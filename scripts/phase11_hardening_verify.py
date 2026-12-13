"""Phase 11 P0 Safety, Correctness & Architecture Hardening Verification Runner (A100 / L4).

Runs:
  1. Hardware DeviceProfile printout + CUDA smoke gate (``triton-lab check --device cuda``)
  2. Full ``pytest -q`` (existing suite + ``tests/test_phase11.py``)
  3. Targeted IR/SASS audit on every Phase 11 modified kernel family:
       - ``max_spills == 0``
       - ``total_f64_ops == 0``
       - ``total_atomic_ops == 0``
       - ``total_dfma_dmul_dadd == 0``
       - ``I2F == 0`` on software FP8 (``fp8_emul``) and W4A16 Marlin TC kernels
  4. ``compute-sanitizer --tool memcheck`` across ``tests/test_phase11.py -m gpu``
  5. Optional ``--check-perf`` spot-check on modified kernels (Cold-L2 + CUDA Graph)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from triton_ops_lab import ops
from triton_ops_lab.artifacts import environment, new_run, output_root, project_root, write_json
from triton_ops_lab.checks import check
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.launch import device_profile
from triton_ops_lab.kernels.rope import build_rope_cache
from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8_frontier_sota_bench as p8  # noqa: E402


@contextmanager
def _capture_group(capture_root: Path, group: str):
    group_dir = capture_root / group
    group_dir.mkdir(parents=True, exist_ok=True)
    prev = os.environ.get("TRITON_LAB_CAPTURE_DIR")
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(group_dir)
    # Clear active fast-dispatch entries (retiring modules safely without unloading)
    # so the next launch compiles/captures IR into group_dir.
    cpp_launcher.clear_fast_cubin_cache(unload_modules=False)
    try:
        yield group_dir
    finally:
        if prev is None:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            os.environ["TRITON_LAB_CAPTURE_DIR"] = prev


def _capture_phase11_kernels(capture_root: Path) -> None:
    torch.manual_seed(11001)
    cap = torch.cuda.get_device_capability()

    # 1. attention_bwd D=128 causal non-aligned N=190
    with _capture_group(capture_root, "attention_bwd_d128_n190"):
        q = torch.randn(2, 4, 190, 128, device="cuda", dtype=torch.float16) * 0.1
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        do = torch.randn_like(q)
        ops.attention_backward(do, q, k, v, causal=True, backend="triton")

    # 2. MoE: gating + zero-atomic sorted-counts alignment + FFN (M=1, E=128, top_k=8)
    with _capture_group(capture_root, "moe_align_and_ffn"):
        x = torch.randn(1, 256, device="cuda", dtype=torch.float16) * 0.25
        w_gu = torch.randn(128, 256, 1024, device="cuda", dtype=torch.float16) * 0.05
        w_dn = torch.randn(128, 512, 256, device="cuda", dtype=torch.float16) * 0.05
        router = torch.randn(1, 128, device="cuda", dtype=torch.float16)
        ops.fused_moe_ffn(x, w_gu, w_dn, router, 8, backend="triton")

    # 3. Sampling: Qwen2.5/3 V=152K top_k=100 & Gemma V=256K top_k=128 + Argmax
    with _capture_group(capture_root, "sampling_v152k_v256k"):
        l_qwen = torch.randn(2, 152064, device="cuda", dtype=torch.float16)
        ops.fused_argmax_logits(l_qwen, backend="triton")
        ops.fused_top_k_top_p_sample(l_qwen, top_k=100, top_p=0.95, temperature=0.8, backend="triton")
        l_gemma = torch.randn(1, 256000, device="cuda", dtype=torch.bfloat16)
        ops.fused_top_k_top_p_sample(l_gemma, top_k=128, top_p=0.95, temperature=0.8, backend="triton")

    # 4. Serving Attention + FP8 emul (reshape_and_cache mixed scales, GQA FP8, MLA mixed FP8/BF16)
    if hasattr(torch, "float8_e4m3fn"):
        with _capture_group(capture_root, "serving_attn_fp8_mixed"):
            b, h_q, h_kv, d, blk_sz, blks_per_seq = 2, 16, 4, 64, 16, 16
            n_blks = b * blks_per_seq
            k_raw = torch.randn(16, h_kv, d, device="cuda", dtype=torch.float16)
            v_raw = torch.randn(16, h_kv, d, device="cuda", dtype=torch.float16)
            kc_f16 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.5
            vc_f16 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.5
            kc_fp8, vc_fp8, ks_ph, _ = quantize_kv_fp8(kc_f16, vc_f16, per_head=True, layout="paged")
            vs_sc = torch.tensor([0.05], device="cuda", dtype=torch.float32)
            slots = torch.arange(16, device="cuda", dtype=torch.int32)
            ops.reshape_and_cache_paged(
                k_raw, v_raw, kc_fp8, vc_fp8, slots, k_scale=ks_ph, v_scale=vs_sc, backend="triton"
            )
            q_gqa = torch.randn(b, h_q, d, device="cuda", dtype=torch.float16) * 0.25
            bt = torch.arange(n_blks, device="cuda", dtype=torch.int32).view(b, blks_per_seq)
            sl = torch.full((b,), blks_per_seq * blk_sz, device="cuda", dtype=torch.int32)
            ops.gqa_paged_decode(
                q_gqa, kc_fp8, vc_fp8, bt, sl, k_scale=ks_ph, v_scale=vs_sc, backend="triton"
            )

            # MLA mixed FP8 latent + BF16 rope
            q_nope = torch.randn(b, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.25
            q_rope = torch.randn(b, 16, 64, device="cuda", dtype=torch.bfloat16) * 0.25
            kv_lat = torch.randn(n_blks, blk_sz, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            kr_bf16 = torch.randn(n_blks, blk_sz, 64, device="cuda", dtype=torch.bfloat16) * 0.5
            kv_sc = (kv_lat.float().abs().amax().clamp_min(1e-6) / 448.0).reshape(1).to(torch.float32)
            kv_fp8 = (kv_lat.float() / kv_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            ops.mla_paged_decode(
                q_nope, q_rope, kv_fp8, kr_bf16, bt, sl, kv_scale=kv_sc, backend="triton"
            )

    # 4b. Dedicated fp8_emul codec kernels (proving strict I2F == 0 on both decode & encode)
    with _capture_group(capture_root, "fp8_emul_codec"):
        import triton
        import triton.language as tl

        from triton_ops_lab.kernels.capture import capture as _cap
        from triton_ops_lab.kernels.fp8_emul import fp8_e4m3fn_u8_to_fp16, fp32_to_fp8_e4m3fn_u8

        @triton.jit
        def _fp8_emul_decode_audit(InPtr, OutPtr):
            offs = tl.arange(0, 256)
            tl.store(OutPtr + offs, fp8_e4m3fn_u8_to_fp16(tl.load(InPtr + offs)))

        @triton.jit
        def _fp8_emul_encode_audit(InPtr, OutPtr):
            offs = tl.arange(0, 256)
            tl.store(OutPtr + offs, fp32_to_fp8_e4m3fn_u8(tl.load(InPtr + offs)))

        u8_in = torch.arange(256, device="cuda", dtype=torch.uint8)
        f16_out = torch.empty(256, device="cuda", dtype=torch.float16)
        _cap(_fp8_emul_decode_audit[(1,)](u8_in, f16_out), "fp8-emul-decode")
        f32_in = torch.randn(256, device="cuda", dtype=torch.float32)
        u8_out = torch.empty(256, device="cuda", dtype=torch.uint8)
        _cap(_fp8_emul_encode_audit[(1,)](f32_in, u8_out), "fp8-emul-encode")

    # 5. SwiGLU packed M=70000 (> 65535 grid.y)
    with _capture_group(capture_root, "swiglu_packed_70k"):
        gu = torch.randn(70000, 512, device="cuda", dtype=torch.float16) * 0.5
        ops.swiglu_packed(gu, backend="triton")

    # 6. QK-Norm + RoPE + Cache with Gemma-3 weight_offset=1.0
    with _capture_group(capture_root, "qk_norm_rope_gemma3"):
        q = torch.randn(2, 16, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k = torch.randn(2, 4, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v = torch.randn(2, 4, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        qw = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
        kw = torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.1
        cos, sin = build_rope_cache(64, 128, device="cuda", dtype=torch.float32)
        kc = torch.zeros(2, 4, 64, 128, device="cuda", dtype=torch.bfloat16)
        vc = torch.zeros_like(kc)
        ops.qk_norm_rope_and_cache(
            q, k, v, qw, kw, kc, vc, cos, sin, pos=16, eps=1e-6, weight_offset=1.0, backend="triton"
        )

    # 7. W4A16 Marlin TC + Matmul fused/prefill + SwiGLU prefill
    with _capture_group(capture_root, "matmul_w4a16_and_prefill"):
        a1 = torch.randn(1, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
        w4 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
        qw4, sc4, zr4 = ops.pack_int4_weights(w4, group_size=128, symmetric=True)
        ops.matmul_w4a16(a1, qw4, sc4, zr4, group_size=128, backend="triton")

        am = torch.randn(512, 1024, device="cuda", dtype=torch.float16) * (1.0 / 32.0)
        bm = torch.randn(1024, 2048, device="cuda", dtype=torch.float16) * (1.0 / 32.0)
        ops.matmul(am, bm, variant="fused", backend="triton")
        ops.matmul_swiglu_prefill(am, bm, bm, backend="triton")
        if cap >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
            from triton_ops_lab.kernels.matmul import quantize_fp8_blockwise

            qa, sa, qb, sb = quantize_fp8_blockwise(am, bm)
            ops.matmul_fp8_blockwise(qa, qb, sa, sb, backend="triton")

    # 8. Fused AdamW (int64 offsets)
    with _capture_group(capture_root, "optimizer_adamw"):
        p = torch.randn(65536, device="cuda", dtype=torch.bfloat16)
        g = torch.randn_like(p) * 0.1
        m = torch.zeros(65536, device="cuda", dtype=torch.float32)
        v_sq = torch.zeros_like(m)
        ops.fused_adamw_step(p, g, m, v_sq, step=1, backend="triton")

    torch.cuda.synchronize()


def _audit_i2f_on_fp8_and_w4a16(capture_root: Path, ir_audit: dict) -> dict[str, int]:
    """Verify zero I2F instructions in SASS for fp8_emul codec, FP8 cache writer & W4A16 Marlin TC."""
    i2f_counts: dict[str, int] = {}
    for label in ir_audit:
        if not (
            label.startswith("fp8_emul_codec/")
            or (label.startswith("serving_attn_fp8_mixed/") and "reshape-and-cache-paged" in label)
            or (label.startswith("matmul_w4a16_and_prefill/") and "w4a16-marlin-tc" in label)
        ):
            continue
        sass_path = capture_root / label / "kernel.sass"
        if not sass_path.is_file():
            continue
        sass_text = sass_path.read_text()
        i2f_counts[label] = len(re.findall(r"\bI2F\b", sass_text))
    return i2f_counts


def _run_memcheck_phase11(sanitizer: str | None) -> dict:
    if not sanitizer:
        return {"status": "missing_tool"}
    cmd = [
        sanitizer,
        "--tool",
        "memcheck",
        "--target-processes",
        "application-only",
        "--print-limit",
        "10",
        "--error-exitcode",
        "1",
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase11.py",
        "-m",
        "gpu",
        "-q",
    ]
    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=project_root(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
    )
    return {
        "status": "passed" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 2),
        "tail": proc.stdout[-3000:],
    }


def _run_perf_spotcheck() -> dict:
    """Fast Cold-L2 + CUDA Graph latency spot-check on Phase 11 modified kernels."""
    torch.manual_seed(11099)
    results = {}

    # 1. GQA Paged Decode (Llama-3-8B: B=1, H_q=32, H_kv=8, D=128, N_kv=4096)
    b, h_q, h_kv, d, blk_sz, blks = 1, 32, 8, 128, 16, 256
    q = torch.randn(b, h_q, d, device="cuda", dtype=torch.float16) * (1.0 / math.sqrt(d))
    kc = torch.randn(blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
    vc = torch.randn(blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
    bt = torch.arange(blks, device="cuda", dtype=torch.int32).view(b, blks)
    sl = torch.full((b,), blks * blk_sz, device="cuda", dtype=torch.int32)
    results["gqa_paged_decode_b1_4k_fp16"] = {
        "cold_l2_ms": round(
            p8._time_cold_l2(lambda: ops.gqa_paged_decode(q, kc, vc, bt, sl, backend="triton")), 4
        ),
        "graph_ms": round(
            p8._time_cuda_graph(lambda: ops.gqa_paged_decode(q, kc, vc, bt, sl, backend="triton")), 4
        ),
    }

    # 2. MoE FFN (Mixtral-8x7B style M=1 and M=32, now CUDA Graph capturable!)
    for m_tok in (1, 32):
        xm = torch.randn(m_tok, 1024, device="cuda", dtype=torch.float16) * 0.1
        w_gu = torch.randn(8, 1024, 4096, device="cuda", dtype=torch.float16) * 0.05
        w_dn = torch.randn(8, 2048, 1024, device="cuda", dtype=torch.float16) * 0.05
        rt = torch.randn(m_tok, 8, device="cuda", dtype=torch.float16)
        results[f"fused_moe_ffn_m{m_tok}_e8_k2"] = {
            "cold_l2_ms": round(
                p8._time_cold_l2(lambda: ops.fused_moe_ffn(xm, w_gu, w_dn, rt, 2, backend="triton")), 4
            ),
            "graph_ms": round(
                p8._time_cuda_graph(lambda: ops.fused_moe_ffn(xm, w_gu, w_dn, rt, 2, backend="triton")),
                4,
            ),
        }

    # 3. Sampling: Llama-3 V=128256 top_k=50 and Qwen3 V=152064 top_k=100
    for name, v_sz, tk in [("llama3_v128k_k50", 128256, 50), ("qwen3_v152k_k100", 152064, 100)]:
        lg = torch.randn(1, v_sz, device="cuda", dtype=torch.float16)
        results[f"sampling_{name}"] = {
            "cold_l2_ms": round(
                p8._time_cold_l2(
                    lambda lg=lg, tk=tk: ops.fused_top_k_top_p_sample(
                        lg, top_k=tk, top_p=0.95, temperature=0.8, backend="triton"
                    )
                ),
                4,
            ),
            "graph_ms": round(
                p8._time_cuda_graph(
                    lambda lg=lg, tk=tk: ops.fused_top_k_top_p_sample(
                        lg, top_k=tk, top_p=0.95, temperature=0.8, backend="triton"
                    )
                ),
                4,
            ),
        }

    # 4. W4A16 M=1 4096x4096
    a1 = torch.randn(1, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    w4 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    qw4, sc4, zr4 = ops.pack_int4_weights(w4, group_size=128, symmetric=True)
    results["w4a16_m1_4096x4096"] = {
        "cold_l2_ms": round(
            p8._time_cold_l2(
                lambda: ops.matmul_w4a16(a1, qw4, sc4, zr4, group_size=128, backend="triton")
            ),
            4,
        ),
        "graph_ms": round(
            p8._time_cuda_graph(
                lambda: ops.matmul_w4a16(a1, qw4, sc4, zr4, group_size=128, backend="triton")
            ),
            4,
        ),
    }

    # 5. SwiGLU packed (4096 x 14336)
    gu = torch.randn(4096, 2 * 14336, device="cuda", dtype=torch.float16) * 0.25
    results["swiglu_packed_4096x14336"] = {
        "cold_l2_ms": round(
            p8._time_cold_l2(lambda: ops.swiglu_packed(gu, backend="triton")), 4
        ),
        "graph_ms": round(
            p8._time_cuda_graph(lambda: ops.swiglu_packed(gu, backend="triton")), 4
        ),
    }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="phase11-hardening")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--skip-pytest", action="store_true")
    parser.add_argument("--skip-sanitizer", action="store_true")
    parser.add_argument("--check-perf", action="store_true")
    args = parser.parse_args()

    out_dir = new_run(
        output_root(Path(args.output_root) if args.output_root else None),
        args.tag,
    )
    capture_root = out_dir / "ir_capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    cuobjdump = p8.find_cuda_tool("cuobjdump")
    sanitizer = p8.find_cuda_tool("compute-sanitizer")

    prof = device_profile(torch.device("cuda"))
    print(f"[Phase 11] Output dir: {out_dir}")
    print(
        f"[Phase 11] GPU DeviceProfile: sm_count={prof.sm_count}, cap={prof.capability}, "
        f"max_smem_optin={prof.max_smem_optin}, l2_bytes={prof.l2_cache_bytes}, "
        f"has_large_smem={prof.has_large_smem}, is_datacenter_high_bw={prof.is_datacenter_high_bw}, "
        f"supports_native_fp8={prof.supports_native_fp8}"
    )

    # 1. Smoke gate
    print("[1/5] Running CUDA smoke gate...")
    smoke = check(device="cuda")
    smoke_ok = all(r["passed"] for r in smoke)
    print(f"  smoke passed: {sum(r['passed'] for r in smoke)}/{len(smoke)}")

    # 2. Full pytest
    pytest_res = {"status": "skipped", "returncode": 0}
    if not args.skip_pytest:
        print("[2/5] Running full pytest suite...")
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=project_root(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        pytest_res = {
            "status": "passed" if proc.returncode == 0 else "failed",
            "returncode": proc.returncode,
            "seconds": round(time.time() - t0, 2),
            "tail": proc.stdout[-3000:],
        }
        print(f"  pytest {pytest_res['status']} ({pytest_res['seconds']}s)")
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
    else:
        print("[2/5] Skipping full pytest (--skip-pytest)")

    # 3. Targeted IR/SASS audit
    print("[3/5] Capturing & auditing IR/SASS for all Phase 11 modified kernels...")
    _capture_phase11_kernels(capture_root)
    ir_audit = p8.inspect_ir_and_sass(capture_root, cuobjdump)
    i2f_counts = _audit_i2f_on_fp8_and_w4a16(capture_root, ir_audit)

    max_spills = max((int(v["spills"] or 0) for v in ir_audit.values()), default=0)
    total_f64 = sum(int(v["ptx"]["f64_ops"]) for v in ir_audit.values())
    total_atom = sum(int(v["ptx"]["atomic_ops"]) for v in ir_audit.values())
    total_dfma = sum(int(v["sass"]["DFMA_DMUL_DADD"]) for v in ir_audit.values())
    total_i2f = sum(i2f_counts.values())
    ir_ok = (
        len(ir_audit) > 0
        and max_spills == 0
        and total_f64 == 0
        and total_atom == 0
        and total_dfma == 0
        and total_i2f == 0
    )
    print(
        f"  IR Gate ({len(ir_audit)} kernels): spills={max_spills}, f64={total_f64}, "
        f"atomic={total_atom}, dfma={total_dfma}, fp8/w4a16_i2f={total_i2f} -> "
        f"{'PASS' if ir_ok else 'FAIL'}"
    )

    # 4. compute-sanitizer memcheck on test_phase11.py
    if args.skip_sanitizer:
        san = {"status": "skipped", "returncode": 0}
        print("[4/5] Skipping compute-sanitizer (--skip-sanitizer)")
    else:
        print("[4/5] Running compute-sanitizer --tool memcheck on tests/test_phase11.py...")
        san = _run_memcheck_phase11(sanitizer)
        print(f"  sanitizer: {san['status']} ({san.get('seconds', 0)}s)")
        if san["status"] == "failed":
            print(san.get("tail", "")[-2000:])
    san_ok = san["status"] in {"passed", "skipped"}

    # 5. Optional perf spot-check
    perf = {}
    if args.check_perf:
        print("[5/5] Running Cold-L2 + CUDA Graph perf spot-check on modified kernels...")
        perf = _run_perf_spotcheck()
        print("  perf spot-check:", json.dumps(perf, indent=2))
    else:
        print("[5/5] Perf spot-check skipped (pass --check-perf to run)")

    summary = {
        "phase": "Phase 11 P0 Safety, Correctness & Architecture Hardening",
        "tag": args.tag,
        "environment": environment(),
        "device_profile": {
            "sm_count": prof.sm_count,
            "capability": list(prof.capability),
            "max_smem_optin": prof.max_smem_optin,
            "l2_cache_bytes": prof.l2_cache_bytes,
            "has_large_smem": prof.has_large_smem,
            "is_datacenter_high_bw": prof.is_datacenter_high_bw,
            "supports_native_fp8": prof.supports_native_fp8,
        },
        "smoke_passed": sum(r["passed"] for r in smoke),
        "smoke_total": len(smoke),
        "pytest": pytest_res,
        "ir_gate_totals": {
            "kernels_audited": len(ir_audit),
            "max_spills": max_spills,
            "total_f64_ops": total_f64,
            "total_atomic_ops": total_atom,
            "total_dfma_dmul_dadd": total_dfma,
            "fp8_and_w4a16_i2f_counts": i2f_counts,
            "passed": ir_ok,
        },
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
        "perf_spotcheck": perf,
        "fast_cubin_cache_stats": cpp_launcher.fast_cubin_cache_stats(),
        "all_gates_passed": bool(smoke_ok and pytest_res["returncode"] == 0 and ir_ok and san_ok),
    }
    summary_path = out_dir / "phase11-hardening-summary.json"
    write_json(summary_path, summary)
    print(f"[Phase 11] Summary written to: {summary_path}")
    print(f"[Phase 11] ALL GATES PASSED: {summary['all_gates_passed']}")
    return 0 if summary["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
