"""Create a private, self-contained notebook from a clean Git commit.

Run with uv run --frozen python scripts/build_colab_delivery.py.
Only tracked committed files travel; the generated notebook remains in storage.
"""

import argparse
import base64
import hashlib
import subprocess
import textwrap

from triton_ops_lab.artifacts import new_run, output_root, project_root, write_json


def build(root, suite="baseline-audit"):
    project = project_root()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=project).strip():
        raise RuntimeError("Commit/review changes before delivery; a clean checkout is required")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    path = new_run(root, "colab-" + suite)
    bundle = path / "source.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "HEAD"], cwd=project, check=True)
    data = bundle.read_bytes()
    payload = "\n".join(textwrap.wrap(base64.b64encode(data).decode(), 100))
    cells = []

    def cell(kind, source, **metadata):
        c = dict(
            cell_type=kind,
            id=f"delivery-{len(cells)}",
            metadata=metadata,
            source=source.splitlines(True),
        )
        if kind == "code":
            compile(source, "colab-cell", "exec")
            c.update(execution_count=None, outputs=[])
        cells.append(c)

    cell(
        "markdown",
        f"# Triton {suite} · {commit[:7]}\n"
        "Select L4/A100. Frozen uv environment. Correctness gates precede timing. "
        "Event and CUDA Graph protocols must be reported separately. "
        "Three runs use rotated backend order on tuning shapes. "
        "Download evidence before deleting the runtime.\n",
    )
    setup = (
        f"""#@title Restore exact source and install locked environment
import base64, hashlib, json, os, subprocess, sys, time, shutil
from pathlib import Path
COMMIT = {commit!r}
SUITE = {suite!r}
PROJECT = Path('/content/triton-ops-lab')
OUTPUT = Path('/content/triton-'+SUITE+'-evidence')
OUTPUT.mkdir(exist_ok=True)
os.environ['TRITON_LAB_OUTPUT_ROOT'] = str(OUTPUT)
os.environ['MPLBACKEND'] = 'Agg'
os.environ['TRITON_DEFAULT_FP_FUSION'] = '1'
for _p in Path('/tmp').glob('torchinductor*'):
    shutil.rmtree(_p, ignore_errors=True)
if SUITE.startswith('study-'):
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
payload = base64.b64decode("""
        + "'''\n"
        + payload
        + "\n''')\n"
        + f"""
assert hashlib.sha256(payload).hexdigest() == {hashlib.sha256(data).hexdigest()!r}
bundle = Path('/content/triton-source.bundle')
bundle.write_bytes(payload)
if not PROJECT.exists():
    subprocess.run(['git','clone',str(bundle),str(PROJECT)],check=True)
    subprocess.run(['git','checkout','--detach',COMMIT],cwd=PROJECT,check=True)
else:
    subprocess.run(['git','fetch',str(bundle),'HEAD'],cwd=PROJECT,check=True)
    subprocess.run(['git','checkout','--force','--detach',COMMIT],cwd=PROJECT,check=True)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip()==COMMIT
assert not subprocess.check_output(['git','status','--porcelain'],cwd=PROJECT,text=True).strip()
subprocess.run([sys.executable,'-m','pip','install','uv==0.12.15'],check=True)
def run(label, args, allowed=(0,), stream=False):
    start=time.time()
    if stream:
        with (OUTPUT/(label+'.log')).open('w') as log:
            process=subprocess.Popen(args,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in process.stdout:
                log.write(line); log.flush(); print(line.rstrip(),flush=True)
            code=process.wait()
        tail=(OUTPUT/(label+'.log')).read_text()[-3500:]
    else:
        result=subprocess.run(args,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (OUTPUT/(label+'.log')).write_text(result.stdout)
        code,tail=result.returncode,result.stdout[-3500:]
    (OUTPUT/(label+'.status.json')).write_text(json.dumps(dict(returncode=code,seconds=time.time()-start,commit=COMMIT)))
    print(label, 'exit=',code, tail, flush=True)
    if code not in allowed: raise RuntimeError(label+' failed; retain evidence')
run('install',['uv','sync','--frozen'])
run('doctor',['uv','run','--frozen','triton-lab','doctor'])
print('SETUP_COMPLETE')
"""
    )
    cell("code", setup, cellView="form")
    cell(
        "code",
        """run('cuda-correctness',['uv','run','--frozen','triton-lab','check','--device','cuda'])
run('gpu-tests',['uv','run','--frozen','python','scripts/gpu_tools.py','check'])
print('GPU_CORRECTNESS_COMPLETE')
""",
    )
    cell(
        "code",
        """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
for repetition in range(3):
    for mode in ('events','graphs'):
        cfg=json.loads((PROJECT/('configs/'+SUITE+'-'+mode+'.json')).read_text())
        backends=cfg['backends']
        shift=(repetition*len(backends))//3
        cfg['backends']=backends[shift:]+backends[:shift]
        label='audit-'+mode+'-'+str(repetition+1)
        cfg['name']=label
        config_path=OUTPUT/(label+'.json')
        config_path.write_text(json.dumps(cfg,indent=2))
        # Exit 1 means recorded failed rows; retain them and continue the audit.
        # Exit 2/unexpected setup errors stop the stage.
        run(label,['uv','run','--frozen','triton-lab','bench','--config',str(config_path)],allowed=(0,1))
print('BASELINE_AUDIT_COMPLETE')
if SUITE == 'gemm-tune':
    for case_id in ('fused-tail-float16','fused-large-float16'):
        run('host-profile-'+case_id,['uv','run','--frozen','python','scripts/gemm_host_profile.py','--case',case_id])
""",
    )
    if suite == "gpu-resource":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('resource-audit',['uv','run','--frozen','python','scripts/gpu_resource_audit.py','run'],allowed=(0,1))
print('RESOURCE_AUDIT_COMPLETE; inspect individual tool statuses before claiming validation')
"""
        compile(source, "resource-audit-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton GPU resources and memcheck · {commit[:7]}\n",
            "L4. Exact uv environment. Development shapes only; no performance measurement. "
            "Missing tools/permissions are not passes. Download evidence before runtime deletion.\n",
        ]
    if suite == "phase1-verify":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('phase1-verify',['uv','run','--frozen','python','scripts/phase1_verify.py'],allowed=(0,1),stream=True)
print('PHASE1_VERIFY_COMPLETE; inspect phase1-verification-summary.json')
"""
        compile(source, "phase1-verify-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 1 verification (L4/A100) · {commit[:7]}\n",
            "Locked PyTorch 2.8.0 + Triton 3.4.0. Runs correctness gates, PTX/SASS audit "
            "(MUFU.EX2 / MUFU.TANH / LDG.128 / zero FP64), exp2 A/B, Event & Graph paired "
            "benchmarks, and compute-sanitizer. Download evidence before runtime deletion.\n",
        ]
    if suite == "phase2-verify":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('phase2-verify',['uv','run','--frozen','python','scripts/phase2_verify.py'],allowed=(0,1),stream=True)
print('PHASE2_VERIFY_COMPLETE; inspect phase2-verification-summary.json')
"""
        compile(source, "phase2-verify-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 2 verification (A10/L4/A100) · {commit[:7]}\n",
            "Locked PyTorch 2.8.0 + Triton 3.4.0. Runs correctness gates, PTX/SASS audit "
            "(LDG.128 / STG.128 / zero K-loop div / zero FP64), Split-KV & FA4 tau=8.0 A/B, "
            "Split-K GEMM A/B, Conv2D 1x1/3x3/NHWC/ReLU & TinyCNN Event/Graph paired benchmarks, "
            "and compute-sanitizer. Download evidence before runtime deletion.\n",
        ]
    if suite == "phase3-verify":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('phase3-verify',['uv','run','--frozen','python','scripts/phase3_verify.py','--full-sanitizer'],allowed=(0,1),stream=True)
print('PHASE3_VERIFY_COMPLETE; inspect phase3-verification-summary.json')
"""
        compile(source, "phase3-verify-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 3 verification & 3.4.0 seal (A10/L4/A100) · {commit[:7]}\n",
            "Locked PyTorch 2.8.0 + Triton 3.4.0. Runs correctness gates, PTX/SASS audit "
            "(f64_ops=0 / LDG.128 / MUFU.RSQ / MUFU.EX2 / MUFU.TANH), Strided Attention, "
            "TinyTransformer & TinyCNN FP16/BF16 Event & Graph paired benchmarks, "
            "torch.library.triton_op fullgraph=True + CUDA Graph verification, policy-v2 arch "
            "pruning checks, and --full-sanitizer (memcheck/racecheck/initcheck/synccheck). "
            "Download evidence before runtime deletion.\n",
        ]
    if suite == "phase35-verify":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('phase35-verify',['uv','run','--frozen','python','scripts/phase35_verify.py'],allowed=(0,1),stream=True)
print('PHASE35_VERIFY_COMPLETE; inspect phase35-verification-summary.json')
"""
        compile(source, "phase35-verify-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 3.5 deep performance sprint (A10/L4/A100) · {commit[:7]}\n",
            "Locked PyTorch 2.8.0 + Triton 3.4.0. Runs attn-long large-tile & prescale/transpose-K/"
            "eviction A/B, live A10 policy-v2-sm_86 freeze & gemm-square check, TinyTransformer "
            "7->5 kernel ablation, real LLM-scale E2E benchmarks, SASS audit, and memcheck. "
            "Download evidence before runtime deletion.\n",
        ]
    if suite == "phase4-verify":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('phase4-verify-triton340',['uv','run','--frozen','python','scripts/phase4_verify.py','--tag','triton340','--skip-sanitizer'],allowed=(0,1),stream=True)
if not Path('/content/venv-triton39/bin/python').exists():
    run('setup-triton39-venv',['uv','venv','/content/venv-triton39','--python','3.12'])
    run('install-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','-r','envs/triton39/requirements-cuda.txt'])
run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
base_jsons=sorted(OUTPUT.glob('*/phase4-verification-summary-triton340.json'))
cmd=['/content/venv-triton39/bin/python','scripts/phase4_verify.py','--tag','triton39']
if base_jsons:
    cmd+=['--compare-baseline',str(base_jsons[-1])]
run('phase4-verify-triton39',cmd,allowed=(0,1),stream=True)
print('PHASE4_VERIFY_COMPLETE; inspect phase4-verification-summary-triton340.json & triton39.json')
"""
        compile(source, "phase4-verify-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 4 verification: Dual-Env (3.4.0 vs 3.7-3.9+) + C++ CUBIN Launcher + Backward/GQA/MLA · {commit[:7]}\n",
            "Runs sealed Triton 3.4.0 baseline and isolated envs/triton39 frontier env on the same GPU. "
            "Covers C++ CUBIN Launcher vs Python Event A/B, GEMM & FlashAttention-2 Backward, "
            "GQA & MLA (Prefill/Decode), SASS audit (f64_ops=0/spills=0), and compute-sanitizer memcheck. "
            "Download evidence before runtime deletion.\n",
        ]
    if suite == "phase5-e2e":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
for preset in ('qwen2.5-0.5b', 'deepseek-mla-lite'):
    out_json = OUTPUT / f'phase5-e2e-{preset}.json'
    run('phase5-e2e-'+preset,['uv','run','--frozen','python','scripts/phase5_e2e_bench.py','--preset',preset,'--prompt-len','512','--decode-steps','32','--output',str(out_json)],allowed=(0,1),stream=True)
print('PHASE5_E2E_COMPLETE; inspect phase5-e2e-*.json')
"""
        compile(source, "phase5-e2e-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 5 E2E LLM Prefill TTFT & Decode TPOT Benchmark · {commit[:7]}\n",
            "Single L4/A10 real-architecture ablation (Qwen2.5-0.5B GQA & DeepSeek-MLA-Lite) "
            "with pre-timing parity gates, Event/Graph separation, C++ CUBIN decode A/B, and Peak VRAM tracking.\n",
        ]
    if suite == "phase6-sota":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
for preset in ('qwen2.5-0.5b', 'deepseek-mla-lite'):
    out_json = OUTPUT / f'phase5-e2e-{preset}.json'
    run('phase5-e2e-'+preset,['uv','run','--frozen','python','scripts/phase5_e2e_bench.py','--preset',preset,'--prompt-len','512','--decode-steps','32','--output',str(out_json)],allowed=(0,1),stream=True)
run('phase6-sota-triton340',['uv','run','--frozen','python','scripts/phase6_sota_verify.py','--tag','triton340','--skip-sanitizer'],allowed=(0,1),stream=True)
if not Path('/content/venv-triton39/bin/python').exists():
    run('setup-triton39-venv',['uv','venv','/content/venv-triton39','--python','3.12'])
    run('install-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','-r','envs/triton39/requirements-cuda.txt'])
run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
run('phase6-sota-triton39',['/content/venv-triton39/bin/python','scripts/phase6_sota_verify.py','--tag','triton39'],allowed=(0,1),stream=True)
print('PHASE6_SOTA_COMPLETE; inspect phase5-e2e-*.json & phase6-sota-summary-*.json')
"""
        compile(source, "phase6-sota-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 6 SOTA Frontier Push + Phase 5 E2E (Colab L4/A10) · {commit[:7]}\n",
            "One-shot verification of Phase 5 E2E (Qwen2.5-0.5B & DeepSeek-MLA-Lite) + Phase 6 all 4 SOTA tracks "
            "(Paged/Split-KV/Ragged/FP8 KV Serving Attention, Large-Tile Attn Bwd & Fused dGELU+dBias, "
            "Persistent+FP8 GEMM & Liger-level RMSNorm/SwiGLU/RoPE/FusedLinearCE, C++ CUBIN Launcher v2 Dynamic Decode, "
            "PTX/SASS f64_ops=0 & compute-sanitizer memcheck). Download evidence before runtime deletion.\n",
        ]
    if suite == "phase7-sota":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('pytest-triton340',['uv','run','--frozen','pytest','-q'],allowed=(0,1),stream=True)
for preset in ('qwen2.5-0.5b', 'deepseek-mla-lite'):
    out_json = OUTPUT / f'phase5-e2e-{preset}.json'
    run('phase5-e2e-'+preset,['uv','run','--frozen','python','scripts/phase5_e2e_bench.py','--preset',preset,'--prompt-len','512','--decode-steps','32','--output',str(out_json)],allowed=(0,1),stream=True)
run('phase7-sota-triton340',['uv','run','--frozen','python','scripts/phase7_sota_verify.py','--tag','triton340','--skip-sanitizer'],allowed=(0,1),stream=True)
if not Path('/content/venv-triton39/bin/python').exists():
    run('setup-triton39-venv',['uv','venv','/content/venv-triton39','--python','3.12'])
    run('install-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','-r','envs/triton39/requirements-cuda.txt'])
run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
run('pytest-triton39',['/content/venv-triton39/bin/python','-m','pytest','tests/test_phase7.py','tests/test_phase6.py','-q'],allowed=(0,1),stream=True)
run('phase7-sota-triton39',['/content/venv-triton39/bin/python','scripts/phase7_sota_verify.py','--tag','triton39'],allowed=(0,1),stream=True)
print('PHASE7_SOTA_COMPLETE; inspect phase5-e2e-*.json & phase7-sota-summary-*.json')
"""
        compile(source, "phase7-sota-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 7 Universal SOTA Engine (Colab L4/A100) · {commit[:7]}\n",
            "Full dual-env (Triton 3.4.0 locked + Triton 3.9.0 frontier) verification: "
            "pytest, Phase 5 E2E (Qwen2.5-0.5B & DeepSeek-MLA-Lite), and Phase 7 6-Track SOTA suite "
            "(Head-Grouped Tensor Core Paged/FP8/Contiguous GQA & MLA + Sliding Window + Cache Writer, "
            "Decode GEMV FP16/W8A16/SwiGLU, Persistent & Ada sm_89 0-Spill FP8 GEMM, Liger-level LLM Ops v2, "
            "0-Spill Backward Autograd, Full-Model C++ CubinSequence Decode, PTX/SASS audit & memcheck).\n",
        ]
    if suite == "phase8-frontier":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('pytest-triton340',['uv','run','--frozen','pytest','-q'],allowed=(0,1),stream=True)
Path('/tmp/t340-pins.txt').write_text('torch==2.8.0\\ntriton==3.4.0\\n')
run('install-sota-competitors-t340',['uv','pip','install','--python','.venv/bin/python','--no-deps','liger-kernel','packaging'],allowed=(0,1),stream=True)
run('install-flashinfer-t340',['uv','pip','install','--python','.venv/bin/python','-c','/tmp/t340-pins.txt','flashinfer-python','ninja'],allowed=(0,1),stream=True)
run('phase8-frontier-triton340',['.venv/bin/python','scripts/phase8_frontier_sota_bench.py','--tag','triton340','--skip-sanitizer'],allowed=(0,1),stream=True)
if not Path('/content/venv-triton39/bin/python').exists():
    run('setup-triton39-venv',['uv','venv','/content/venv-triton39','--python','3.12'])
    run('install-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','-r','envs/triton39/requirements-cuda.txt'])
run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
run('install-liger-t39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','liger-kernel','packaging'],allowed=(0,1),stream=True)
run('pytest-triton39',['/content/venv-triton39/bin/python','-m','pytest','tests/test_phase8.py','tests/test_phase7.py','-q'],allowed=(0,1),stream=True)
run('phase8-frontier-triton39',['/content/venv-triton39/bin/python','scripts/phase8_frontier_sota_bench.py','--tag','triton39'],allowed=(0,1),stream=True)
print('PHASE8_FRONTIER_COMPLETE; inspect */phase8-frontier-summary.json')
"""
        compile(source, "phase8-frontier-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 8 Frontier SOTA Arena (L4/A100/H100) · {commit[:7]}\n",
            "Un-gamed head-to-head SOTA comparison against NVIDIA cuBLASLt FP8 (torch._scaled_mm), "
            "FlashInfer, Liger-Kernel, and torch.compile(max-autotune / reduce-overhead) under BOTH "
            "Cold-L2 (64 MB L2 Flush) and Hot-L2 (CUDA Graph), plus measured silicon Roofline % SOL, "
            "DeepSeek-V3 Blockwise FP8 GEMM, Vocab-Tiled Flash Linear+CE (V=32K/128K), 8B-scale E2E, "
            "dual-env IR/SASS audit (0 spills/0 f64/0 atomic) & compute-sanitizer memcheck.\n",
        ]
    if suite == "phase9-sota":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
run('pytest-triton340',['uv','run','--frozen','pytest','-q'],allowed=(0,1),stream=True)
Path('/tmp/t340-pins.txt').write_text('torch==2.8.0\\ntriton==3.4.0\\n')
run('install-sota-competitors-t340',['uv','pip','install','--python','.venv/bin/python','--no-deps','liger-kernel','packaging'],allowed=(0,1),stream=True)
run('install-flashinfer-t340',['uv','pip','install','--python','.venv/bin/python','-c','/tmp/t340-pins.txt','flashinfer-python','ninja'],allowed=(0,1),stream=True)
run('phase9-sota-triton340',['.venv/bin/python','scripts/phase9_sota_suite_bench.py','--tag','triton340','--skip-sanitizer'],allowed=(0,1),stream=True)
san = shutil.which('compute-sanitizer') or next((str(p) for p in sorted(Path('/usr/local').glob('cuda*/bin/compute-sanitizer'), reverse=True) if p.is_file()), None)
if san:
    run('sanitizer-triton340',[san,'--tool','memcheck','--target-processes','application-only','--print-limit','10','--error-exitcode','1','.venv/bin/python','-m','pytest','tests/test_phase9.py','tests/test_phase8.py','-m','gpu','-q'],allowed=(0,1),stream=True)
if not Path('/content/venv-triton39/bin/python').exists():
    run('setup-triton39-venv',['uv','venv','/content/venv-triton39','--python','3.12'])
    run('install-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','-r','envs/triton39/requirements-cuda.txt'])
run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
run('install-liger-t39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','liger-kernel','packaging'],allowed=(0,1),stream=True)
run('pytest-triton39',['/content/venv-triton39/bin/python','-m','pytest','tests/test_phase9.py','tests/test_phase8.py','tests/test_phase7.py','-q'],allowed=(0,1),stream=True)
run('phase9-sota-triton39',['/content/venv-triton39/bin/python','scripts/phase9_sota_suite_bench.py','--tag','triton39','--skip-sanitizer'],allowed=(0,1),stream=True)
if san:
    run('sanitizer-triton39',[san,'--tool','memcheck','--target-processes','application-only','--print-limit','10','--error-exitcode','1','/content/venv-triton39/bin/python','-m','pytest','tests/test_phase9.py','tests/test_phase8.py','-m','gpu','-q'],allowed=(0,1),stream=True)
print('PHASE9_SOTA_COMPLETE; inspect */phase9-sota-summary.json')
"""
        compile(source, "phase9-sota-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 9 Zero-Weakness & Frontier SOTA Operator Library (L4/A100/H100) · {commit[:7]}\n",
            "Full 13-Arena SOTA Suite: Part A zero-weakness verification vs cuBLASLt FP8, LIVE FlashInfer TC, "
            "Liger-Kernel & torch.compile(max-autotune / reduce-overhead) under Cold-L2 + CUDA Graph; "
            "Part B 6 new frontier operator families (MoE, W4A16 INT4, Mamba-2 SSD, LLM Sampling V=128K, "
            "Qwen3 QK-Norm+RoPE+Cache & Fused Prefill GEMM+SwiGLU, Fused AdamW); "
            "Dual-env Triton 3.4.0 & 3.9.0 IR/SASS audit (0 spills/0 f64/0 atomic/0 DFMA) & memcheck.\n",
        ]
    if suite == "phase11-hardening":
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
sys.path.insert(0, str(PROJECT / 'src'))
from triton_ops_lab.resource_audit import sanitizer_result

def run_standalone_san(pybin, tag):
    san = shutil.which('compute-sanitizer') or next((str(p) for p in sorted(Path('/usr/local').glob('cuda*/bin/compute-sanitizer'), reverse=True) if p.is_file()), None)
    if not san:
        return {'status': 'missing_tool'}
    print(f'=== STANDALONE SANITIZER ({tag}) ===', flush=True)
    cmd = [san, '--tool', 'memcheck', '--target-processes', 'application-only', '--print-limit', '10', '--error-exitcode', '1', str(pybin), '-u', '-m', 'pytest', 'tests/test_phase11.py', '-m', 'gpu', '-v']
    p = subprocess.Popen(cmd, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if any(tok in line for tok in ('PASSED', 'FAILED', 'ERROR', 'Invalid', 'passed in', 'ERROR SUMMARY')):
            print(line, end='', flush=True)
    rc = p.wait()
    out = ''.join(lines)
    res = sanitizer_result(rc, out)
    if res.get('status') != 'passed':
        res['stdout_excerpt'] = out[-3000:]
    print(f'=== SANITIZER ({tag}) RESULT ===', json.dumps(res), flush=True)
    return res

run('phase11-hardening-triton340',['uv','run','--frozen','python','-u','scripts/phase11_hardening_verify.py','--tag','a100-triton340','--skip-sanitizer','--check-perf'],allowed=(0,1),stream=True)
s34_path = sorted(OUTPUT.glob('*a100-triton340*/phase11-hardening-summary.json'))[-1]
d34 = json.loads(s34_path.read_text())
d34['sanitizer'] = run_standalone_san(PROJECT / '.venv/bin/python', 'triton340')
d34['all_gates_passed'] = bool(d34['all_gates_passed'] and d34['sanitizer'].get('status') == 'passed')
s34_path.write_text(json.dumps(d34, indent=2))
print('=== PHASE11 TRITON 3.4.0 SUMMARY ===', json.dumps({k: d34[k] for k in ('device_profile','smoke_passed','smoke_total','ir_gate_totals','sanitizer','perf_spotcheck','all_gates_passed')}, indent=2), flush=True)

if Path('/content/venv-triton39/bin/python').exists():
    run('install-editable-triton39',['uv','pip','install','--python','/content/venv-triton39/bin/python','--no-deps','-e','.'])
    run('phase11-hardening-triton39',['/content/venv-triton39/bin/python','-u','scripts/phase11_hardening_verify.py','--tag','a100-triton39','--skip-sanitizer','--check-perf'],allowed=(0,1),stream=True)
    s39_path = sorted(OUTPUT.glob('*a100-triton39*/phase11-hardening-summary.json'))[-1]
    d39 = json.loads(s39_path.read_text())
    d39['sanitizer'] = run_standalone_san('/content/venv-triton39/bin/python', 'triton39')
    d39['all_gates_passed'] = bool(d39['all_gates_passed'] and d39['sanitizer'].get('status') == 'passed')
    s39_path.write_text(json.dumps(d39, indent=2))
    print('=== PHASE11 TRITON 3.9.0 SUMMARY ===', json.dumps({k: d39[k] for k in ('device_profile','smoke_passed','smoke_total','ir_gate_totals','sanitizer','perf_spotcheck','all_gates_passed')}, indent=2), flush=True)

print('PHASE11_HARDENING_COMPLETE', flush=True)
"""
        compile(source, "phase11-hardening-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton Phase 11 P0 Safety, Correctness & Architecture Hardening (A100 High-RAM) · {commit[:7]}\n",
            "Locked PyTorch 2.8.0 + Triton 3.4.0. Verifies DeviceProfile hardware gating, C++ CUBIN "
            "launcher hardening (multi-stream scratch isolation, dtype/arity/int32 guards, CUDA-Graph-safe "
            "eviction), attention_bwd D=128 causal fix, zero-sync CUDA Graph MoE alignment, V=152K/256K "
            "sampling + pure Top-P + NaN safety, FP8 emul NaN/-0.0 bit-exactness, swiglu_packed M>65535, "
            "Gemma-3 QK-Norm weight_offset=1.0, targeted IR/SASS gates, and compute-sanitizer memcheck.\n",
        ]
    if suite in {
        "study-development",
        "study-evaluation",
        "study-replication",
        "study-cost",
        "study-qualification",
    }:
        phase = suite.removeprefix("study-")
        source = """assert json.loads((OUTPUT/'cuda-correctness.status.json').read_text())['returncode']==0
assert json.loads((OUTPUT/'gpu-tests.status.json').read_text())['returncode']==0
"""
        if phase == "qualification":
            source += "run('qualification',['uv','run','--frozen','python','scripts/qualify_gpu.py','all'],allowed=(0,1),stream=True)\n"
        else:
            source += f"run({phase!r},['uv','run','--frozen','python','scripts/run_study.py','--suite','configs/study/{phase}-suite.json'],stream=True)\n"
        compile(source, "study-development-cell", "exec")
        cells[-1]["source"] = source.splitlines(True)
        cells[0]["source"] = [
            f"# Triton technical {phase} · {commit[:7]}\n",
            "L4/A100, locked source/environment. Separate timing protocols. "
            "Development learns configurations; later phases require a frozen policy and never update it. "
            "Live job progress and raw evidence; no paper/report generation.\n",
        ]
    cell(
        "code",
        """from google.colab import files
for metrics in sorted(OUTPUT.glob('*/metrics.csv')):
    run('analysis-'+metrics.parent.name,['uv','run','--frozen','triton-lab','analyze',str(metrics.parent)])
print((OUTPUT/'doctor.log').read_text())
for log in sorted(OUTPUT.glob('*/execution.log')):
    print(log, log.read_text()[-2000:])
if SUITE.startswith('study-'):
    import zipfile
    omitted=[]
    retained=[]
    for file in sorted(OUTPUT.rglob('*')):
        if not file.is_file(): continue
        rel=file.relative_to(OUTPUT)
        if {'triton-cache','inductor-cache','controlled-cache'} & set(rel.parts):
            omitted.append(dict(path=str(rel),bytes=file.stat().st_size))
        else:
            retained.append(file)
    inventory=OUTPUT/'archive-inventory.json'
    inventory.write_text(json.dumps(dict(
        omitted_cache_files=len(omitted),omitted_cache_bytes=sum(x['bytes'] for x in omitted),
        omitted=omitted,note='Only rebuildable compiler caches excluded. Explicit capture IR, cubin, SASS and profiling evidence retained.'
    ),indent=2))
    retained.append(inventory)
    archive='/content/triton-'+SUITE+'-evidence.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for file in retained: z.write(file,file.relative_to(OUTPUT))
else:
    archive=shutil.make_archive('/content/triton-'+SUITE+'-evidence','zip',OUTPUT)
print('Evidence bytes:',Path(archive).stat().st_size)
files.download(archive)
""",
    )
    notebook = path / f"triton-{suite}-{commit[:7]}.ipynb"
    nb_meta: dict = {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "accelerator": "GPU",
    }
    if suite in {"phase8-frontier", "phase9-sota"}:
        nb_meta["colab"] = {"gpuType": "L4"}
    elif suite == "phase11-hardening":
        nb_meta["colab"] = {"gpuType": "A100"}
    write_json(
        notebook,
        dict(
            cells=cells,
            metadata=nb_meta,
            nbformat=4,
            nbformat_minor=5,
        ),
    )
    write_json(
        path / "manifest.json",
        dict(
            commit=commit,
            bundle_sha256=hashlib.sha256(data).hexdigest(),
            notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
            gpu_verified=False,
        ),
    )
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    parser.add_argument(
        "--suite",
        choices=[
            "baseline-audit",
            "mm-compat",
            "gemm-tune",
            "gpu-resource",
            "phase1-verify",
            "phase2-verify",
            "phase3-verify",
            "phase35-verify",
            "phase4-verify",
            "phase5-e2e",
            "phase6-sota",
            "phase7-sota",
            "phase8-frontier",
            "phase9-sota",
            "phase11-hardening",
            "study-development",
            "study-evaluation",
            "study-replication",
            "study-cost",
            "study-qualification",
        ],
        default="baseline-audit",
    )
    args = parser.parse_args()
    print(build(output_root(args.output_root), args.suite))
