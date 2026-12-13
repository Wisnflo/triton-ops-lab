"""Phase 13 tests: AutoAWQ->Marlin zero-loss loader, Paged FP8 C++ CubinSequence, & Sparse MoE CUDA-Graph engine."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from triton_ops_lab.integrations import (
    PagedFP8KVCache,
    PagedKVCache,
    TritonCausalLMEngine,
    TritonMoECausalLMEngine,
    prepare_real_llm_paged_fp8_decode_cpp,
    unpack_awq_gemm_to_marlin,
)
from triton_ops_lab.ops import dequantize_int4, fused_moe_ffn, matmul_w4a16


def _load_p12():
    p = Path(__file__).resolve().parent / "test_phase12.py"
    spec = importlib.util.spec_from_file_location("_p12_helpers", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


_p12 = _load_p12()
Qwen3RMSNorm = _p12.Qwen3RMSNorm
_MockHFCausalLM = _p12._MockHFCausalLM
_MockQwenAttention = _p12._MockQwenAttention
_MockRotaryEmbedding = _p12._MockRotaryEmbedding
_SimpleHFCache = _p12._SimpleHFCache


def _pack_awq_gemm_int32(q_u8: torch.Tensor) -> torch.Tensor:
    """Reference AutoAWQ-GEMM int32 packer (shifts [0, 16, 4, 20, 8, 24, 12, 28])."""
    k, n = q_u8.shape
    assert n % 8 == 0
    q_grp = q_u8.to(torch.int32).reshape(k, n // 8, 8)
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=q_u8.device)
    packed = torch.zeros((k, n // 8), dtype=torch.int32, device=q_u8.device)
    for j in range(8):
        packed = packed | ((q_grp[:, :, j] & 0x0F) << int(shifts[j].item()))
    return packed


class _MockQwen3MoeTopKRouter(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.num_experts = cfg.num_experts
        self.norm_topk_prob = cfg.norm_topk_prob
        self.weight = nn.Parameter(torch.randn(cfg.num_experts, cfg.hidden_size) * 0.05)

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            vals = vals / vals.sum(dim=-1, keepdim=True)
        return logits, vals.to(x.dtype), idx


class _MockQwen3MoeExperts(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.gate_up_proj = nn.Parameter(
            torch.randn(cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size) * 0.05
        )
        self.down_proj = nn.Parameter(
            torch.randn(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size) * 0.05
        )

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for m_i in range(x.shape[0]):
            acc = torch.zeros(x.shape[-1], device=x.device, dtype=torch.float32)
            for k_i in range(top_k_index.shape[1]):
                e = int(top_k_index[m_i, k_i].item())
                w = float(top_k_weights[m_i, k_i].item())
                gu = F.linear(x[m_i : m_i + 1], self.gate_up_proj[e])
                g, u = gu.chunk(2, dim=-1)
                h = F.silu(g) * u
                y = F.linear(h, self.down_proj[e]).squeeze(0).float()
                acc += y * w
            out[m_i] = acc.to(x.dtype)
        return out


class _MockQwen3MoeBlock(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.gate = _MockQwen3MoeTopKRouter(cfg)
        self.experts = _MockQwen3MoeExperts(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        _, w, idx = self.gate(x_2d)
        return self.experts(x_2d, idx, w).reshape(orig_shape)


class _MockQwen3MoeLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = _MockQwenAttention(cfg, layer_idx)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _MockQwen3MoeBlock(cfg)

    def forward(self, hidden_states, position_embeddings, cache=None):
        res = hidden_states
        h = self.input_layernorm(hidden_states)
        a_out, _ = self.self_attn(h, position_embeddings, attention_mask=None, cache=cache)
        hidden_states = res + a_out
        res = hidden_states
        h2 = self.post_attention_layernorm(hidden_states)
        return res + self.mlp(h2)


class _MockQwen3MoeInner(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = _MockRotaryEmbedding(cfg.head_dim, base=cfg.rope_theta)
        self.layers = nn.ModuleList([_MockQwen3MoeLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, cache: _SimpleHFCache | None = None, pos: int = 0):
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(pos, pos + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, pos_emb, cache=cache)
        return self.norm(x)


class _MockQwen3MoeForCausalLM(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        num_experts: int = 8,
        num_experts_per_tok: int = 2,
        moe_intermediate_size: int = 128,
        num_layers: int = 2,
        vocab_size: int = 256,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            _name_or_path="mock/qwen3-moe",
            model_type="qwen3_moe",
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0,
            norm_topk_prob=True,
            use_qk_norm=True,
            attention_bias=False,
            tie_word_embeddings=False,
        )
        self.model = _MockQwen3MoeInner(self.config)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, cache: _SimpleHFCache | None = None, pos: int = 0):
        return self.lm_head(self.model(input_ids, cache=cache, pos=pos))


def test_phase13_unpack_awq_gemm_to_marlin_exact_cpu():
    torch.manual_seed(0)
    k, n, g = 256, 128, 128
    q_true = torch.randint(0, 16, (k, n), dtype=torch.uint8)
    qz_true = torch.randint(0, 16, (k // g, n), dtype=torch.uint8)
    scales = (torch.rand(k // g, n, dtype=torch.float16) * 0.05 + 0.01)

    qw_i32 = _pack_awq_gemm_int32(q_true)
    qz_i32 = _pack_awq_gemm_int32(qz_true)

    qw_m, sc_m, zr_m = unpack_awq_gemm_to_marlin(qw_i32, qz_i32, scales, group_size=g, dtype=torch.float32)
    w_got = dequantize_int4(qw_m, sc_m, zr_m, group_size=g)
    w_ref = (q_true.float() - qz_true.float().repeat_interleave(g, dim=0)) * scales.float().repeat_interleave(g, dim=0)
    assert torch.allclose(w_got, w_ref, atol=1e-5, rtol=1e-5)


def test_phase13_moe_engine_cpu_parity():
    torch.manual_seed(5)
    hf = _MockQwen3MoeForCausalLM().eval()
    eng = TritonMoECausalLMEngine.from_hf_pretrained(hf, max_seq_len=64, weight_mode="native")
    assert eng.cfg.num_experts == 8
    assert eng.cfg.num_experts_per_tok == 2

    prompt = torch.randint(0, 256, (1, 13))
    c_ref = _SimpleHFCache()
    ref_pre = hf(prompt, cache=c_ref, pos=0)
    tri_pre, tri_cache = eng.prefill(prompt, return_all_logits=True)
    assert isinstance(tri_cache, PagedKVCache)
    assert torch.allclose(tri_pre, ref_pre, atol=1e-4, rtol=1e-4)

    tok = ref_pre[:, -1, :].argmax(dim=-1, keepdim=True)
    for step in range(3):
        r = hf(tok, cache=c_ref, pos=13 + step)
        t = eng.decode_step(tok, tri_cache, 13 + step, use_cuda_graph=False)
        assert torch.allclose(t, r, atol=1e-4, rtol=1e-4)
        tok = r[:, -1, :].argmax(dim=-1, keepdim=True)


@pytest.mark.gpu
@pytest.mark.parametrize("weight_mode", ["native", "w8a16", "w4a16"])
def test_gpu_phase13_paged_fp8_cpp_cubin_sequence(weight_mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(17)
    hf = _MockHFCausalLM(
        model_type="qwen3",
        use_qk_norm=True,
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=512,
        num_layers=2,
        vocab_size=512,
    ).to(device="cuda", dtype=torch.bfloat16).eval()

    eng = TritonCausalLMEngine.from_hf_pretrained(
        hf, max_seq_len=128, weight_mode=weight_mode, kv_cache_dtype="fp8"
    )
    prompt = torch.randint(0, 512, (1, 33), device="cuda")

    # Compare C++ CubinSequence Paged FP8 KV vs Python Paged FP8 KV across 5 steps (covering all pos % 4!)
    pre_cpp, cache_cpp = eng.prefill(prompt)
    pre_py, cache_py = eng.prefill(prompt)
    assert isinstance(cache_cpp, PagedFP8KVCache)
    runner = prepare_real_llm_paged_fp8_decode_cpp(eng, cache_cpp)
    assert runner.kernel_count > 10

    tok = pre_cpp[:, -1, :].argmax(dim=-1, keepdim=True)
    for step in range(5):
        pos = 33 + step
        out_cpp = eng.decode_step(tok, cache_cpp, pos, use_cpp_decode=True)
        out_py = eng.decode_step(tok, cache_py, pos, use_cpp_decode=False)
        cos = F.cosine_similarity(out_cpp[:, -1, :].float(), out_py[:, -1, :].float(), dim=-1).item()
        assert cos > 0.9995, f"{weight_mode} step={step} cos={cos}"
        tok = out_py[:, -1, :].argmax(dim=-1, keepdim=True)


@pytest.mark.gpu
def test_gpu_phase13_awq_marlin_and_moe_m1_cuda_graph():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(23)

    # 1. AutoAWQ-GEMM -> Marlin W4A16 GPU parity in BF16
    k, n, g = 256, 256, 128
    q_true = torch.randint(0, 16, (k, n), device="cuda", dtype=torch.uint8)
    qz_true = torch.randint(0, 16, (k // g, n), device="cuda", dtype=torch.uint8)
    scales = (torch.rand(k // g, n, device="cuda", dtype=torch.bfloat16) * 0.04 + 0.01)
    qw_i32 = _pack_awq_gemm_int32(q_true)
    qz_i32 = _pack_awq_gemm_int32(qz_true)
    qw_m, sc_m, zr_m = unpack_awq_gemm_to_marlin(qw_i32, qz_i32, scales, group_size=g, dtype=torch.bfloat16)
    a = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    out = matmul_w4a16(a, qw_m, sc_m, zr_m, group_size=g, backend="triton")
    w_ref = (q_true.float() - qz_true.float().repeat_interleave(g, dim=0)) * scales.float().repeat_interleave(g, dim=0)
    ref = torch.mm(a.float(), w_ref).to(torch.bfloat16)
    assert F.cosine_similarity(out.float(), ref.float(), dim=-1).item() > 0.999

    # 2. Direct M=1 MoE FFN fast path parity (E=16, top_k=4, BF16 & W8A16)
    x = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    w_gu = torch.randn(16, 256, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(16, 256, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    rlog = torch.randn(1, 16, device="cuda", dtype=torch.bfloat16)
    tri_moe = fused_moe_ffn(x, w_gu, w_dn, rlog, 4, backend="triton")
    ref_moe = fused_moe_ffn(x, w_gu, w_dn, rlog, 4, backend="reference")
    assert F.cosine_similarity(tri_moe.float(), ref_moe.float(), dim=-1).item() > 0.999

    # 3. Full TritonMoECausalLMEngine with CUDA-Graph captured decode (native BF16 + w8a16 + Paged FP8 KV)
    hf = _MockQwen3MoeForCausalLM(
        hidden_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=256,
        num_layers=2,
        vocab_size=256,
    ).to(device="cuda", dtype=torch.bfloat16).eval()
    prompt = torch.randint(0, 256, (1, 19), device="cuda")
    c_ref = _SimpleHFCache()
    ref_pre = hf(prompt, cache=c_ref, pos=0)
    tok1 = ref_pre[:, -1, :].argmax(dim=-1, keepdim=True)
    ref_d1 = hf(tok1, cache=c_ref, pos=19)
    tok2 = ref_d1[:, -1, :].argmax(dim=-1, keepdim=True)
    ref_d2 = hf(tok2, cache=c_ref, pos=20)

    for wm, kv_dt, min_cos in [("native", "auto", 0.999), ("native", "fp8", 0.995), ("w8a16", "auto", 0.99)]:
        eng = TritonMoECausalLMEngine.from_hf_pretrained(
            hf, max_seq_len=128, weight_mode=wm, kv_cache_dtype=kv_dt
        )
        # Warmup graph capture cleanly before exact parity check
        tmp_cache = eng.make_cache(1, max_seq_len=128)
        _, tmp_cache = eng.prefill(prompt, kv_cache=tmp_cache)
        _ = eng.decode_step(tok1, tmp_cache, 19, use_cuda_graph=True)

        # Fresh prefill + 2 CUDA-Graph replayed decode steps
        pre, cache = eng.prefill(prompt, kv_cache=tmp_cache)
        d1 = eng.decode_step(tok1, cache, 19, use_cuda_graph=True)
        d2 = eng.decode_step(tok2, cache, 20, use_cuda_graph=True)
        assert F.cosine_similarity(pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item() > min_cos
        assert F.cosine_similarity(d1[:, -1, :].float(), ref_d1[:, -1, :].float(), dim=-1).item() > min_cos
        assert F.cosine_similarity(d2[:, -1, :].float(), ref_d2[:, -1, :].float(), dim=-1).item() > min_cos
