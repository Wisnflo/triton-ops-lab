"""Phase 5 tests: LLM/HF integrations, vLLM/SGLang serving backend adapter, and E2E bench plan."""

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from triton_ops_lab.integrations import (
    DEEPSEEK_MLA_PRESETS,
    GQA_PRESETS,
    AttentionMetadata,
    DeepSeekMLALM,
    GQALM,
    TritonOpsLabAttentionBackend,
    TritonOpsLabAttentionImpl,
    patch_hf_model,
    unpatch_hf_model,
)


def _load_e2e_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "phase5_e2e_bench.py"
    spec = importlib.util.spec_from_file_location("phase5_e2e_bench", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_phase5_e2e_dry_run_plans():
    mod = _load_e2e_script()
    gqa_plan = mod.build_dry_run_plan(
        "qwen2.5-0.5b", batch_size=1, prompt_len=512, decode_steps=32, dtype="float16"
    )
    assert gqa_plan["dry_run"] is True
    assert gqa_plan["kv_compression_ratio"] == 7.0  # 14 Q heads / 2 KV heads
    mla_plan = mod.build_dry_run_plan(
        "deepseek-mla-lite", batch_size=1, prompt_len=512, decode_steps=32, dtype="float16"
    )
    assert mla_plan["kv_compression_ratio"] > 10.0  # compressed latent vs full 2*H*D MHA


def test_gqa_and_mla_lm_cpu_prefill_and_decode_parity():
    torch.manual_seed(0)
    gqa_cfg = GQA_PRESETS["tiny-gqa-smoke"]
    gqa_lm = GQALM(gqa_cfg).eval()
    x_pre = torch.randn(1, 16, gqa_cfg.hidden_size)
    x_dec = torch.randn(1, 1, gqa_cfg.hidden_size)
    c1 = gqa_lm.make_cache(1, device="cpu", dtype=torch.float32)
    c2 = gqa_lm.make_cache(1, device="cpu", dtype=torch.float32)
    y1 = gqa_lm(x_pre, kv_cache=c1, pos=0, backend="torch")
    y2 = gqa_lm(x_pre, kv_cache=c2, pos=0, backend="reference")
    assert torch.allclose(y1, y2, atol=1e-4, rtol=1e-4)
    d1 = gqa_lm(x_dec, kv_cache=c1, pos=16, backend="torch")
    d2 = gqa_lm(x_dec, kv_cache=c2, pos=16, backend="reference")
    assert torch.allclose(d1, d2, atol=1e-4, rtol=1e-4)

    mla_cfg = DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"]
    assert mla_cfg.kv_cache_bytes(1, 512) < mla_cfg.equivalent_mha_kv_cache_bytes(1, 512)
    mla_lm = DeepSeekMLALM(mla_cfg).eval()
    mc1 = mla_lm.make_cache(1, device="cpu", dtype=torch.float32)
    mc2 = mla_lm.make_cache(1, device="cpu", dtype=torch.float32)
    my1 = mla_lm(x_pre, kv_cache=mc1, pos=0, backend="torch")
    my2 = mla_lm(x_pre, kv_cache=mc2, pos=0, backend="reference")
    assert torch.allclose(my1, my2, atol=1e-4, rtol=1e-4)
    md1 = mla_lm(x_dec, kv_cache=mc1, pos=16, backend="torch")
    md2 = mla_lm(x_dec, kv_cache=mc2, pos=16, backend="reference")
    assert torch.allclose(md1, md2, atol=1e-4, rtol=1e-4)


class _MockHFAttention(nn.Module):
    def __init__(self, hidden=128, num_heads=4, num_kv_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = hidden // num_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states, **kwargs):
        return self.o_proj(hidden_states), None


def test_hf_patch_and_unpatch_roundtrip():
    model = nn.Sequential(_MockHFAttention())
    info = patch_hf_model(model, backend="triton")
    assert info["patched_count"] == 1
    x = torch.randn(1, 8, 128)
    out, _ = model[0](x)
    assert out.shape == (1, 8, 128)
    restored = unpatch_hf_model(model)
    assert restored["restored_count"] == 1


def test_serving_backend_adapter_cpu():
    assert TritonOpsLabAttentionBackend.get_name() == "TRITON_OPS_LAB"
    assert TritonOpsLabAttentionBackend.get_impl_cls() is TritonOpsLabAttentionImpl
    assert TritonOpsLabAttentionBackend.get_kv_cache_shape(16, 16, 2, 64) == (2, 16, 16, 2, 64)
    assert TritonOpsLabAttentionBackend.get_mla_kv_cache_shape(16, 16, 128, 64) == (16, 16, 192)

    gqa_impl = TritonOpsLabAttentionImpl(num_heads=4, head_size=32, num_kv_heads=2)
    q = torch.randn(1, 4, 12, 32)
    k = torch.randn(1, 2, 12, 32)
    v = torch.randn(1, 2, 12, 32)
    out = gqa_impl.forward(q, k, v, attn_metadata=AttentionMetadata(True, 12, 12, causal=True))
    assert out.shape == q.shape

    mla_impl = TritonOpsLabAttentionImpl(
        num_heads=4, head_size=64, use_mla=True, kv_lora_rank=64, qk_rope_head_dim=32
    )
    q_nope = torch.randn(1, 4, 8, 64)
    q_rope = torch.randn(1, 4, 8, 32)
    c_kv = torch.randn(1, 8, 64)
    k_rope = torch.randn(1, 8, 32)
    out_mla = mla_impl.forward(
        q_nope,
        c_kv,
        c_kv,
        attn_metadata=AttentionMetadata(True, 8, 8, causal=True, use_mla=True),
        q_rope=q_rope,
        k_rope=k_rope,
    )
    assert out_mla.shape == q_nope.shape


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_phase5_e2e_gqa_mla_cuda_parity(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    gqa_cfg = GQA_PRESETS["tiny-gqa-smoke"]
    gqa_lm = GQALM(gqa_cfg).to(device="cuda", dtype=dtype).eval()
    x = torch.randn(1, 32, gqa_cfg.hidden_size, device="cuda", dtype=dtype)
    c_ref = gqa_lm.make_cache(1, device="cuda", dtype=dtype)
    c_tri = gqa_lm.make_cache(1, device="cuda", dtype=dtype)
    y_ref = gqa_lm(x, kv_cache=c_ref, pos=0, backend="torch")
    y_tri = gqa_lm(x, kv_cache=c_tri, pos=0, backend="triton")
    tol = 5e-2 if dtype == torch.float16 else 2e-1
    assert torch.allclose(y_tri, y_ref, atol=tol, rtol=tol)

    mla_cfg = DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"]
    mla_lm = DeepSeekMLALM(mla_cfg).to(device="cuda", dtype=dtype).eval()
    mc_ref = mla_lm.make_cache(1, device="cuda", dtype=dtype)
    mc_tri = mla_lm.make_cache(1, device="cuda", dtype=dtype)
    my_ref = mla_lm(x, kv_cache=mc_ref, pos=0, backend="torch")
    my_tri = mla_lm(x, kv_cache=mc_tri, pos=0, backend="triton")
    assert torch.allclose(my_tri, my_ref, atol=tol, rtol=tol)
