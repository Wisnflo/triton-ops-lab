"""Phase 12 tests: Real HuggingFace CausalLM engine (Qwen3/Qwen2/Llama), W8A16/W4A16/Paged-FP8, & HF patch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from triton_ops_lab.integrations import (
    PagedFP8KVCache,
    StaticKVCache,
    TritonCausalLMEngine,
    hf_fused_causal_lm_loss,
    patch_hf_model,
    prepare_real_llm_decode_cpp,
    unpatch_hf_model,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class _SimpleHFCache:
    """Minimal HuggingFace-5.x-compatible dynamic KV cache for unit tests."""

    def __init__(self) -> None:
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, kwargs=None):
        while len(self.keys) <= layer_idx:
            self.keys.append(torch.empty(0))
            self.values.append(torch.empty(0))
        if self.keys[layer_idx].numel() == 0:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size) + 0.05 * torch.randn(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        v = xf.pow(2).mean(-1, keepdim=True)
        return (xf * torch.rsqrt(v + self.variance_epsilon)).to(dt) * self.weight


class _MockRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 1_000_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self.attention_scaling = 1.0

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.attention_scaling).to(x.dtype), (emb.sin() * self.attention_scaling).to(x.dtype)


class _MockQwenAttention(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_idx: int) -> None:
        super().__init__()
        self.config = cfg
        self.layer_idx = layer_idx
        self.head_dim = cfg.head_dim
        self.num_key_value_groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.sliding_window = None
        bias = bool(getattr(cfg, "attention_bias", False))
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(cfg.num_attention_heads * self.head_dim, cfg.hidden_size, bias=False)
        if getattr(cfg, "use_qk_norm", True):
            self.q_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: _SimpleHFCache | None = None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim)
        if hasattr(self, "q_norm"):
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cos, sin = position_embeddings
        q = (q * cos.unsqueeze(1)) + (_rotate_half(q) * sin.unsqueeze(1))
        k = (k * cos.unsqueeze(1)) + (_rotate_half(k) * sin.unsqueeze(1))
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        k_rep = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_key_value_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(q_len > 1 and attention_mask is None))
        out = out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        return self.o_proj(out), None


class _MockQwenMLP(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MockQwenLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = _MockQwenAttention(cfg, layer_idx)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = _MockQwenMLP(cfg)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None):
        res = hidden_states
        h = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(h, position_embeddings, attention_mask=attention_mask, cache=cache)
        hidden_states = res + attn_out
        res = hidden_states
        h2 = self.post_attention_layernorm(hidden_states)
        return res + self.mlp(h2)


class _MockHFModelInner(nn.Module):
    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = _MockRotaryEmbedding(cfg.head_dim, base=cfg.rope_theta)
        self.layers = nn.ModuleList([_MockQwenLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, cache: _SimpleHFCache | None = None, pos: int = 0):
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(pos, pos + seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.rotary_emb(x, position_ids)
        for layer in self.layers:
            x = layer(x, pos_emb, attention_mask=None, cache=cache)
        return self.norm(x)


class _MockHFCausalLM(nn.Module):
    def __init__(
        self,
        *,
        model_type: str = "qwen3",
        use_qk_norm: bool = True,
        attention_bias: bool = False,
        tie_word_embeddings: bool = False,
        hidden_size: int = 256,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        intermediate_size: int = 512,
        num_layers: int = 2,
        vocab_size: int = 512,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            _name_or_path=f"mock/{model_type}",
            model_type=model_type,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
            rms_norm_eps=1e-6,
            rope_theta=1_000_000.0 if use_qk_norm else 10_000.0,
            use_qk_norm=use_qk_norm,
            attention_bias=attention_bias,
            tie_word_embeddings=tie_word_embeddings,
        )
        self.model = _MockHFModelInner(self.config)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, cache: _SimpleHFCache | None = None, pos: int = 0):
        h = self.model(input_ids, cache=cache, pos=pos)
        return self.lm_head(h)


def test_phase12_engine_qwen3_and_qwen2_cpu_parity():
    torch.manual_seed(0)
    for model_type, qk_norm, attn_bias, tied in [
        ("qwen3", True, False, False),
        ("qwen2", False, True, True),
    ]:
        hf = _MockHFCausalLM(
            model_type=model_type,
            use_qk_norm=qk_norm,
            attention_bias=attn_bias,
            tie_word_embeddings=tied,
        ).eval()
        eng = TritonCausalLMEngine.from_hf_pretrained(hf, max_seq_len=128, weight_mode="native")
        assert eng.cfg.has_qk_norm is qk_norm
        assert eng.cfg.has_qkv_bias is attn_bias
        assert eng.cfg.tie_word_embeddings is tied

        prompt = torch.randint(0, 512, (1, 17))
        ref_cache = _SimpleHFCache()
        ref_logits = hf(prompt, cache=ref_cache, pos=0)
        tri_logits, tri_cache = eng.prefill(prompt, return_all_logits=True)
        assert torch.allclose(tri_logits, ref_logits, atol=1e-4, rtol=1e-4)

        # 4 autoregressive decode steps
        tok = ref_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for step in range(4):
            pos = 17 + step
            r_step = hf(tok, cache=ref_cache, pos=pos)
            t_step = eng.decode_step(tok, tri_cache, pos)
            assert torch.allclose(t_step, r_step, atol=1e-4, rtol=1e-4)
            tok = r_step[:, -1, :].argmax(dim=-1, keepdim=True)

        # Greedy generate + PPL check
        gen_ids, stats = eng.generate(prompt, max_new_tokens=5, temperature=0.0)
        assert gen_ids.shape == (1, 22)
        assert stats["generated_tokens"] == 5

        ppl_res = eng.compute_loss_and_ppl(prompt, chunk_size=8)
        ref_loss = F.cross_entropy(
            ref_logits[:, :-1, :].reshape(-1, 512), prompt[:, 1:].reshape(-1)
        )
        assert abs(ppl_res["loss"] - float(ref_loss.item())) < 1e-4


def test_phase12_hf_patch_qwen3_norm_mlp_attn_roundtrip_cpu():
    torch.manual_seed(7)
    hf = _MockHFCausalLM(model_type="qwen3", use_qk_norm=True).eval()
    prompt = torch.randint(0, 512, (1, 12))
    tok = torch.randint(0, 512, (1, 1))

    c_ref = _SimpleHFCache()
    ref_pre = hf(prompt, cache=c_ref, pos=0)
    ref_dec = hf(tok, cache=c_ref, pos=12)

    info = patch_hf_model(hf, backend="triton")
    assert len(info["patched_attentions"]) == 2
    assert len(info["patched_mlps"]) == 2
    # 2 layers * (input_ln + post_attn_ln + q_norm + k_norm) + final norm = 9 RMSNorms
    assert len(info["patched_norms"]) == 9
    assert info["patched_count"] == 13

    c_pat = _SimpleHFCache()
    pat_pre = hf(prompt, cache=c_pat, pos=0)
    pat_dec = hf(tok, cache=c_pat, pos=12)
    assert torch.allclose(pat_pre, ref_pre, atol=1e-4, rtol=1e-4)
    assert torch.allclose(pat_dec, ref_dec, atol=1e-4, rtol=1e-4)

    restored = unpatch_hf_model(hf)
    assert restored["restored_count"] == 13


def test_phase12_fused_causal_lm_loss_parity_cpu():
    torch.manual_seed(3)
    hidden = torch.randn(2, 16, 64)
    w = torch.randn(128, 64) * 0.1
    ids = torch.randint(0, 128, (2, 16))
    fused = hf_fused_causal_lm_loss(hidden, w, ids, chunk_size=8, backend="reference")
    logits = F.linear(hidden[:, :-1, :], w).reshape(-1, 128)
    ref = F.cross_entropy(logits, ids[:, 1:].reshape(-1))
    assert torch.allclose(fused, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gpu_phase12_engine_native_w8a16_w4a16_and_paged_fp8(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(42)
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
    ).to(device="cuda", dtype=dtype).eval()

    prompt = torch.randint(0, 512, (1, 33), device="cuda")
    ref_cache = _SimpleHFCache()
    ref_pre = hf(prompt, cache=ref_cache, pos=0)
    next_tok = ref_pre[:, -1, :].argmax(dim=-1, keepdim=True)
    ref_dec1 = hf(next_tok, cache=ref_cache, pos=33)
    next_tok2 = ref_dec1[:, -1, :].argmax(dim=-1, keepdim=True)
    ref_dec2 = hf(next_tok2, cache=ref_cache, pos=34)

    # 1. Native BF16/FP16 + single-call C++ CubinSequence
    eng_nat = TritonCausalLMEngine.from_hf_pretrained(hf, max_seq_len=128, weight_mode="native")
    nat_pre, nat_cache = eng_nat.prefill(prompt, return_all_logits=True)
    assert isinstance(nat_cache, StaticKVCache)
    cos_pre = F.cosine_similarity(nat_pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item()
    assert cos_pre > 0.999
    assert int(nat_pre[:, -1, :].argmax(dim=-1).item()) == int(next_tok.item())

    nat_dec1 = eng_nat.decode_step(next_tok, nat_cache, 33, use_cpp_decode=True)
    nat_dec2 = eng_nat.decode_step(next_tok2, nat_cache, 34, use_cpp_decode=True)
    assert F.cosine_similarity(nat_dec1[:, -1, :].float(), ref_dec1[:, -1, :].float(), dim=-1).item() > 0.999
    assert F.cosine_similarity(nat_dec2[:, -1, :].float(), ref_dec2[:, -1, :].float(), dim=-1).item() > 0.999
    assert int(nat_dec1[:, -1, :].argmax(dim=-1).item()) == int(next_tok2.item())

    # Verify fused_linear_cross_entropy loss parity on GPU
    ppl_res = eng_nat.compute_loss_and_ppl(prompt, chunk_size=16)
    ref_loss = F.cross_entropy(ref_pre[:, :-1, :].float().reshape(-1, 512), prompt[:, 1:].reshape(-1))
    assert abs(ppl_res["loss"] - float(ref_loss.item())) < 2e-2

    # 2. W8A16 (FP8 2x weights, zero-I2F sm_80 decode, CubinSequence)
    eng_w8 = TritonCausalLMEngine.from_hf_pretrained(hf, max_seq_len=128, weight_mode="w8a16")
    assert eng_w8.model_weight_bytes() < eng_nat.model_weight_bytes()
    w8_pre, w8_cache = eng_w8.prefill(prompt)
    w8_dec1 = eng_w8.decode_step(next_tok, w8_cache, 33, use_cpp_decode=True)
    assert F.cosine_similarity(w8_pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item() > 0.99
    assert F.cosine_similarity(w8_dec1[:, -1, :].float(), ref_dec1[:, -1, :].float(), dim=-1).item() > 0.99

    # 3. W4A16 (Marlin zero-I2F group-128 asymmetric INT4 4x weights, CubinSequence)
    eng_w4 = TritonCausalLMEngine.from_hf_pretrained(
        hf, max_seq_len=128, weight_mode="w4a16", group_size=128, symmetric_w4=False
    )
    assert eng_w4.model_weight_bytes() < eng_w8.model_weight_bytes()
    w4_pre, w4_cache = eng_w4.prefill(prompt)
    w4_dec1 = eng_w4.decode_step(next_tok, w4_cache, 33, use_cpp_decode=True)
    assert F.cosine_similarity(w4_pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item() > 0.95
    assert F.cosine_similarity(w4_dec1[:, -1, :].float(), ref_dec1[:, -1, :].float(), dim=-1).item() > 0.95
    # Verify explicit prepare_real_llm_decode_cpp works for W4A16 too
    runner_w4 = prepare_real_llm_decode_cpp(eng_w4, w4_cache)
    assert runner_w4.kernel_count > 10

    # 4. Paged FP8 KV Cache (2x KV memory compression + sm_80 zero-I2F decode)
    eng_fp8kv = TritonCausalLMEngine.from_hf_pretrained(
        hf, max_seq_len=128, weight_mode="native", kv_cache_dtype="fp8"
    )
    fp8_pre, fp8_cache = eng_fp8kv.prefill(prompt)
    assert isinstance(fp8_cache, PagedFP8KVCache)
    assert fp8_cache.memory_bytes() < nat_cache.memory_bytes()
    fp8_dec1 = eng_fp8kv.decode_step(next_tok, fp8_cache, 33)
    assert F.cosine_similarity(fp8_pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item() > 0.999
    assert F.cosine_similarity(fp8_dec1[:, -1, :].float(), ref_dec1[:, -1, :].float(), dim=-1).item() > 0.995


@pytest.mark.gpu
def test_gpu_phase12_qwen2_bias_and_hf_patch_and_generate():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(11)
    # Qwen2-style (QKV bias, no QK-Norm, tied lm_head)
    hf_q2 = _MockHFCausalLM(
        model_type="qwen2",
        use_qk_norm=False,
        attention_bias=True,
        tie_word_embeddings=True,
    ).to(device="cuda", dtype=torch.bfloat16).eval()
    prompt = torch.randint(0, 512, (1, 24), device="cuda")

    c_ref = _SimpleHFCache()
    ref_pre = hf_q2(prompt, cache=c_ref, pos=0)
    tok = ref_pre[:, -1, :].argmax(dim=-1, keepdim=True)
    ref_dec = hf_q2(tok, cache=c_ref, pos=24)

    eng = TritonCausalLMEngine.from_hf_pretrained(hf_q2, max_seq_len=128, weight_mode="native")
    pre, cache = eng.prefill(prompt)
    dec = eng.decode_step(tok, cache, 24, use_cpp_decode=True)
    assert F.cosine_similarity(pre[:, -1, :].float(), ref_pre[:, -1, :].float(), dim=-1).item() > 0.999
    assert F.cosine_similarity(dec[:, -1, :].float(), ref_dec[:, -1, :].float(), dim=-1).item() > 0.999

    # Test autoregressive generate (both greedy & Qwen3-style top-k/top-p sampling)
    ids_greedy, st_g = eng.generate(prompt, max_new_tokens=8, temperature=0.0, stop_on_eos=False)
    assert ids_greedy.shape == (1, 32)
    assert st_g["decode_steps"] == 7 and st_g["decode_tok_s"] > 0

    ids_samp, _ = eng.generate(prompt, max_new_tokens=6, temperature=0.6, top_k=20, top_p=0.95)
    assert ids_samp.shape == (1, 30)

    # Test reversible in-place HF patch on CUDA BF16 Qwen3
    hf_q3 = _MockHFCausalLM(model_type="qwen3", use_qk_norm=True).to(device="cuda", dtype=torch.bfloat16).eval()
    c1 = _SimpleHFCache()
    r1 = hf_q3(prompt, cache=c1, pos=0)
    r2 = hf_q3(tok, cache=c1, pos=24)
    info = patch_hf_model(hf_q3, backend="triton")
    assert info["patched_count"] == 13
    c2 = _SimpleHFCache()
    p1 = hf_q3(prompt, cache=c2, pos=0)
    p2 = hf_q3(tok, cache=c2, pos=24)
    assert F.cosine_similarity(p1[:, -1, :].float(), r1[:, -1, :].float(), dim=-1).item() > 0.999
    assert F.cosine_similarity(p2[:, -1, :].float(), r2[:, -1, :].float(), dim=-1).item() > 0.999
    assert unpatch_hf_model(hf_q3)["restored_count"] == 13


@pytest.mark.gpu
def test_gpu_phase12_fp8_emul_u8_to_bf16_exhaustive_256():
    """Verify bit-exact 256/256 float8_e4m3fn -> bfloat16 decoding on GPU with zero I2F/F2F."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import triton
    import triton.language as tl

    from triton_ops_lab.kernels.fp8_emul import fp8_e4m3fn_u8_to_bf16

    @triton.jit
    def _dec_bf16(U, Out):
        offs = tl.arange(0, 256)
        u = tl.load(U + offs)
        tl.store(Out + offs, fp8_e4m3fn_u8_to_bf16(u))

    u = torch.arange(256, device="cuda", dtype=torch.uint8)
    out = torch.empty(256, device="cuda", dtype=torch.bfloat16)
    _dec_bf16[(1,)](u, out)
    ref = u.view(torch.float8_e4m3fn).to(torch.bfloat16)
    nan_mask = torch.isnan(ref)
    assert torch.equal(torch.isnan(out), nan_mask)
    non_nan = ~nan_mask
    assert torch.equal(out.view(torch.int16)[non_nan], ref.view(torch.int16)[non_nan])
