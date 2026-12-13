"""Explicit forward-only dispatch. Importing this module never imports Triton."""

import importlib
import platform

import torch
import torch.nn.functional as F

from . import references
from .compat import mm_fp32


class UnsupportedBackend(RuntimeError):
    pass


_IS_LINUX = platform.system() == "Linux"
_TRITON_IMPORTED = False
_CAP_CHECKED = False
_KERNEL_MODULE_CACHE: dict[str, object] = {}


def require_cuda():
    global _TRITON_IMPORTED, _CAP_CHECKED
    if not _IS_LINUX or not torch.cuda.is_available():
        raise UnsupportedBackend(
            "Triton experiments require a Linux NVIDIA CUDA host; no CPU fallback"
        )
    if not _CAP_CHECKED:
        if torch.cuda.get_device_capability()[0] < 8:
            raise UnsupportedBackend("GPU compute capability must be >= 8.0")
        _CAP_CHECKED = True
    if not _TRITON_IMPORTED:
        try:
            importlib.import_module("triton")
        except ImportError as exc:
            raise UnsupportedBackend("Compatible Triton installation is missing") from exc
        _TRITON_IMPORTED = True


def _validate(tensors, backend):
    if backend not in {"torch", "torch_mm_compat", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if not tensors or any(not isinstance(t, torch.Tensor) for t in tensors):
        raise TypeError("Inputs must be torch tensors")
    first = tensors[0]
    for t in tensors:
        if t.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValueError("Only floating point FP16/BF16/FP32/FP64 inputs supported")
        if t.dtype != first.dtype or t.device != first.device:
            raise ValueError("All inputs must have the same dtype and device")
        if not t.numel():
            raise ValueError("Empty tensors and non-positive strides are unsupported")
        for s in t.stride():
            if s <= 0:
                raise ValueError("Empty tensors and non-positive strides are unsupported")
        if t.requires_grad:
            raise ValueError("Forward inference only; detach inputs before calling")
    if backend == "triton":
        require_cuda()
        if first.device.type != "cuda" or first.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError("Triton backend requires CUDA FP16/BF16 tensors")


def _kernel_module(name):
    mod = _KERNEL_MODULE_CACHE.get(name)
    if mod is None:
        mod = importlib.import_module(f".kernels.{name}", __package__)
        _KERNEL_MODULE_CACHE[name] = mod
    return mod


def _kernel(name):
    return getattr(_kernel_module(name), name)


def _validate_config(config, op, backend):
    if config is None:
        return
    if backend != "triton" or not isinstance(config, dict):
        raise ValueError("Explicit tile config is only supported by the Triton backend")
    keys = {"bm", "bn", "warps", "stages"}
    if op != "attention":
        keys.add("bk")
    allowed = keys | {"maxnreg", "eviction_policy"} | ({"group"} if op == "matmul" else set())
    if not keys <= set(config) <= allowed:
        raise ValueError("Tile config requires exact integer bm/bn/[bk]/warps/stages fields")
    int_fields = {k: v for k, v in config.items() if k != "eviction_policy"}
    if any(type(v) is not int for v in int_fields.values()):
        raise ValueError("Tile config requires exact integer bm/bn/[bk]/warps/stages fields")
    if any(config[k] not in {16, 32, 64, 128} for k in ("bm", "bn")):
        raise ValueError("Tile dimensions must be 16/32/64/128")
    if (
        config.get("bk", 32) not in {32, 64}
        or config["warps"] not in {4, 8}
        or not 1 <= config["stages"] <= 5
    ):
        raise ValueError("Unsupported reduction tile, warp count or pipeline stage count")
    if config.get("group", 8) not in {1, 4, 8, 16}:
        raise ValueError("Unsupported GEMM group size")
    if "maxnreg" in config and config["maxnreg"] not in {64, 96, 128, 160, 192, 255}:
        raise ValueError("Unsupported maxnreg cap")
    if "eviction_policy" in config and config["eviction_policy"] not in {
        "none",
        "q_first_kv_last",
        "kv_first",
        "evict_first",
    }:
        raise ValueError("Unsupported eviction_policy")


@torch.no_grad()
def vector_add(x, y, *, backend="torch"):
    _validate((x, y), backend)
    if x.ndim != 1 or x.shape != y.shape or not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("vector_add requires equal contiguous vectors")
    if backend == "triton":
        return _kernel("vector_add")(x, y)
    return references.vector_add(x, y) if backend == "reference" else x + y


def _validate_softmax(x, backend):
    _validate((x,), backend)
    if x.ndim != 2 or not x.is_contiguous():
        raise ValueError("softmax requires a contiguous 2D tensor")


@torch.no_grad()
def softmax(x, *, backend="torch"):
    _validate_softmax(x, backend)
    if backend == "triton":
        return _kernel("softmax")(x)
    return references.softmax(x) if backend == "reference" else torch.softmax(x, dim=-1)


def prepare_softmax(x):
    """Bind CUDA softmax input and CompiledKernel launch parameters.

    Contents may change in place; storage/shape/strides/dtype/device/grad state may
    not. Every invocation allocates and returns a fresh output. Rebind explicitly
    for new tensors or metadata.
    """
    _validate_softmax(x, "triton")
    module = importlib.import_module(".kernels.softmax", __package__)
    return module.prepare_softmax(x)


def _validate_layernorm(x, weight, bias, eps, backend, residual=None):
    tensors = [x]
    if residual is not None:
        tensors.append(residual)
    if weight is not None:
        tensors.append(weight)
    if bias is not None:
        tensors.append(bias)
    _validate(tuple(tensors), backend)
    if x.ndim < 2 or not x.is_contiguous():
        raise ValueError("layernorm requires a contiguous >=2D tensor")
    d = x.shape[-1]
    if residual is not None and (residual.shape != x.shape or not residual.is_contiguous()):
        raise ValueError("residual must be contiguous and match x shape")
    if weight is not None and (weight.shape != (d,) or not weight.is_contiguous()):
        raise ValueError("weight must be a contiguous [D] vector")
    if bias is not None and (bias.shape != (d,) or not bias.is_contiguous()):
        raise ValueError("bias must be a contiguous [D] vector")
    if not isinstance(eps, (int, float)) or isinstance(eps, bool) or eps <= 0:
        raise ValueError("eps must be a positive float")


@torch.no_grad()
def layernorm(x, weight=None, bias=None, *, eps=1e-5, backend="torch"):
    _validate_layernorm(x, weight, bias, eps, backend)
    if backend == "triton":
        return _kernel("layernorm")(x, weight, bias, eps=eps)
    if backend == "reference":
        return references.layernorm(x, weight, bias, eps=eps)
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps=eps)


def prepare_layernorm(x, weight=None, bias=None, *, eps=1e-5):
    """Bind CUDA LayerNorm inputs and CompiledKernel launch parameters."""
    _validate_layernorm(x, weight, bias, eps, "triton")
    module = importlib.import_module(".kernels.layernorm", __package__)
    return module.prepare_layernorm(x, weight, bias, eps=eps)


@torch.no_grad()
def residual_layernorm(x, residual, weight=None, bias=None, *, eps=1e-5, backend="torch"):
    _validate_layernorm(x, weight, bias, eps, backend, residual=residual)
    if backend == "triton":
        module = importlib.import_module(".kernels.layernorm", __package__)
        return module.residual_layernorm(x, residual, weight, bias, eps=eps)
    if backend == "reference":
        return references.residual_layernorm(x, residual, weight, bias, eps=eps)
    h = x + residual
    return F.layer_norm(h, (x.shape[-1],), weight, bias, eps=eps), h


def prepare_residual_layernorm(x, residual, weight=None, bias=None, *, eps=1e-5):
    """Bind CUDA Residual+LayerNorm inputs and CompiledKernel launch parameters."""
    _validate_layernorm(x, weight, bias, eps, "triton", residual=residual)
    module = importlib.import_module(".kernels.layernorm", __package__)
    return module.prepare_residual_layernorm(x, residual, weight, bias, eps=eps)


def _validate_matmul(a, b, bias, activation, backend, variant, config, residual=None):
    _validate_config(config, "matmul", backend)
    tensors = [a, b]
    if bias is not None:
        tensors.append(bias)
    if residual is not None:
        tensors.append(residual)
    _validate(tuple(tensors), backend)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("matmul requires [M,K] and [K,N]")
    if any(not (t.is_contiguous() or t.T.is_contiguous()) for t in (a, b)):
        raise ValueError("matmul accepts contiguous or transposed contiguous matrices")
    if bias is not None and (bias.shape != (b.shape[1],) or not bias.is_contiguous()):
        raise ValueError("bias must be a contiguous [N] vector")
    if residual is not None and (
        residual.shape != (a.shape[0], b.shape[1]) or not residual.is_contiguous()
    ):
        raise ValueError("residual must be a contiguous [M,N] matrix")
    if activation not in {None, "gelu"} or variant not in {
        "basic",
        "grouped",
        "fused",
        "splitk",
        "persistent",
        "gemv",
    }:
        raise ValueError("Unsupported activation or GEMM variant")


@torch.no_grad()
def matmul(
    a,
    b,
    bias=None,
    *,
    activation=None,
    residual=None,
    backend="torch",
    variant="grouped",
    config=None,
    split_k="auto",
):
    _validate_matmul(a, b, bias, activation, backend, variant, config, residual=residual)
    if backend == "triton":
        return _kernel("matmul")(
            a, b, bias, activation, variant, config, split_k=split_k, residual=residual
        )
    if backend == "reference":
        return references.matmul(a, b, bias, activation, residual=residual)
    # Match fused epilogue semantics: FP32 accumulation and epilogue before final cast.
    dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    # CUDA low-precision inputs retain Tensor Core GEMM with FP32 epilogue output.
    if bias is None and activation is None and residual is None:
        return a @ b
    if a.is_cuda and a.dtype in {torch.float16, torch.bfloat16}:
        out = (
            mm_fp32(a, b)
            if backend == "torch_mm_compat"
            else torch.mm(a, b, out_dtype=torch.float32)
        )
    else:
        out = a.to(dtype) @ b.to(dtype)
    if bias is not None:
        out = out + bias.to(dtype)
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    if residual is not None:
        out = out + residual.to(dtype)
    return out.to(a.dtype)


def prepare_matmul(
    a, b, bias=None, *, activation=None, residual=None, config=None, split_k="auto"
):
    """Bind CUDA inputs and fused launch parameters, retaining per-call metadata guards.

    Contents may change in place; storage/shape/strides/dtype/device/grad state may
    not. Every invocation allocates and returns a fresh output. Rebind explicitly
    for new tensors or metadata. Preparation cost is separate from steady calls.
    """
    _validate_matmul(a, b, bias, activation, "triton", "fused", config, residual=residual)
    module = importlib.import_module(".kernels.matmul", __package__)
    return module.prepare_matmul(
        a, b, bias, activation, config, split_k=split_k, residual=residual
    )


def _validate_attention(q, k, v, causal, backend, config, out=None):
    _validate_config(config, "attention", backend)
    tensors = (q, k, v) if out is None else (q, k, v, out)
    _validate(tensors, backend)
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] not in {32, 64, 128}:
        raise ValueError("attention requires equal [B,H,N,D] with D=32/64/128")
    if out is not None and out.shape != q.shape:
        raise ValueError("attention out tensor must match q shape [B,H,N,D]")
    if any(t.stride(-1) != 1 for t in tensors) or not isinstance(causal, bool):
        raise ValueError(
            "attention requires last-dim contiguous (stride(-1) == 1) tensors and a boolean causal flag"
        )


@torch.no_grad()
def attention(
    q,
    k,
    v,
    *,
    causal=False,
    backend="torch",
    config=None,
    split_kv="auto",
    rescale_tau=0.0,
    out=None,
):
    _validate_attention(q, k, v, causal, backend, config, out=out)
    if backend == "triton":
        return _kernel("attention")(
            q, k, v, causal, config, split_kv=split_kv, rescale_tau=rescale_tau, out=out
        )
    if backend == "reference":
        res = references.attention(q, k, v, causal)
    else:
        res = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    if out is not None:
        out.copy_(res)
        return out
    return res


def prepare_attention(
    q,
    k,
    v,
    *,
    causal=False,
    config=None,
    split_kv="auto",
    rescale_tau=0.0,
    out_layout="bhnd",
):
    """Bind CUDA attention inputs (contiguous or strided with stride(-1)==1) and kernel(s).

    Contents may change in place; storage/shape/strides/dtype/device/grad state may
    not. Every invocation allocates and returns a fresh output. Rebind explicitly
    for new tensors or metadata.
    """
    _validate_attention(q, k, v, causal, "triton", config)
    module = importlib.import_module(".kernels.attention", __package__)
    return module.prepare_attention(
        q,
        k,
        v,
        causal,
        config,
        split_kv=split_kv,
        rescale_tau=rescale_tau,
        out_layout=out_layout,
    )


def _validate_conv2d(x, weight, stride, padding, activation, backend, config):
    _validate_config(config, "conv2d", backend)
    _validate((x, weight), backend)
    if x.ndim != 4 or weight.ndim != 4 or x.shape[1] != weight.shape[1]:
        raise ValueError("conv2d requires NCHW inputs and OIHW weights with matching channels")
    if (
        weight.shape[2:] not in {(1, 1), (3, 3)}
        or type(stride) is not int
        or type(padding) is not int
        or stride not in {1, 2}
        or padding not in {0, 1}
    ):
        raise ValueError("Only 1x1/3x3, stride=1/2 and padding=0/1 are supported")
    if activation not in {None, "relu"}:
        raise ValueError(f"Unsupported conv2d activation: {activation!r}")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("conv2d requires contiguous NCHW/OIHW")
    if any(s + 2 * padding < k for s, k in zip(x.shape[2:], weight.shape[2:], strict=True)):
        raise ValueError("Convolution output dimensions must be positive")


@torch.no_grad()
def conv2d(x, weight, *, stride=1, padding=0, activation=None, backend="torch", config=None):
    _validate_conv2d(x, weight, stride, padding, activation, backend, config)
    if backend == "triton":
        return _kernel("conv2d")(x, weight, stride, padding, config, activation=activation)
    if backend == "reference":
        return references.conv2d(x, weight, stride, padding, activation=activation)
    out = F.conv2d(x, weight, stride=stride, padding=padding)
    return F.relu(out) if activation == "relu" else out


def prepare_conv2d(x, weight, *, stride=1, padding=0, activation=None, config=None):
    """Bind CUDA conv2d inputs and CompiledKernel launch parameters.

    Contents may change in place; storage/shape/strides/dtype/device/grad state may
    not. Every invocation allocates and returns a fresh output. Rebind explicitly
    for new tensors or metadata.
    """
    _validate_conv2d(x, weight, stride, padding, activation, "triton", config)
    module = importlib.import_module(".kernels.conv2d", __package__)
    return module.prepare_conv2d(x, weight, stride, padding, config, activation=activation)


def _validate_gqa(q, k, v, causal, backend, config, out=None):
    _validate_config(config, "attention", backend)
    tensors = (q, k, v) if out is None else (q, k, v, out)
    _validate(tensors, backend)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("gqa_attention requires 4D [B,H,N,D] tensors")
    b, h_q, _, d = q.shape
    if (
        k.shape != v.shape
        or k.shape[0] != b
        or k.shape[-1] != d
        or d not in {32, 64, 128}
        or h_q % k.shape[1] != 0
    ):
        raise ValueError(
            "gqa_attention requires matching B/D (32/64/128), K.shape==V.shape, and H_q % H_kv == 0"
        )
    if out is not None and out.shape != q.shape:
        raise ValueError("gqa_attention out tensor must match q shape")
    if any(t.stride(-1) != 1 for t in tensors) or not isinstance(causal, bool):
        raise ValueError("gqa_attention requires stride(-1) == 1 tensors and a boolean causal flag")


@torch.no_grad()
def gqa_attention(
    q, k, v, *, causal=False, backend="torch", config=None, out=None, out_layout="bhnd"
):
    _validate_gqa(q, k, v, causal, backend, config, out=out)
    if backend == "triton":
        module = _kernel_module("gqa")
        return module.gqa_attention(
            q, k, v, causal=causal, config=config, out=out, out_layout=out_layout
        )
    if backend == "reference":
        res = references.gqa_attention(q, k, v, causal=causal)
    else:
        if causal and q.shape[2] != k.shape[2]:
            res = references.gqa_attention(q, k, v, causal=True)
        else:
            res = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=causal, enable_gqa=(q.shape[1] != k.shape[1])
            )
    if out is not None:
        out.copy_(res)
        return out
    return res


def prepare_gqa_attention(q, k, v, *, causal=False, config=None, out_layout="bhnd"):
    """Bind CUDA GQA inputs (contiguous or strided with stride(-1)==1) and kernel."""
    _validate_gqa(q, k, v, causal, "triton", config)
    module = importlib.import_module(".kernels.gqa", __package__)
    return module.prepare_gqa_attention(
        q, k, v, causal=causal, config=config, out_layout=out_layout
    )


def _validate_mla(q_nope, q_rope, kv_latent, k_rope, causal, scale, backend, config, out=None):
    _validate_config(config, "attention", backend)
    tensors = (
        (q_nope, q_rope, kv_latent, k_rope)
        if out is None
        else (q_nope, q_rope, kv_latent, k_rope, out)
    )
    _validate(tensors, backend)
    if q_nope.ndim != 4 or q_rope.ndim != 4 or kv_latent.ndim != 3 or k_rope.ndim != 3:
        raise ValueError("mla_attention requires 4D q_nope/q_rope and 3D kv_latent/k_rope")
    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    if (
        q_rope.shape[:3] != (b, h, n_q)
        or kv_latent.shape != (b, n_kv, d_c)
        or k_rope.shape != (b, n_kv, d_r)
        or d_c not in {32, 64, 128, 256}
        or d_r not in {32, 64}
    ):
        raise ValueError(
            "mla_attention shape/dimension mismatch (D_c in {32,64,128,256}, D_r in {32,64})"
        )
    if out is not None and out.shape != q_nope.shape:
        raise ValueError("mla_attention out tensor must match q_nope shape")
    if any(t.stride(-1) != 1 for t in tensors) or not isinstance(causal, bool):
        raise ValueError("mla_attention requires stride(-1) == 1 tensors and a boolean causal flag")
    if scale is not None and (
        not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0
    ):
        raise ValueError("mla_attention scale must be a positive float")


@torch.no_grad()
def mla_attention(
    q_nope,
    q_rope,
    kv_latent,
    k_rope,
    *,
    causal=False,
    scale=None,
    backend="torch",
    config=None,
    out=None,
    out_layout="bhnd",
):
    _validate_mla(q_nope, q_rope, kv_latent, k_rope, causal, scale, backend, config, out=out)
    if backend == "triton":
        module = _kernel_module("mla")
        return module.mla_attention(
            q_nope,
            q_rope,
            kv_latent,
            k_rope,
            causal=causal,
            scale=scale,
            config=config,
            out=out,
            out_layout=out_layout,
        )
    res = references.mla_attention(q_nope, q_rope, kv_latent, k_rope, causal=causal, scale=scale)
    if out is not None:
        out.copy_(res)
        return out
    return res


def prepare_mla_attention(
    q_nope, q_rope, kv_latent, k_rope, *, causal=False, scale=None, config=None, out_layout="bhnd"
):
    """Bind CUDA MLA inputs (contiguous or strided with stride(-1)==1) and kernel."""
    _validate_mla(q_nope, q_rope, kv_latent, k_rope, causal, scale, "triton", config)
    module = importlib.import_module(".kernels.mla", __package__)
    return module.prepare_mla_attention(
        q_nope,
        q_rope,
        kv_latent,
        k_rope,
        causal=causal,
        scale=scale,
        config=config,
        out_layout=out_layout,
    )


@torch.no_grad()
def matmul_backward(
    grad_out, a, b, bias=None, *, activation=None, pre_act=None, backend="torch", config=None
):
    tensors = [grad_out, a, b]
    if bias is not None:
        tensors.append(bias)
    if pre_act is not None:
        tensors.append(pre_act)
    _validate(tuple(tensors), backend)
    if activation not in {None, "gelu"}:
        raise ValueError(f"Unsupported activation: {activation!r}")
    if backend == "triton":
        module = importlib.import_module(".kernels.matmul_bwd", __package__)
        return module.matmul_backward(
            grad_out,
            a,
            b,
            has_bias=bias is not None,
            activation=activation,
            bias=bias,
            pre_act=pre_act,
            config=config,
        )
    return references.matmul_backward(grad_out, a, b, bias=bias, activation=activation)


@torch.no_grad()
def attention_backward(
    grad_out, q, k, v, *, out=None, lse=None, causal=False, backend="torch", config=None
):
    _validate_attention(q, k, v, causal, backend, config, out=out)
    _validate((grad_out, q), backend)
    if grad_out.shape != q.shape:
        raise ValueError("grad_out must match q shape")
    if backend == "triton":
        module = importlib.import_module(".kernels.attention_bwd", __package__)
        if out is None or lse is None:
            out, lse = module.attention_fwd_lse(q, k, v, causal=causal, config=config)
        return module.attention_backward(grad_out, q, k, v, out, lse, causal=causal, config=config)
    return references.attention_backward(grad_out, q, k, v, causal=causal)


def gqa_paged_decode(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    *,
    k_scale=None,
    v_scale=None,
    scale=None,
    split_kv="auto",
    window_size=None,
    backend="torch",
):
    if backend == "triton":
        if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
            raise ValueError("k_cache and v_cache must match and be 4D [num_blocks, block_size, H_kv, D]")
        if k_cache.shape[1] not in {16, 32, 64}:
            raise ValueError("Paged KV block_size must be in {16, 32, 64}")
        require_cuda()
        return _kernel_module("serving_attention").gqa_paged_decode(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            k_scale=k_scale,
            v_scale=v_scale,
            scale=scale,
            split_kv=split_kv,
            window_size=window_size,
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    if k_cache.shape != v_cache.shape or k_cache.ndim != 4:
        raise ValueError("k_cache and v_cache must match and be 4D [num_blocks, block_size, H_kv, D]")
    if k_cache.shape[1] not in {16, 32, 64}:
        raise ValueError("Paged KV block_size must be in {16, 32, 64}")
    with torch.no_grad():
        return references.gqa_paged_decode(
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            k_scale=k_scale,
            v_scale=v_scale,
            scale=scale,
            window_size=window_size,
        )


@torch.no_grad()
def mla_paged_decode(
    q_nope,
    q_rope,
    kv_latent_cache,
    k_rope_cache,
    block_table,
    seq_lens,
    *,
    kv_scale=None,
    k_rope_scale=None,
    scale=None,
    split_kv="auto",
    backend="torch",
):
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if kv_latent_cache.ndim != 3 or k_rope_cache.ndim != 3:
        raise ValueError("MLA paged caches must be 3D [num_blocks, block_size, D]")
    if kv_latent_cache.shape[1] not in {16, 32, 64}:
        raise ValueError("MLA paged KV block_size must be in {16, 32, 64}")
    if backend == "triton":
        require_cuda()
        module = _kernel_module("serving_attention")
        return module.mla_paged_decode(
            q_nope,
            q_rope,
            kv_latent_cache,
            k_rope_cache,
            block_table,
            seq_lens,
            kv_scale=kv_scale,
            k_rope_scale=k_rope_scale,
            scale=scale,
            split_kv=split_kv,
        )
    return references.mla_paged_decode(
        q_nope,
        q_rope,
        kv_latent_cache,
        k_rope_cache,
        block_table,
        seq_lens,
        kv_scale=kv_scale,
        k_rope_scale=k_rope_scale,
        scale=scale,
    )


@torch.no_grad()
def gqa_ragged_prefill(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q=None,
    causal=True,
    window_size=None,
    backend="torch",
    config=None,
):
    _validate((q, k, v), backend)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("gqa_ragged_prefill requires 3D [total_tokens, H, D] tensors")
    if backend == "triton":
        module = _kernel_module("serving_attention")
        return module.gqa_ragged_prefill(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            causal=causal,
            window_size=window_size,
            config=config,
        )
    return references.gqa_ragged_prefill(
        q, k, v, cu_seqlens_q, cu_seqlens_k, causal=causal, window_size=window_size
    )


@torch.no_grad()
def mla_ragged_prefill(
    q_nope,
    q_rope,
    kv_latent,
    k_rope,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q=None,
    causal=True,
    scale=None,
    backend="torch",
    config=None,
):
    _validate((q_nope, q_rope, kv_latent, k_rope), backend)
    if q_nope.ndim != 3 or q_rope.ndim != 3 or kv_latent.ndim != 2 or k_rope.ndim != 2:
        raise ValueError("mla_ragged_prefill requires 3D q and 2D kv_latent/k_rope")
    if backend == "triton":
        module = importlib.import_module(".kernels.serving_attention", __package__)
        return module.mla_ragged_prefill(
            q_nope,
            q_rope,
            kv_latent,
            k_rope,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            causal=causal,
            scale=scale,
            config=config,
        )
    return references.mla_ragged_prefill(
        q_nope, q_rope, kv_latent, k_rope, cu_seqlens_q, cu_seqlens_k, causal=causal, scale=scale
    )


@torch.no_grad()
def matmul_fp8(
    a_fp8,
    b_fp8,
    scale_a,
    scale_b,
    *,
    bias=None,
    activation=None,
    residual=None,
    out_dtype=torch.float16,
    backend="torch",
    config=None,
    persistent=True,
):
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if a_fp8.ndim != 2 or b_fp8.ndim != 2 or a_fp8.shape[1] != b_fp8.shape[0]:
        raise ValueError("matmul_fp8 requires [M, K] and [K, N] matrices")
    if backend == "triton":
        require_cuda()
        if torch.cuda.get_device_capability(a_fp8.device) < (8, 9):
            raise UnsupportedBackend("Native FP8 GEMM requires NVIDIA Ada sm_89 or newer")
        module = importlib.import_module(".kernels.matmul", __package__)
        return module.matmul_fp8(
            a_fp8,
            b_fp8,
            scale_a,
            scale_b,
            bias=bias,
            activation=activation,
            residual=residual,
            out_dtype=out_dtype,
            config=config,
            persistent=persistent,
        )
    return references.matmul_fp8(
        a_fp8,
        b_fp8,
        scale_a,
        scale_b,
        bias=bias,
        activation=activation,
        residual=residual,
        out_dtype=out_dtype,
    )


@torch.no_grad()
def matmul_fp8_blockwise(
    a_fp8,
    b_fp8,
    scale_a,
    scale_b,
    *,
    bias=None,
    activation=None,
    residual=None,
    out_dtype=torch.float16,
    config=None,
    persistent=True,
    backend="torch",
):
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if a_fp8.ndim != 2 or b_fp8.ndim != 2 or a_fp8.shape[1] != b_fp8.shape[0]:
        raise ValueError("matmul_fp8_blockwise requires [M, K] and [K, N] matrices")
    if backend == "triton":
        require_cuda()
        if torch.cuda.get_device_capability(a_fp8.device) < (8, 9):
            raise UnsupportedBackend("Native FP8 blockwise GEMM requires NVIDIA Ada sm_89 or newer")
        module = importlib.import_module(".kernels.matmul", __package__)
        return module.matmul_fp8_blockwise(
            a_fp8,
            b_fp8,
            scale_a,
            scale_b,
            bias=bias,
            activation=activation,
            residual=residual,
            out_dtype=out_dtype,
            config=config,
            persistent=persistent,
        )
    return references.matmul_fp8_blockwise(
        a_fp8,
        b_fp8,
        scale_a,
        scale_b,
        bias=bias,
        activation=activation,
        residual=residual,
        out_dtype=out_dtype,
    )


@torch.no_grad()
def rmsnorm(x, weight=None, *, eps=1e-6, backend="torch"):
    tensors = (x,) if weight is None else (x, weight)
    _validate(tensors, backend)
    if x.ndim < 2 or not x.is_contiguous():
        raise ValueError("rmsnorm requires a contiguous >=2D tensor")
    if weight is not None and (weight.shape != (x.shape[-1],) or not weight.is_contiguous()):
        raise ValueError("rmsnorm weight must be a contiguous [D] vector")
    if backend == "triton":
        return _kernel_module("rmsnorm").rmsnorm(x, weight=weight, eps=eps)
    return references.rmsnorm(x, weight=weight, eps=eps)


@torch.no_grad()
def residual_rmsnorm(x, residual, weight=None, *, eps=1e-6, backend="torch"):
    tensors = (x, residual) if weight is None else (x, residual, weight)
    _validate(tensors, backend)
    if x.ndim < 2 or not x.is_contiguous() or residual.shape != x.shape or not residual.is_contiguous():
        raise ValueError("residual_rmsnorm requires matching contiguous >=2D tensors")
    if weight is not None and (weight.shape != (x.shape[-1],) or not weight.is_contiguous()):
        raise ValueError("residual_rmsnorm weight must be a contiguous [D] vector")
    if backend == "triton":
        return _kernel_module("rmsnorm").residual_rmsnorm(x, residual, weight=weight, eps=eps)
    return references.residual_rmsnorm(x, residual, weight=weight, eps=eps)


@torch.no_grad()
def swiglu(gate, up, *, backend="torch"):
    _validate((gate, up), backend)
    if gate.shape != up.shape:
        raise ValueError("swiglu requires matching gate and up shapes")
    if backend == "triton":
        return _kernel_module("swiglu").swiglu(gate, up)
    if backend == "reference":
        return references.swiglu(gate, up)
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


@torch.no_grad()
def swiglu_packed(gate_up, *, backend="torch"):
    _validate((gate_up,), backend)
    if gate_up.ndim < 2 or gate_up.shape[-1] % 2 != 0:
        raise ValueError("swiglu_packed requires >=2D tensor with even last dim (2 * D)")
    if backend == "triton":
        return _kernel_module("swiglu").swiglu_packed(gate_up)
    if backend == "reference":
        return references.swiglu_packed(gate_up)
    d = gate_up.shape[-1] // 2
    return (F.silu(gate_up[..., :d].float()) * gate_up[..., d:].float()).to(gate_up.dtype)


@torch.no_grad()
def rope(x, cos, sin, *, backend="torch"):
    _validate((x,), backend)
    if x.ndim != 4 or x.shape[-1] % 2 != 0 or x.stride(-1) != 1:
        raise ValueError("rope requires 4D [B, H, N, D] tensor with even D and stride(-1)==1")
    if backend == "triton":
        return _kernel_module("rope").rope(x, cos, sin)
    return references.rope(x, cos, sin)


@torch.no_grad()
def rope_and_cache_update(
    q, k, v, k_cache, v_cache, cos, sin, pos, *, apply_rope=True, backend="torch"
):
    _validate((q, k, v, k_cache, v_cache), backend)
    if backend == "triton":
        return _kernel_module("rope").rope_and_cache_update(
            q, k, v, k_cache, v_cache, cos, sin, pos, apply_rope=apply_rope
        )
    return references.rope_and_cache_update(
        q, k, v, k_cache, v_cache, cos, sin, pos, apply_rope=apply_rope
    )


def gemv(
    a,
    b,
    bias=None,
    *,
    activation=None,
    residual=None,
    scale_b=None,
    split_k="auto",
    backend="torch",
):
    if backend == "triton":
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError("gemv requires [M, K] and [K, N]")
        if activation is not None and activation != "gelu":
            raise ValueError(f"Unsupported gemv activation: {activation!r}")
        require_cuda()
        return _kernel_module("gemv").gemv(
            a,
            b,
            bias=bias,
            activation=activation,
            residual=residual,
            scale_b=scale_b,
            split_k=split_k,
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("gemv requires [M, K] and [K, N]")
    if activation not in {None, "gelu"}:
        raise ValueError(f"Unsupported gemv activation: {activation!r}")
    with torch.no_grad():
        return references.gemv(
            a, b, bias=bias, activation=activation, residual=residual, scale_b=scale_b
        )


def gemv_swiglu(a, w_gate_up, *, scale_gu=None, split_k="auto", backend="torch"):
    if backend == "triton":
        if a.ndim != 2 or w_gate_up.ndim != 2 or a.shape[1] != w_gate_up.shape[0]:
            raise ValueError("gemv_swiglu requires a [1, K] and w_gate_up [K, 2*N]")
        require_cuda()
        return _kernel_module("gemv").gemv_swiglu(
            a, w_gate_up, scale_gu=scale_gu, split_k=split_k
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    if a.ndim != 2 or w_gate_up.ndim != 2 or a.shape[1] != w_gate_up.shape[0]:
        raise ValueError("gemv_swiglu requires a [1, K] and w_gate_up [K, 2*N]")
    with torch.no_grad():
        return references.gemv_swiglu(a, w_gate_up, scale_gu=scale_gu)


@torch.no_grad()
def reshape_and_cache_paged(
    k, v, k_cache, v_cache, slot_mapping, *, k_scale=None, v_scale=None, backend="torch"
):
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
        raise ValueError("reshape_and_cache_paged requires matching 3D [T, H_kv, D] k and v")
    if backend == "triton":
        require_cuda()
        return _kernel_module("serving_attention").reshape_and_cache_paged(
            k, v, k_cache, v_cache, slot_mapping, k_scale=k_scale, v_scale=v_scale
        )
    return references.reshape_and_cache_paged(
        k, v, k_cache, v_cache, slot_mapping, k_scale=k_scale, v_scale=v_scale
    )


@torch.no_grad()
def fused_linear_cross_entropy(
    x,
    weight,
    targets,
    *,
    bias=None,
    ignore_index=-100,
    chunk_size=256,
    backend="torch",
):
    tensors = (x, weight) if bias is None else (x, weight, bias)
    _validate(tensors, backend)
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("fused_linear_cross_entropy requires x [M, H] and weight [V, H]")
    if backend == "triton":
        module = _kernel_module("fused_linear_ce")
        loss, _, _, _ = module.fused_linear_cross_entropy_fwd_bwd(
            x,
            weight,
            targets,
            bias=bias,
            ignore_index=ignore_index,
            chunk_size=chunk_size,
            compute_grad=False,
        )
        return loss
    return references.fused_linear_cross_entropy(
        x, weight, targets, bias=bias, ignore_index=ignore_index
    )


@torch.no_grad()
def matmul_swiglu_prefill(a, w_gate, w_up, *, backend="torch"):
    """Fused Prefill Dual-GEMM + SwiGLU: ``silu(A @ W_gate) * (A @ W_up)``."""
    _validate((a, w_gate, w_up), backend)
    if a.ndim != 2 or w_gate.ndim != 2 or w_up.ndim != 2 or w_gate.shape != w_up.shape or a.shape[1] != w_gate.shape[0]:
        raise ValueError("matmul_swiglu_prefill requires a [M, K] and matching w_gate/w_up [K, N]")
    if backend == "triton":
        return _kernel_module("matmul").matmul_swiglu_prefill(a, w_gate, w_up)
    return references.matmul_swiglu_prefill(a, w_gate, w_up)


@torch.no_grad()
def moe_topk_gating(router_logits, top_k, *, use_sigmoid=False, renormalize=True, backend="torch"):
    """Fused MoE Softmax/Sigmoid + Top-K + Renormalization returning ``(topk_weights, topk_ids)``."""
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "triton":
        require_cuda()
        return _kernel_module("moe").moe_topk_gating(
            router_logits, top_k, use_sigmoid=use_sigmoid, renormalize=renormalize
        )
    return references.moe_topk_gating(
        router_logits, top_k, use_sigmoid=use_sigmoid, renormalize=renormalize
    )


@torch.no_grad()
def fused_moe_gemm(
    x,
    w_experts,
    topk_ids,
    topk_weights=None,
    *,
    scale_w=None,
    apply_weights=False,
    backend="torch",
):
    """Single-Launch Grouped Token-Routed MoE GEMM (FP16/BF16 & W8A16 FP8 weights)."""
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if x.ndim != 2 or w_experts.ndim != 3 or x.shape[1] != w_experts.shape[1]:
        raise ValueError("fused_moe_gemm requires x [M, K] and w_experts [E, K, N]")
    if backend == "triton":
        require_cuda()
        return _kernel_module("moe").fused_moe_gemm(
            x,
            w_experts,
            topk_ids,
            topk_weights,
            scale_w=scale_w,
            apply_weights=apply_weights,
        )
    return references.fused_moe_gemm(
        x,
        w_experts,
        topk_ids,
        topk_weights,
        scale_w=scale_w,
        apply_weights=apply_weights,
    )


@torch.no_grad()
def fused_moe_ffn(
    x,
    w_gate_up,
    w_down,
    router_logits,
    top_k,
    *,
    use_sigmoid=False,
    renormalize=True,
    scale_gu=None,
    scale_down=None,
    backend="torch",
):
    """End-to-end Fused MoE SwiGLU FFN layer (FP16/BF16 & W8A16 FP8)."""
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "triton":
        require_cuda()
        return _kernel_module("moe").fused_moe_ffn(
            x,
            w_gate_up,
            w_down,
            router_logits,
            top_k,
            use_sigmoid=use_sigmoid,
            renormalize=renormalize,
            scale_gu=scale_gu,
            scale_down=scale_down,
        )
    return references.fused_moe_ffn(
        x,
        w_gate_up,
        w_down,
        router_logits,
        top_k,
        use_sigmoid=use_sigmoid,
        renormalize=renormalize,
        scale_gu=scale_gu,
        scale_down=scale_down,
    )


@torch.no_grad()
def pack_int4_weights(weight, *, group_size=128, symmetric=True):
    """Pack ``[K, N]`` FP16/BF16 weights into ``uint8 [K // 2, N]`` W4A16 format."""
    return references.pack_int4_weights(weight, group_size=group_size, symmetric=symmetric)


@torch.no_grad()
def dequantize_int4(qweight, scales, zeros=None, *, group_size=128):
    """Dequantize ``uint8 [K // 2, N]`` W4A16 packed weights to ``[K, N]``."""
    return references.dequantize_int4(qweight, scales, zeros, group_size=group_size)


def matmul_w4a16(
    a,
    qweight,
    scales,
    zeros=None,
    *,
    group_size=128,
    bias=None,
    residual=None,
    split_k="auto",
    backend="torch",
):
    """W4A16 group-wise packed INT4/UINT4 GEMV & Tensor Core GEMM (4x weight compression)."""
    if backend == "triton":
        if a.ndim != 2 or qweight.ndim != 2 or a.shape[1] != qweight.shape[0] * 2:
            raise ValueError("matmul_w4a16 requires a [M, K] and qweight [K // 2, N]")
        require_cuda()
        return _kernel_module("quant_w4a16").matmul_w4a16(
            a,
            qweight,
            scales,
            zeros,
            group_size=group_size,
            bias=bias,
            residual=residual,
            split_k=split_k,
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    if a.ndim != 2 or qweight.ndim != 2 or a.shape[1] != qweight.shape[0] * 2:
        raise ValueError("matmul_w4a16 requires a [M, K] and qweight [K // 2, N]")
    with torch.no_grad():
        return references.matmul_w4a16(
            a, qweight, scales, zeros, group_size=group_size, bias=bias, residual=residual
        )


def ssd_chunk_scan(x, dt, a, b_mat, c_mat, *, d_skip=None, chunk_size=64, backend="torch"):
    """Mamba-2 State-Space Duality (SSD) parallel Tensor Core chunked selective scan."""
    if backend == "triton":
        require_cuda()
        return _kernel_module("ssm").ssd_chunk_scan(
            x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=chunk_size
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    with torch.no_grad():
        return references.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=chunk_size)


def fused_argmax_logits(logits, *, backend="torch"):
    """Split-V vectorized greedy argmax over ``[B, V]`` vocabulary logits."""
    if backend == "triton":
        require_cuda()
        return _kernel_module("sampling").fused_argmax_logits(logits)
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    with torch.no_grad():
        return references.fused_argmax_logits(logits)


def fused_top_k_top_p_sample(
    logits, *, top_k=50, top_p=0.95, temperature=1.0, seed=42, backend="torch"
):
    """Fused 2-stage Top-K + Temperature + Top-P Nucleus Sampling over ``[B, V]`` logits."""
    if backend == "triton":
        require_cuda()
        return _kernel_module("sampling").fused_top_k_top_p_sample(
            logits, top_k=top_k, top_p=top_p, temperature=temperature, seed=seed
        )
    if backend not in {"torch", "reference"}:
        raise ValueError(f"Unknown backend: {backend}")
    with torch.no_grad():
        return references.fused_top_k_top_p_sample(
            logits, top_k=top_k, top_p=top_p, temperature=temperature, seed=seed
        )


@torch.no_grad()
def qk_norm_rope_and_cache(
    q,
    k,
    v,
    q_norm_weight,
    k_norm_weight,
    k_cache,
    v_cache,
    cos,
    sin,
    pos,
    *,
    eps=1e-6,
    weight_offset=0.0,
    backend="torch",
):
    """Qwen3 / Gemma-3 / Llama-4 single-kernel Fused QK-RMSNorm + RoPE + KV Cache append."""
    _validate((q, k, v, q_norm_weight, k_norm_weight, k_cache, v_cache), backend)
    if backend == "triton":
        return _kernel_module("rope").qk_norm_rope_and_cache(
            q,
            k,
            v,
            q_norm_weight,
            k_norm_weight,
            k_cache,
            v_cache,
            cos,
            sin,
            pos,
            eps=eps,
            weight_offset=weight_offset,
        )
    return references.qk_norm_rope_and_cache(
        q,
        k,
        v,
        q_norm_weight,
        k_norm_weight,
        k_cache,
        v_cache,
        cos,
        sin,
        pos,
        eps=eps,
        weight_offset=weight_offset,
    )


@torch.no_grad()
def fused_adamw_step(
    param,
    grad,
    exp_avg,
    exp_avg_sq,
    *,
    step,
    lr=1e-3,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.01,
    backend="torch",
):
    """Single-pass vectorized decoupled AdamW optimizer update (in-place)."""
    if backend not in {"torch", "reference", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "triton":
        require_cuda()
        return _kernel_module("optimizer").fused_adamw_step(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            step=step,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
        )
    return references.fused_adamw_step(
        param,
        grad,
        exp_avg,
        exp_avg_sq,
        step=step,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
    )
