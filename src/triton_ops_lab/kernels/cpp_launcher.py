"""Native C++/CUDA Driver API CUBIN launcher eliminating Python dispatch overhead.

Compiles ``_cpp_cubin_launcher.cpp`` on demand using the host C++ compiler (``g++``
or ``clang++``, <0.5s, zero PyTorch C++ ABI coupling, dynamically loads
``libcuda.so.1`` via ``dlopen``). Gracefully skips/reports unavailable on non-Linux
or non-CUDA hosts.
"""

import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import sysconfig

import torch

from ..contracts import BoundTensorGuard
from .launch import (
    bind_compiled_kernel,
    extract_cubin_metadata,
    normalize_grid,
    runtime_arg_indices,
)

_EXT_CACHE = None
_EXT_ERROR = None


class CppLauncherUnavailable(RuntimeError):
    """Raised when the native C++ CUBIN launcher cannot be built or loaded."""


def parse_ptx_entry_params(ptx_text):
    """Parse ``.visible .entry <name>(...)`` parameter PTX types in exact ABI order.

    Returns ``(entry_name, [ptx_type, ...])`` where each ``ptx_type`` is a string
    such as ``"u64"``, ``"u32"``, ``"b32"``, ``"s32"``, ``"f32"``, or ``"f64"``.
    """
    if not ptx_text:
        return "", []
    match = re.search(
        r"\.visible\s+\.entry\s+([A-Za-z0-9_$.]+)\s*\((.*?)\)",
        ptx_text,
        flags=re.DOTALL,
    )
    if not match:
        return "", []
    name = match.group(1)
    body = match.group(2)
    params = re.findall(r"\.param\s+\.([a-z0-9]+)\b", body)
    return name, params


def _pack_slot(val, ptx_type=None):
    """Pack a single runtime argument into an 8-byte little-endian slot."""
    if isinstance(val, torch.Tensor):
        return struct.pack("<Q", int(val.data_ptr()))
    if ptx_type in {"f32"}:
        return struct.pack("<f4x", float(val))
    if ptx_type in {"f64"}:
        return struct.pack("<d", float(val))
    if ptx_type in {"u64", "b64"}:
        return struct.pack("<Q", int(val) & 0xFFFFFFFFFFFFFFFF)
    if ptx_type in {"s64"}:
        return struct.pack("<q", int(val))
    if ptx_type in {"u32", "b32"}:
        return struct.pack("<I4x", int(val) & 0xFFFFFFFF)
    if ptx_type in {"s32", "u16", "s16", "u8", "s8", "pred"}:
        return struct.pack("<i4x", int(val))
    if isinstance(val, bool):
        return struct.pack("<i4x", int(val))
    if isinstance(val, int):
        if -2147483648 <= val <= 2147483647:
            return struct.pack("<i4x", val)
        return struct.pack("<q", val)
    if isinstance(val, float):
        return struct.pack("<f4x", val)
    raise TypeError(f"Unsupported CUBIN runtime argument type: {type(val)!r}")


def build_arg_spec(jit_fn, compiled, full_args, out_index):
    """Build packed 8-byte arg slots and output slot index for ``CubinKernel``.

    Matches Triton's post-specialization runtime arguments against the PTX
    ``.entry`` parameter list and appends any trailing Triton scratch pointer
    parameters (``global_scratch`` / ``profile_scratch``) present in Triton 3.4-3.9+.
    """
    meta = extract_cubin_metadata(compiled)
    rt_indices = runtime_arg_indices(jit_fn, compiled, len(full_args))
    ptx_name, ptx_params = parse_ptx_entry_params(meta["ptx"])
    func_name = ptx_name or meta["name"]

    # Determine output slot in the runtime arg list (if single output tensor).
    out_slot = -1
    if out_index is not None:
        if isinstance(out_index, tuple):
            raise ValueError("CubinKernel supports single out_index or None")
        if out_index not in rt_indices:
            raise ValueError(f"out_index={out_index} is not a runtime argument: {rt_indices}")
        out_slot = rt_indices.index(out_index)

    slots = bytearray()
    for pos, arg_idx in enumerate(rt_indices):
        ptx_ty = ptx_params[pos] if pos < len(ptx_params) else None
        slots.extend(_pack_slot(full_args[arg_idx], ptx_ty))

    # Triton 3.4+ may append 1 or 2 trailing u64 scratch pointers (global_scratch,
    # profile_scratch) to the CUBIN entry signature.
    extra_params = max(0, len(ptx_params) - len(rt_indices))
    scratch_tensors = []
    for extra_i in range(extra_params):
        scratch_size = (
            meta["global_scratch_size"] if extra_i == 0 else meta["profile_scratch_size"]
        )
        if scratch_size > 0 and torch.cuda.is_available():
            buf = torch.empty((scratch_size,), device="cuda", dtype=torch.uint8)
            scratch_tensors.append(buf)
            slots.extend(struct.pack("<Q", int(buf.data_ptr())))
        else:
            slots.extend(struct.pack("<Q", 0))

    return {
        "func_name": func_name,
        "cubin": meta["cubin"],
        "num_warps": meta["num_warps"],
        "shared": meta["shared"],
        "runtime_indices": rt_indices,
        "ptx_params": ptx_params,
        "arg_slots_bytes": bytes(slots),
        "out_slot": out_slot,
        "scratch_tensors": scratch_tensors,
    }


def _find_cxx():
    for candidate in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def _cache_dir():
    override = os.environ.get("TRITON_LAB_CPP_CACHE_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "triton_ops_lab" / "cpp_launcher"


def ensure_extension():
    """Compile (on demand) and import the ``_cpp_cubin_launcher`` C++ extension."""
    global _EXT_CACHE, _EXT_ERROR
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    if _EXT_ERROR is not None:
        raise CppLauncherUnavailable(_EXT_ERROR)
    if platform.system() != "Linux" or not torch.cuda.is_available():
        _EXT_ERROR = "C++ CUBIN launcher requires Linux with an active NVIDIA CUDA GPU"
        raise CppLauncherUnavailable(_EXT_ERROR)

    cxx = _find_cxx()
    if not cxx:
        _EXT_ERROR = "No C++ compiler (g++/clang++) found for building _cpp_cubin_launcher"
        raise CppLauncherUnavailable(_EXT_ERROR)

    src = Path(__file__).with_name("_cpp_cubin_launcher.cpp")
    if not src.is_file():
        _EXT_ERROR = f"Missing C++ source file: {src}"
        raise CppLauncherUnavailable(_EXT_ERROR)

    py_inc = sysconfig.get_path("include")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    key = hashlib.sha256(
        (src.read_text() + sys.version + cxx + str(py_inc)).encode("utf-8")
    ).hexdigest()[:16]
    cache = _cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    so_path = cache / f"_cpp_cubin_launcher_{key}{ext_suffix}"

    if not so_path.is_file():
        tmp_path = cache / f"_cpp_cubin_launcher_{key}_{os.getpid()}{ext_suffix}"
        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{py_inc}",
            str(src),
            "-ldl",
            "-o",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0:
            _EXT_ERROR = f"Failed to compile _cpp_cubin_launcher: {proc.stdout[-1000:]}"
            raise CppLauncherUnavailable(_EXT_ERROR)
        tmp_path.replace(so_path)

    spec = importlib.util.spec_from_file_location("_cpp_cubin_launcher", str(so_path))
    if spec is None or spec.loader is None:
        _EXT_ERROR = f"Unable to create module spec for {so_path}"
        raise CppLauncherUnavailable(_EXT_ERROR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_CACHE = mod
    return mod


def is_available():
    """Return True if the native C++ CUBIN launcher can be compiled and loaded on this host."""
    try:
        ensure_extension()
        return True
    except CppLauncherUnavailable:
        return False


def wrap_compiled_with_cpp(compiled_launcher):
    """Wrap an existing ``bind_compiled_kernel`` launcher with C++ ``CubinKernel``.

    Returns a callable with identical semantics (``launch()`` for ``out_index=None``
    or ``launch(out)`` for single ``out_index``) and exposes ``.cpp_kernel`` for
    ``CubinSequence`` fusion.
    """
    ext = ensure_extension()
    compiled = compiled_launcher.compiled
    grid_3 = normalize_grid(compiled_launcher.grid)
    spec = build_arg_spec(
        compiled_launcher.jit_fn,
        compiled,
        compiled_launcher.full_args,
        compiled_launcher.out_index,
    )
    if not spec["cubin"]:
        raise CppLauncherUnavailable("CompiledKernel did not expose a CUBIN binary")
    block_x = int(spec["num_warps"]) * 32
    cpp_kernel = ext.CubinKernel(
        spec["cubin"],
        spec["func_name"],
        grid_3[0],
        grid_3[1],
        grid_3[2],
        block_x,
        int(spec["shared"]),
        spec["arg_slots_bytes"],
        int(spec["out_slot"]),
    )
    current_stream = torch.cuda.current_stream
    scratch_keepalive = spec["scratch_tensors"]

    if compiled_launcher.out_index is None:

        def launch_fixed():
            cpp_kernel.launch_fixed(current_stream().cuda_stream)

        launch_fixed.compiled = compiled
        launch_fixed.cpp_kernel = cpp_kernel
        launch_fixed.grid = grid_3
        launch_fixed._scratch = scratch_keepalive
        return launch_fixed

    def launch_out(out):
        cpp_kernel.launch_with_out(out.data_ptr(), current_stream().cuda_stream)
        return out

    launch_out.compiled = compiled
    launch_out.cpp_kernel = cpp_kernel
    launch_out.grid = grid_3
    launch_out._scratch = scratch_keepalive
    return launch_out


def bind_cpp_cubin_kernel(
    jit_fn, grid, full_args, *, num_warps, num_stages, label, out_index, maxnreg=None
):
    """Warm up a Triton kernel and bind it directly to the C++ CUBIN launcher."""
    py_launcher = bind_compiled_kernel(
        jit_fn,
        grid,
        full_args,
        num_warps=num_warps,
        num_stages=num_stages,
        label=label,
        out_index=out_index,
        maxnreg=maxnreg,
    )
    return wrap_compiled_with_cpp(py_launcher)


def prepare_softmax_cpp(x):
    """Pre-bind CUDA softmax using the native C++ CUBIN launcher."""
    from .softmax import LOG2E, _softmax, _softmax_launch_params

    m, n = x.shape
    guard = BoundTensorGuard((x,))
    grid, block_r, block_c, num_warps = _softmax_launch_params(m, n)
    dummy_out = torch.empty_like(x)
    launch = bind_cpp_cubin_kernel(
        _softmax,
        grid,
        (x, dummy_out, m, n, block_r, block_c, LOG2E),
        num_warps=num_warps,
        num_stages=2,
        label="softmax-cpp-prepared",
        out_index=1,
    )
    shape, device, dtype = x.shape, x.device, x.dtype

    def invoke():
        guard.check()
        return launch(torch.empty(shape, device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    invoke.cpp_kernel = launch.cpp_kernel
    return invoke


def prepare_attention_cpp(q, k, v, causal=False, config=None, *, out_layout="bhnd"):
    """Pre-bind single-stage CUDA attention using the native C++ CUBIN launcher."""
    import math

    import triton

    from .attention import LOG2E, _alloc_out, _attention, _eviction_code

    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h, n, d = q.shape
    guard = BoundTensorGuard((q, k, v))
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    evict_mode = _eviction_code(cfg.get("eviction_policy", "none"))
    device, dtype = q.device, q.dtype
    dummy_out = _alloc_out(b, h, n, d, device, dtype, out_layout)
    launch = bind_cpp_cubin_kernel(
        _attention,
        (triton.cdiv(n, cfg["bm"]), b * h),
        (
            q,
            k,
            v,
            dummy_out,
            h,
            n,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *dummy_out.stride(),
            qk_scale,
            d,
            causal,
            cfg["bm"],
            cfg["bn"],
            False,
            0.0,
            False,
            False,
            evict_mode,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="attention-cpp-prepared",
        out_index=3,
        maxnreg=cfg.get("maxnreg"),
    )

    def invoke():
        guard.check()
        return launch(_alloc_out(b, h, n, d, device, dtype, out_layout))

    invoke.compiled = launch.compiled
    invoke.cpp_kernel = launch.cpp_kernel
    return invoke


def prepare_tiny_transformer_cpp(model, x, plan=None, *, fused_ln_mm=True):
    """Pre-bind 5-kernel TinyTransformer into a single C++ ``CubinSequence`` call.

    Executes all 5 fused kernels (LN1+QKV -> Strided Attn -> Proj+Res -> LN2+Up+GELU
    -> Down+Res) in one C++ call with zero Python loop overhead between kernels.
    """
    import importlib

    from ..models import TinyTransformer

    if not isinstance(model, TinyTransformer):
        raise TypeError("prepare_tiny_transformer_cpp requires a TinyTransformer instance")
    if not fused_ln_mm:
        raise ValueError("prepare_tiny_transformer_cpp targets the 5-kernel fused_ln_mm path")
    b, n, d = x.shape
    if d > 256:
        raise ValueError("fused_ln_mm=True requires model.width <= 256")

    ext = ensure_extension()

    def tile(name):
        return None if plan is None else plan["layers"][name]["config"]

    k_ln = importlib.import_module(".layernorm", __package__)
    k_mm = importlib.import_module(".matmul", __package__)
    k_attn = importlib.import_module(".attention", __package__)

    guard = BoundTensorGuard((x, model.qkv, model.proj, model.up, model.down, model.bias))
    device, dtype = x.device, x.dtype
    bn = b * n
    hd = d // model.heads
    x_2d = x.view(bn, d)

    qkv = torch.empty((bn, 3 * d), device=device, dtype=dtype)
    qkv_5d = qkv.view(b, n, 3, model.heads, hd)
    q_view = qkv_5d[:, :, 0].transpose(1, 2)
    k_view = qkv_5d[:, :, 1].transpose(1, 2)
    v_view = qkv_5d[:, :, 2].transpose(1, 2)
    attn_bnhd = torch.empty((b, n, model.heads, hd), device=device, dtype=dtype)
    attn_out_view = attn_bnhd.transpose(1, 2)
    attn_2d = attn_bnhd.view(bn, d)
    x1 = torch.empty((bn, d), device=device, dtype=dtype)
    up_out = torch.empty((bn, 2 * d), device=device, dtype=dtype)
    dummy_final = torch.empty((bn, d), device=device, dtype=dtype)

    py_k1 = k_ln.bind_layernorm_matmul_fixed_out(x_2d, model.qkv, qkv)
    py_k2 = k_attn.bind_attention_fixed_out(
        q_view, k_view, v_view, attn_out_view, causal=True, config=tile("attention"), split_kv=1
    )
    py_k3 = k_mm.bind_matmul_fixed_out(
        attn_2d, model.proj, x1, residual=x_2d, config=tile("proj"), split_k=1
    )
    py_k4 = k_ln.bind_layernorm_matmul_fixed_out(
        x1, model.up, up_out, bias=model.bias, activation="gelu"
    )

    import triton

    cfg_down = dict(tile("down") or {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2})
    fast_gelu = dtype in (torch.float16, torch.bfloat16)
    even_k = (2 * d) % cfg_down["bk"] == 0
    rm, rn = x1.stride()
    py_k5 = bind_compiled_kernel(
        k_mm._gemm,
        (triton.cdiv(bn, cfg_down["bm"]) * triton.cdiv(d, cfg_down["bn"]),),
        (
            up_out,
            model.down,
            up_out,
            x1,
            dummy_final,
            bn,
            d,
            2 * d,
            *up_out.stride(),
            *model.down.stride(),
            rm,
            rn,
            cfg_down["bm"],
            cfg_down["bn"],
            cfg_down["bk"],
            cfg_down.get("group", 8),
            False,
            False,
            fast_gelu,
            True,
            even_k,
        ),
        num_warps=cfg_down["warps"],
        num_stages=cfg_down["stages"],
        label="tinytransformer-down-cpp",
        out_index=4,
    )

    cpp_launchers = [wrap_compiled_with_cpp(k) for k in (py_k1, py_k2, py_k3, py_k4, py_k5)]
    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_launchers])
    current_stream = torch.cuda.current_stream
    out_shape = (b, n, d)
    # Retain intermediate scratch buffers for lifetime of invoke closure.
    keepalive = (qkv, attn_bnhd, x1, up_out, cpp_launchers)

    def invoke():
        guard.check()
        out = torch.empty((bn, d), device=device, dtype=dtype)
        seq.launch_all_with_last_out(out.data_ptr(), current_stream().cuda_stream)
        return out.view(out_shape)

    invoke.kernel_count = 5
    invoke.compiled_kernels = [w.compiled for w in cpp_launchers]
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke


class ShapeKeyedCubinCache:
    """Shape-keyed dynamic dispatch cache for C++ CUBIN launchers (v2).

    Caches compiled ``CubinKernel`` / ``CubinSequence`` handles keyed by shape,
    dtype, and layout signature so dynamic decode steps hit compiled CUBINs with
    zero recompilation and in-place pointer/scalar slot updates.
    """

    def __init__(self, max_entries: int = 128) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = int(max_entries)
        self._cache: dict = {}
        self.hits = 0
        self.misses = 0

    def get_or_build(self, key, builder):
        entry = self._cache.get(key)
        if entry is not None:
            self.hits += 1
            return entry
        self.misses += 1
        entry = builder()
        if len(self._cache) >= self.max_entries:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[key] = entry
        return entry

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "entries": len(self._cache),
            "max_entries": self.max_entries,
        }

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0


class DynamicGQADecodeCppDispatcher:
    """Shape-keyed C++ CUBIN v2 dispatcher for dynamic-seq_len LLM decode steps.

    Compiles the GQA decode CUBIN once per ``(B, H_q, H_kv, D, dtype, kv_strides)``
    and updates ``(Q, K, V, Out, N_KV)`` argument slots in-place via
    ``CubinKernel.launch_with_ptrs`` in a single C++ call per decode step.
    """

    def __init__(self, *, config=None, max_entries: int = 64) -> None:
        self.config = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
        self.cache = ShapeKeyedCubinCache(max_entries=max_entries)

    def _build_entry(self, q, k, v, causal):
        import math

        import triton

        from .gqa import LOG2E, _gqa_attention
        from .launch import has_approx_fdiv

        b, h_q, n_q, d = q.shape
        h_kv, n_kv = k.shape[1], k.shape[2]
        group_size = h_q // h_kv
        qk_scale = (1.0 / math.sqrt(d)) * LOG2E
        approx_fdiv = has_approx_fdiv()
        dummy_out = torch.empty((b, h_q, n_q, d), device=q.device, dtype=q.dtype)
        py_launcher = bind_compiled_kernel(
            _gqa_attention,
            (triton.cdiv(n_q, self.config["bm"]), b * h_q),
            (
                q,
                k,
                v,
                dummy_out,
                h_q,
                n_q,
                n_kv,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *dummy_out.stride(),
                qk_scale,
                group_size,
                d,
                causal,
                self.config["bm"],
                self.config["bn"],
                approx_fdiv,
            ),
            num_warps=self.config["warps"],
            num_stages=self.config["stages"],
            label="gqa-dynamic-decode-cpp-v2",
            out_index=3,
            maxnreg=self.config.get("maxnreg"),
        )
        cpp_wrap = wrap_compiled_with_cpp(py_launcher)
        rt = runtime_arg_indices(_gqa_attention, py_launcher.compiled, len(py_launcher.full_args))
        # Map full_args indices (0=Q, 1=K, 2=V, 3=Out, 6=N_KV) to packed runtime slot indices.
        slot_q = rt.index(0)
        slot_k = rt.index(1)
        slot_v = rt.index(2)
        slot_out = rt.index(3)
        slot_nkv = rt.index(6)
        return {
            "cpp_wrap": cpp_wrap,
            "cpp_kernel": cpp_wrap.cpp_kernel,
            "compiled": cpp_wrap.compiled,
            "slots": (slot_q, slot_k, slot_v, slot_out, slot_nkv),
        }

    def __call__(self, q, k, v, *, seq_len_kv=None, causal=False, out=None):
        b, h_q, n_q, d = q.shape
        h_kv = k.shape[1]
        n_kv = int(k.shape[2] if seq_len_kv is None else seq_len_kv)
        out_buf = torch.empty((b, h_q, n_q, d), device=q.device, dtype=q.dtype) if out is None else out
        key = (
            b,
            h_q,
            h_kv,
            n_q,
            d,
            q.dtype,
            q.stride(),
            k.stride(),
            v.stride(),
            out_buf.stride(),
            bool(causal),
        )
        entry = self.cache.get_or_build(key, lambda: self._build_entry(q, k, v, bool(causal)))
        entry["cpp_kernel"].launch_with_ptrs(
            entry["slots"],
            (q.data_ptr(), k.data_ptr(), v.data_ptr(), out_buf.data_ptr(), n_kv),
            torch.cuda.current_stream().cuda_stream,
        )
        return out_buf


def prepare_dynamic_gqa_decode_cpp(*, config=None, max_entries: int = 64):
    """Create a shape-keyed C++ CUBIN v2 dispatcher for dynamic-seq_len GQA decode."""
    ensure_extension()
    return DynamicGQADecodeCppDispatcher(config=config, max_entries=max_entries)
