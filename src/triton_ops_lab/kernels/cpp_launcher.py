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
_FAST_CUBIN_CACHE: dict = {}
_RETIRED_CUBINS: list = []
_FAST_CUBIN_HITS = 0
_FAST_CUBIN_MISSES = 0
_FAST_CUBIN_MAX_ENTRIES = 4096
_SCRATCH_CACHE: dict = {}
_SCRATCH_VIEW_CACHE: dict = {}
_SCRATCH_MAX_STREAMS_PER_TAG = 16
_RAW_STREAM_FN = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_IS_CAPTURING_FN = getattr(torch.cuda, "is_current_stream_capturing", None)
_OS_ENVIRON = os.environ


def _resolve_device_index(device) -> int:
    if isinstance(device, int) and not isinstance(device, bool):
        return int(device)
    if isinstance(device, torch.device) and device.type == "cuda":
        if device.index is not None:
            return int(device.index)
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    return 0


def current_cuda_stream_ptr(dev_idx: int = 0) -> int:
    """Return raw CUstream handle (~0.3us vs ~8us for torch.cuda.current_stream())."""
    if _RAW_STREAM_FN is not None and dev_idx >= 0:
        return int(_RAW_STREAM_FN(dev_idx))
    return int(torch.cuda.current_stream(device=dev_idx).cuda_stream)


def get_scratch_tensor(tag: str, shape: tuple[int, ...], device, dtype) -> torch.Tensor:
    """Return a reusable per-(device, stream) scratch buffer (fresh during CUDA Graph capture)."""
    if _IS_CAPTURING_FN is not None and _IS_CAPTURING_FN():
        return torch.empty(shape, device=device, dtype=dtype)
    dev_idx = _resolve_device_index(device)
    stream_ptr = current_cuda_stream_ptr(dev_idx)
    vkey = (tag, dev_idx, stream_ptr, dtype, shape)
    view = _SCRATCH_VIEW_CACHE.get(vkey)
    if view is not None:
        return view
    key = (tag, dev_idx, stream_ptr, dtype)
    need = 1
    for dim in shape:
        need *= dim
    buf = _SCRATCH_CACHE.get(key)
    if buf is None or buf.numel() < need:
        # Cap distinct stream buckets per (tag, dev_idx, dtype) so ephemeral streams do not leak VRAM.
        if buf is None:
            same_bucket = [k for k in _SCRATCH_CACHE if k[0] == tag and k[1] == dev_idx and k[3] == dtype]
            if len(same_bucket) >= _SCRATCH_MAX_STREAMS_PER_TAG:
                drop_k = same_bucket[0]
                del _SCRATCH_CACHE[drop_k]
                for old_v in [vk for vk in _SCRATCH_VIEW_CACHE if vk[:4] == drop_k]:
                    del _SCRATCH_VIEW_CACHE[old_v]
        buf = torch.empty((need,), device=device, dtype=dtype)
        _SCRATCH_CACHE[key] = buf
        # Invalidate older smaller views for this backing (tag, device, stream, dtype).
        for old_k in [k for k in _SCRATCH_VIEW_CACHE if k[:4] == key]:
            del _SCRATCH_VIEW_CACHE[old_k]
    view = buf[:need].view(shape)
    _SCRATCH_VIEW_CACHE[vkey] = view
    return view


def f32_to_u64(val: float) -> int:
    """Pack a Python float as IEEE-754 float32 bits in the low 32 bits of a u64 slot."""
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def f64_to_u64(val: float) -> int:
    """Pack a Python float as IEEE-754 float64 bits in a u64 slot."""
    return struct.unpack("<Q", struct.pack("<d", float(val)))[0]


def clear_fast_cubin_cache(*, unload_modules: bool = False) -> None:
    """Clear the automatic C++ CUBIN v3 fast-dispatch cache and scratch buffers.

    By default keeps loaded ``CUmodule`` handles alive in ``_RETIRED_CUBINS`` so any
    previously captured CUDA Graphs remain safe to replay. Pass ``unload_modules=True``
    only after synchronizing and destroying live CUDA Graphs.
    """
    global _FAST_CUBIN_HITS, _FAST_CUBIN_MISSES
    if not unload_modules and _FAST_CUBIN_CACHE:
        _RETIRED_CUBINS.extend(_FAST_CUBIN_CACHE.values())
    _FAST_CUBIN_CACHE.clear()
    _SCRATCH_CACHE.clear()
    _SCRATCH_VIEW_CACHE.clear()
    if unload_modules:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _RETIRED_CUBINS.clear()
    _FAST_CUBIN_HITS = 0
    _FAST_CUBIN_MISSES = 0


def fast_cubin_cache_stats() -> dict[str, int]:
    """Return hit/miss/entry statistics for the automatic C++ CUBIN v3 fast-dispatch cache."""
    return {
        "hits": _FAST_CUBIN_HITS,
        "misses": _FAST_CUBIN_MISSES,
        "entries": len(_FAST_CUBIN_CACHE),
        "retired": len(_RETIRED_CUBINS),
        "max_entries": _FAST_CUBIN_MAX_ENTRIES,
    }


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

    target_device = None
    for a in full_args:
        if isinstance(a, torch.Tensor) and a.is_cuda:
            target_device = a.device
            break
    dev_idx = _resolve_device_index(target_device) if target_device is not None else -1

    # Triton 3.4+ may append 1 or 2 trailing u64 scratch pointers (global_scratch,
    # profile_scratch) to the CUBIN entry signature.
    extra_params = max(0, len(ptx_params) - len(rt_indices))
    scratch_tensors = []
    if extra_params == 1:
        scratch_sizes = [meta["global_scratch_size"] or meta["profile_scratch_size"]]
    else:
        scratch_sizes = [
            meta["global_scratch_size"] if i == 0 else meta["profile_scratch_size"]
            for i in range(extra_params)
        ]
    for scratch_size in scratch_sizes:
        if scratch_size > 0 and torch.cuda.is_available():
            alloc_dev = target_device if target_device is not None else torch.device("cuda")
            buf = torch.empty((scratch_size,), device=alloc_dev, dtype=torch.uint8)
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
        "device_index": dev_idx,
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
    dev_idx = int(spec.get("device_index", -1))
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
        dev_idx,
    )
    scratch_keepalive = spec["scratch_tensors"]
    if scratch_keepalive and hasattr(cpp_kernel, "set_keepalive"):
        cpp_kernel.set_keepalive(tuple(scratch_keepalive))
    stream_dev = dev_idx if dev_idx >= 0 else 0

    if compiled_launcher.out_index is None:

        def launch_fixed():
            cpp_kernel.launch_fixed(current_cuda_stream_ptr(stream_dev))

        launch_fixed.compiled = compiled
        launch_fixed.cpp_kernel = cpp_kernel
        launch_fixed.grid = grid_3
        launch_fixed._scratch = scratch_keepalive
        return launch_fixed

    def launch_out(out):
        cpp_kernel.launch_with_out(out.data_ptr(), current_cuda_stream_ptr(stream_dev))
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
        self.explicit_config = dict(config) if config is not None else None
        self.config = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
        self.cache = ShapeKeyedCubinCache(max_entries=max_entries)

    def _build_entry(self, q, k, v, causal):
        import math

        import triton

        from .gqa import LOG2E, _gqa_attention, _gqa_decode_grouped_stage1
        from .launch import device_sm_count, has_approx_fdiv
        from .serving_attention import _decode_splitkv_reduce, choose_decode_splits

        b, h_q, n_q, d = q.shape
        h_kv, max_kv = k.shape[1], k.shape[2]
        group_size = h_q // h_kv
        qk_scale = (1.0 / math.sqrt(d)) * LOG2E
        approx_fdiv = has_approx_fdiv()
        dummy_out = torch.empty((b, h_q, n_q, d), device=q.device, dtype=q.dtype)
        # Non-div16 warmup_nkv prevents Triton from specializing N_KV % 16 == 0.
        warmup_nkv = max(3, max_kv if (max_kv != 1 and max_kv % 16 != 0) else max_kv - 1)

        if n_q == 1 and self.explicit_config is None and q.dtype in (torch.float16, torch.bfloat16):
            bn = 32
            h_tile = 16
            num_h_tiles = (group_size + h_tile - 1) // h_tile
            ns = choose_decode_splits(b, h_kv * num_h_tiles, max(max_kv, 64), bn, device_sm_count(q.device), "auto")
            ns = max(1, min(ns, 16))
            write_direct = ns == 1
            q_3d = q.squeeze(2)
            out_3d = dummy_out.squeeze(2)
            o_part = (
                out_3d
                if write_direct
                else torch.empty((b * h_q, ns, d), device=q.device, dtype=torch.float32)
            )
            lse_part = (
                out_3d
                if write_direct
                else torch.empty((b * h_q, ns), device=q.device, dtype=torch.float32)
            )
            py_s1 = bind_compiled_kernel(
                _gqa_decode_grouped_stage1,
                (b * h_kv * num_h_tiles, ns),
                (
                    q_3d,
                    k,
                    v,
                    o_part,
                    lse_part,
                    out_3d,
                    h_q,
                    h_kv,
                    warmup_nkv,
                    q_3d.stride(0),
                    q_3d.stride(1),
                    q_3d.stride(2),
                    *k.stride(),
                    *v.stride(),
                    out_3d.stride(0),
                    out_3d.stride(1),
                    out_3d.stride(2),
                    qk_scale,
                    group_size,
                    h_tile,
                    num_h_tiles,
                    bn,
                    d,
                    ns,
                    write_direct,
                ),
                num_warps=4,
                num_stages=2,
                label="gqa-dynamic-decode-grp-s1",
                out_index=None,
            )
            w1 = wrap_compiled_with_cpp(py_s1)
            rt1 = runtime_arg_indices(
                _gqa_decode_grouped_stage1, py_s1.compiled, len(py_s1.full_args)
            )
            s1_q, s1_k, s1_v, s1_nkv = rt1.index(0), rt1.index(1), rt1.index(2), rt1.index(8)
            if write_direct:
                s1_out = rt1.index(5)
                return {
                    "mode": "single",
                    "cpp_wrap": w1,
                    "cpp_kernel": w1.cpp_kernel,
                    "compiled": w1.compiled,
                    "slots": (s1_q, s1_k, s1_v, s1_out, s1_nkv),
                }
            split_pad = triton.next_power_of_2(ns)
            py_s2 = bind_compiled_kernel(
                _decode_splitkv_reduce,
                (b * h_q,),
                (
                    o_part,
                    lse_part,
                    out_3d,
                    h_q,
                    out_3d.stride(0),
                    out_3d.stride(1),
                    out_3d.stride(2),
                    d,
                    ns,
                    split_pad,
                    approx_fdiv,
                ),
                num_warps=4,
                num_stages=2,
                label="gqa-dynamic-decode-grp-s2",
                out_index=None,
            )
            w2 = wrap_compiled_with_cpp(py_s2)
            rt2 = runtime_arg_indices(_decode_splitkv_reduce, py_s2.compiled, len(py_s2.full_args))
            s2_out = rt2.index(2)
            ext = ensure_extension()
            seq = ext.CubinSequence([w1.cpp_kernel, w2.cpp_kernel])
            return {
                "mode": "split_seq",
                "seq": seq,
                "keepalive": (w1, w2, o_part, lse_part),
                "compiled": w1.compiled,
                "s1_q": s1_q,
                "s1_k": s1_k,
                "s1_v": s1_v,
                "s1_nkv": s1_nkv,
                "s2_out": s2_out,
            }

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
                warmup_nkv,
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
        slot_q = rt.index(0)
        slot_k = rt.index(1)
        slot_v = rt.index(2)
        slot_out = rt.index(3)
        slot_nkv = rt.index(6)
        return {
            "mode": "single",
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
        dev_idx = _resolve_device_index(q.device)
        key = (
            dev_idx,
            b,
            h_q,
            h_kv,
            n_q,
            d,
            q.dtype,
            k.dtype,
            v.dtype,
            out_buf.dtype,
            q.stride(),
            k.stride(),
            v.stride(),
            out_buf.stride(),
            bool(causal),
        )
        entry = self.cache.get_or_build(key, lambda: self._build_entry(q, k, v, bool(causal)))
        stream_ptr = current_cuda_stream_ptr(dev_idx)
        if entry["mode"] == "split_seq":
            entry["seq"].launch_all_with_updates(
                (
                    (0, entry["s1_q"], q.data_ptr()),
                    (0, entry["s1_k"], k.data_ptr()),
                    (0, entry["s1_v"], v.data_ptr()),
                    (0, entry["s1_nkv"], n_kv),
                    (1, entry["s2_out"], out_buf.data_ptr()),
                ),
                stream_ptr,
            )
        else:
            entry["cpp_kernel"].launch_with_ptrs(
                entry["slots"],
                (q.data_ptr(), k.data_ptr(), v.data_ptr(), out_buf.data_ptr(), n_kv),
                stream_ptr,
            )
        return out_buf


def prepare_dynamic_gqa_decode_cpp(*, config=None, max_entries: int = 64):
    """Create a shape-keyed C++ CUBIN v2 dispatcher for dynamic-seq_len GQA decode."""
    ensure_extension()
    return DynamicGQADecodeCppDispatcher(config=config, max_entries=max_entries)


def _arg_spec_flags(full_args, rt_indices=None):
    """Build exact Triton specialization signature (dtype, eq1, div16, align16, int32/64) for safety."""
    indices = range(len(full_args)) if rt_indices is None else rt_indices
    flags = []
    for i in indices:
        a = full_args[i]
        if isinstance(a, torch.Tensor):
            flags.append((a.dtype, (a.data_ptr() & 15) == 0))
        elif type(a) is int:
            div_cls = 2 if a == 1 else (1 if (a & 15) == 0 else 0)
            if -2147483648 <= a <= 2147483647:
                flags.append(div_cls)
            elif 0 <= a <= 4294967295:
                flags.append((div_cls, 1))
            else:
                flags.append((div_cls, 2))
    return tuple(flags)


def _pack_runtime_u64(val, kind):
    if kind == 0:
        return val.data_ptr()
    if kind == 1:
        return int(val)
    if kind == 2:
        return f32_to_u64(val)
    return f64_to_u64(val)


def fast_launch_cubin(
    op_key,
    jit_fn,
    grid,
    full_args,
    *,
    num_warps=4,
    num_stages=2,
    maxnreg=None,
    label="fast-cubin",
):
    """Transparently dispatch a Triton kernel via cached C++ CUBIN v3 ``fast_dispatch``.

    Returns True if dispatched via C++ CUBIN, or False if bypassed (e.g., when
    ``TRITON_LAB_CAPTURE_DIR`` is set for PTX/SASS auditing, or when the C++
    launcher is unavailable on non-Linux/non-CUDA hosts).

    Safety guarantees:
    - Never runs when ``TRITON_LAB_CAPTURE_DIR`` is set (preserves IR/SASS capture).
    - Automatically verifies arity, tensor dtypes, ``equal_to_1``, ``divisible_by_16``,
      16-byte pointer alignment, and 32-bit PTX int ranges inside C++ on every cache hit.
    - Uses ``jit_fn.warmup`` directly (zero redundant Triton ``loadBinary`` calls).
    - Switches to the target device's primary CUDA context when needed (multi-GPU safe)
      and launches on the current CUDA stream (100% CUDA Graph safe).
    """
    global _FAST_CUBIN_HITS, _FAST_CUBIN_MISSES
    env = _OS_ENVIRON
    if "TRITON_LAB_CAPTURE_DIR" in env:
        return False
    if "TRITON_LAB_DISABLE_CPP_FAST_DISPATCH" in env and env["TRITON_LAB_DISABLE_CPP_FAST_DISPATCH"] == "1":
        return False
    if _EXT_CACHE is None:
        if _EXT_ERROR is not None or not is_available():
            return False

    n_g = len(grid)
    gx = grid[0]
    gy = grid[1] if n_g > 1 else 1
    gz = grid[2] if n_g > 2 else 1

    a0 = full_args[0]
    if type(a0) is torch.Tensor or isinstance(a0, torch.Tensor):
        dev_idx = _resolve_device_index(a0.device)
    else:
        dev_idx = 0
        for a in full_args:
            if isinstance(a, torch.Tensor) and a.is_cuda:
                dev_idx = _resolve_device_index(a.device)
                break

    base_key = (op_key, dev_idx, num_warps, num_stages, maxnreg)
    entry = _FAST_CUBIN_CACHE.get(base_key)
    stream_ptr = (
        _RAW_STREAM_FN(dev_idx)
        if _RAW_STREAM_FN is not None
        else torch.cuda.current_stream(device=dev_idx).cuda_stream
    )

    if entry is not None:
        if entry["cpp_kernel"].fast_dispatch(gx, gy, gz, full_args, stream_ptr):
            _FAST_CUBIN_HITS += 1
            return True
        spec_key = (base_key, len(full_args), _arg_spec_flags(full_args))
        spec_entry = _FAST_CUBIN_CACHE.get(spec_key)
        if spec_entry is not None:
            if spec_entry["cpp_kernel"].fast_dispatch(gx, gy, gz, full_args, stream_ptr):
                _FAST_CUBIN_HITS += 1
                return True
        base_key = spec_key

    if _IS_CAPTURING_FN is not None and _IS_CAPTURING_FN():
        return False

    _FAST_CUBIN_MISSES += 1
    grid_3 = (int(gx), int(gy), int(gz))
    warmup_kwargs = dict(grid=grid_3, num_warps=num_warps, num_stages=num_stages)
    if maxnreg is not None:
        warmup_kwargs["maxnreg"] = int(maxnreg)
    compiled = jit_fn.warmup(*full_args, **warmup_kwargs)
    spec = build_arg_spec(jit_fn, compiled, full_args, None)
    if not spec["cubin"]:
        return False
    ext = ensure_extension()
    cpp_kernel = ext.CubinKernel(
        spec["cubin"],
        spec["func_name"],
        grid_3[0],
        grid_3[1],
        grid_3[2],
        int(spec["num_warps"]) * 32,
        int(spec["shared"]),
        spec["arg_slots_bytes"],
        -1,
        dev_idx,
    )
    if spec["scratch_tensors"] and hasattr(cpp_kernel, "set_keepalive"):
        cpp_kernel.set_keepalive(tuple(spec["scratch_tensors"]))
    rt_indices = spec["runtime_indices"]
    ptx_params = spec["ptx_params"]
    fast_arg_idx = []
    fast_arg_kind = []
    fast_arg_dtypes = []
    for pos, arg_idx in enumerate(rt_indices):
        a = full_args[arg_idx]
        ptx_ty = ptx_params[pos] if pos < len(ptx_params) else None
        fast_arg_idx.append(arg_idx)
        if isinstance(a, torch.Tensor):
            kind = 0x80 if (a.data_ptr() & 15) == 0 else 0
            fast_arg_kind.append(kind)
            fast_arg_dtypes.append(a.dtype)
        elif ptx_ty == "f32" or (ptx_ty is None and isinstance(a, float)):
            fast_arg_kind.append(2)
            fast_arg_dtypes.append(None)
        elif ptx_ty == "f64":
            fast_arg_kind.append(3)
            fast_arg_dtypes.append(None)
        else:
            kind = 0x41 if (type(a) is int and (a & 15) == 0) else 1
            if ptx_ty in {"s32", "i32"}:
                kind |= 0x20
            elif ptx_ty in {"u32", "b32"}:
                kind |= 0x10
            fast_arg_kind.append(kind)
            fast_arg_dtypes.append(None)

    rt_set = set(rt_indices)
    eq1_indices = tuple(
        i for i, a in enumerate(full_args) if i not in rt_set and type(a) is int and a == 1
    )
    cpp_kernel.set_fast_meta(
        fast_arg_idx, fast_arg_kind, eq1_indices, len(full_args), fast_arg_dtypes
    )

    entry = {
        "cpp_kernel": cpp_kernel,
        "compiled": compiled,
        "scratch": spec["scratch_tensors"],
    }
    if len(_FAST_CUBIN_CACHE) >= _FAST_CUBIN_MAX_ENTRIES:
        oldest = next(iter(_FAST_CUBIN_CACHE))
        _RETIRED_CUBINS.append(_FAST_CUBIN_CACHE.pop(oldest))
    _FAST_CUBIN_CACHE[base_key] = entry
    cpp_kernel.launch_fixed(stream_ptr)
    return True
