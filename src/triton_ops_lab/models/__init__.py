"""Small complete forward modules with identical weights across backends."""

import importlib

import torch
import torch.nn.functional as F

from ..contracts import BoundTensorGuard
from ..ops import attention, conv2d, layernorm, matmul, require_cuda


class TinyTransformer(torch.nn.Module):
    def __init__(self, width=64, heads=2):
        super().__init__()
        if width % heads or width // heads not in {32, 64, 128}:
            raise ValueError("head dimension must be 32/64/128")
        self.width, self.heads = width, heads
        for name, shape in {
            "qkv": (width, 3 * width),
            "proj": (width, width),
            "up": (width, 2 * width),
            "down": (2 * width, width),
        }.items():
            self.register_buffer(name, torch.randn(shape) / width**0.5)
        self.register_buffer("bias", torch.randn(2 * width) * 0.01)

    def make_plan(self, shape, dtype, policy):
        b, n, d = shape
        if d != self.width:
            raise ValueError("Input width does not match model")
        specifications = {
            "qkv": dict(op="matmul", shape=[b * n, 3 * d, d]),
            "attention": dict(
                op="attention", shape=[b, self.heads, n, d // self.heads], causal=True
            ),
            "proj": dict(op="matmul", shape=[b * n, d, d]),
            "up": dict(op="matmul", shape=[b * n, 2 * d, d], bias=True, activation="gelu"),
            "down": dict(op="matmul", shape=[b * n, d, 2 * d]),
        }
        return dict(
            input_shape=list(shape),
            dtype=dtype,
            layers={
                name: dict(
                    case={**case, "dtype": dtype}, config=policy.choose({**case, "dtype": dtype})
                )
                for name, case in specifications.items()
            },
        )

    @torch.no_grad()
    def forward(self, x, backend="torch", plan=None):
        if plan is not None and (
            backend != "triton"
            or list(x.shape) != plan["input_shape"]
            or str(x.dtype).removeprefix("torch.") != plan["dtype"]
        ):
            raise ValueError("A Triton policy plan requires its original input shape and dtype")

        def tile(name):
            return None if plan is None else plan["layers"][name]["config"]

        b, n, d = x.shape
        hd = d // self.heads
        x_2d = x.reshape(-1, d)

        if backend == "triton":
            z = layernorm(x_2d, backend="triton")
            qkv = matmul(
                z, self.qkv, backend="triton", variant="fused", config=tile("qkv")
            ).view(b, n, 3, self.heads, hd)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            attn_bnhd = torch.empty((b, n, self.heads, hd), device=x.device, dtype=x.dtype)
            attention(
                q,
                k,
                v,
                causal=True,
                backend="triton",
                config=tile("attention"),
                out=attn_bnhd.transpose(1, 2),
            )
            x1 = matmul(
                attn_bnhd.view(-1, d),
                self.proj,
                residual=x_2d,
                backend="triton",
                variant="fused",
                config=tile("proj"),
            )
            z2 = layernorm(x1, backend="triton")
            up = matmul(
                z2,
                self.up,
                self.bias,
                activation="gelu",
                backend="triton",
                variant="fused",
                config=tile("up"),
            )
            return matmul(
                up,
                self.down,
                residual=x1,
                backend="triton",
                variant="fused",
                config=tile("down"),
            ).view(b, n, d)

        z = F.layer_norm(x, (d,))
        qkv = matmul(z.reshape(-1, d), self.qkv, backend=backend, config=tile("qkv")).reshape(
            b, n, 3, self.heads, hd
        )
        q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
        a = attention(q, k, v, causal=True, backend=backend, config=tile("attention")).transpose(
            1, 2
        )
        x = x + matmul(
            a.reshape(-1, d), self.proj, backend=backend, config=tile("proj")
        ).reshape(b, n, d)
        z = F.layer_norm(x, (d,)).reshape(-1, d)
        z = matmul(
            z,
            self.up,
            self.bias,
            activation="gelu",
            backend=backend,
            variant="fused",
            config=tile("up"),
        )
        return x + matmul(z, self.down, backend=backend, config=tile("down")).reshape(b, n, d)


class TinyCNN(torch.nn.Module):
    def __init__(self, channels=3, hidden=8):
        super().__init__()
        self.register_buffer("w1", torch.randn(hidden, channels, 3, 3) / (channels * 9) ** 0.5)
        self.register_buffer("w2", torch.randn(hidden, hidden, 1, 1) / hidden**0.5)

    def make_plan(self, shape, dtype, policy):
        b, c, h, w = shape
        if c != self.w1.shape[1]:
            raise ValueError("Input channels do not match model")
        hidden = self.w1.shape[0]
        specifications = {
            "conv1": dict(op="conv2d", shape=[b, c, h, w, hidden, 3], stride=1, padding=1),
            "conv2": dict(op="conv2d", shape=[b, hidden, h, w, hidden, 1], stride=2, padding=0),
        }
        return dict(
            input_shape=list(shape),
            dtype=dtype,
            layers={
                name: dict(
                    case={**case, "dtype": dtype}, config=policy.choose({**case, "dtype": dtype})
                )
                for name, case in specifications.items()
            },
        )

    @torch.no_grad()
    def forward(self, x, backend="torch", plan=None):
        if plan is not None and (
            backend != "triton"
            or list(x.shape) != plan["input_shape"]
            or str(x.dtype).removeprefix("torch.") != plan["dtype"]
        ):
            raise ValueError("A Triton policy plan requires its original input shape and dtype")

        def tile(name):
            return None if plan is None else plan["layers"][name]["config"]

        z = conv2d(
            x, self.w1, padding=1, activation="relu", backend=backend, config=tile("conv1")
        )
        z = conv2d(
            z, self.w2, stride=2, activation="relu", backend=backend, config=tile("conv2")
        )
        return z.mean(dim=(-1, -2))


def prepare_tiny_transformer(
    model,
    x,
    plan=None,
    *,
    fused_ln_mm=False,
    prescale_q=False,
    transpose_k_load=False,
    eviction_policy=None,
):
    """Pre-bind TinyTransformer end-to-end with zero-copy strided Attention & fused kernels.

    - Default (``fused_ln_mm=False``): 7 pre-bound CompiledKernel launches (LN1, QKV,
      strided Attention writing BNHD directly, Proj+Residual, LN2, Up+Bias+GELU,
      Down+Residual) supporting all widths (64..1024+).
    - Compressed (``fused_ln_mm=True``, requires ``width <= 256``): 5 pre-bound launches
      fusing ``LN1+QKV`` and ``LN2+Up+Bias+GELU`` in registers, eliminating ``z1``/``z2``
      global memory round-trips.
    Safe for both CUDA Event and CUDA Graph protocols.
    """
    require_cuda()
    if not isinstance(model, TinyTransformer):
        raise TypeError("prepare_tiny_transformer requires a TinyTransformer instance")
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 3
        or not x.is_contiguous()
        or x.device.type != "cuda"
        or x.dtype not in {torch.float16, torch.bfloat16}
        or x.requires_grad
    ):
        raise ValueError("prepare_tiny_transformer requires a contiguous CUDA FP16/BF16 3D tensor")
    b, n, d = x.shape
    if d != model.width:
        raise ValueError("Input width does not match TinyTransformer")
    if fused_ln_mm and d > 256:
        raise ValueError("fused_ln_mm=True requires model.width <= 256")
    if plan is not None and (
        list(x.shape) != plan["input_shape"]
        or str(x.dtype).removeprefix("torch.") != plan["dtype"]
    ):
        raise ValueError("A Triton policy plan requires its original input shape and dtype")

    def tile(name):
        return None if plan is None else plan["layers"][name]["config"]

    k_ln = importlib.import_module("..kernels.layernorm", __package__)
    k_mm = importlib.import_module("..kernels.matmul", __package__)
    k_attn = importlib.import_module("..kernels.attention", __package__)

    guard = BoundTensorGuard((x, model.qkv, model.proj, model.up, model.down, model.bias))
    device = x.device
    dtype = x.dtype
    bn = b * n
    hd = d // model.heads
    x_2d = x.view(bn, d)

    # Pre-allocate all intermediate scratch buffers once (CUDA Graph safe, zero hot-path alloc).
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

    launch_attn = k_attn.bind_attention_fixed_out(
        q_view,
        k_view,
        v_view,
        attn_out_view,
        causal=True,
        config=tile("attention"),
        prescale_q=prescale_q,
        transpose_k_load=transpose_k_load,
        eviction_policy=eviction_policy,
    )
    launch_proj = k_mm.bind_matmul_fixed_out(
        attn_2d, model.proj, x1, residual=x_2d, config=tile("proj")
    )
    launch_down = k_mm.prepare_matmul(up_out, model.down, residual=x1, config=tile("down"))
    out_shape = (b, n, d)

    if fused_ln_mm:
        launch_ln1_qkv = k_ln.bind_layernorm_matmul_fixed_out(x_2d, model.qkv, qkv)
        launch_ln2_up = k_ln.bind_layernorm_matmul_fixed_out(
            x1, model.up, up_out, bias=model.bias, activation="gelu"
        )

        def invoke_5k():
            guard.check()
            launch_ln1_qkv()
            launch_attn()
            launch_proj()
            launch_ln2_up()
            return launch_down().view(out_shape)

        invoke_5k.kernel_plan = plan
        invoke_5k.kernel_count = (
            2
            + getattr(launch_attn, "kernel_count", 1)
            + getattr(launch_proj, "kernel_count", 1)
            + (2 if getattr(launch_down, "split_k", 1) > 1 else 1)
        )
        invoke_5k.compiled_kernels = [
            launch_ln1_qkv.compiled,
            launch_attn.compiled,
            launch_proj.compiled,
            launch_ln2_up.compiled,
            launch_down.compiled,
        ]
        return invoke_5k

    z1 = torch.empty((bn, d), device=device, dtype=dtype)
    z2 = torch.empty((bn, d), device=device, dtype=dtype)
    launch_ln1 = k_ln.bind_layernorm_fixed_out(x_2d, z1)
    launch_qkv = k_mm.bind_matmul_fixed_out(z1, model.qkv, qkv, config=tile("qkv"))
    launch_ln2 = k_ln.bind_layernorm_fixed_out(x1, z2)
    launch_up = k_mm.bind_matmul_fixed_out(
        z2, model.up, up_out, bias=model.bias, activation="gelu", config=tile("up")
    )

    def invoke():
        guard.check()
        launch_ln1()
        launch_qkv()
        launch_attn()
        launch_proj()
        launch_ln2()
        launch_up()
        return launch_down().view(out_shape)

    invoke.kernel_plan = plan
    invoke.kernel_count = (
        2
        + getattr(launch_qkv, "kernel_count", 1)
        + getattr(launch_attn, "kernel_count", 1)
        + getattr(launch_proj, "kernel_count", 1)
        + getattr(launch_up, "kernel_count", 1)
        + (2 if getattr(launch_down, "split_k", 1) > 1 else 1)
    )
    invoke.compiled_kernels = [
        launch_ln1.compiled,
        launch_qkv.compiled,
        launch_attn.compiled,
        launch_proj.compiled,
        launch_ln2.compiled,
        launch_up.compiled,
        launch_down.compiled,
    ]
    return invoke


def prepare_tiny_cnn(model, x, plan=None):
    """Pre-bind TinyCNN end-to-end with fused Conv2D+ReLU CompiledKernel launches."""
    require_cuda()
    if not isinstance(model, TinyCNN):
        raise TypeError("prepare_tiny_cnn requires a TinyCNN instance")
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 4
        or not x.is_contiguous()
        or x.device.type != "cuda"
        or x.dtype not in {torch.float16, torch.bfloat16}
        or x.requires_grad
    ):
        raise ValueError("prepare_tiny_cnn requires a contiguous CUDA FP16/BF16 4D tensor")
    b, c, h, w = x.shape
    if c != model.w1.shape[1]:
        raise ValueError("Input channels do not match TinyCNN")
    if plan is not None and (
        list(x.shape) != plan["input_shape"]
        or str(x.dtype).removeprefix("torch.") != plan["dtype"]
    ):
        raise ValueError("A Triton policy plan requires its original input shape and dtype")

    def tile(name):
        return None if plan is None else plan["layers"][name]["config"]

    k_conv = importlib.import_module("..kernels.conv2d", __package__)
    guard = BoundTensorGuard((x, model.w1, model.w2))
    device = x.device
    dtype = x.dtype
    hidden = model.w1.shape[0]
    oh2 = (h - 1) // 2 + 1
    ow2 = (w - 1) // 2 + 1

    z1 = torch.empty((b, hidden, h, w), device=device, dtype=dtype)
    z2 = torch.empty((b, hidden, oh2, ow2), device=device, dtype=dtype)
    launch_conv1 = k_conv.bind_conv2d_fixed_out(
        x, model.w1, z1, stride=1, padding=1, config=tile("conv1"), activation="relu"
    )
    launch_conv2 = k_conv.bind_conv2d_fixed_out(
        z1, model.w2, z2, stride=2, padding=0, config=tile("conv2"), activation="relu"
    )

    def invoke():
        guard.check()
        launch_conv1()
        launch_conv2()
        return z2.mean(dim=(-1, -2))

    invoke.kernel_plan = plan
    invoke.kernel_count = 2
    invoke.compiled_kernels = [launch_conv1.compiled, launch_conv2.compiled]
    return invoke
