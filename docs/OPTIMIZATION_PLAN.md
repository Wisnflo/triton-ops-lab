# Triton Ops Lab 深度优化技术规划（Optimization Plan）

> **定位**：本项目从“单算子教学/基准实验（基线提交 `54f29c2`）”升级为“跨架构高性能算子研发与系统集成平台”的权威技术设计基准。  
> **维护方式**：主控对话（Orchestrator）负责跨阶段审视与修订；各独立开发对话（Dev Session）按本规划与 [`ROADMAP.md`](ROADMAP.md) 执行代码迭代与真机验证。

---

## 1. 硬件、依赖与契约边界（已锁定）

### 1.1 真机硬件策略
- **主力算力**：NVIDIA **L4 (`sm_89`, Ada)** 与 **A100 (`sm_80`, Ampere)**（Colab 配额充裕，作为所有 Phase 的强制验收卡）。
- **前瞻预留**：Hopper（H100 / H20 `sm_90a`）因 Colab 排队过长不作为阻塞性验收依赖；在内核抽象与 `policy` 结构中预留 `sm_90a` 扩展位（`TensorDescriptor`、`warp_specialize=True`），有卡时直接启用。
- **本地 Mac（arm64）职责**：代码编写、静态检查（`ruff`）、CPU 数学参考与单元测试（`pytest`）、实验数据分析与归档审计；严禁以 MPS 替代 CUDA 性能结论。

### 1.2 双环境依赖策略（严守可比性 + 吃满前沿红利）
- **基线锁定环境（Phase 1–3）**：严格沿用根目录 `uv.lock` 锁定的 **PyTorch 2.8.0 + Triton 3.4.0（CUDA 12.8）**，确保与历史基线 `54f29c2` 的同卡、同协议、同依赖绝对可比。
- **前沿升级环境（Phase 4–5）**：在独立分支/独立配置下升级至 **Triton 3.7–3.9+ & 配套 PyTorch**，解锁前端 JIT 提速、Batched MMAv2 40× 加速、`tl.fdiv(..., approx=True)` 等新原语（[Triton Releases](https://github.com/triton-lang/triton/releases)），并单独记录环境元数据，不与 `3.4.0` 结论混算。

### 1.3 接口与能力边界
- **向后兼容 + 渐进扩张**：保留现有公有接口与 `validation.py` 严格精度门禁不放宽；允许新增并行优化路径（`v2`/融合模块）、放宽内部布局限制（Strided Attention、NHWC 内部激活、`torch.library.triton_op`），并允许在 Phase 4 扩展 **Backward（反向传播）、GQA / MLA、C++ Launcher**。
- **四大最终验收维度**：
  1. **极致加速**：消除所有退化点，在融合模块与小/中形状上达到 **2×+** 加速。
  2. **严谨审计**：全套通过 `compute-sanitizer`（memcheck/racecheck/initcheck/synccheck）、NCU/PTX/SASS 归因与独立双会话复验。
  3. **生态打通**：沉淀进 `../operator_toolkit`（`opkit`）统一评测/门禁底座，并挑选核心算子接入 **vLLM / SGLang** 验证真实模型 TTFT/TPOT 收益。
  4. **对外资产**：沉淀为可公开发布的高质量开源仓库、跨芯片 Roofline 深度技术报告及社区 PR。

---

## 2. 源码级退化点与低收益根因诊断（基线 `54f29c2`）

| 模块 / 算子 | 源码文件 | 现状（L4 FP16） | 精确根因定位 |
| :--- | :--- | :--- | :--- |
| **`TinyTransformer`** | `src/triton_ops_lab/models/__init__.py` | `0.908×` vs `compile_mm_compat`（CUDA Graph） | 1. 每次前向执行 **4 次 `.transpose(1,2).contiguous()`** 显存拷贝（Q/K/V 3 次 + Attn 输出 1 次），根源在于 `ops.py` 强制连续输入；<br>2. 2 次独立 `F.layer_norm` + 2 次独立残差加，将 `[1,127,64]` 拆碎为 **13+ 个微核**；<br>3. 子算子反复走 `ops.py` 全量校验与 `importlib.import_module`。 |
| **`Attention`** | `src/triton_ops_lab/kernels/attention.py` | `0.858×`（Event） / `1.640×`（Graph）vs SDPA Flash | 1. 无 `prepare_attention` 快路径，单次调用重复执行 `require_cuda()` / `_validate` / `importlib` / `capture()`，**25–40µs Python 开销淹没 ~10µs 内核**；<br>2. 内循环使用 `tl.exp`（`__nv_expf`）而非预吸收 `LOG2E` 的 `tl.math.exp2`，且每块重复乘 `SCALE`；<br>3. `acc = acc * alpha + tl.dot(...)` 未用原地累加 `tl.dot(..., acc)`；<br>4. Causal 每块都做 `tl.where` 未拆分无掩码全块与对角块；<br>5. `[1,2,65,32]` 仅发射 **6 CTA**（L4 58 SM 利用率 10.3%，A100 108 SM 仅 5.6%），无 Split-KV。 |
| **`GEMM + Bias + GELU`** | `src/triton_ops_lab/kernels/matmul.py` | `2.02×`（`[129,193,257]` prepared vs eager）；窄/小矩阵偏低 | 1. GELU 存在冗余代数 `0.5*acc*(1+(2/(1+tl.exp(-2*z))-1))` 且未用硬件 `MUFU.TANH`；<br>2. `acc += tl.dot(a, b)` 非原地累加；<br>3. K 循环每步重算全 2D 地址而非指针自增，缺 `tl.multiple_of`/`max_contiguous`/`assume`，且 `M,N,K` 标为 `tl.constexpr` 导致编译缓存膨胀；<br>4. `[16,512,256]` / `[129,193,257]` 仅 8–20 CTA，缺少 Split-K / Stream-K。 |
| **`Conv2D` & `TinyCNN`** | `src/triton_ops_lab/kernels/conv2d.py` | NCHW 存在访存与 ALU 瓶颈；ReLU 未融合 | 1. K 循环内执行非 2 次幂整数除法 `r // (KH*KW)`、`% (KH*KW) // KW`、`% KW`；<br>2. NCHW 按 `channel * H * W` 跨步 gather 破坏 `LDG.128` 合并访存（实证研究在 A100 上扇区字节利用率仅 12.55%）；<br>3. 无 `1×1` 特化 GEMM 路径，`acc += tl.dot` 非原地，`TinyCNN` 外挂 `torch.relu`。 |
| **`Softmax`** | `src/triton_ops_lab/kernels/softmax.py` | 小 `N` 下 warp 利用率低 | 使用 `tl.exp` 非 `exp2`，且 1 CTA 仅处理 1 行。 |

---

## 3. 四维协同加速技术库

### 3.1 维度 A：主机发射零开销（Host Dispatch Elimination）
- **现象**：热缓存下 `kernel[grid](...)` 仍走 Python 参数绑定、特化与通用 launcher，短核主机开销可达 25–220µs（[Triton RFC #10140](https://github.com/triton-lang/triton/issues/10140)；[Triton Issue #2637](https://github.com/triton-lang/triton/issues/2637)）。
- **三层落地路径**：
  1. **Phase 1（纯 Python 零构建成本）**：参考 `prepare_matmul` 与 FlagGems `LibEntry`（[FlagGems README](https://gitee.com/magicor/FlagGems/blob/master/README.md)），用 `kernel.warmup(...)` + 直接调用 `CompiledKernel` 绕过 `JITFunction.run`，剥离热路径 `_validate`/`importlib`/`capture()`；用 `tl.static_assert` 消除设备端运行时断言（[Triton `static_assert` Docs](https://triton-lang.org/main/python-api/generated/triton.language.static_assert.html)）。
  2. **Phase 3（PyTorch 编译态融合）**：采用 `torch.library.triton_op` + `wrap_triton` 注册算子，无图中断接入 `torch.compile(fullgraph=True)` 与 Inductor `StaticCudaLauncher`（[PyTorch Triton Recipe](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html)；[PyTorch Issue #149440](https://github.com/pytorch/pytorch/issues/149440)）。
  3. **Phase 4（C++ 原生发射器）**：参考 `libtriton_jit`（小算子 2.5–4×，[PerfXLab Talk](https://perfxlab.com/news/2?lang=en)）与 `Trident`（端到端 1.33–1.73×，[arXiv:2609.37241v1](https://arxiv.org/html/2609.37241v1)），编写轻量 C++/pybind11 `cuLaunchKernel` / CUBIN launcher 彻底消除 Python 解释器抖动。

### 3.2 维度 B：高精度快速数学逼近（严格对齐 `validation.py`）
NVIDIA GPU 上 SFU 吞吐固定为 **16 ops/clk/SM**，仅为 FP16 Tensor Core 的 1/64（L4）至 1/128（A100）（[CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)；[Tri Dao FA3 Slides](https://semianalysis.com/wp-content/uploads/2025/03/Optimizing-Attention-for-Modern-Hardware-Tri-Dao.pdf)）。

| 运算 | 推荐公式与原语 | 硬件指令与收益 | 误差上界 | `validation.py` 门禁 |
| :--- | :--- | :--- | :--- | :--- |
| **Attention / Softmax `exp`** | 主机预乘 `qk_scale = (1/sqrt(D)) * 1.44269504`；内循环 `tl.math.exp2(qk - m)` 或内联 PTX `ex2.approx.ftz.f32`（[Triton `06-fused-attention.py`](https://github.com/triton-lang/triton/blob/main/python/tutorials/06-fused-attention.py)；[Lei Mao](https://leimao.github.io/blog/CUDA-Approximate-Sigmoid/)） | 单条 `MUFU.EX2` + `FFMA` | **2 ULP** FP32（[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)） | FP16 (`8e-3`) / BF16 (`4e-2`) / FP32 (`2e-5`) 全过 |
| **GELU（FP16/BF16）** | Horner FMA `u = x * (0.7978845608 + 0.0356774081 * x * x)` + `tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [u], dtype=tl.float32, is_pure=True, pack=1)`（[NeMo `situ_triton`](https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/kimi_k3/situ_triton)） | 单条 `MUFU.TANH`（`sm_75+` 原生），比 `ex2+rcp` 快 **1.77–1.84×**（[Juffa](https://forums.developer.nvidia.com/t/hardware-accelerated-tanh-on-turing/173291)；[Lei Mao](https://leimao.github.io/blog/CUDA-Approximate-Sigmoid/)） | 对 `erf` 约 `5e-4` + PTX 契约 $2^{-11}$（实测 $1.11\times 10^{-5}$） | FP16 (`2e-2`) / BF16 (`8e-2`) 稳过；FP32 保持 `tl.erf` |
| **QuickGELU** | $x / (1 + 2^{-2.455467x})$ | 1–2 SFU | 约 `2e-2`（[Ultralytics](https://www.ultralytics.com/glossary/gelu-gaussian-error-linear-unit)） | **禁用**（踩 FP16 `2e-2` 红线） |
| **LayerNorm `rsqrt`** | `libdevice.rsqrt` / `rsqrt.approx.ftz.f32`（[Liger `rms_norm.py`](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/rms_norm.py)） | 单条 `MUFU.RSQ` | **$2^{-22.9} \approx 1.28\times 10^{-7}$** | 全过，无需牛顿迭代 |
| **Attention 末段 `1/l`** | 延迟到循环外做 `rcp.approx.ftz.f32`（或 Triton 3.9 `tl.fdiv(..., approx=True)`） | 单条 `MUFU.RCP` | **1 ULP** FP32 | 全过 |
| **长序列 SFU 减负** | FlashAttention-4 条件重缩放（`m_new - m <= 8.0` 跳过 `O * alpha`）+ Cody-Waite 3 次 Horner FMA `exp2` 分流（[FA4, arXiv:2603.05451v1](https://arxiv.org/html/2603.05451v1)） | 削减 `O * alpha` 矢量乘并分流 SFU 压力 | 3 次多项式 FP32 相对误差 **$8.77\times 10^{-5}$** | FP16 / BF16 稳过 |

**强制防坑规则**：
1. 所有传入 Triton 内核的 Python `float` 标量（`eps`, `scale`）必须显式 `tl.cast(..., tl.float32)`，防止 `torch.compile` 隐式提升为 FP64 导致寄存器翻倍和 12.5× 性能暴跌（[Liger-Kernel #1330](https://github.com/linkedin/Liger-Kernel/issues/1330)）。
2. 在线 Softmax 必须防护全 `-inf` 掩码行：`ref_m = tl.where(m_new == float("-inf"), 0.0, m_new)`，避免 `-inf - (-inf) = NaN`（[Liger-Kernel #1660](https://github.com/linkedin/Liger-Kernel/issues/1660)）。

### 3.3 维度 C：并行度、访存与整块融合
- **Split-KV FlashDecoding**：小 batch / 短中序列（`B * H * cdiv(N, BM) < num_sms`）按 KV 维切分 2 阶段归约，吃满 58/108 SM（[vLLM Triton Deep Dive](https://vllm.ai/blog/2026-03-04-vllm-triton-backend-deep-dive)）。
- **Split-K / Stream-K GEMM**：窄/小矩阵按 K 维切分消除 Wave Quantization（[PyTorch `mm.py`](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/kernel/mm.py)；[`ROCm/tritonBLAS`](https://github.com/ROCm/tritonBLAS)）。
- **Strided Attention + `Residual+LayerNorm` + `Matmul+Residual`**：消除 `TinyTransformer` 的 4 次 `.contiguous()` 拷贝与 4 次未融合访存往返；I/O 保持原生 FP16/BF16、仅统计量用 FP32（[arXiv:2607.04454v3](https://arxiv.org/html/2607.04454v3)；[`bassrehab/triton-kernels`](https://github.com/bassrehab/triton-kernels)）。
- **Conv2D 访存修复**：消除 K 循环 `//` 与 `%`，增加 `1×1` Strided GEMM 快路径，内部采用 NHWC / 16B 对齐隐式 GEMM 恢复 `LDG.128` 与 `cp.async`，并在 Epilogue 融合 `Bias+ReLU`（[arXiv:2607.04454v3](https://arxiv.org/html/2607.04454v3)）。
- **编译器提示**：指针自增 K 循环 + `tl.assume` + `tl.max_contiguous(tl.multiple_of(...))` + `eviction_policy="evict_first"/"evict_last"`（[Triton `assume` Docs](https://triton-lang.org/main/python-api/generated/triton.language.assume.html)）。

### 3.4 维度 D：L4 (`sm_89`) vs A100 (`sm_80`) 微架构调参铁律

| 硬件指标 | NVIDIA L4 (`sm_89`) | NVIDIA A100 (`sm_80`) | 对 Triton 调度的硬约束 |
| :--- | :--- | :--- | :--- |
| **SM / Max Warps per SM** | **58 SM / 48 warps** | **108 SM / 64 warps** | L4 优先 `num_warps=4`；A100 支持 `4` 或 `8` |
| **L2 Cache / 有效显存带宽** | **48 MB** / ~240 GB/s（300 GB/s 扣 ~20% GDDR6 ECC 税） | **40 MB** / 1,555–2,039 GB/s HBM2e | L4 有效 FP16 Ridge 高达 **~504 FLOP/B**（A100 仅 153–201），L4 上**融合 + L2 Swizzle (`GROUP_SIZE_M=4~8`)** 收益极大 |
| **Max SMEM per SM / Block** | **100 KB / 99 KB** | **164 KB / 163 KB** | L4 强制剪枝 `num_stages <= 3`，严防超 99 KB 退化为 1 CTA/SM |
| **异步拷贝与 MMA** | `cp.async` + `mma.sync` | `cp.async` + `mma.sync` | 必须靠 `LDG.128` 对齐触发 `cp.async`，并监控 `ptxas -v` / `maxnreg` 防寄存器溢出 |

---

## 4. 物理 Roofline 边界声明

- **2×+ 目标可达成区**：`Attention (Event)`、`TinyTransformer`、`Conv2D`/`TinyCNN`、以及带 Bias+GELU/Residual Epilogue 的小/窄 GEMM（`[129,193,257]`、`[16,512,256]`、`[511,33,129]`）。
- **物理天花板区**：大尺寸纯计算受限方阵（`1024³`、`16384²`）或 `M=1` GEMV 上，cuBLAS/cuBLASLt 已逼近硬件屋顶线（如 `16384²` L2 命中率 80.5%，调优 Triton 约达 cuBLAS 的 81.9%，[arXiv:2607.04454v3](https://arxiv.org/html/2607.04454v3)）。此类形状不追求“单算子打败 cuBLAS 2×”，而是通过 **Epilogue 融合** 获取真实系统加速。
