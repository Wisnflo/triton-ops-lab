# Triton Ops Lab 多轮迭代工程路线图（Roadmap）

> **执行原则**：**1 个 Phase = 1 个独立开发对话（Dev Session）**。每完成一个 Phase，开发对话将实测数据与变更回写至 [`HANDOFF.md`](HANDOFF.md)，随后回到**主控对话（Orchestrator）**进行验收审计与下一阶段拍板，避免长上下文漂移。

---

## 总览表

| 阶段 | 对应开发对话 | 依赖环境 | 核心目标 | 关键量化验收门禁（L4 / A100 FP16） |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Dev Session 1 | `Triton 3.4.0`（锁定） | 主机零开销 + 硬件快数学 + 原地累加 | `Attention (Event)` `0.858× → ≥1.8×`；`GEMM+Bias+GELU` `>2.3×`；全部单测与 Sanitizer 0 新增告警 |
| **Phase 2** | Dev Session 2 | `Triton 3.4.0`（锁定） | Split-KV / Split-K 拉满 SM + Conv2D/`TinyCNN` 访存与融合重构 | 小/窄 GEMM 与 Attention 吃满 58/108 SM；`Conv2D` 消除整除与 `LDG.128` 退化；`TinyCNN` `>2.0×` |
| **Phase 3** | Dev Session 3 | `Triton 3.4.0`（锁定） | 终结 `TinyTransformer 0.908×` + `triton_op` + 分架构 `policy-v2` 框架 | 已封版：`TinyTransformer` Event `3.34×` / Graph `1.35×–1.44×`；四件套 Sanitizer `187/187` 项目核 0 告警 |
| **Phase 3.5** | Dev Session 3.5 | `Triton 3.4.0`（锁定） | 3.4.0 深度性能冲刺：攻克 `attn-long 0.72×`、实测冻结 `policy-v2-sm_86`、`TinyTransformer` 压核与真实 LLM 尺度评测 | `attn-long (Graph)` `0.72× → ≥1.05×`；`gemm-square (Graph)` `0.925× → ≥1.0×`；真实 LLM 尺度与压核对比落地 |
| **Phase 4** | Dev Session 4 | `Triton 3.7–3.9`（新分支环境） | 新版 Triton 红利 + C++ Launcher + Backward / GQA / MLA 扩展 | C++ Launcher 压低小算子 Event 开销；GEMM/Attn Backward 精度达标；GQA/MLA 跑通 |
| **Phase 5** | Dev Session 5 | 双环境对齐 | 真实模型 / vLLM-SGLang 端到端集成 + 对外开源/Roofline 报告与社区 PR 交付（保持与 `opkit` 解耦） | 本地交付验收通过：`integrations/` + `phase5_e2e_bench.py` + `README.md` + `ROOFLINE_REPORT.md` + `OSS_PR_PROPOSAL.md` |
| **Phase 6** | Dev Session 6 | 双环境对齐（L4 `sm_89` 重点解锁 FP8） | 全线对标 2026 前沿终极冲刺：Paged/Split-KV/FP8 Attention、Backward 翻正、Persistent+FP8 GEMM、LLM 融合全家桶、C++ 动态 Shape Launcher 与真机 E2E 闭环 | Backward `≥1.05× vs torch`；Paged/Split-KV+FP8 KV Decode 显存再降 ~50% 且提速；FP8 GEMM 大矩阵反超 FP16 cuBLAS；Liger 级融合全家桶 + L4 真机 E2E 报告归档 |

---

## Phase 1：主机零开销、硬件快数学与原地累加（Triton 3.4.0）

**何时新开对话**：立即开启 **Dev Session 1**。

### 改造清单
1. **`src/triton_ops_lab/ops.py` & `kernels/`**：
   - 新增 `prepare_attention`、`prepare_conv2d`、`prepare_softmax`，采用 `kernel.warmup(...)` + `CompiledKernel` 预绑定直发，剥离热路径 `require_cuda()` / `_validate` / `importlib` / `capture()`。
   - 使用 `tl.static_assert` 校验 `constexpr` 约束。
2. **`src/triton_ops_lab/kernels/attention.py`**：
   - 主机预吸收 `qk_scale = (1 / math.sqrt(d)) * 1.4426950408889634`，循环外预缩放 `q`（或融合进 `FFMA`）。
   - `tl.exp` → `tl.math.exp2`（对比内联 PTX `ex2.approx.ftz.f32`）。
   - `acc = acc * alpha[:, None] + tl.dot(...)` → `acc *= alpha[:, None]; acc = tl.dot(p.to(q.dtype), v, acc)`。
   - 增加全 `-inf` 掩码行 NaN 防护：`ref_m = tl.where(m_new == float("-inf"), 0.0, m_new)`。
   - Causal 循环拆分为“无掩码全块循环”+“对角线/尾块掩码循环”。
3. **`src/triton_ops_lab/kernels/matmul.py`**：
   - FP16/BF16 GELU 改为 Horner FMA + `tanh.approx.f32`（`MUFU.TANH`）；FP32 保持精确 `erf` 路径。
   - `acc += tl.dot(a, b)` → `acc = tl.dot(a, b, acc)`。
   - 移除 `M, N, K` 的 `tl.constexpr`，改为 K 循环指针自增（`a_ptrs += BK * stride_ak`）+ `tl.assume` / `tl.multiple_of` / `tl.max_contiguous` + `EVEN_K` 无掩码分支。
4. **`src/triton_ops_lab/kernels/softmax.py`**：
   - 改 `tl.math.exp2(x * 1.4426950408889634)`，并为小 `N` 增加多行打包（`BLOCK_R > 1`）。

### 验收标准（回到主控对话前必须满足）
- 本地 Mac：`uv run --frozen pytest -q` 与 `uv run --frozen ruff check .` 全绿；新增 CPU/边界单测覆盖全 `-inf` 行与 GELU 精度。
- 远程 L4 / A100：`triton-lab check --device cuda` 全过（严格不放宽 `validation.py` 门禁）；`gpu_tools.py sanitize` 0 新增项目核告警；`eval.json` 对比 `54f29c2`：`Attention (Event)` ≥ `1.8×`，`GEMM+Bias+GELU` > `2.3×`；输出 PTX/SASS 确认 `MUFU.EX2`、`MUFU.TANH` 与 `LDG.128` 生效。

---

## Phase 2：SM 并行度拉满与 Conv2D / `TinyCNN` 访存重构（Triton 3.4.0）

**何时新开对话**：Phase 1 在主控对话通过验收后，开启 **Dev Session 2**。

### 改造清单
1. **Split-KV FlashDecoding（`kernels/attention.py`）**：
   - 当 `B * H * cdiv(N, BM) < num_sms` 时，触发 2 阶段 Split-KV 内核（Stage 1 分片输出部分 `(O_part, lse_part)`，Stage 2 跨分片归约），重点攻克 `[1,2,65,32]` 与 `[1,2,257,64]`。
   - 长序列 `[1,2,2048,128]` 消融验证 FlashAttention-4 条件重缩放（$\tau = 8.0$）收益。
2. **Split-K GEMM（`kernels/matmul.py`）**：
   - 为 `[16,512,256]`、`[129,193,257]`、`[511,33,129]` 等小/窄形状实现 Split-K 变体，拉满 58（L4）/ 108（A100）SM。
3. **Conv2D & `TinyCNN` 重构（`kernels/conv2d.py`, `models/__init__.py`）**：
   - 消除 K 循环内 `// (KH*KW)`、`% (KH*KW) // KW`、`% KW` 整除取模（展开 `3×3` 或预计算偏移）。
   - 新增 `1×1` Conv2D 无 im2col Strided GEMM 快路径（直击 `[1,8,31,29,16,1]`）。
   - 引入 NHWC 内部布局或 16B 对齐隐式 GEMM 修复 `LDG.128` 扇区利用率崩溃；在 Conv2D Epilogue 融合 `Bias + ReLU` 供 `TinyCNN` 调用。

### 验收标准
- L4 / A100 上 NCU 实测验证 Conv2D `LDG.128` 恢复与 sector efficiency 显著提升；`TinyCNN` 较 `torch.compile` 达到 `≥2.0×`；小/窄 GEMM 与短/中 Attention 较 Phase 1 进一步提速且 `validation.py` 全过。

---

## Phase 3：终结 `TinyTransformer 0.908×` 与分架构冻结策略 `policy-v2`（Triton 3.4.0）

**何时新开对话**：Phase 2 在主控对话通过验收后，开启 **Dev Session 3**。

### 改造清单
1. **Strided Attention 零拷贝**：
   - 放开 `ops.py` 与 `attention.py` 的连续性限制，显式传入 `(stride_b, stride_h, stride_n, stride_d)`，彻底移除 `TinyTransformer` 中的 **4 次 `.transpose(1,2).contiguous()`**。
2. **Transformer 块级融合**：
   - 新增融合 `Residual + LayerNorm` Triton 内核（FP16/BF16 I/O + FP32 寄存器统计量 + 显式 `tl.cast(eps, tl.float32)`）。
   - 为 `matmul.py` 增加 `Residual Add` Epilogue 融合，用于 `proj` 和 `down` 投影，将 `TinyTransformer` 从 13+ 个微核压至 4–5 核。
   - 使用 `torch.library.triton_op` + `wrap_triton` 注册核心算子，验证 `torch.compile(fullgraph=True)` 无图中断与 CUDA Graph 兼容。
3. **分架构调参剪枝与 `policy-v2.json`**：
   - 在 `policy.py` 与配置中按架构分池（L4 `sm_89`: `num_stages <= 3, num_warps=4, GROUP_SIZE_M=4~8`；A100 `sm_80`: `num_stages=3..5, num_warps in (4,8)`；预留 `sm_90a`）。
   - 在 L4（两独立会话）与 A100 上跑完 `development → freeze_policy → evaluation → replication → cost → audit_completion.py` 全套闭环。

### 验收标准
- `TinyTransformer (Graph)` 从 `0.908×` 跃升至 **`≥2.0×`**（相对 `compile_mm_compat`）。
- 完整产出 `3.4.0` 同环境与 `54f29c2` 的配对审计报告，所有 `audit_completion.py` 检查通过。

---

## Phase 3.5：Triton 3.4.0 深度性能冲刺（榨干 3.4.0 算法与调优上限）

**何时新开对话**：Phase 3 安全与基础功能封版后、进入 Phase 4 升级编译器前，开启 **Dev Session 3.5**（仍在 `main` / `Triton 3.4.0` 锁定环境，确保“算法/Tile/融合收益”与后续“编译器升级红利”严格剥离）。

### 改造清单
1. **攻克 `attn-long` (`[1,2,2048,128]`) `0.721×` 洼地（`kernels/attention.py`）**：
   - 解锁大 Tile 配置空间（`BM in {64, 128}`、`BN in {32, 64}`、`num_warps in {4, 8}`、`num_stages in {2, 3}`、`maxnreg` 探索），打破 `policy-v1` 的 `32×32` 低算术密度枷锁；
   - A/B 验证循环外预缩放 `q = (q * qk_scale).to(q.dtype)`（严守 `validation.py` 精度红线）、行主序加载 `K` + `tl.trans(k)` 与 `eviction_policy` 收益。
2. **A10 真机实测冻结 `configs/policy-v2-sm_86.json`（`policy_v2.py`、`scripts/freeze_policy.py`）**：
   - 扩展 `policy_v2.py` 候选池（加入 `BK=64`、`num_stages=3`、`GROUP_SIZE_M in {4, 8}`、`eviction_policy` 与长序列大 Tile）；
   - 在 A10 上跑通开发集调优并冻结 `configs/policy-v2-sm_86.json`，重点把 `gemm-square (256³)` Graph 从 `0.925×` 翻正至 `≥1.0×`。
3. **`TinyTransformer` 压核消融（7 核 → 5 核）与真实 LLM 尺度端到端评测（`models/__init__.py`、`configs/llm_shapes.json`）**：
   - 评估在 `[1,127,64]` 上融合 `LN1+QKV` 或 `Proj+Residual+LN2` 的 5 核方案，验证 Graph 能否逼近 `1.8×–2.0× vs compile_mm_compat`；
   - 新增真实 LLM Transformer 块尺度基准（如 `B=1..4, N=512..2048, D=512..1024, H=8..16`），在远离 2µs 启动底噪的真实算力/带宽区量化零拷贝 Strided Attention + 融合算子的端到端提速与显存收益。
4. **测试与 `scripts/phase35_verify.py`**：
   - 严守 `uv.lock`、`validation.py`、`policy.py` 零改动；新增 `tests/test_phase35.py` 与 `scripts/phase35_verify.py`（覆盖 `attn-long` 消融、`policy-v2-sm_86` 对比、`TinyTransformer` 压核、真实 LLM 尺度评测、SASS `spills=0`/`f64_ops=0` 与 `memcheck`）。

### 验收标准
- `attn-long (Graph)` 从 `0.721×` 提升至 **`≥1.05×` vs `sdpa_flash`**；
- `gemm-square (Graph)` 翻正至 **`≥1.0×` vs `torch`**，并产出一个经真机实测冻结的 `configs/policy-v2-sm_86.json`；
- 输出 `TinyTransformer` 压核消融结论与真实 LLM 尺度端到端加速比，`pytest` 全绿且 `memcheck` 0 错误。

---

## Phase 4：前沿 Triton 3.7–3.9 升级、C++ Launcher 与能力边界扩张

**何时新开对话**：Phase 3.5 在主控对话验收封版后，开启 **Dev Session 4**（独立分支/环境）。

### 改造清单
1. **独立环境升级**：新建独立依赖环境升级至 `Triton 3.7–3.9+` 与配套 PyTorch，验证前端 JIT 降耗、`tl.fdiv(..., approx=True)` 与 Batched MMAv2 加速，并与 Phase 3（`3.4.0`）做清晰版本隔离对比。
2. **C++ 原生 Launcher**：引入轻量 C++/pybind11 CUBIN launcher（对标 `libtriton_jit`），实测压缩小算子 CUDA Event 主机开销至 `<5µs`。
3. **算子能力扩张**：
   - 补齐 **GEMM Backward** 与 **FlashAttention Backward**（含 `dQ/dK/dV` 梯度数值检验 `gradcheck` / FP32 Oracle）。
   - 扩展 **GQA（Grouped-Query Attention）** 与 **MLA（Multi-Head Latent Attention）** 前向内核。

### 验收标准
- 反向传播精度与 `torch.autograd` 在 FP16/BF16 下满足预声明门禁；C++ Launcher 在小算子 Event 协议下较 Python `CompiledKernel` 进一步降延迟；GQA/MLA 通过正确性与性能基准。

---

## Phase 5：端到端模型集成与对外硬核资产交付

**何时新开对话**：Phase 4 合入 `main` 后，开启 **Dev Session 5**（已决策：**不与 `../operator_toolkit` 桥接**，保持 `triton` 独立纯 GPU 算子仓与 `opkit` 轻量竞赛工具台各自干净解耦）。

### 改造清单
1. **真实推理引擎 / 模型端到端验证（vLLM / SGLang / HuggingFace）**：将核心融合算子（GQA/MLA、Zero-Copy Strided Attention、Fused LayerNorm+Matmul、C++ CUBIN Sequence）以插件式后端接入标准 Transformer / vLLM-SGLang 推理链路，在单卡 L4/A10 可跑通的真实模型尺度（如 Qwen2.5 / Llama-3 / DeepSeek-MLA 结构）上跑出 Prefill TTFT、Decode TPOT 与峰值显存消融结果。
2. **对外硬核资产沉淀**：重构公开仓库 `README.md` 与 `docs/ROOFLINE_REPORT.md`，基于已归档的 A10 (`sm_86`) + L4 (`sm_89`)、Triton 3.4.0 vs 3.9.0 真实数据沉淀完整演进曲线与微架构分析。
3. **社区开源 PR 准备**：提炼 1 个自包含、高含金量的候选贡献（如 C++ CUBIN Sequence Launcher 或 Zero-Copy Strided GQA/MLA 核），准备面向 FlagGems / vLLM / SGLang 的 PR 草案与独立验证用例。

---

## Phase 6：全线对标前沿的终极冲刺（SOTA Frontier Push）

**何时新开对话**：Phase 5 本地提交完成后，开启 **Dev Session 6**（最后一轮硬核拉满，直击与 FlashInfer / FlashMLA / FlashAttention-3/4 / cuBLASLt / Liger-Kernel 的四大真实代差，严格保持 `uv.lock`、`validation.py` 原有门禁、`policy.py` 零破坏）。

### 四大冲刺赛道
1. **赛道 1 · 生产级 Serving Attention（对标 FlashInfer / FlashMLA）**：
   - 为 GQA 与 DeepSeek-MLA 补齐 **Paged KV Cache (`block_table`)**、**Split-KV Decode**（解决小 Batch/单请求长上下文 Decode 时 L4 58 SM / A10 72 SM 吃不满的瓶颈）以及 **变长 Ragged (`cu_seqlens`) Prefill**；
   - 在 L4 (`sm_89`) 上落地 **FP8 (`float8_e4m3fn`) KV Cache 在线反量化融合解码**，实测显存再减半 + 带宽受限 Decode 提速。
2. **赛道 2 · 攻克 Backward 洼地（把 `0.85×` 翻正至 `≥1.05× vs torch`）**：
   - 解除 `attention_bwd.py` 保守的 `32×32` Tile 锁，探索 `64×32` / `64×64` 大 Tile、单遍重算与 `eviction_policy`（或合并 `dK/dV/dQ` 调度），在保持零 `atomic_add` 与 0 spills 前提下将 `attn-bwd-causal` 从 `0.86×` 推过 **`1.05×+`**；
   - 融合 `matmul_bwd.py` 的 `dGELU + dBias`（消除中间张量往返），将 `gemm-gelu-bwd` 从 `0.86×` 推过 **`1.0×+`**。
3. **赛道 3 · Persistent + FP8 GEMM 与现代 LLM 融合全家桶（对标 cuBLASLt & Liger-Kernel）**：
   - 实现 **Persistent GEMM（SM 级持久化循环 + L2 Swizzle）** 与 **Ada `sm_89` 原生 FP8 (`e4m3fn`) GEMM**（per-tensor / per-row scaling），在大矩阵（`1024³–4096³`）上验证对比 FP16 cuBLAS 的吞吐跨越；
   - 补齐现代 LLM 必备融合四件套：**`Fused RMSNorm`**、**`Fused SwiGLU`**、**`Fused RoPE`**、**`Fused Linear + CrossEntropy`（分块在线 LogSumExp，避免 `[B*N, V]` 巨型 logits 显存爆炸）**，直接接入 `integrations/` 的 `GQALM` 与 `DeepSeekMLALM`。
4. **赛道 4 · C++ CUBIN Launcher v2 + 单卡 L4/A10 终极 E2E 真机闭环**：
   - 升级 `_cpp_cubin_launcher.cpp` / `cpp_launcher.py` 支持 **多参数指针原地刷新（`update_ptrs`）与 Shape-Keyed 动态缓存分发**，让 LLM Decode Step 整层在动态 `seq_len` 下也能零 Python 循环直发；
   - 编写 `scripts/phase6_sota_verify.py` + `build_colab_delivery.py --suite phase6-sota`，在单卡 Colab L4 上一次跑通 Phase 5 + Phase 6 全部真机压测（含 `qwen2.5-0.5b` / `deepseek-mla-lite` 真实 Prefill TTFT、Decode TPOT Event/Graph、FP8 KV/GEMM、Backward 翻正、Liger 四件套显存与速度、SASS `f64_ops=0` 与 `memcheck`），将实测数据回填至 `README.md` 与 `docs/ROOFLINE_REPORT.md` 最终封版。

### 终极验收门禁
- `attn-bwd-causal` 与 `gemm-gelu-bwd` 在 L4 真机上双双反超 `torch`（`≥1.05×` / `≥1.0×`）；
- Paged + Split-KV + FP8 KV Decode 通过精度门禁且较 FP16 连续 KV 进一步降延迟、省显存 ~50%；
- L4 `sm_89` FP8 GEMM 在 `2048³`/`4096³` 上相对 FP16 `torch.matmul` 实现显著吞吐跃升；
- `Fused Linear + CrossEntropy` 在 `V=32000..151936` 词表尺度下实现显著峰值显存削减且反向梯度通过 FP64/PyTorch Oracle 校验；
- 全量 `pytest`（含 `test_phase6.py`）、`ruff`、`export_repository.py` 与 `memcheck` 项目核 0 错误全部通过。
