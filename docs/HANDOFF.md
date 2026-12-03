# Triton Ops Lab 跨对话交接与状态追踪（HANDOFF）

> **协同工作流**：
> - **主控对话（Orchestrator）**：仅负责每轮迭代后的验收检查、偏差纠偏、下一步规划与决定何时新开开发对话，不直接堆砌冗长编码细节。
> - **开发对话（Dev Session）**：按 [`ROADMAP.md`](ROADMAP.md) 每次只专注 **1 个 Phase** 的编码、单测、真机压测与审计；结束前**必须更新本文件**的“当前状态”与“迭代台账”，供主控对话验收。

---

## 1. 当前项目状态（Live Snapshot）

- **更新时间**：2026-12-03
- **当前所处阶段**：`Phase 6（SOTA Frontier Push）+ Phase 5 E2E 已在 Colab NVIDIA L4 (sm_89) 完成双环境（Triton 3.4.0 vs Triton 3.9.0）全量终极真机验收与归档！495/495 pytest 双环境全绿，uv.lock / pyproject.toml / policy.py 全程零改动`
- **Phase 6 SOTA + Phase 5 E2E Colab L4 双环境真机验收结果（`463a30c` + L4 真机补丁，归档：`local-data/downloads/phase6-l4-triton340-summary.json`、`phase6-l4-triton39-summary.json`、`phase5-l4-e2e-qwen25-05b.json`、`phase5-l4-e2e-deepseek-mla.json`）**：
  - **正确性与安全**：双环境 `triton-lab check --device cuda` **28/28 passed**、全量 `pytest -q` **495/495 passed**（修复 `attention_bwd.py` 中 `scf.if` 触发 Triton 3.4.0 `TritonGPUCoalesce` `SmallVector` 越界断言，改用 `tl.where` 彻底根治；修复 `phase6_sota_verify.py` `1024³–4096³` 大矩阵 Xavier 方差归一化，未放宽 `validation.py`）；`compute-sanitizer memcheck`（Triton 3.9.0，14/14 Phase 6 GPU 用例）**项目内核 0 访存错误**（全部 4 条告警均为 Triton 3.9 `cuda_utils.so:loadBinary` `cuFuncSetAttribute`）；16 核 PTX/SASS 全部 **`f64_ops=0` / `atomic_ops=0` / `DFMA_DMUL_DADD=0`**。
  - **赛道 1 · Serving Attention**：GQA Paged + Split-KV Decode (`N_kv=2048, BS=32`) 在 CUDA Graph 下达 **`3.263×` (3.4.0, `68.5→21.0µs`) / `3.295×` (3.9.0, `52.6→16.0µs`, `max_abs=5.96e-8`)**；FP8 KV Cache 显存直降 **2.0×**（`18.5µs` Graph, `max_abs=1.19e-7`）；MLA Paged Decode Graph **`30.4µs`** (FP16) / **`39.2µs`** (FP8)；Ragged `cu_seqlens` Prefill 全通。
  - **赛道 2 · Backward 洼地**：`gemm-gelu-bwd` 翻正——Triton 3.9.0 FP16 `256³` **`1.018×`** / `1024³` **`0.999×`** vs torch，Triton 3.4.0 BF16 `1024³` **`1.040×`**；`attn-bwd-causal-512` (FP16) 从 3.4.0 `0.629×` 跃升至 Triton 3.9.0 **`0.938× vs torch`**（`attention-bwd-dq` 从 14 spills 降至 `194 regs / 0 spills`）。
  - **赛道 3 · Persistent + FP8 GEMM & LLM 四件套**：`4096³` FP16 Persistent GEMM 在 3.9.0 Event 达 **`1.024× vs cuBLAS`**、3.4.0 Graph 达 **`98.1% cuBLAS`**（`max_abs=0.0`, `0 spills`）；**Ada `sm_89` 原生 FP8 GEMM** 在 Triton 3.4.0（`247 regs, 0 spills`）达 **`129.85 TFLOPS`（`2048³` `1.749×` vs FP16 cuBLAS Graph）与 `113.40 TFLOPS`（`4096³` `2.168×` Graph / `2.113×` Event）**（并实测发现 Triton 3.9.0 同一 `128×128×64, warps=4` 配置发生寄存器溢出 `190 spills` 掉至 `14.1 TFLOPS`，验证了分版本 SASS 审计的必要性）；**`fused_linear_ce_v32000`** (`M=2048,H=1024,V=32000`) 峰值显存从 **`876.0 → 398.0 MB`（直省 `478.0 MB`, `2.201×`）** 且 `loss_max_abs=0.0`；`rope` **`1.305×`**、`rmsnorm` **`1.051×`** vs torch（3.9.0）。
  - **赛道 4 · C++ CUBIN Launcher v2 & Phase 5 E2E**：32 步动态 `seq_len` GQA Decode 达 **`11.85×` (3.4.0, `18.65µs/step`) / `12.35×` (3.9.0, `15.45µs/step`)**（`cache hits=2111, misses=1`）；Phase 5 E2E `deepseek-mla-lite` (12L) CUDA Graph TPOT **`1.031× vs torch`** 且**峰值显存省 `41.62 MB`**，`qwen2.5-0.5b` (24L) Graph TPOT `0.953×`、单层 C++ 解码 **`1.142×`**。
- **历史锁定基线**：提交 `54f29c2`（L4 / A100，`PyTorch 2.8.0` + `Triton 3.4.0` + `CUDA 12.8`）
- **Triton 3.4.0 终极封版基线**：Phase 3.5 提交 `b194992` + `configs/policy-v2-sm_89.json`（Colab NVIDIA L4 `sm_89` 实测；A10 `sm_86` 已完成 Phase 1–3 与四件套 `--full-sanitizer`；`uv.lock`、`validation.py`、`policy.py` 全程零改动）
- **Phase 4 Colab L4 双环境真机验收结果（`4f5f514` + `test_compilation.py` 兼容补丁，归档：`local-data/downloads/phase4-l4-triton340-summary.json`、`local-data/downloads/phase4-l4-triton39-summary.json`）**：
  - **双环境同卡对照**：Triton 3.4.0（`PyTorch 2.8.0 + CUDA 12.8`, `has_approx_fdiv=false`, `cpp_launcher_available=true`）vs 隔离环境 `.venv-triton39` Triton 3.9.0（`PyTorch 2.15.0 + CUDA 13.2`, `has_approx_fdiv=true`, `cpp_launcher_available=true`），同一张 NVIDIA L4 (`sm_89`, driver `580.82.07`)。
  - **正确性与安全**：双环境 `triton-lab check --device cuda` 均为 **28/28 passed**；双环境全量 `pytest -q` 均为 **466/466 passed**（发现并修复 `tests/test_compilation.py` 在 PyTorch 2.15 下 `.item()` 已被 Dynamo 捕获、改用 `torch._dynamo.graph_break()` 双环境均 9/9 通过）；`compute-sanitizer memcheck`（Triton 3.9.0，214/214 GPU 单测）**项目内核 0 访存错误**（全部 10 条 API 告警经逐行归因均为 Triton 3.9.0 自身 `cuda_utils.so:loadBinary` 在 `sm_89` 大 SMEM 核上调用 `cuFuncSetAttribute` 触发的非致命 `CUDA_ERROR_INVALID_VALUE`）；10 核 PTX/SASS 全部 **`f64_ops=0` / `DFMA_DMUL_DADD=0` / `spills=0`**。
  - **C++ CUBIN Launcher A/B（CUDA Event）**：5 核 `TinyTransformer` 在 Triton 3.4.0 达 **`2.136×` (FP16, `88.88→41.61µs`, `8.32µs/kernel`) / `2.149×` (BF16, `89.70→41.75µs`, `8.35µs/kernel`)**，在 Triton 3.9.0 达 **`2.016×` (FP16, `86.56→42.94µs`, `8.59µs/kernel`) / `1.992×` (BF16, `86.56→43.45µs`, `8.69µs/kernel`)**；`attn-short` 提速 `1.084×–1.110×`。
  - **Backward Autograd（FP16/BF16, `register_autograd`）**：Triton 3.9.0 较 3.4.0 明显提速——`gemm-gelu-bwd-256` 从 `0.434ms (0.715×)` 提速至 **`0.402ms (0.859× vs torch)`**，`attn-bwd-causal-256` 从 `0.369ms (0.652×)` 提速至 **`0.308ms (0.862× vs torch)`**，梯度误差全部满足 `validation.py` 门禁。
  - **GQA / MLA 前向（Event 与 Graph 分离，Triton 3.9.0）**：**CUDA Event** 下 `gqa-prefill-512` **`2.06×`/`2.04×`**、`gqa-decode-512` **`18.90×`/`18.62×`**、`mla-prefill-512` **`18.81×`/`18.36×`**、`mla-decode-512` **`19.02×`/`19.07×`** vs torch；**CUDA Graph** 下 `mla-prefill-512` **`7.20×`/`7.72×`**（`30.4µs`/`29.9µs`）、`gqa-decode-512` **`1.86×`/`1.86×`**（`13.5µs`）、`mla-decode-512` **`1.54×`/`1.54×`**（`16.5µs`）、`gqa-prefill-512` `0.88×`/`0.87×`（`16.9µs` vs `14.8µs`）。
- **Phase 3.5 Colab L4 真机验收结果（`b194992`，归档：`local-data/downloads/phase35-l4-verification-summary.json`、`configs/policy-v2-sm_89.json`）**：
  - 正确性与安全：`triton-lab check --device cuda` **28/28 passed (17.0s)**、全量 `pytest -q` **429/429 passed (183.05s)**、`compute-sanitizer memcheck` **196/196 passed, 0 errors**。
  - **`attn-long` (`[1,2,2048,128]`) 彻底反超 `sdpa_flash`**：`tile-128x64-w8s2` 将 FP16 Event 从 `0.627× → 1.131×`（`0.0923ms` vs `0.1043ms`）、FP16 Graph 从 `0.619× → 1.071×`（`88.9µs` vs `95.2µs`）、BF16 Event `1.127×`、BF16 Graph `1.048×`；SASS 确认 `MUFU.EX2=68, LDG.128=40, LDGSTS.128=32, STG.128=8, f64_ops=0`（注：255 regs / 8B spills，强压 `maxnreg=128` 反而掉至 `0.499×`）。
  - **L4 真机冻结 `configs/policy-v2-sm_89.json`**（`sha256: be5b7410...`，开发集拟合 95.8s）：`gemm-square 256³` Graph 达 **`1.222×` (FP16) / `1.499×` (BF16) vs `torch`**（Event `1.60×` / `1.56×`）；`gemm-skinny` Graph 较 v1 提速 **+12.5%**。
  - **`TinyTransformer` 7 核 → 5 核压核消融（`_layernorm_matmul`，`43–44 regs, 0 spills, f64_ops=0`）**：5 核较 7 核在 Event/Graph 均净胜 **+23.5%–24.1%**——Event 达 **`5.410×` (FP16) / `5.368×` (BF16) vs `compile_mm_compat`**（`92.3µs` vs `499.1µs`）；Graph 达 **`11.47µs`（`1.589×` FP16 / `1.714×` BF16 vs `compile_mm_compat`、`2.286×` / `2.411×` vs `torch`）**。
  - **真实 LLM 尺度端到端压测（`configs/llm_shapes.json`）**：`[1,512,512]` 与 `[1,1024,512]` (`H=8`) 在 Event 达 **`3.56×–3.65× vs compile_mm_compat`**、Graph 全面反超至 **`1.042×–1.064×`**（`1.17×–1.24× vs torch`），峰值显存省 `6.5–13.0 MB`；`[1,2048,1024]` (`H=16`) Graph 达 `1.247×` (FP16) / `1.193×` (BF16) vs `torch`（`0.990×` / `0.920×` vs `compile_mm_compat`），峰值显存直省 **`49.0–52.0 MB`**。
- **Phase 3 A10 真机验证结果（`76a567c`，归档：`local-data/downloads/phase3-a10-verification-summary.json`、`phase3-a10-full-sanitizer.json`）**：
  - 正确性与安全：`triton-lab check --device cuda` **28/28 passed (10.58s)**、全量 `pytest -q` **409/409 passed (114.33s)**；**`--full-sanitizer` 四件套全量覆盖 187/187 GPU 单测**：`memcheck` 0 errors、`synccheck` 0 errors (57.95s)、`initcheck` 0 errors (33.40s)、`racecheck` 0 errors / 40 warnings (712.03s，逐行归因确认 **40/40 全部来自 NVIDIA 厂商 cuDNN 核 `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1`，项目核 `triton_ops_lab` 0 errors / 0 warnings**)。
  - PTX / SASS：全部 11 核 **`f64_ops=0` / `DFMA_DMUL_DADD=0` / `spills=0`**；`LayerNorm`/`Residual+LayerNorm` 确认 `18 regs, MUFU.RSQ=1`；Strided Attention（零拷贝 BNHD）确认 `MUFU.EX2=36, LDG.128=9, LDGSTS.128=8, STG.128=1`；`Matmul+Residual` 确认 `54 regs, LDG.128=8, LDGSTS.128=6, STG.128=2`。
  - `triton_op` 与 `policy-v2`：`torch.compile(fullgraph=True)` 复合 Transformer 块（`max_abs=0.0`）、CUDA Graph 重放（`max_abs=0.0`）与 `conv2d` 全部通过；`policy-v2` 正确识别 `sm_86` 并通过全部 Event/Graph 剪枝候选池。
  - 端到端压测（`triton_prepared_rule`，Event 与 Graph 分离）：
    - **CUDA Event**：`TinyTransformer` FP16 **`0.0998ms`（`3.337× vs compile_mm_compat`、`3.946× vs torch`）**、BF16 **`0.1004ms`（`3.327×` / `3.959×`）**；`TinyCNN` FP16 **`0.0373ms`（`5.299× vs compile`、`3.679× vs torch`）**、BF16 **`0.0375ms`（`5.212×` / `3.664×`）**。
    - **CUDA Graph**：`TinyTransformer`（7 核）FP16 **`16.28µs`（`1.346× vs compile_mm_compat`、`1.925× vs torch`）**、BF16 **`16.36µs`（`1.444×` / `2.009×`）**（彻底扭转基线 `0.908×` 退化，距 `≥2.0× vs compile_mm_compat` 目标尚有 ~5.3µs 空间）；`TinyCNN` FP16 **`2.114×`** / BF16 **`2.348× vs compile`**。
- **Phase 2.1 A10 真机复测结果（`b35ae67`，归档：`local-data/downloads/phase2.1-a10-verification-summary.json`）**：
  - 正确性与安全：`triton-lab check --device cuda` **28/28 passed (8.82s)**、全量 `pytest -q` **366/366 passed (100.65s)**、`compute-sanitizer memcheck` **164/164 passed, 0 errors**。
  - PTX / SASS 全面兑现：全部 9 核 `f64_ops=0` / `DFMA_DMUL_DADD=0`；Conv2D 全线 `div_rem_int=0`；**`conv3x3-nchw-relu` 恢复 `cp_async=6, LDG.128=6, LDGSTS.128=6`**、**`conv3x3-nhwc-relu` 恢复 `cp_async=15, LDG.128=20, LDGSTS.128=20`**！
  - 核心性能突破（Event 与 Graph 分离）：
    - **`TinyCNN` Graph 超额达成 `≥2.0× vs compile` 门禁**：FP16 **`5.73µs`（`2.107× vs compile`、`2.893× vs torch`）**、BF16 **`5.73µs`（`2.357× vs compile`、`2.946× vs torch`）**！
    - **Conv2D Graph**：`conv3-relu` **`3.050×` NCHW (`4.10µs`) / `2.976×` NHWC (`4.20µs`)**；`conv3` **`2.725×` NCHW (`4.10µs`)**；`conv1x1` **`2.059×` NHWC (`1.74µs`)**。
    - **Split-K / Split-KV 零退化**：`gemm-skinny` Split-K Graph **`3.69µs`（+13.9% vs 单阶段 `4.20µs`）**；`attn-short` Event **`3.289×`**、`attn-med` Event **`3.621×`**、`gemm-fused` Event **`3.525×`** / Graph **`2.196×`**、`gemm-square` Event **`1.697×`**、`gemm-tall` Event **`1.755×`** / Graph **`1.175×`**。
- **Phase 1 真机核心突破（NVIDIA A10, FP16, 同卡实时配对）**：
  - `attn-short-fp16` (`[1,2,65,32]`): Event **`3.249×`**（20.6µs vs SDPA Flash 66.9µs，原 `triton_rule` 0.788×）/ Graph **`1.500×`**（3.69µs vs 5.53µs）
  - `attn-med-fp16` (`[1,2,257,64]`): Event **`3.571×`**（21.0µs vs 75.0µs）/ Graph **`1.264×`**（8.91µs vs 11.26µs）
  - `gemm-fused-fp16` (`[129,193,257]`): Event **`3.515×`**（20.9µs vs 73.4µs）/ Graph **`2.196×`**（5.73µs vs 12.60µs）
  - `gemm-square-fp16` (`[256,256,256]`): Event **`1.676×`** / Graph **`0.925×`**（4.10µs vs 3.79µs）
  - `conv3-fp16` (`[1,16,32,32,32,3]`): Event **`1.805×`** / Graph **`3.406×`**（3.28µs vs 11.16µs）
  - `softmax-small-fp16` (`[64,37]`): Event **`0.994×`**（16.9µs vs 16.8µs）/ Graph **`0.952×`**（2.15µs vs 2.05µs）
- **已锁定约束**：
  1. 当前主力真机为 **NVIDIA A10 (`sm_86`, 72 SM, 600 GB/s, 48 warps/SM)**（后续拿到 L4/A100 时在 Phase 3 封版前补跑双会话对齐 `54f29c2`）；T4 (`sm_75`) 不满足 `CC >= 8.0` 禁用。
  2. **双环境策略**：Phase 1–3 严格锁定 `Triton 3.4.0`（`uv.lock` 不动）；Phase 4 起新建独立环境升级 `Triton 3.7–3.9`。
  3. 严格保留 `validation.py` 精度门禁，不得为提速放宽 `atol`/`rtol`。

---

## 2. 迭代台账（Iteration Ledger）

| Phase | 状态 | 分支 / Commit | 环境 | 关键结果摘要 | 归档路径 / 审计结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | 已封存 | `54f29c2` | PyTorch 2.8.0 / Triton 3.4.0 | L4 双会话 + A100 单会话 + Sanitizer/NCU 全量基线 | 见 [`project.md`](project.md) §5 |
| **Phase 1** | **已验收通过** | `3cbe8d0`（本地 `15f7854`） | PyTorch 2.8.0 / Triton 3.4.0（A10 `sm_86`） | 28/28 smoke、302/302 pytest、`memcheck` 134/134 0 错；SASS 实锤 `MUFU.EX2=24`/`MUFU.TANH=16`/`LDG.128`/`LDGSTS.128`/`f64_ops=0`/`spills=0`；Event `Attention` 达 **3.25×–3.57×**、`GEMM+GELU` **3.51×**；A/B 证实 `tl.math.exp2` 在长序列比内联 PTX `ex2.approx.ftz.f32` 快 4.6–10.1%（锁定 `tl.math.exp2` 为默认） | 主控验收通过；Phase 3 封版前需补 `--full-sanitizer`（race/init/sync） |
| **Phase 2** | **已验收通过（封版）** | `main` (`0bfdb83` + `b35ae67`) | PyTorch 2.8.0 / Triton 3.4.0（A10 `sm_86`） | **2.1 复测 (`b35ae67`)**：28/28 smoke、366/366 pytest、`memcheck` 164/164 0 错；`conv3x3` 全面恢复 `cp.async`/`LDGSTS.128`（NCHW `6/6`、NHWC `15/20`）且 `div_rem_int=0`；`conv3-relu` Graph **`3.050×` NCHW / `2.976×` NHWC**、`conv1x1` **`2.059×` NHWC**；**`TinyCNN` Graph 达 `2.107×` (FP16) / `2.357×` (BF16) vs `compile`**（超额达标 `≥2.0×`）；`gemm-skinny` Split-K Graph **+13.9%**；小形状零退化（`attn-short` Event `3.289×`、`attn-med` `3.621×`、`gemm-fused` `3.525×`） | `local-data/downloads/phase2.1-a10-verification-summary.json`；主控正式验收封版 |
| **Phase 3** | **已验收通过（封版）** | `main` (`76a567c` / `ed82347`) | PyTorch 2.8.0 / Triton 3.4.0（A10 `sm_86`） | 28/28 smoke、409/409 pytest；**`--full-sanitizer` 四件套 187/187 项目核 0 errors / 0 warnings**（`racecheck` 40 warnings 全归因于 cuDNN Winograd 厂商核）；11 核 `f64_ops=0`/`spills=0`；`triton_op` `fullgraph=True`+Graph 全通；Event `TinyTransformer` **`3.34×`/`3.33×`**、`TinyCNN` **`5.30×`/`5.21×`**；Graph `TinyTransformer`（7 核 16.28µs）达 **`1.35×`/`1.44×` vs `compile_mm_compat`**（`1.93×`/`2.01×` vs torch） | `phase3-a10-verification-summary.json` + `phase3-a10-full-sanitizer.json`；主控正式验收封版 |
| **Phase 3.5** | **已验收通过（3.4.0 终极封版）** | `main` (`b194992` / `40205d8`) | PyTorch 2.8.0 / Triton 3.4.0（Colab L4 `sm_89`） | 28/28 smoke、429/429 pytest、`memcheck` 196/196 0 错；`attn-long` (`tile-128x64-w8s2`) 反超 `sdpa_flash` 达 **1.071× (FP16 Graph) / 1.131× (FP16 Event) / 1.048× (BF16 Graph)**；真机冻结 `configs/policy-v2-sm_89.json`，`gemm-square 256³` Graph 达 **1.222× (FP16) / 1.499× (BF16) vs torch**；`TinyTransformer` 5 核压核较 7 核净胜 **+24.1%**（Event **5.41×** / Graph **1.59×–1.71× vs compile**、**2.29×–2.41× vs torch**，0 spills）；LLM 尺度 `[1,512,512]`/`[1,1024,512]` Graph 达 **1.04×–1.06× vs compile**、`[1,2048,1024]` 省显存 **49–52 MB** | `phase35-l4-verification-summary.json` + `configs/policy-v2-sm_89.json`；主控正式终极封版 `Triton 3.4.0` 里程碑 |
| **Phase 4** | **已验收通过（封版，批准合入 `main`）** | `phase4-triton39`（`4f5f514` + `6ac6961`） | Colab L4 `sm_89`：Triton 3.4.0 (`PyTorch 2.8.0/CUDA 12.8`) vs 隔离 `.venv-triton39` Triton 3.9.0 (`PyTorch 2.15.0/CUDA 13.2`) | 双环境 28/28 smoke + **466/466 pytest 全绿**；`memcheck` 214/214 项目核 **0 访存错误**（10 条均为 Triton 3.9 `cuda_utils.so:loadBinary` `cuFuncSetAttribute` 告警）；10 核 PTX/SASS **`f64_ops=0`/`spills=0`**；C++ CUBIN Launcher 在 5 核 `TinyTransformer` Event 达 **2.14×–2.15× (3.4.0) / 1.99×–2.02× (3.9.0)**（`8.32–8.69µs/kernel`）；Backward 在 3.9.0 达 `0.84×–0.86× vs torch`；GQA/MLA Event 达 **2.04×–19.07×**、Graph 下 `mla-prefill` **7.20×–7.72×**、`gqa-decode` **1.86×**、`mla-decode` **1.54×** | `phase4-l4-triton340-summary.json` + `phase4-l4-triton39-summary.json`；主控正式验收封版，批准合入 `main` |
| **Phase 5** | **已验收通过（L4 真机 E2E 实测）** | `main` (`164f535`) | Colab L4 `sm_89`（Triton 3.4.0） | `integrations/`（HF 补丁 + Qwen2.5/Llama-3/DeepSeek-MLA + vLLM/SGLang 后端）+ `README.md` + `ROOFLINE_REPORT.md` + `OSS_PR_PROPOSAL.md`；L4 实测 `deepseek-mla-lite` Graph TPOT **`1.031×`**、省显存 **`41.62 MB`**；`qwen2.5-0.5b` Graph TPOT `0.953×`、单层 C++ 解码 **`1.142×`** | `phase5-l4-e2e-qwen25-05b.json` + `phase5-l4-e2e-deepseek-mla.json`；主控验收封版 |
| **Phase 6** | **已验收通过（双环境 L4 终极封版）** | `main` (`463a30c` + L4 补丁) | Colab L4 `sm_89`：Triton 3.4.0 vs 隔离 `.venv-triton39` Triton 3.9.0 | 双环境 28/28 smoke + **495/495 pytest 全绿**；`memcheck` 14/14 项目核 **0 访存错误**（4 条为 Triton 3.9 `loadBinary`）；16 核 `f64_ops=0`/`atomic_ops=0`；GQA Split-KV Graph **`3.295×`**（`16.0µs`）、FP8 KV 省显存 **2.0×**；`gemm-gelu-bwd` **`1.018×–1.040×`**、`attn-bwd` **`0.938×`**；Persistent GEMM **`1.024×`** Event / **`98.1%`** Graph；Ada FP8 GEMM（3.4.0, 0 spills）**`129.85 TFLOPS` (`2048³` `1.75×`) / `2.17×` (`4096³`) vs FP16 cuBLAS**；`fused_linear_ce` 省显存 **`478.0 MB` (`2.20×`)**；C++ v2 动态 32 步解码 **`12.35×` (`15.45µs/step`)** | `phase6-l4-triton340-summary.json` + `phase6-l4-triton39-summary.json`；主控终极封版 |

### 2.1 Phase 1 关键技术结论（供 Phase 2 直接继承）
1. **锁定 `tl.math.exp2`**：在 A10 上与内联 PTX `ex2.approx.ftz.f32` 精度逐位一致（`max_abs` 完全相同），但 `attn-long-fp16` (`[1,2,2048,128]`) 上 `tl.math.exp2` 快 **4.6%（Graph）–10.1%（Event）**（内联 asm 阻断指令重排调度）。Phase 2 保持 `tl.math.exp2` 默认，并已移除 `attention.py` 无掩码 `full_blocks` 循环中多余的 `ref_m = tl.where(new_m == -float("inf"), ...)`。
2. **CUDA Event 瓶颈已基本榨干，Phase 2 主攻 CUDA Graph 下的 SM 利用率与访存**：
   - `gemm-square-fp16` (`256³`) Graph 下为 `0.925×`（4.10µs vs 3.79µs），在 A10 (72 SM) 上常规 2D grid 仅 32 CTA，是 Split-K 的头号目标。
   - `attn-short-fp16` (`[1,2,65,32]`, 6 CTA) 与 `attn-med-fp16` (`[1,2,257,64]`, 18 CTA) Graph 下分别仅 `1.500×` 与 `1.264×`，在 72 SM 上大量 SM 闲置，是 Split-KV 的头号目标。
   - 奇数尾块 `gemm-gelu-tail-fp16` (`[129,193,257]`) 因步长非 16B 对齐导致 `LDG_128=0, cp_async=0, regs=128`，属预期物理边界（已通过 `MUFU.TANH` + 融合在 Graph 下做到 `2.196×`）。

### 2.2 Phase 2 变更清单、A10 验证入口与遗留风险

#### 变更清单
- `src/triton_ops_lab/kernels/launch.py`：`bind_compiled_kernel` 新增 `out_index=None` 分支，用于预绑定写入固定预分配 workspace 的 Stage 1 内核（零热路径开销、CUDA Graph 安全）。
- `src/triton_ops_lab/kernels/attention.py`：
  - 清理无掩码 `full_blocks` 循环多余 `ref_m` 判断，保持 `tl.math.exp2` 默认；
  - 新增 `choose_kv_splits`、`_attention_splitkv_stage1`（`if/else` 兼容 Triton 3.4.0 无早返回、空分片显式覆写 `-inf`/`0.0` 防 CUDA Graph 脏数据）与 `_attention_splitkv_reduce`（单遍 log2 在线合并，零 `atomic_add`），并接入 `prepare_attention`（一次性预分配 `o_part`/`lse_part` workspace）；
  - 新增可选 `rescale_tau`（默认 `0.0`，消融支持 `8.0`）实现 FlashAttention-4 条件重缩放。
- `src/triton_ops_lab/kernels/matmul.py`：
  - 新增 `choose_split_k`、`_gemm_splitk`（Stage 1 写入确定性 FP32 `Partial`）、`_gemm_splitk_reduce`（Stage 2 1D 合并读 + 融合 Bias / `MUFU.TANH` GELU Epilogue，零 `atomic_add`）；
  - 接入 `prepare_matmul`（一次性预分配 `partial` workspace）与 `matmul(..., variant="fused"|"splitk", split_k="auto")`，保留 `variant="basic"` / `variant="grouped"` 单阶段基线对比。
- `src/triton_ops_lab/kernels/conv2d.py`、`src/triton_ops_lab/ops.py`、`src/triton_ops_lab/references/__init__.py`、`src/triton_ops_lab/models/__init__.py`、`src/triton_ops_lab/benchmarks/cases.py`：
  - 新增 `_conv1x1`（`1×1` Strided GEMM 快路径，无 im2col 坐标算术；`stride=1, pad=0` 零整除直通 GEMM）；
  - 重构 `_conv`（`3×3` `tl.static_range(3)` 静态展开彻底消除 K 循环 `//` 与 `%`，`UNIT_SPATIAL` 路径恢复空间维单位步长合并访存）；
  - 新增 16B 对齐 `_conv_nhwc`、`pack_weight_khwc`、`conv2d_nhwc`、`prepare_conv2d_nhwc` 恢复 `X`/`W`/`Out` 全链 `LDG.128`/`STG.128`；
  - 为 `conv2d` / `prepare_conv2d` / `references.conv2d` 增加可选 `activation="relu"` 融合 Epilogue；重构 `TinyCNN.forward` 直接调用融合 `activation="relu"`，消除 2 次外挂 `torch.relu` 发射。
- `tests/test_phase2.py`、`scripts/phase2_verify.py`、`scripts/build_colab_delivery.py`：
  - 补齐 16 项本地 CPU 参考与契约单测 + 26 项 `@pytest.mark.gpu` 真机/CUDA Graph 单测；
  - 新增 `scripts/phase2_verify.py` 与 `build_colab_delivery.py --suite phase2-verify`（覆盖 Event/Graph 分离配对压测、Split-KV/FA4 `tau=8.0`/Split-K A/B、Conv2D NCHW vs NHWC SASS/LDG.128 核验与 `compute-sanitizer`）。

#### A10 真机验证入口
```bash
# 1. 全量 GPU 单测（预期 344/344 全绿）
uv run --frozen pytest -q

# 2. Phase 2 完整真机验证（smoke + PTX/SASS + Split-KV/FA4 + Split-K + Conv2D/TinyCNN + memcheck）
uv run --frozen python scripts/phase2_verify.py

# 3. 如需打包独立 Colab Notebook 交付件（需先 git commit）
uv run --frozen python scripts/build_colab_delivery.py --suite phase2-verify
```

#### 遗留风险（需 A10 真机实测确认）
1. **极短序列/小矩阵 2 阶段发射税权衡**：`[1,2,65,32]`（仅 3 KV 块）或 `[129,193,257]` 在 CUDA Event 模式下多出 1 次 Stage 2 发射，需通过 `phase2_verify.py` 的 `single_stage` vs `split_kv`/`split_k` A/B 实测确认 Event 与 Graph 下净收益，必要时收紧 `choose_kv_splits` / `choose_split_k` 触发门槛（例如仅当 `k_tiles >= 4` 或 `n >= 128` 时分裂）。
2. **FA4 条件重缩放（`tau=8.0`）动态分支代价**：`_attention` 中 `if tl.max(new_m - m, axis=0) > COND_RESCALE_TAU:` 在 Triton 3.4.0 下引入 1 次 tile 级规约 + `scf.if` 分支；默认关闭（`rescale_tau=0.0`），仅通过 `phase2_verify.py` 在 `[1,2,2048,128]` 上做实测消融决定是否默认开启。
3. **`_conv` 3×3 静态展开寄存器压力**：`tl.static_range(3)` 嵌套 9 次内联展开可能抬高 `registers` 或触发少量 spill，需核验 `phase2-verification-summary.json` 中 `conv3x3-nchw-relu-fp16` 与 `conv3x3-nhwc-relu-fp16` 的 `registers`/`spills`/`LDG_128`/`div_rem_int`。
4. **公有 NCHW vs 内部 NHWC 布局边界**：`ops.conv2d` 严格保持向后兼容 NCHW/OIHW 契约；`_conv_nhwc` 用于无转置 16B 对齐验证与后续 Phase 3 模型内部全 NHWC 链路扩展。

### 2.3 Phase 3 变更清单、A10 真机验证入口与遗留风险

#### 变更清单
- **Strided Attention 零拷贝**（`src/triton_ops_lab/kernels/attention.py`、`src/triton_ops_lab/ops.py`）：
  - `_validate_attention` 放宽为仅要求正步长且末维连续（`stride(-1) == 1`），新增可选 `out` 写入视图与 `out_layout="bhnd"|"bnhd"`；
  - `_attention`、`_attention_splitkv_stage1`、`_attention_splitkv_reduce` 显式接收 `H` 与 `(stride_b, stride_h, stride_n, stride_d)` 及输出步长 `(stride_ob, stride_oh, stride_on, stride_od)`，支持直接读取 `qkv.view(B, N, 3, H, D)[:, :, i].transpose(1, 2)` 并直接写出 `[B, N, H, D]` 布局，新增 `bind_attention_fixed_out`；
  - 彻底消除 `TinyTransformer` 中 Q/K/V 与 Attention 输出的 **4 次 `.transpose(1,2).contiguous()` 显存拷贝**。
- **Transformer 整块融合与预绑定**（新增 `src/triton_ops_lab/kernels/layernorm.py`，更新 `src/triton_ops_lab/kernels/matmul.py`、`src/triton_ops_lab/kernels/conv2d.py`、`src/triton_ops_lab/models/__init__.py`、`src/triton_ops_lab/references/__init__.py`、`src/triton_ops_lab/ops.py`、`src/triton_ops_lab/benchmarks/cases.py`、`src/triton_ops_lab/__init__.py`）：
  - 新增 `_layernorm` 与 `_residual_layernorm` Triton 内核（FP16/BF16 原生 I/O + FP32 寄存器统计量 + 显式 `tl.cast(EPS, tl.float32)` 防 FP64 提升 + `libdevice.rsqrt`），配套 `layernorm`/`prepare_layernorm`/`residual_layernorm`/`prepare_residual_layernorm` 与 `bind_layernorm_fixed_out`；
  - 为 `_gemm`、`_gemm_splitk_reduce`、`_epilogue`、`matmul`、`prepare_matmul`、`bind_matmul_fixed_out` 增加可选 `residual` 融合 Epilogue（`acc += residual`，用于 `proj` 和 `down` 投影）；
  - 重构 `TinyTransformer.forward` 接入融合 `layernorm`、零拷贝 Strided Attention 与 `matmul(..., residual=...)`，新增 `prepare_tiny_transformer` 与 `prepare_tiny_cnn`（预分配全部中间 scratch + 预绑定 `CompiledKernel` 直发，同步打通 `triton_prepared` / `triton_prepared_rule` 与 CUDA Event / CUDA Graph 双协议）。
- **`torch.library.triton_op` + `wrap_triton` 标准化注册**（新增 `src/triton_ops_lab/triton_ops.py`）：
  - 注册 `triton_ops_lab::matmul`、`triton_ops_lab::attention`（支持 Strided 输入与 `out_bnhd=True`）、`triton_ops_lab::layernorm`、`triton_ops_lab::residual_layernorm`、`triton_ops_lab::conv2d` 及完整 `@register_fake` meta kernel；导入时不急切加载 `triton`，兼容 CPU/macOS schema 验证与 CUDA `torch.compile(fullgraph=True)` + CUDA Graph。
- **分架构调参剪枝与 `policy-v2`**（新增 `src/triton_ops_lab/policy_v2.py`，更新 `src/triton_ops_lab/benchmarks/selection.py`、`scripts/freeze_policy.py`、`src/triton_ops_lab/ops.py`）：
  - 严格保持 `src/triton_ops_lab/policy.py` 零改动以保全 `configs/policy-v1.json` 的 `feature_implementation_sha256` 校验；
  - 在 `policy_v2.py` 实现 `detect_arch`、`ARCH_PROFILES`（`sm_86`/`sm_89`: `stages<=3, warps=4, group in {4,8}`；`sm_80`: `stages=3..5, warps in {4,8}`；预留 `sm_90a` TMA/`warp_specialize`）、`prune_candidates`（按架构 + `cuda_event`/`cuda_graph` 分池）与 `FrozenPolicyV2`，并在 `scripts/freeze_policy.py` 增加 `--schema v2 --arch ...` 冻结入口；`ops._validate_config` 放开 `stages` 上限至 5 以支持 A100。
- **测试与全套封版验证脚本**（新增 `tests/test_phase3.py`、`scripts/phase3_verify.py`，更新 `scripts/build_colab_delivery.py`）：
  - `tests/test_phase3.py` 新增 19 项本地 CPU/FakeTensor/策略单测与 23 项 `@pytest.mark.gpu` 真机/CUDA Graph/`torch.compile(fullgraph=True)` 单测；
  - `scripts/phase3_verify.py` 与 `build_colab_delivery.py --suite phase3-verify` 覆盖 smoke、PTX/SASS（`f64_ops=0`/`LDG.128`/`MUFU.RSQ`）、`TinyTransformer` & `TinyCNN` FP16/BF16 Event & Graph 对比、`triton_op` `fullgraph=True` + CUDA Graph、`policy-v2` 分架构池验证以及 `--full-sanitizer`（`memcheck` + `racecheck` + `initcheck` + `synccheck`）。

#### A10 真机验证入口（供主控对话安排验收与 3.4.0 阶段总封版）
```bash
# 1. 全量 GPU 单测（预期 408/408 全绿）
uv run --frozen pytest -q

# 2. Phase 3 完整真机验证 + 3.4.0 封版四件套 Sanitizer（memcheck + racecheck + initcheck + synccheck）
uv run --frozen python scripts/phase3_verify.py --full-sanitizer

# 3. 如需打包独立 Colab Notebook 交付件（需先 git commit）
uv run --frozen python scripts/build_colab_delivery.py --suite phase3-verify

# 4. 完成开发集压测后冻结 policy-v2（待 L4/A10/A100 development suite 跑完）
uv run --frozen python scripts/freeze_policy.py <development-study-dir> --schema v2 --arch sm_86 --output configs/policy-v2-sm_86.json
```

#### 遗留风险（需 A10 真机实测确认）
1. **`TinyTransformer` 实际核数与 Graph 加速比**：`prepare_tiny_transformer` 已将原 13+ 核（含 4 次 `.contiguous()` 与 2 次独立残差加）压至 **7 个预绑定 Triton 核**（LN1 → QKV → Strided Attn → Proj+Res → LN2 → Up+Bias+GELU → Down+Res，零中间分配、零拷贝）。若 A10 上 `TinyTransformer (Graph)` 距离 `≥2.0× vs compile_mm_compat` 仍有差距，可进一步用 `residual_layernorm` 或将 `LN1` 吸收进前端测试消融。
2. **`torch.library.triton_op` + `wrap_triton` 在 Triton 3.4.0 / PyTorch 2.8.0 下的 `fullgraph=True` 捕获**：需在 A10 真机实测确认 `triton_ops_lab::attention`（含 22 个位置标量/stride 参数）与 `triton_ops_lab::matmul` 在 Inductor + CUDA Graph 下无动态步长 guard 回退。
3. **`compute-sanitizer` 四件套（`racecheck`/`initcheck`/`synccheck`）耗时与误报甄别**：`--full-sanitizer` 跑全量 187 项 GPU 单测预计耗时较长（`racecheck`/`initcheck` 约 5–10× 慢于 `memcheck`），如遇 PyTorch/cuBLAS 内部非项目核告警需通过 `sanitizer_result` 日志精确归因到 `triton_ops_lab` 内核。
4. **`policy-v2` 真实数据冻结**：当前已完成分架构/分协议剪枝池、校验器与 `freeze_policy.py --schema v2` 流程，待在 A10/L4/A100 上跑完 development suite 后生成并提交正式 `configs/policy-v2-*.json`。

### 2.4 Phase 3.5 变更清单、A10 真机验证入口与遗留风险

#### 变更清单
- **攻克 `attn-long` (`[1,2,2048,128]`)**（`src/triton_ops_lab/kernels/attention.py`、`src/triton_ops_lab/kernels/launch.py`、`src/triton_ops_lab/ops.py`、`src/triton_ops_lab/triton_ops.py`）：
  - `_attention` 新增 `PRESCALE_Q`（循环外预缩放 `q = (q.to(tl.float32) * qk_scale).to(q.dtype)`）、`TRANSPOSE_K_LOAD`（行主序加载 `K[BN, D]` + `tl.trans(k_row)` 恢复 `LDGSTS.128`/`cp.async`）、`EVICT_MODE`（`eviction_policy="evict_first"/"evict_last"`）与可选 `maxnreg`（通过 `bind_compiled_kernel(..., maxnreg=...)` 与 `ops._validate_config` 透传）；
  - 解锁长序列大 Tile 配置空间（`BM in {64, 128}`、`BN in {32, 64}`、`warps in {4, 8}`、`stages in {2, 3}`），所有组合均受 A10 99 KB SMEM 上限校验。
- **分架构扩展池与 A10 `policy-v2-sm_86.json` 冻结闭环**（`src/triton_ops_lab/policy_v2.py`、`scripts/freeze_policy.py`）：
  - `policy_v2.py` 新增 `estimate_smem_bytes` 与 SMEM 上限过滤，为 `sm_86`/`sm_89` 扩展 `matmul` 候选池（加入 `BK=64`、`stages=3`、`group in {4, 8}` 直击 `gemm-square 256³`）以及 `N >= 512` 长序列 `attention` 大 Tile 池（含 `eviction_policy="q_first_kv_last"`）；
  - `scripts/freeze_policy.py` 新增 `--tune-live` 入口（`tune_and_freeze_v2`），严格在 `configs/study/*-dev.json`（与 `configs/eval.json` 强制互斥）上实测并直接冻结 `configs/policy-v2-sm_86.json`。
- **`TinyTransformer` 7→5 核压核消融与真实 LLM 尺度基准**（`src/triton_ops_lab/kernels/layernorm.py`、`src/triton_ops_lab/models/__init__.py`、`src/triton_ops_lab/benchmarks/cases.py`、新增 `configs/llm_shapes.json`）：
  - 新增 `_layernorm_matmul` 融合内核（寄存器内 FP32 LayerNorm + `libdevice.rsqrt` + `tl.dot` + 可选 Bias/`MUFU.TANH` GELU），在 `prepare_tiny_transformer(..., fused_ln_mm=True)` 中将 `LN1+QKV` 与 `LN2+Up+Bias+GELU` 融合，把 `TinyTransformer` 从 7 核压缩至 **5 核**（并消除 `z1`/`z2` 两个中间全局缓冲）；
  - 新增 `configs/llm_shapes.json`（`[1, 512, 512]` `H=8`、`[1, 1024, 512]` `H=8`、`[1, 2048, 1024]` `H=16`，`D_head=64`，FP16/BF16），并更新 `cases.make_inputs` 支持多头 LLM 块构造与显存节省量化。
- **测试与验证脚本**（新增 `tests/test_phase35.py`、`scripts/phase35_verify.py`，更新 `scripts/build_colab_delivery.py`）：
  - 新增 11 项本地 CPU 精度/契约/池约束单测 + 9 项 `@pytest.mark.gpu` 真机与 CUDA Graph 单测；
  - `scripts/phase35_verify.py` 与 `--suite phase35-verify` 一键覆盖 `attn-long` 15 组大 Tile + 优化 A/B、`policy-v2-sm_86.json` 实时冻结与 `gemm-square` 复测、`TinyTransformer` 7 核 vs 5 核消融、真实 LLM 尺度 Event/Graph 与峰值显存对比、SASS 审计及 `memcheck`。

#### A10 真机验证入口（供主控对话安排 Phase 3.5 验收与 3.4.0 终极封版）
```bash
# 1. 全量 GPU 单测（预期 429/429 全绿）
uv run --frozen pytest -q

# 2. Phase 3.5 全套冲刺验证（含 attn-long A/B + 冻结 configs/policy-v2-sm_86.json + 5核消融 + LLM 尺度 + SASS + memcheck）
uv run --frozen python scripts/phase35_verify.py

# 3. 单独实时冻结 policy-v2-sm_86.json（如仅重跑开发集调优）
uv run --frozen python scripts/freeze_policy.py --tune-live --schema v2 --arch sm_86 --output configs/policy-v2-sm_86.json --overwrite

# 4. 打包独立 Colab Notebook 交付件（需先 git commit）
uv run --frozen python scripts/build_colab_delivery.py --suite phase35-verify
```

#### 遗留风险（需 A10 真机实测确认）
1. **`attn-long` 大 Tile（`BM=128, BN=64, D=128`）寄存器溢出风险**：大 Tile 在 A10（64K 寄存器/SM）上可能抬高单线程寄存器压力或产生 spill；`phase35_verify.py` 已内置 `BM=128, BN=32, warps=4`、`BM=128, BN=64, warps=8, maxnreg=128` 等多组对照并自动审计 `spills`/`LDG.128`，以实测无 spill 最优配置为准。
2. **`_layernorm_matmul` 5 核压核跨列块重复计算权衡**：`LN1+QKV`（`N=192, BN=64` 仅 3 列块）与 `LN2+Up`（`N=128, BN=64` 仅 2 列块）在 `TinyTransformer` 小宽度（`D=64`）下重复归一化成本极低，预期 Graph 显著净胜；若实测寄存器偏高或仅在小宽度受益，保持 `fused_ln_mm` 仅对 `D <= 256` 启用，大宽度 LLM 块默认走 7 核路径。
3. **LLM 尺度（`[1, 2048, 1024]`）`torch.compile(compile_mm_compat)` 首次编译耗时**：A10 上大尺度 Inductor 编译耗时较长，建议验证脚本保持 `TORCHINDUCTOR_COMPILE_THREADS=1` 并确认显存峰值无 OOM。
4. **`configs/policy-v2-sm_86.json` 提交闭环**：本地 Mac 无 CUDA，正式 `configs/policy-v2-sm_86.json` 需在 A10 跑完 `phase35_verify.py` 后拉回仓库并 `git commit` 归档。

### 2.5 Phase 4 变更清单、L4/A10 真机验证入口与遗留风险

#### 变更清单（分支 `phase4-triton39`，基于 `40205d8`）
- **双环境隔离与 `launch.py` 双 ABI 兼容**（新增 `envs/triton39/{pyproject.toml,requirements-cuda.txt,README.md}`，更新 `src/triton_ops_lab/kernels/launch.py`）：
  - 严格保留根目录 `pyproject.toml`、`uv.lock`（Triton 3.4.0 封版基线）与 `policy.py` 零改动；
  - 在 `envs/triton39/` 下建立独立的 `triton>=3.7.0,<4.0` 前沿环境配置与双环境安装说明；
  - `launch.py` 新增 `triton_version_tuple()`、`has_approx_fdiv()`（检测 Triton 3.7–3.9+ `tl.fdiv(..., approx=True)`）、`extract_cubin_metadata()`（兼容 3.4.0 namedtuple 与 3.7–3.9+ dict/对象元数据），并使 `bind_compiled_kernel` 同时兼容 3.4.0 全参模式与 3.7–3.9+ 运行时参模式，暴露 `.jit_fn`/`.full_args`/`.out_index` 供 C++ 发射器封装。
- **C++ 原生 CUBIN Launcher（打穿 Python Event 17–20µs 底噪）**（新增 `src/triton_ops_lab/kernels/_cpp_cubin_launcher.cpp`、`src/triton_ops_lab/kernels/cpp_launcher.py`）：
  - 基于纯 Python C-API + `dlopen("libcuda.so.1")` 动态解析 CUDA Driver API（`cuModuleLoadData`、`cuModuleGetFunction`、`cuFuncSetAttribute`、`cuLaunchKernel`），零 PyTorch C++ ABI 耦合、无需 `nvcc`、按需 <0.5s 编译缓存、非 Linux/无 CUDA 主机优雅抛出 `CppLauncherUnavailable` / `is_available() == False`；
  - 通过解析 PTX `.visible .entry` 参数列表（`parse_ptx_entry_params` / `build_arg_spec`）自动对齐 8 字节参数槽与 Triton 3.4–3.9+ 尾随 `global_scratch`/`profile_scratch` 指针；
  - 提供 `CubinKernel`（单核 `launch_fixed` / `launch_with_out`）与 `CubinSequence`（`launch_all_with_last_out` 单次 C++ 调用连发 5 核），配套 `prepare_softmax_cpp`、`prepare_attention_cpp`、`prepare_tiny_transformer_cpp`（5 核零 Python 循环）。
- **算子能力边界扩张：Backward + GQA / MLA**（新增 `src/triton_ops_lab/kernels/{matmul_bwd.py,attention_bwd.py,gqa.py,mla.py}`，更新 `src/triton_ops_lab/{references/__init__.py,ops.py,triton_ops.py,__init__.py,validation.py}`）：
  - **GEMM (+Bias+GELU) Backward**：实现 `_gelu_bwd_kernel`（FP16/BF16 用硬件 `MUFU.TANH` 精确导数、FP32 用 `erf`）、无竞态 `_bias_grad_kernel`（零 `atomic_add`）并复用 `_gemm` 计算 `dA`/`dB`，接入 `triton_ops_lab::matmul` 的 `register_autograd`；
  - **FlashAttention-2 Backward**：实现 `_attention_fwd_lse`（保存 FP32 log2 LSE）、`_attention_bwd_preprocess`（`Delta = sum(O * dO)`）、无竞态 `_attention_bwd_dkdv` 与 `_attention_bwd_dq`（零 `atomic_add`、含全 `-inf` 掩码行防 NaN 保护），接入 `triton_ops_lab::attention` 与零重算 `triton_ops_lab::attention_lse` 的 `register_autograd`；
  - **GQA & MLA 前向内核**：实现 `_gqa_attention`（`H_q % H_kv == 0`，支持 Strided 视图、Prefill 与 `N_q=1` Decode、可选 `tl.fdiv(..., approx=True)`）与 `_mla_attention`（DeepSeek 压缩 KV + 解耦 RoPE 吸收形式，支持 `D_c in {32,64,128,256}`、`D_r in {32,64}`、Strided 视图、Prefill/Decode），配套 `prepare_gqa_attention`、`prepare_mla_attention` 与 `triton_ops_lab::{gqa_attention,mla_attention}` 注册；
  - **`validation.py`**：完整保留全部 Phase 1–3.5 门禁零放宽，新增 `matmul_bwd`、`attention_bwd`、`gqa`、`mla` 专项容差。
- **测试与 Phase 4 双环境验证脚本**（新增 `tests/test_phase4.py`、`scripts/phase4_verify.py`，更新 `scripts/build_colab_delivery.py`）：
  - `tests/test_phase4.py` 覆盖 CPU 数学参考/梯度校验（FP64 autograd oracle）、PTX 参数解析与 8B 槽打包、FakeTensor/autograd schema、门禁不可变性，以及全套 `@pytest.mark.gpu` 用例；
  - `scripts/phase4_verify.py` 与 `build_colab_delivery.py --suite phase4-verify` 覆盖 3.4.0 vs 3.7–3.9+ 同卡对比、C++ Launcher vs Python Event A/B、Backward/GQA/MLA 精度与性能、SASS `f64_ops=0`/`spills=0` 与 `compute-sanitizer memcheck`。

#### L4/A10 真机验证入口
```bash
# 0. 本地 Mac 复核全量 CPU 单测与 lint（注：沙盒内 .venv/bin/python 指向外部 tools/python 目录，请在本机终端复跑 pytest）
uv run --frozen pytest -q && uv run --frozen ruff check .

# 1. 真机（Triton 3.4.0 封版环境）全量单测 + Phase 4 基线采集
uv run --frozen pytest -q
uv run --frozen python scripts/phase4_verify.py --tag triton340 --skip-sanitizer

# 2. 真机建立独立 Triton 3.7-3.9+ 环境并跑 Phase 4 完整验证（含同卡对比与 memcheck）
uv venv .venv-triton39 --python 3.12
uv pip install --python .venv-triton39/bin/python -r envs/triton39/requirements-cuda.txt
uv pip install --python .venv-triton39/bin/python --no-deps -e .
.venv-triton39/bin/python -m pytest -q
.venv-triton39/bin/python scripts/phase4_verify.py --tag triton39 --compare-baseline <triton340-summary.json>

# 3. 打包独立 Colab Notebook 双环境交付件（需先 git commit）
uv run --frozen python scripts/build_colab_delivery.py --suite phase4-verify
```

#### 遗留风险（需本地 pytest 复核及 L4/A10 真机实测确认）
1. **本地沙盒无法执行 `.venv/bin/python`**：本会话已完成 `.venv/bin/ruff check .`（0 errors）与全量 14 个 Python 文件的 `py_compile` 语法校验，但 `.venv/bin/python` 软链接指向未连接的 `<local-project-path>`，请在本地终端补跑 `uv run --frozen pytest -q` 复核 CPU 单测后再提交。
2. **C++ CUBIN Launcher 在 Triton 3.7–3.9+ 上的尾随 Scratch 参数 ABI**：`build_arg_spec` 已通过解析 PTX `.visible .entry` 自动检测并补齐尾随 `global_scratch`/`profile_scratch` 指针槽；若新版 Triton 引入新的隐式参数（如 `tensormap` 或非末尾 scratch），需在 L4/A10 真机通过 `phase4_verify.py` 实测确认并微调参数槽顺序。
3. **FlashAttention-2 Backward (`_attention_bwd_dkdv` / `_attention_bwd_dq`) 寄存器与 SMEM 压力**：在 `D=128` 大头维下双转置 `tl.dot` 可能推高寄存器占用，默认 `BM=32, BN=32, warps=4, stages=2` 偏保守以确保 L4/A10 0 spills；真机需核验 SASS `spills=0` 与 `f64_ops=0`。
4. **`torch.library.triton_op.register_autograd` 在 PyTorch 2.8 vs 2.9+/2.10 的 `torch.compile` 行为**：eager autograd 已完整接入 `matmul` / `attention` / `attention_lse`，真机在 `envs/triton39` 需确认新版 PyTorch 下 `register_autograd` 与 `memcheck` 全绿。

---

### 2.6 Phase 5 变更清单、验证入口与交付成果

#### 架构决策与红线
- 保持 `triton` 为**独立纯 GPU 算子仓**，不与 `../operator_toolkit` 做跨仓桥接或代码耦合；
- 严格保持 `uv.lock`、`src/triton_ops_lab/validation.py`、`src/triton_ops_lab/policy.py` 与 Phase 1–4 历史封版数据零改动。

#### 变更与交付清单
- **真实推理引擎 / LLM 插件集成**（新增 `src/triton_ops_lab/integrations/{__init__.py,hf_patch.py,serving_backend.py}`）：
  - `GQALM`（内置 `qwen2.5-0.5b`、`llama3-1b`、`qwen2.5-1.5b`、`llama3-3b`、`tiny-gqa-smoke`）与 `DeepSeekMLALM`（`deepseek-mla-lite`、`tiny-mla-smoke`），配套零分配 `StaticKVCache` / `CompressedMLAKVCache`，支持 `torch` / `triton` / `triton_op` / `reference` 后端切换；
  - 可逆 HuggingFace 补丁 `patch_hf_model` / `unpatch_hf_model`（原位替换 Llama/Qwen2 Attention 为 `triton_ops_lab` GQA）；
  - vLLM v1 / SGLang 兼容适配层 `TritonOpsLabAttentionBackend` / `TritonOpsLabAttentionImpl` / `AttentionMetadata`，以及绑定 C++ CUBIN Launcher 的 `prepare_gqa_decode_cpp`。
- **单卡 L4/A10 端到端压测脚本与 Colab 套件**（新增 `scripts/phase5_e2e_bench.py`，更新 `scripts/build_colab_delivery.py`）：
  - `scripts/phase5_e2e_bench.py` 支持 `--dry-run`（已实测 `qwen2.5-0.5b` 7.0× 与 `deepseek-mla-lite` 10.67× KV 压缩比）、Prefill TTFT、严格分离的 CUDA Event vs CUDA Graph Decode TPOT、Peak VRAM 消融、C++ CUBIN 解码 A/B 与计时前数值一致性校验；
  - `scripts/build_colab_delivery.py` 新增 `--suite phase5-e2e` 套件。
- **对外硬核资产**（更新 `README.md`，新增 `docs/ROOFLINE_REPORT.md`、`docs/OSS_PR_PROPOSAL.md`）：
  - `README.md` 重构为公开仓主页，汇总 A10 (`sm_86`) + L4 (`sm_89`) + Triton 3.4.0 vs 3.9.0 实测亮点、E2E 集成与双环境快速开始；
  - `docs/ROOFLINE_REPORT.md` 100% 锚定归档 JSON（`local-data/downloads/phase*.json` 与 `docs/project.md` §5），完整呈现 `54f29c2` → Phase 4 演进、硬件 Roofline 矩阵、Triton 3.4.0 vs 3.9.0 同卡对照与 4 项负优化实证（内联 PTX `ex2`、FA4 `tau=8.0`、`maxnreg=128`、小形状 Split-K Event 发射税）；
  - `docs/OSS_PR_PROPOSAL.md` 提炼面向 FlagGems / Triton Runtime 的零依赖 C++ CUBIN Sequence Launcher 独立 PR 草案与自包含补丁清单。
- **测试与发布门禁**（新增 `tests/test_phase5.py`，更新 `tools/export_repository.py`）：
  - `tests/test_phase5.py` 覆盖 `--dry-run` 计划、GQA/MLA CPU 预填充与解码对齐、`patch_hf_model`/`unpatch_hf_model` 往返、Serving Backend 适配与 `@pytest.mark.gpu` CUDA 对齐测试；
  - `tools/export_repository.py` 白名单补充 `envs` 目录以覆盖已跟踪的 `envs/triton39/*`。

#### 本地与真机验证入口
```bash
# 1. 本地 Mac 终端复核全量单测、lint 与发布门禁（注：沙盒内 .venv/bin/python 指向外部 tools/python，需在本机终端复跑 pytest）
uv run --frozen pytest -q
uv run --frozen ruff check .
python3 tools/export_repository.py --output local-data/publish/phase5-release-check

# 2. 本地干跑检查真实模型 KV 压缩与配置
uv run --frozen python scripts/phase5_e2e_bench.py --preset qwen2.5-0.5b --dry-run
uv run --frozen python scripts/phase5_e2e_bench.py --preset deepseek-mla-lite --dry-run

# 3. 单卡 L4/A10 运行 Phase 5 端到端 Prefill TTFT + Decode TPOT (Event & Graph) + Peak VRAM 消融
uv run --frozen python scripts/phase5_e2e_bench.py --preset qwen2.5-0.5b --prompt-len 512 --decode-steps 32 --output /tmp/phase5-e2e-qwen.json
uv run --frozen python scripts/phase5_e2e_bench.py --preset deepseek-mla-lite --prompt-len 512 --decode-steps 32 --output /tmp/phase5-e2e-mla.json
```

---

### 2.7 Phase 6（SOTA Frontier Push）变更清单与真机验证入口

#### 红线核查
- `uv.lock`、`pyproject.toml`、`src/triton_ops_lab/policy.py` 保持零改动；
- `src/triton_ops_lab/validation.py` 既有 Phase 1–5 精度门禁零放宽，仅追加 `fp8_kv`、`fp8_gemm`、`rmsnorm`、`swiglu`、`rope`、`fused_linear_ce` 新算子容差；
- 保持独立纯 GPU 算子仓，未触碰 `../operator_toolkit`；所有新核均显式 FP32 标量转换（`f64_ops=0`）、零 `atomic_add`、Event 与 Graph 口径严格分离。

#### 四大赛道变更清单
1. **赛道 1 · 生产级 Serving Attention（对标 FlashInfer / FlashMLA）**：
   - 新增 `src/triton_ops_lab/kernels/serving_attention.py`：实现 GQA 与 DeepSeek-MLA 的 **Paged KV Cache（`block_table`, `block_size in {16, 32, 64}`）**、**2 阶段 Split-KV Decode**（`_gqa_paged_decode_stage1` / `_mla_paged_decode_stage1` + `_decode_splitkv_reduce`，吃满 L4 58 SM / A10 72 SM，零 `atomic_add`，空分片显式覆写 `-inf`/`0.0` 保 CUDA Graph 安全）、**变长 Ragged (`cu_seqlens`) Prefill**（`_gqa_ragged_prefill` / `_mla_ragged_prefill`）与 **Ada `sm_89` FP8 (`float8_e4m3fn`) KV Cache 在线反量化融合解码**（`quantize_kv_fp8` / `quantize_mla_kv_fp8`，支持 per-head 与 per-tensor scale，将 scale 无损吸收进 `qk_scale` 与 epilogue 消除内循环多余乘）；
   - 更新 `src/triton_ops_lab/integrations/serving_backend.py`：`AttentionMetadata` 与 `TritonOpsLabAttentionImpl.forward` 无缝分发 Ragged Prefill、Paged/Split-KV/FP8 Decode 与标准连续 GQA/MLA。
2. **赛道 2 · 攻克 Backward 洼地**：
   - 深度调优 `src/triton_ops_lab/kernels/attention_bwd.py`：新增 `default_bwd_config(n, d)` 解除 `32×32` 保守锁（`D<=64` 解锁 `64×64`、`D=128` 解锁 `64×32`），`_attention_bwd_dkdv` 与 `_attention_bwd_dq` 拆分为对角掩码/无掩码全块/尾块三段循环、将 `sm_scale` 移至循环外 epilogue 一次缩放、加入 `tl.max_contiguous`/`tl.multiple_of` 与流式 `eviction_policy="evict_first"`（保持零 `atomic_add` 与 0 spills）；
   - 升级 `src/triton_ops_lab/kernels/matmul_bwd.py`：新增 `_fused_gelu_bias_bwd_kernel` 在单遍访存中同时写出 `dZ` 并归约 `dBias`（消除 1 次核发射与 1 次全量 `[M, N]` 读回，零 `atomic_add`），并将默认反向 GEMM Tile 升级至 `64×64×32, stages=3`。
3. **赛道 3 · Persistent + FP8 GEMM 与 Liger 级 LLM 融合四件套**：
   - 更新 `src/triton_ops_lab/kernels/matmul.py`：新增 SM 持久化 + L2 Swizzle **`_gemm_persistent`**（`variant="persistent"` / `matmul_persistent`）与 **Ada `sm_89` 原生 FP8 (`float8_e4m3fn`) GEMM `_gemm_fp8`**（`quantize_fp8` / `matmul_fp8`，支持 per-tensor/per-row scale、自动列主序 RHS 对齐与持久化循环）；
   - 新增 4 个独立清晰 LLM 融合模块：`src/triton_ops_lab/kernels/rmsnorm.py`（`Fused RMSNorm` 前反向，零 `atomic_add`）、`swiglu.py`（`Fused SwiGLU` `MUFU.EX2` 前反向）、`rope.py`（`Fused RoPE` 正交前反向）与 `fused_linear_ce.py`（分块在线 LogSumExp `Fused Linear + CrossEntropy`，原位写回 `dLogits`，峰值显存由 `O(M*V)` 降至 `O(chunk_size*V)`）；
   - 在 `src/triton_ops_lab/triton_ops.py` 注册 `triton_ops_lab::{rmsnorm,swiglu,rope,fused_linear_ce}` 及其 `register_fake` + `register_autograd`；在 `ops.py`、`references/__init__.py`、`__init__.py` 补齐派发与 FP32/FP64 参考；在 `integrations/hf_patch.py` 为 `GQALM` 与 `DeepSeekMLALM` 接入 `use_modern_llm_ops=True`（全线启用 RMSNorm + SwiGLU + RoPE）与 `compute_loss`（`Fused Linear + CrossEntropy`）。
4. **赛道 4 · C++ CUBIN Launcher v2 + 一键 Colab L4 终极验证套件**：
   - 升级 `src/triton_ops_lab/kernels/_cpp_cubin_launcher.cpp` 与 `cpp_launcher.py`：新增 `CubinKernel.{update_ptrs,set_grid,launch_with_ptrs}`、`CubinSequence.launch_all_with_updates`、`ShapeKeyedCubinCache` 与 `DynamicGQADecodeCppDispatcher`（`prepare_dynamic_gqa_decode_cpp`），实现动态 `seq_len` LLM Decode 零重编译单次 C++ 原地槽位更新直发；
   - 新增 `tests/test_phase6.py`、`scripts/phase6_sota_verify.py` 与 `scripts/build_colab_delivery.py --suite phase6-sota`（一次打包跑通 Phase 5 E2E + Phase 6 全部 4 大赛道双环境真机压测 + PTX/SASS + `compute-sanitizer memcheck`）。

#### 本地与真机验证入口
```bash
# 1. 本地 Mac 终端复核全量单测、lint 与发布门禁
uv run --frozen pytest -q
uv run --frozen ruff check .
python3 tools/export_repository.py --output local-data/publish/phase6-release-check

# 2. 提交后一键打包 Colab L4 终极交付 Notebook（含 Phase 5 E2E + Phase 6 全 4 大赛道 + SASS + memcheck）
uv run --frozen python scripts/build_colab_delivery.py --suite phase6-sota

# 3. 单卡 L4/A10 直接运行 Phase 6 全赛道真机验证
uv run --frozen python scripts/phase6_sota_verify.py --tag triton340 --skip-sanitizer
.venv-triton39/bin/python scripts/phase6_sota_verify.py --tag triton39
```

---

## 3. 新开开发对话启动模板（直接复制使用）

### 下一轮：启动 Phase 6（Dev Session 6 · 全线对标前沿终极冲刺轮）

```text
请先阅读以下三份项目基准文档，严格对齐硬件约束、双环境证据链与终极前沿冲刺验收标准：
1. <local-project-path>
2. <local-project-path>
3. <local-project-path>

Phase 1–5 已全部完成验收（保持独立纯 GPU 算子仓，未触碰 ../operator_toolkit）。本对话负责执行最后一轮 **Phase 6（SOTA Frontier Push：全线直击 FlashInfer / FlashMLA / FlashAttention-3/4 / cuBLASLt / Liger-Kernel 四大差距）**。严守红线：`uv.lock`、`pyproject.toml`、`policy.py` 零改动，`validation.py` 既有门禁绝不放宽（仅可追加新算子容差），所有新核必须满足 `f64_ops=0`、`memcheck` 0 项目错误，Event 与 Graph 口径严格分离：

1. **赛道 1 · 生产级 Serving Attention（对标 FlashInfer / FlashMLA）**：
   - 为 GQA 与 DeepSeek-MLA 实现 **Paged KV Cache (`block_table`, `block_size in {16, 32, 64}`)**、**Split-KV Decode**（吃满 L4 58 SM / A10 72 SM，零 `atomic_add` 两阶段归约）与 **变长 Ragged (`cu_seqlens`) Prefill**；
   - 实现 **Ada `sm_89` FP8 (`float8_e4m3fn`) KV Cache 在线反量化融合解码**（带 per-head/per-tensor scale），并接入 `integrations/serving_backend.py`。
2. **赛道 2 · 攻克 Backward 洼地（把 `0.85×` 翻正至 `≥1.05× vs torch`）**：
   - 深度调优 `attention_bwd.py`：解除 `32×32` 保守 Tile 锁，解锁 `64×32` / `64×64` 大 Tile、单遍重算与 `eviction_policy`（保持零 `atomic_add` 与 0 spills），目标 L4 上 `attn-bwd-causal` 达到 `≥1.05× vs torch`；
   - 融合 `matmul_bwd.py` 的 `dGELU + dBias`（省去 1 次全量写回/读回），目标 `gemm-gelu-bwd` 达到 `≥1.0× vs torch`。
3. **赛道 3 · Persistent + FP8 GEMM 与 Liger 级 LLM 融合四件套**：
   - 在 `matmul.py` 新增 **Persistent GEMM（SM 持久化 + L2 Swizzle）** 与 **Ada `sm_89` 原生 FP8 (`float8_e4m3fn`) GEMM**（per-tensor/per-row scale），在大矩阵 `1024³–4096³` 上正面硬刚 FP16 cuBLAS；
   - 新增现代 LLM 融合四件套（独立清晰模块 + `triton_op` + `register_autograd`）：**`Fused RMSNorm`**、**`Fused SwiGLU`**、**`Fused RoPE`** 与 **`Fused Linear + CrossEntropy`（分块在线 LogSumExp，避免 `[B*N, V]` 巨型 logits 显存爆炸）**，并接入 `integrations/` 的 `GQALM` 与 `DeepSeekMLALM`。
4. **赛道 4 · C++ CUBIN Launcher v2 + 一键 Colab L4 终极验证套件**：
   - 升级 `_cpp_cubin_launcher.cpp` / `cpp_launcher.py` 支持多指针原地更新与 Shape-Keyed 动态缓存分发，打通 LLM Decode Step 动态 `seq_len` 零 Python 循环直发；
   - 新增 `tests/test_phase6.py`、`scripts/phase6_sota_verify.py` 与 `build_colab_delivery.py --suite phase6-sota`（一次打包跑通 Phase 5 E2E + Phase 6 全部 4 大赛道真机压测 + SASS + `memcheck`）；确保本地 CPU 单测、`ruff check .` 与 `tools/export_repository.py` 全绿，并将完整变更清单与真机验证入口回写至 `docs/HANDOFF.md`。
```

---

## 4. 主控对话验收检查清单（Dev Session 结束后回到主控对话核对）

每次新对话完成一个 Phase 并回写本文件后，回到主控对话执行以下 5 项把关：
1. **精度零妥协**：`validation.py` 门禁未被放宽，FP16/BF16/FP32 全部边界与全 `-inf` 样本通过。
2. **指令级兑现**：PTX/SASS 产物证实目标硬件指令生效（如 `MUFU.EX2`、`MUFU.TANH`、`LDG.128`、无意外 `.f64` 提升、无异常寄存器溢出）。
3. **安全零新增**：`compute-sanitizer`（memcheck/racecheck/initcheck/synccheck）无新增项目内核告警。
4. **统计严谨性**：L4/A100/A10 数据按协议（Event vs Graph）与 dtype 分开统计，未混算。
5. **交接完备性**：`HANDOFF.md` 已更新 commit/数据/坑点，决定是继续微调本 Phase，还是切入下一个 Phase 并生成下一轮启动 Prompt。
