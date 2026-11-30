# 2026-11-30 · DCPA-Flat v3.3 Triton 融合算子套件、海马体 2 槽紧缩与 Stage 1–3 训练加速技术评审报告

- **日期**：2026-11-30
- **分支**：`perf/triton-fused-kernels`（基于 `feat/dcpa-flat-v3-3 @ 64014df`，与主开发分支完全隔离）
- **关联提交**：
  - `73c30f4`：`perf(flat-v3.3): add Triton fused kernels 1-5, Hippocampus 2-slot compaction, and cloud GPU benchmark`
  - `ad570b1`：`perf(train): add Stage 1-3 Triton custom_op fwd/bwd suite, fused cosine CE, async prefetch & scan tuning`
- **变更规模**：19 个文件，`+9,151 / -615` 行（其中纯新增 Triton 核、压测脚本与单测占 7,445 行，现有模型核心代码改动克制且均有精确回退路径）
- **核心约束与边界**：
  1. **零模型语义漂移 / 零权重布局变化**：所有模型权重张量名、形状、导出 `safetensors` 与 `dcpa-core-rs` 推理栈 100% 不变（Gate 6 双栈对齐 `max_abs_err <= 1.3e-6`、`0 allocs/byte`、`0.0` 插件漂移）。
  2. **双后端无缝降级**：CUDA + Triton 环境自动启用融合核；macOS 本地（CPU / MPS）或手动关闭开关（`DCPA_TRITON_FUSED=0` / `triton_fused_override(False)`）自动回退纯 PyTorch 等价实现。
  3. **严格遵守仓库既有红线**：所有热路径模块维持零 `nonzero` / `repeat_interleave` / `.item()` / `.cpu()` / `.tolist()`；`model_flat.py` 与 `train/train_flat.py` 遵守 Iron Law #1（零裸 `torch.cuda.*`）。
  4. **当前验证边界声明**：本分支在 macOS 本地开发，**尚未在 NVIDIA GPU 实机执行 CUDA Kernel**；本地已完成全量 AST 静态编译门禁、CPU/MPS 双向梯度等价性、Rust Gate 6 与训练烟测，并交付一键云端精度+性能验收脚本（详见第八节 Reviewer 云端验收清单）。

---

## 一、Roofline 瓶颈诊断与总体架构设计

### 1. 静态代码审计识别的 5 类核心 GPU 瓶颈

以生产配置 `flat_206m`（`P=32, T=4096, S=640, D=768, H=12, Dh=64, d_s=192, W=128, K=8`）为例，基准 PyTorch 路径存在以下高代价访存与调度瓶颈：

| 类别 | 位置 | 根因描述 | 融合前 HBM / 计算浪费 |
|---|---|---|---|
| **1. 注意力 `2W` 拷贝与 265 列 Softmax 墙** | `cortical_moe.py`（L1/L4/L6）、`copy_ring.py` | 为规避跨 chunk 切片，将 `[P, S, H, Dh]` 复制成 `[P, N_c, H, 2W, Dh]`（2× KV 拷贝），并完整物化 `[P, N_c, H, W, 2W+K+1]`（265 列）FP32 注意力矩阵供 Softmax 与反向保存 | 单层 L4/L6 前向额外物化 **260 MiB** FP32 注意力矩阵 + 2× KV 拷贝；反向重复读回 |
| **2. 双份 `[P, T, 256]` FP32 Logits 显存墙** | `sgsc.py` (`SGSCFlat`)、`pmd.py` (`PMDFlat`)、`model_flat.py` | Stage 1–5 训练时 SGSC 先验与 PMD 解码各自完整物化 `[32, 4096, 256]` FP32 Logits（各 **134.2 MiB**），且 `DCPAModelFlat` 曾对 `prior_logits` 重复算第二次 `F.cross_entropy` | 单微批产生 **268.4 MiB** 无下游消费的 FP32 Logits 读写与激活驻留 |
| **3. 逐元素/行归约碎片化算子与非原地分配** | `rmsnorm.py`、`rope.py`、`cortical_moe.py`（MoE）、`graph_carrier.py` | `Residual Add + RMSNorm`、`2D Concept-RoPE`、`Gather + Holo-RoPE`、`SwiGLU`、MoE `scatter_add_` 原子竞争反排、Carrier 单步 20+ 微小 Tensor 算子 | 每个碎片算子多触发 2–4 次完整 HBM 往返；`scatter_add_` 存在写原子冲突与中间缓冲分配 |
| **4. Stage 4 海马体 8 槽稀疏计算与 32× 拷贝炸弹** | `hippocampus_flat.py`、`graph_carrier.py` | G2 每步最多驱逐/写入 **2 个槽**（`u_star, v_star`），但海马体在 `K=8` 全槽上做块内/表达侧三角求解与 DG 编码；此外循环内 `buf_delta = buf_delta + step_f4 * delta_c` 每步分配并复制整个 `[P, 32, K, D]`（每块 32× 全拷贝） | 表达侧 `256×256` 三角求解冗余 **~64×** 算力、**~16×** 显存；DG 投影冗余 **4×**；`buf_delta` 每块多拷贝 ~500 MiB |
| **5. `static_lif_scan` 指针倍增 + 训练循环同步/喂数气泡** | `static_grid.py`、`train_flat.py`、`ops/scan.py` | `static_lif_scan` 无梯度离散脉冲发射需 16 步滑窗 + `log2(4096)=12` 轮 `scatter_add`/`gather`；`scan.py` 对 `d_s=192` 使用 `BLOCK_D=16`（仅 64B 半缓存行）；`train_flat.py` 同步喂数且每步做 Watchdog `.item()` 同步 | 额外 30+ 次小 Kernel 启动与跨步 GPU->CPU 流水线停顿 |

### 2. 双轨调度架构（训练 `custom_op` / 推理 In-place / CPU-MPS 回退）

```mermaid
flowchart TD
    Call["模块调用 (RMSNorm / MoE / L1-L4-L6 Attn / CopyRing / SGSC / PMD / LIF / Carrier)"] --> CudaCheck{"x.is_cuda & HAS_TRITON & enabled?"}
    CudaCheck -- "No (macOS CPU/MPS 或禁用)" --> PyTorch["纯 PyTorch 精确参考实现 (100% 本地可测)"]
    CudaCheck -- "Yes (CUDA + Triton)" --> ModeCheck{"is_grad_enabled() 或 is_compiling()?"}
    ModeCheck -- "Yes (训练 / torch.compile)" --> TrainOps["triton_train_ops.py: torch.library.custom_op + register_fake + register_autograd"]
    ModeCheck -- "No (eager inference_mode)" --> InferOps["triton_fused.py: 零 LSE / In-place 原地融合核 (restore_value 保护)"]
    TrainOps --> Fullgraph["完整解析反向 + 兼容 fullgraph=True, dynamic=False"]
    InferOps --> ZeroAlloc["最小化临时显存与 HBM 读写"]
```

### 3. 明确保留原生 PyTorch / cuBLAS 的边界（不做负优化）

- **所有稠密 `nn.Linear` 与 `_grouped_mm` 专家 GEMM**：直接走 cuBLAS / CUTLASS Tensor Core，不用 Triton 重写。
- **既有 `parallel_diag_scan` 与 `parallel_stack_scan` 3-Pass Triton 核**（`dcpa/ops/scan.py`）：已具备完整 `custom_op` 前反向，本分支仅将 `_select_diag_block_d` 调优至 128B 缓存行对齐。
- **L2/L3/L5/L7/L8 纯 `K=8` 图交叉注意力**：单行仅 8 列，已走原生 BF16 Tensor Core，瓶颈不在 Softmax 矩阵大小。

---

## 二、提交 1 (`73c30f4`) 详细优化清单：推理核 1–5、海马体 2 槽紧缩与纯 PyTorch 修复

### 2.1 推理 Triton 融合核套件（`dcpa-train-py/dcpa/ops/triton_fused.py`，18 个 `@triton.jit` 核）

所有原地（in-place）核均满足 4 条强约束：① 显式校验 `not torch.is_grad_enabled() and not torch.compiler.is_compiling()`；② `_is_safe_inplace_2d_or_contig` 校验连续/安全 stride；③ 无跨 CTA 数据依赖（零 Race Condition）；④ `@triton.autotune(..., restore_value=[...])` 防止 autotune 多配置 benchmark 反复累加污染输入张量。

| 编号 | Kernel 函数名 | 接入模块与调用点 | 优化内容与 HBM 访存缩减（Roofline 估算） |
|---|---|---|---|
| **K1** | `_rmsnorm_oop_kernel` / `_rmsnorm_inplace_kernel` / `_add_rmsnorm_oop_kernel` / `_residual_rmsnorm_inplace_kernel` | `dcpa/ops/rmsnorm.py` (`RMSNorm.{forward, forward_inplace, forward_add, forward_residual_inplace}`)，调用点覆盖 `sgsc.py`、`cortical_moe.py`（L1–L8 残差进入 MoE 前直接融合 `residual + delta -> (sum, norm)` 且原地覆写 `delta`） | 单遍 FP32 平方和规约 + 缩放；`Residual + RMSNorm` 从 3 次 Kernel / 6 次张量读写（`read x, read dx, write s, read s, write rms`）降至 **1 次 Kernel / 4 次读写（HBM 读写 -33%，临时缓冲 -50%）** |
| **K2A** | `_concept_rope_2d_oop_kernel` / `_concept_rope_2d_inplace_kernel` | `dcpa/ops/rope.py` (`apply_concept_rope_2d(..., inplace=True)`)，接入 `cortical_moe.py`（L1/L4/L6）与 `copy_ring.py` | 消除 2D 位置+深度 RoPE 的 `cos/sin` 扩展张量与 `cat`/`stack` 临时分配；支持 broadcast `stride=0` 的 `pos/depth` 与非 2 幂 `d_k=24`；原地旋转 **HBM 读写 -60% ~ -75%** |
| **K2B** | `_holo_rope_oop_kernel` / `_holo_rope_inplace_kernel` / `_gather_holo_rope_kernel` | `dcpa/ops/rope.py` (`apply_holographic_rope`, `gather_and_apply_holographic_rope`)，接入 `sgsc.py` 与 `pmd.py` | `gather_and_apply_holographic_rope` 将 `PMDFlat` 中 `[P, S, d_s] -> [P, T, d_s]` 含垃圾槽 `S` 清零的 `gather_seg_to_byte` 与逆向全息 RoPE 融合为单核，省去 `[P, T, d_s]` 中间张量（**HBM 读写 -50%**，垃圾槽 `byte_to_seg == S` 直接写 `0.0`） |
| **K3A** | `_swiglu_inplace_left_kernel` / `_masked_swiglu_kernel` | `dcpa/modules/cortical_moe.py` (`DecoupledPluggableMoE.forward`) | 共享专家 `shared_w_gu(x_n)` `[N, 2H]` 直接原地将 `SiLU(g)*u` 写回左半边 `[:, :H]` 返回视图（**省 1 份 `[N, H]` 分配，HBM 读写 -33%**）；路由专家 `_masked_swiglu_kernel` 在 `active_row=False` 时屏蔽访存并输出 `0.0`，免疫 `_grouped_mm` 尾部未初始化 NaN |
| **K3B** | `_moe_unpermute_residual_oop_kernel` / `_moe_unpermute_residual_inplace_kernel` | `dcpa/modules/cortical_moe.py` (`DecoupledPluggableMoE.forward`) | 将 MoE `scatter_add_`（写原子冲突）+ 权重乘法 + 3 路残差 `x + y_shared + y_routed` 转为基于 `inv_perm` 的**无原子 Gather 融合核**，支持 `inplace_x=True` 原地累加回 `x`（**消除原子争用与 2 份 `[N, D]` 缓冲，HBM 读写 -45%**） |
| **K4** | `_unified_window_graph_attn_kernel` / `_copy_ring_attn_kernel` | `dcpa/modules/cortical_moe.py`（L1/L4/L6）、`dcpa/modules/copy_ring.py` | FlashAttention-2 在线 Softmax 分块核：直接按滑窗范围 `[max(0, q_start-W), q_end)` 读取 `K, V`，并在线合并 `K` 个图槽（支持任意非 2 幂 `K=10` 及非连续转置 `v_g`）与 `b_sink`，**完全消除 `2W` KV 拷贝与 265 列 FP32 Softmax 矩阵（HBM 读写 -70% ~ -82%）**；CopyRing 核在片上完成跨头均值聚合 |
| **K5** | `_carrier_slots_occ_oop_kernel` / `_carrier_slots_occ_inplace_kernel` / `_carrier_edges_oop_kernel` / `_carrier_edges_inplace_kernel` | `dcpa/modules/graph_carrier.py` (`ContractiveGraphCarrier.step_single`) | 将 G1/G2 单步状态更新中 20+ 碎片化张量操作（路由合并、空槽写入、同化、Slot-0 pin/unpin、闭合球归一化、$K \times K$ 边矩阵缩放/衰减/合并继承）合并为 2 个寄存器驻留核（支持 `K <= 16` 非 2 幂，G1 支持原地覆写状态），**大幅压低每块 16 步的 Python/CUDA Launch 开销与状态读写（HBM -65%）** |

### 2.2 Stage 4 海马体 2 槽驱逐紧缩与 `buf_delta` 拷贝修复

改动文件：`dcpa/modules/hippocampus_flat.py`、`dcpa/modules/graph_carrier.py`、`dcpa/model_flat.py`。

1. **数学等价的 2 槽驱逐紧缩（`compact_two_slot=True`）**：
   - **不变式**：在 `ContractiveGraphCarrier.step_single` 中，单步仅当 `merge_active` 成立时发生驱逐，且驱逐权重 `evict_weight [P, K]` 最多只在排序对 `evict_pair = [u_star, v_star]`（2 个槽位）非零，其余 $K-2$ 个槽位恒为 `0.0`（当 `return_slot_info=True` 时透传 `evict_pair`）。
   - **压缩效果**：当 `_G2CarrierStepAdapter.emits_two_slot_eviction = True` 且 `compact_two_slot` 未显式关闭时，海马体将写入槽数从 $K=8$ 压至 $K_w = 2$：
     - 块内理解侧写前合并隐式线性系统 $(I + L)x = b$ 退化为精确的 **2×2 闭式 WY 求解**（`_solve_step_writes`），无需构造 $8 \times 8$ 系统与幂零多项式展开。
     - 块级批量 DG 编码输入从 `[P, C_c, 8, D]` 缩为 `[P, C_c, 2, D]`（**4× 计算量与显存缩减**）。
     - 表达侧三角求解 `read_expression_chunk_triangular` 的块矩阵尺寸从 `(C_c \cdot K)^2 = 256^2` 降为 `(C_c \cdot 2)^2 = 64^2`（`solve_triangular` **计算量降 64×、显存降 16×**）。
   - **实测等价性**：`test_hippocampus_two_slot_compaction_forward_and_backward_parity` 在开启 `use_checkpoint=True` 下验证，2 槽紧缩与稠密 `K`-slot 在 `c_fused_seq` / `f_hip` / `rho_out` / `max_beta_seq` / `g2_scan.slots_seq` 前向差 `< 1e-5`，在 `x3.grad` / `f_stem.grad` / `q_exp.grad` / `alpha_q.grad` / `alpha_out.grad` 反向梯度差 `< 1e-4`。
2. **修复 `buf_delta` 32× 全量重分配炸弹与 Autograd 版本冲突**：
   - 原代码在 `s_loc = 0..31` 循环中执行 `buf_delta = buf_delta + step_f4 * delta_c.unsqueeze(1)`，每步都分配并复制整个 `[P, 32, K, D]` 张量（单块 32 次全量拷贝）。
   - 改为：无梯度推理路径（`not grad_on`）直接原地写 `buf_delta[:, s_loc] = delta_w`；有梯度训练路径（`grad_on=True`）收集单步列表并仅在块尾 `torch.stack(step_delta_list, dim=1)`（严格避免原地修改被 `.gather()` 保存的张量而触发 autograd version-counter RuntimeError）。
3. **Chunk 级 G2 权重与初始态提升（Weight Hoisting）**：
   - `_G2CarrierStepAdapter` 实现 `chunk_context(batch_size, device, dtype)`，块入口调用一次 `ContractiveGraphCarrier.prepare_step_context(...)`，预先拼接 `w_in = cat([w_x, w_key_e, w_val_e])` 并物化初始槽/边，块内 32 步直接复用，消除每步 32× 重复权重拼接。

### 2.3 纯 PyTorch 零风险优化（CPU / MPS / CUDA 全端生效）

1. **`ScatterBridgeOut.prior_ce` 复用**（`interfaces.py`, `sgsc.py`, `model_flat.py`）：`SGSCFlat` 计算 `info`（逐字节先验交叉熵）后通过 `ScatterBridgeOut.prior_ce` 透传，`DCPAModelFlat.forward` 直接复用，彻底消除对 `[P, T, 256]` FP32 `prior_logits` 的第二次 `F.cross_entropy`（单步省 134 MiB 读取与整遍 256 路 `log_softmax`）。
2. **`SGSCFlat.step_streaming_byte` 非脉冲步跳过读出**（`sgsc.py`）：在 `not torch.is_grad_enabled() and not torch.compiler.is_compiling() and not bool(fire.any())` 时直接跳过 ~90% 非触发字节的 16 步 RoPE + Softmax + `w_sem`/`w_res` 读出计算（返回零占位张量，数学上完全不影响任何状态转移或发射段）。
3. **`HolographicCopyRing` 原生 Tensor Core + O(1) 原地环写**（`copy_ring.py`）：
   - 批前向 `Q @ K^T` 与 `copy_weights @ V` 移出 `fp32_island`，运行在原生 BF16/FP16 Tensor Core（仅掩码 + sink Softmax 保留 FP32）。
   - 新增 `push_ring_inplace` 环形覆写接口（`slot = write_ptr % W`），因 `step_streaming` 按 `ring_pos` 索引天然置换不变，单步流式推理消除每段 4 次 `torch.cat` 分配（`test_copy_ring_push_inplace_parity` 验证误差 `< 1e-6`）。
4. **深层 `CorticalStackFlat` (`n_layers > 8`) 共享 `build_graph_kv` 提升**（`cortical_moe.py`）：非 checkpoint 路径下仅计算一次 `G1` / `G2` 的 `SharedGraphKV` 供后续层复用，避免每 2 层子块重复投影。

---

## 三、提交 2 (`ad570b1`) 详细优化清单：Stage 1–3 训练加速套件

### 3.1 训练期 `torch.library.custom_op` 套件（`dcpa-train-py/dcpa/ops/triton_train_ops.py`，14 个 `@triton.jit` 核）

所有算子均通过 `@torch.library.custom_op` + `.register_fake` + `.register_autograd` 完整注册，原生兼容 Eager CUDA（BF16 / FP16 / FP32）与 `torch.compile(..., fullgraph=True, dynamic=False)`，零图中断、零原子写冲突。

| 算子组 | Custom Op 名称 | 接入位置 | 前反向算法与数值安全设计 |
|---|---|---|---|
| **Op 1** | `dcpa::flash_win_graph_fwd` / `dcpa::flash_win_graph_bwd` | `cortical_moe.py`（`PreG1CorticalLayer` L1、`UnifiedWindowGraphCorticalLayer` L4/L6） | **前向**：在线 Softmax 仅保存紧凑 `LSE [P, S, H]` FP32（较 265 列矩阵省 **>99%** 激活显存）。**反向**：先算 $D_i = \sum_d dO_{i,d} O_{i,d}$；Pass 1（Query 并行）计算精确 `dQ`、`dScores_g`、`dV_g` 及每块局部 `dSink_part`（配 `reset_to_zero=["dsink_part_ptr"]`）；Pass 2（KV 并行，仅遍历 `[k, k+W]` 查询块）无原子计算 `dK`、`dV`。对 `scores_g` 做 `tl.maximum(sg, -1.0e20)` 防护避免 `-inf` 产生 `NaN`。 |
| **Op 2** | `dcpa::flash_copy_ring_fwd` / `dcpa::flash_copy_ring_bwd` | `copy_ring.py` (`HolographicCopyRing.forward`) | **关键数学处理**：CopyRing 输出 $f_{\text{copy}} = \frac{1}{H}\sum_h O_h$，Softmax 反向标量必须是**逐头** $D_{h,q} = \sum_k P_{h,q,k}(dO_h \cdot V_k)$ 而不能用均值 $f_{\text{copy}}$ 点积替代。Pass 1 通过 Sub-pass A 算精确 `D_h` 与 `dSink_part`（`reset_to_zero=["dsink_part_ptr"]`），Sub-pass B 算 `dQ`，**无需物化 `[P, S, H, d_s]` 逐头激活**；Pass 2 跨 `H` 头无原子累计 `dK` 与共享 `dV` (`f_stem`)。 |
| **Op 3** | `dcpa::fused_cosine_ce_fwd` / `dcpa::fused_cosine_ce_bwd` | `sgsc.py` (`SGSCFlat.forward`)、`pmd.py` (`PMDFlat.forward`)、`model_flat.py` (`DCPAModelFlat.forward`) | 针对 `V=256` 字节词表将 $V$ 分为 `8 × 32` 块（T4 上 SMEM ≤ 16 KB），片上完成行 L2 归一化 $\hat{h} = h/\sqrt{\|h\|_2^2 + \epsilon_h}$、$\hat{w} = w/\sqrt{\|w\|_2^2 + \epsilon_w}$、温度缩放与在线 Softmax CE，仅输出 `[N]` FP32 `ce` 与 `lse`，**零 `[P, T, 256]` HBM 分配**。反向 Pass 1 算精确 `dH`（使用精确行 L2 雅可比 $\text{inv}_h(g_{\hat{h}} - \hat{h}\langle g_{\hat{h}}, \hat{h}\rangle)$）及局部 `dTemp_part`（`reset_to_zero=["dtemp_part_ptr"]`）；Pass 2 按 Split-K（最多 32 splits，仅占 6.3 MiB 临时缓冲）无原子归约 `dW_n` 后套用精确行 L2 雅可比得 `dW`。`SGSCFlat` 与 `PMDFlat` 均严格采用 `h_eps=1e-2, w_eps=1e-6`。 |
| **Op 4** | `dcpa::fused_rmsnorm_fwd/bwd`、`dcpa::fused_masked_swiglu_fwd/bwd`、`dcpa::fused_moe_unperm_res_fwd/bwd` | `rmsnorm.py`、`cortical_moe.py` (`DecoupledPluggableMoE`) | 训练/编译态 RMSNorm（Split-K 64 路无原子归约 `dW`，指针步进免除循环内 `.to(tl.int64)`）；NaN-safe Masked SwiGLU 反向在非活跃行跳过访存并输出严格 `0.0`（免疫 `_grouped_mm` 尾部 NaN）；MoE Unpermute 反向利用 `inv_perm` 双射属性每槽独立写回 `dY_raw[pos]` 与行归约 `dG_base[n, k]`，全程零原子操作。 |
| **Op 5** | `dcpa::static_lif_discrete` | `static_grid.py` (`static_lif_scan` 内部 `with torch.no_grad():`) | 1 CTA/lane 单遍顺序运行 UTF-8 延续状态机、`max_seg_len=16` 硬顶、文档边界强制复位与阈值脉冲发射，替代 16 步滑窗 + `log2(T)` 轮 `scatter_add`/`gather` 指针倍增。布尔掩码经 `uint8` 传递规避 Triton `i1` 写入坑；可微膜电位 `v_tilde` 仍沿用既有 4 步分段仿射扫描，梯度链路零变化。 |

### 3.2 `return_logits: bool = True` 渐进式接线策略

- `SGSCFlat.forward`、`PMDFlat.forward`、`DCPAModelFlat.forward` 全部新增 `return_logits: bool = True`（默认行为 100% 向后兼容所有既有单测与 `visual_probe.py`）。
- 当 `return_logits=False` 时，`SGSCFlat` 与 `PMDFlat` 直接调用 `fused_cosine_linear_ce`，`prior_logits` / `byte_logits` 返回 0 字节占位张量 `shape=(0, 0, 256)`，单微批立省 **268 MiB** FP32 Logits 显存与双向 HBM 流量。
- `train/train_flat.py` 在**训练循环**与 **`evaluate_val_bpc`** 均统一传入 `return_logits=False`，保证 `torch.compile` 在整个训练周期中只编译一份静态图（避免 eval 时因参数分支不同触发二次重编译）。

### 3.3 `scan.py` `BLOCK_D` 缓存行对齐调优

- `dcpa-train-py/dcpa/ops/scan.py` (`_select_diag_block_d`)：将 `D >= 128` 时的 `BLOCK_D` 从 `16`（64B 半缓存行）提升至 `32`（`32 × 4B = 128B` 满缓存行合并访存），对 Flat v3.3 的 `d_s = 192`（6 个 tile 替代 12 个）和 `d_s = 256`（8 个 tile 替代 16 个）直接将 3-Pass 对角扫描 CTA 数量减半；同时保留 `D = 64` 为 `16` 以维持单遍 Regime 1 SM 占用率。

### 3.4 训练循环异步 H2D 预取与调度控制

- **`utils/device.py` 新增 `AsyncBatchPrefetcher`**：
  - CUDA 下创建独立 `torch.cuda.Stream`，通过 `prefetch(fetch_cpu_fn)` 在 GPU Backward 执行期间并行拉取下一微批并异步 H2D 传输；`pop_or_fetch` 通过 `cur_stream.wait_stream(copy_stream)` 同步并对 `StaticGridBatch` 内全部 CUDA 张量递归执行 `record_stream(cur_stream)` 防止显存分配器过早复用。
  - CPU / MPS（或 `enabled=False`）下为空操作直通；全部 `torch.cuda.*` 封装在 `utils/device.py`，严格维持 `train/train_flat.py` 的 Iron Law #1。
- **`train/train_flat.py` 新增 CLI / YAML 参数**：
  - `--compile-mode {default, reduce-overhead}`（默认 `default`）：透传给 `model.enable_compiled_submodules(..., mode=eff_compile_mode)`，支持在静态网格上按需开启 Inductor CUDAGraphs。
  - `--watchdog-sync-every N`（默认 `1`）：当 `N > 1` 且处于 BF16 稳态（非 warmup、非阶段切换前 50 步、非 FP16、非日志/评估/保存步）时，跳过中间步的阻塞 `.item()` 同步，保持 GPU 命令队列满载；一旦进入任何风险窗口或保存边界仍 100% 强制执行全量健康检查。

---

## 四、理论 Roofline 收益汇总（待云端实测校准）

> [!NOTE]
> 以下加速倍率为基于 HBM 读写字节数缩减与 Kernel Launch 合并的 Roofline 理论估算区间，实际倍率取决于具体 GPU 的 HBM 带宽/算力比（T4 / L4 / A100 / H100 / Blackwell）以及是否开启 `torch.compile`；请以第八节云端实测数据为准。

| 场景 | 核心受益项 | 理论端到端提速 | 理论峰值显存变化（`P=32, T=4096, S=640`） |
|---|---|---|---|
| **Stage 1 Sensory 训练**（SGSC + PMD） | `fused_cosine_ce` (`return_logits=False`) + `static_lif_discrete` + `scan.py BLOCK_D=32` + `AsyncBatchPrefetcher` | **~1.4× – 1.8×** | **-268 MiB+**（消除双份 `[P, T, 256]` FP32 Logits） |
| **Stage 2–3 Cortex 训练**（8L/16L/20L + G1/G2 + CopyRing） | Op 1 Flash L1/L4/L6 + Op 2 Flash CopyRing + Op 3 Cosine-CE + Op 4 RMSNorm/MoE + Op 5 LIF + 异步预取/降频 Watchdog | **~1.25× – 1.55×**（叠加 `compile`） | **-0.9 GiB – 1.6 GiB**（消除 `2W` KV 拷贝、265 列 Softmax 激活与双份 134 MiB Logits） |
| **Stage 4 Hippocampus 训练/推理** | 2 槽驱逐紧缩（闭式 2×2 WY + 64×64 表达求解 + 4× 缩减 DG）+ 消除 `buf_delta` 32× 全拷贝 + G2 chunk 权重提升 | 海马体子模块 **~3× – 6×**；整步 **~1.4× – 2.2×** | 海马体块工作集 **-60% – 75%** |
| **全量推理 Forward（eval / no_grad）** | Kernels 1–5 原地融合 + Stage 4 2 槽紧缩 + 纯 PyTorch 修复 | **~1.5× – 2.4×** | 临时激活峰值 **-40% – 60%** |
| **单文档流式 Decode** | SGSC 非脉冲步跳过 ~90% 读出 + CopyRing `push_ring_inplace` + K1/K2/K5 原地核 | **~1.8× – 3.0×** | 零 `torch.cat` 环分配抖动 |

---

## 五、离线静态审计提前捕获并修复的关键风险（Reviewer 重点核查）

在无实机 CUDA 条件下，我们编写了自动化 AST 编译器合规门禁（`tests/test_triton_fused_fallback_and_ast.py::test_triton_kernels_static_ast_audit`）并逐行人工复审，提前拦截并修复了以下 6 类高隐蔽性缺陷：

1. **`@triton.autotune` 多 `BLOCK_M` 配置污染部分归约缓冲**：`_flash_win_graph_bwd_dq_kernel`、`_copy_ring_bwd_dq_dh_kernel`、`_cosine_ce_bwd_dh_kernel` 均向定长 `dsink_part_ptr` / `dtemp_part_ptr` 按 `pid_m` 写入局部和。若 Config 1（`BLOCK_M=16`）写了 `0..39` 而 Config 2（`BLOCK_M=32`）只写 `0..19`，尾部 `20..39` 会残留 Config 1 的脏值导致 `dSink`/`dTemp` 错误。**修复**：全部补齐 `reset_to_zero=["dsink_part_ptr"]` / `reset_to_zero=["dtemp_part_ptr"]`，并纳入 AST 审计校验参数名合法性。
2. **循环变量调用 `.to(tl.int64)` 编译崩溃风险**：Triton 中 `for` / `while` 标量循环变量在部分版本中保持为 Python `int`，调用 `.to(tl.int64)` 会直接抛出 `AttributeError`。**修复**：`_rmsnorm_bwd_kernel` 改用 64-bit 起始指针 + 循环内 `+= stride` 步进；`_static_lif_discrete_kernel` 改用 64-bit `base + t + offs0`（`t <= 65536` 不溢出 int32）；AST 审计新增禁止对 `for` 循环变量调用 `.to()` 的硬规则。
3. **海马体训练态原地写 `buf_k_idx[:, s_loc]` 触发 Autograd 版本错误**：原地修改被 `.gather()` 保存的索引张量在反向时报错 `version 16; expected 15`。**修复**：`grad_on=True` 时一律用 step-list + 块尾 `torch.stack`，原地写严格限定 `not grad_on`。
4. **Triton `tl.store` 写入 `torch.bool` (`i1`) 跨版本兼容坑**：不同 Triton 2.x/3.x 版本对 `i1` 指针写入行为不一致。**修复**：`_static_lif_discrete_op` 内部全部经 `uint8` 读写，返回时零开销转 `.bool()`。
5. **`scores_g` 传入 `-inf` 导致 `sg - lse` 生成 `NaN`**：**修复**：Op 1 前反向对 `scores_g` 施加 `tl.maximum(sg, -1.0e20)`，且所有反向 `tl.exp` 均采用 `tl.where(valid_tile, tl.exp(tl.where(valid_tile, s_ij - lse, -1.0e20)), 0.0)` 双重防护。
6. **Triton 2.x / 3.x API 漂移与原地 Kernel autotune 污染**：统一封装 `_tl_dot_safe` 自动适配 `input_precision="ieee"`（Triton 3.x）与 `allow_tf32=False`（Triton 2.x）；禁用 `tl.rsqrt`/`tl.clamp`/`tl.math.tanh` 和 0D `tl.zeros(())`；所有 `inplace` 核强制声明 `restore_value`；AST 审计自动核对 **全部 32 个 `@triton.jit` 核与 30+ 处 `kernel[grid](...)` 调用点**的参数个数与 autotune 键零冲突。

---

## 六、修改文件逐项索引（Code Review 导航地图）

| 文件路径 | 变更行数 | 核心改动与 Review 关注点 |
|---|---|---|
| `dcpa-train-py/dcpa/ops/triton_fused.py` | `+2499`（新增） | 推理融合核 Kernels 1–5（18 个 `@triton.jit` 核）+ 双后端封装 + 全局开关 `triton_fused_override` |
| `dcpa-train-py/dcpa/ops/triton_train_ops.py` | `+2902`（新增） | 训练/编译融合 `torch.library.custom_op` 套件 Ops 1–5（14 个 `@triton.jit` 核 + `register_fake` + `register_autograd`） |
| `dcpa-train-py/dcpa/ops/__init__.py` | `+61` | 统一导出推理与训练融合算子封装 |
| `dcpa-train-py/dcpa/ops/rmsnorm.py` | `+45 / -7` | `RMSNorm` 接入训练 `fused_rmsnorm_autograd` 与推理 `fused_rmsnorm*` 原地/残差核 |
| `dcpa-train-py/dcpa/ops/rope.py` | `+77 / -11` | `apply_concept_rope_2d` / `apply_holographic_rope` 增加 `inplace` 参数；新增 `gather_and_apply_holographic_rope` |
| `dcpa-train-py/dcpa/ops/scan.py` | `+7 / -2` | `_select_diag_block_d(D)`: `D >= 128 -> 32`（128B 缓存行对齐），`D < 128 -> 16` |
| `dcpa-train-py/dcpa/ops/static_grid.py` | `+71 / -53` | `static_lif_scan` 内部 `no_grad` 离散路径优先调用 `fused_static_lif_discrete`，保持 AST 红线洁净 |
| `dcpa-train-py/dcpa/interfaces.py` | `+1` | `ScatterBridgeOut` 新增可选字段 `prior_ce: Optional[torch.Tensor] = None` |
| `dcpa-train-py/dcpa/modules/sgsc.py` | `+91 / -22` | `SGSCFlat.forward` 填充 `prior_ce`、支持 `return_logits=False` 走 `fused_cosine_linear_ce`；`step_streaming_byte` 非脉冲步跳过读出；RoPE 原地标志 |
| `dcpa-train-py/dcpa/modules/pmd.py` | `+25 / -11` | `PMDFlat.forward` 使用 `gather_and_apply_holographic_rope` 并支持 `return_logits=False` 走 `fused_cosine_linear_ce` |
| `dcpa-train-py/dcpa/modules/copy_ring.py` | `+47 / -15` | 接入 Flash CopyRing（训练/推理双轨）、PyTorch 路径迁至 Tensor Core、新增 O(1) `push_ring_inplace` |
| `dcpa-train-py/dcpa/modules/cortical_moe.py` | `+293 / -103` | L1/L4/L6 接入 Flash Window+Graph+Sink（训练/推理双轨）；MoE 接入 Masked SwiGLU & 无原子 Unpermute-Residual；深层非 ckpt 路径提升单次 `build_graph_kv` |
| `dcpa-train-py/dcpa/modules/graph_carrier.py` | `+227 / -123` | `step_single` 接入 K5 融合更新、`prepare_step_context` 权重提升、输出 `evict_pair` 供海马体 2 槽紧缩 |
| `dcpa-train-py/dcpa/modules/hippocampus_flat.py` | `+558 / -157` | 实现 `compact_two_slot`（闭式 2×2 WY 求解 + 动态 `K_w` 表达三角求解 + 4× 缩减 DG）、消除 `buf_delta` 32× 全拷贝、接入 `chunk_context` |
| `dcpa-train-py/dcpa/model_flat.py` | `+62 / -33` | `_G2CarrierStepAdapter` 透传 `emits_two_slot_eviction` 与 `chunk_context`；复用 `bridge.prior_ce`；透传 `return_logits`；流式接入 `push_ring_inplace` |
| `utils/device.py` | `+61` | 新增 `AsyncBatchPrefetcher` + 递归 `record_stream`（Iron Law #1） |
| `train/train_flat.py` | `+120 / -38` | 拆分 `next_batch_cpu` 接入 `AsyncBatchPrefetcher`；训练与 `evaluate_val_bpc` 传 `return_logits=False`；新增 `--compile-mode` 与 `--watchdog-sync-every` |
| `scripts/benchmark_triton_kernels.py` | `+1254`（新增） | 云端一键精度（推理 K1–5 + 训练反向梯度 Ops 1–5 + Hippocampus 2-slot + E2E）与 Roofline 延迟/带宽/显存压测脚本 |
| `tests/test_triton_fused_fallback_and_ast.py` | `+790`（新增） | 本地 macOS 零 CUDA 门禁：双模块 Triton AST 静态审计、CPU/MPS 回退、海马体 2 槽前反向、`return_logits=False` 梯度、预取器与 Iron Law #1 测试 |

---

## 七、新增开关、参数与默认值速查

| 位置 | 开关 / 参数 | 默认值 | 用途与回退说明 |
|---|---|---|---|
| 环境变量 | `DCPA_TRITON_FUSED` | `"1"`（启用） | 设为 `"0"` / `"false"` 可在云端零改代码一键关闭全部 Triton 融合核（推理+训练），用于线上排障或 A/B 对比 |
| `dcpa.ops.triton_fused` | `triton_fused_override(bool)` | — | 线程/上下文局部临时开关，供 benchmark 与精度对比测试使用 |
| `SGSCFlat` / `PMDFlat` / `DCPAModelFlat` | `return_logits: bool` | `True` | 默认保留完整 `[P, T, 256]` Logits 保证旧测试/探针兼容；`train_flat.py` 显式传 `False` 激活融合 Cosine-CE 省 268 MiB |
| `HippocampusFlat` | `compact_two_slot: Optional[bool]` | `None`（自动检测 `carrier_step_fn.emits_two_slot_eviction`） | 传 `False` 可强制回退稠密 `K`-slot 路径做 A/B 数值校验 |
| `train/train_flat.py` | `--compile-mode` | `default` | 可选 `reduce-overhead` 开启 Inductor CUDAGraphs |
| `train/train_flat.py` | `--watchdog-sync-every` | `1` | 默认每步检查（完全兼容旧行为）；BF16 稳态可设 `10` 去除每步 GPU->CPU 同步气泡（warmup / 阶段切换前 50 步 / FP16 / 保存步强制回退为每步检查） |

---

## 八、验证现状与云端实机验收 Checklist

### 8.1 本地 macOS 已通过验证（CPU + MPS + Rust，未运行任何 CUDA 命令）

- **全量 Flat v3.3 单测**（`pytest -v tests/test_triton_fused_fallback_and_ast.py tests/test_flat_*.py`）：**64 / 64 PASSED**
  - `test_triton_kernels_static_ast_audit`：通过（覆盖 `triton_fused.py` 18 核 + `triton_train_ops.py` 14 核 + 全部 launch 参数校验 + `train_flat.py` 零裸 `torch.cuda.*` 审计）
  - `test_ws2_mps_inductor_fullgraph_compile` & `test_compile_fullgraph_carrier_chunk_and_cortical_stack`：通过
  - `test_ws2/ws3/ws4/ws5` 全部既有 AST 红线审计：通过
  - `test_model_return_logits_false_exact_loss_and_grad_parity`（`sensory` & `cortex`）：全参数梯度差 `< 1e-4`，通过
  - `test_hippocampus_two_slot_compaction_forward_and_backward_parity`：前向 `< 1e-5`、反向 `< 1e-4`，通过
  - `test_rust_no_std_workspace_and_gate6_flat_plus_sleep_daemon`（Gate 6）：`0 allocs/byte`、`max_abs_err <= 1.3e-6`、`0.0` 插件漂移，通过
- **端到端训练烟测**（`train/train_flat.py --config configs/v3/dcpa_flat_48m_v3.yaml --smoke --resume none --watchdog-sync-every 2 --compile-mode default`）：4 步完整跑通 `sensory -> cortex -> hippocampus -> full` + `val_bpc` + checkpoint + Rust 导出，**PASS**。

### 8.2 云端 NVIDIA GPU 合并前实机验收清单（Reviewer 执行）

请在云端 GPU 实例（建议至少覆盖 **1 张 BF16 卡如 L4/A100/H100**，以及可选 **1 张 Turing T4 FP16/FP32**）拉取分支后依次执行：

```bash
git fetch origin && git checkout perf/triton-fused-kernels && git pull

# 1. 全套推理 K1-5 + 训练反向梯度 Ops 1-5 数值等价性校验 + 48M / 206M 端到端压测
python scripts/benchmark_triton_kernels.py --preset 48m --dtype bf16 --json-out bench_48m_bf16.json
python scripts/benchmark_triton_kernels.py --preset 206m --dtype bf16 --iters 30 --json-out bench_206m_bf16.json

# (可选：若在 T4 上测试，自动回退 fp16 压测并校验 fp32 + fp16 全量前反向梯度)
python scripts/benchmark_triton_kernels.py --preset 48m --dtype fp16 --json-out bench_48m_t4.json

# 2. 验证真实训练器在 torch.compile(default / reduce-overhead) + AsyncBatchPrefetcher 下 10 步零图中断、零 NaN
python train/train_flat.py --config configs/v3/dcpa_flat_48m_v3.yaml \
  --resume none --total-steps 10 --compile-mode default --watchdog-sync-every 5 \
  --local-cache-dir /tmp/dcpa_verify_default

python train/train_flat.py --config configs/v3/dcpa_flat_48m_v3.yaml \
  --resume none --total-steps 10 --compile-mode reduce-overhead --watchdog-sync-every 5 \
  --local-cache-dir /tmp/dcpa_verify_cudagraph

# 3. 验证一键回退开关 DCPA_TRITON_FUSED=0 正常生效
DCPA_TRITON_FUSED=0 python train/train_flat.py --config configs/v3/dcpa_flat_48m_v3.yaml \
  --resume none --total-steps 4 --local-cache-dir /tmp/dcpa_verify_fallback
```

**合并门槛（Pass Criteria）**：
- [ ] `benchmark_triton_kernels.py` 末尾输出 `ALL CORRECTNESS ASSERTIONS PASSED.`（含推理 K1–5、`Train.Op1`–`Op5` 全部反向梯度与 `static_lif_scan` 脉冲 bit-exact 校验）。
- [ ] `Train Fwd+Bwd (Stage 1 sensory)` 与 `Train Fwd+Bwd (Stage 2-3 cortex)` 均呈现正向加速且峰值显存显著下降（`ΔVRAM < -250 MiB`）。
- [ ] `train_flat.py` 在 `--compile-mode default` 下 10 步 `loss` / `grad_norm` 有限且与 `DCPA_TRITON_FUSED=0` 同 seed 初始步 loss 对齐。
- [ ] 若 `--compile-mode reduce-overhead` 在目标 PyTorch/Triton 版本上出现 CUDAGraph 显存复用告警，记录并在 YAML 维持默认 `compile_mode: default`（不影响其余全部融合核收益）。
