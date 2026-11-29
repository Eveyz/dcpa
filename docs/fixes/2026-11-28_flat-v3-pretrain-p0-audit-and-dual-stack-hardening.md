# 2026-11-28 · DCPA-Flat v3.3 大训前 P0 数学/架构审计修复与双栈吞吐加固简报

- **日期**：2026-11-28
- **分支**：`feat/dcpa-flat-v3-3`
- **关联提交**：`01fa1df`–`4ae46a1`（数据管线 HF 5.x 校验、流式 Drive 打包解压与 `My Drive/dcpa_flat` 路径隔离）、`504998f`（第一轮 P0 审计与双栈加固）、`c6dd924` / `a73b46f`（第二、三轮交叉审计补漏）、`03b9bb6` / `679aff0`（免费 T4 预演：Colab Cell 4/5 路径与日志修补、WS-3 插件零漂移单测同批对齐消除 MKL 1-ULP 差）、`9cf1636`（第四轮 6 项纯 Python 排雷）、`815fc07`（第五轮显存悬崖与双栈快照修复）、`50ee4bf`（第六轮封版收口 5 项）、`33a1c34`（OOV 800B 探针因果相位对齐与 Colab Cell 5 裁决单补齐）、`02e6967`（第七轮 `grouped_mm`/L4 重算拆块/Rust 环复位收口）及本轮第八轮深层 Dense-MoE（300M-16L / 650M-20L）与 2 层细粒度 Checkpoint 提交
- **背景**：在正式租用 Colab RTX Pro 6000 / A100 启动 `killgate_5k` 与 `206M` 长程预训练前，对 DCPA-Flat v3.3 Python 训练栈与 Rust `no_std` 推理栈做了一次端到端独立审计与二次复核，集中清除会导致表征坍缩、错位绑定、死参数、显存/算力空转以及门控对比失真的 P0/P1 隐患。
- **原则**：所有涉及前向语义的改动均同步落地至 Rust `no_std` 引擎（保持 `0 allocs/byte`、`BrainSnapshotV3` 字节布局零膨胀、Gate 6 双栈对齐 `max_abs_err <= 1.5e-6`），并严格执行 5 条实现级护栏防止修旧 Bug 引入新 Bug。

---

## 一、问题根因与边界取舍

### 1. 必须在大训前清除的 P0/P1 根因
1. **JEPA 自监督分支平凡坍缩与伪 EMA 腐化**：原 `self.jepa_norm` 带可学习仿射权重并同时作用于预测端 `jepa_hat` 与目标端 `jepa_tgt`，在 `weight_decay=0.05` 与预测梯度夹击下会被压向 `0` 导致 `seg_jepa_err -> 0`（连带污染不确定性头 `u_n` 回归目标）；原 `jepa_target_online` 挂在实时 `x3` 上且 `RMSNorm` 径向梯度恒为 `0`，在 WD 下只会指数衰减直至触碰 `eps` 噪声，白占 ~1.18M 参数（206M）。
2. **优化器 Weight Decay 错伤一维参数与初始态**：`parameter_groups()` 曾将全部 `RMSNorm`、偏置、门控标量及图载体初始槽/边放进 `weight_decay=0.05`，长程训练会缓慢侵蚀归一化尺度与门控偏置。
3. **SGSC 单字节编码缺少局部 N-gram 感受野**：仅用单字节查表直接进入对角扫描，UTF-8 多字节汉字（3B）与代码标识符前缀缺少低层局部组合能力。
4. **G2 → 海马体槽位归属错配与死参数**：`ContractiveGraphCarrier.step_single` 未向海马体透传真实写入槽 `slot_star` 与合并对 `(win_i, win_j, merge_active)`，导致资格迹更新与实际图合并解耦；`HippocampusFlat.f_prec_cort` 无下游消费，属纯死参数；`rho_out = sigmoid(alpha_out * (g_sem - theta_out))` 在海马体空表（`g_sem == 0`）时仍保留非零底噪；内层 $K \le 8$ 三角求解在每块调用通用 `solve_triangular` 开销过高。
5. **Cortical 窗口注意力降回 FP32 + 精修门控硬阶跃**：`PreG1CorticalLayer` 将 `Q @ K^T` 与 `Attn @ V` 整个包在 `fp32_island` 中，损失 BF16 Tensor Core 吞吐；L7–L8 门控 `sigmoid(u_n - tau) * (u_n > tau)` 在阈值 `u_n = tau` 处存在 `0 -> 0.5` 不连续跳变；`206M/650M` 使用 `n_heads=8` 导致 `d_head=96/128` 不统一。
6. **训练器/Killgate/插件工程瓶颈与对比偏差**：
   - `train_flat.py` 存在每步双次 GPU 同步、DataLoader 单进程无 `pin_memory`、子模块未启用 `torch.compile`、`grad_accum > 1` 仅用最后 micro-step 的 `expert_counts` 更新 MoE 负载偏置、阶段切换冷启动无微热身及 `cap_mix_prob` 阶跃切入。
   - `run_flat_killgate_5k.py` 启动时预加载全量 5,800 个 batch 占满显存、缺少 CUDA BF16/compile、Run A 基线未与 Run C 对齐 padding 掩码与逐泳道 `lang_ids`、未拆分 `val_en_zh` 与 `val_code`、日志缺 `steady_kb_s` / `overflow_byte_ratio`。
   - `train_plugin.py` 采集隐状态原型时未按 `sample_mask` 过滤 lane 尾部 padding 段。

### 2. 经复核明确**不做**或**延后**的项目
- **拒绝将 `charge_e` 回灌进 `PMD.x_in`**：`charge_e` 依赖前序 `m_seq` 累积耗电，回灌会构成跨步非线性闭环并破坏 `parallel_diag_scan` 并行扫描；改为将 `lambda_halt` 从 `1.0` 下调至 `0.2` 消除梯度抢占。
- **保留 `x_seed = x3_prev` 不强换 `c_fused_prev`**：避免 Stage 3 → Stage 4 切入海马体时主干残差分布跳变。
- **延后至 `killgate_5k` / 底座训练后**：多卡 DDP、自回归 `chat-flat`、Rust 环缓存与 BF16 权重格式、多轮离线睡眠回放（均不影响单卡底座数学语义与权重布局）。

---

## 二、修复清单（做了什么）

### 1. JEPA 无参数 Unit-RMSNorm 与精修前难度解耦（护栏 #1）
- **`dcpa-train-py/dcpa/model_flat.py`**：
  - 删除 `jepa_target_online`、`jepa_target_ema`、`jepa_norm` 与 `_sync_jepa_ema`。
  - 实现无仿射参数 `_unit_rmsnorm(x)`（保持 $\|x\|_2 = \sqrt{D}$，避免 `F.normalize` 配合 `.pow(2).mean(-1)` 导致损失被除以 $D=768$ 缩小近千倍），使 `loss_jepa` 与 `seg_jepa_err` 稳定在 `O(1)` 量级。
  - `seg_difficulty` 里的 JEPA 误差项改用 L7–L8 精修前的 `z_hat_6` 计算，切断精修对不确定性目标的负反馈。

### 2. 优化器 5 组拆分与 Weight Decay 严格免除
- **`dcpa-train-py/dcpa/model_flat.py`**：
  - 重写 `parameter_groups()`：全部 `ndim < 2` 参数（`RMSNorm` 权重、偏置、门控标量等）以及 `init_slots_raw`、`init_edges_raw`、`sgsc.conv_w` 强制归入 `weight_decay = 0.0` 分组；所有分组显式附带 `"base_lr"` 键供余弦调度与阶段微热身精确缩放。

### 3. SGSC 文档隔离 `k=3` 因果深度可分离卷积（护栏 #2，Python + Rust 同步）
- **`dcpa-train-py/dcpa/modules/sgsc.py`**：
  - 新增 `conv_w [3, d_s]`，初始化为 `[1, 0, 0]`（零改动初始方差）。
  - 批前向禁用裸 `nn.Conv1d(..., padding=2)`（会令同一泳道内相邻两篇独立文档跨界污染），改用 `scan_reset` 严格掩码的 `t, t-1, t-2` 三阶移位加权，确保跨文档泄漏恒为 `0.00e+00`。
  - `SGSCFlatStreamState.prev2_bytes` 初始化改为哨兵 `[-1, -1]`，保证 `t=0, 1, 2...` 单步流式与批处理完全对齐。
- **`dcpa-core-rs/src/flat/{state.rs, weights.rs, engine.rs}`**：
  - `FlatSgscState::new/reset` 将 `prev2_bytes` 置为 `[-1, -1]`（不改变 `BrainSnapshotV3` 任何字节偏移或大小）。
  - `FlatWeights` 加载 `sgsc.conv_w`（删除已移除的 `hip_f_prec_cort_w/b`）。
  - `DcpaFlatEngine::sgsc_ingest_byte` 同步执行基于 `prev2_bytes` 哨兵保护的三阶加权。

### 4. G2 → 海马体真实槽归属、去死参数、幂零逆与平滑 `rho_out`（护栏 #3，Python + Rust 同步）
- **`dcpa-train-py/dcpa/modules/graph_carrier.py`**：
  - `step_single` 新增 `return_slot_info: bool = False`，输出精确的 `{slot_assign, win_i: u_star, win_j: v_star, merge_active}`（`u_star = min(win_i, win_j)`、`v_star = max(win_i, win_j)`，排除固定 Slot-0）；`DCPAModelFlat._g2_carrier_step_adapter` 透传 `return_slot_info=True`。
  - 新增 `enable_compiled_chunk` / `disable_compiled_chunk` 支持块级 `torch.compile`。
- **`dcpa-train-py/dcpa/modules/hippocampus_flat.py`**：
  - 移除死参数 `f_prec_cort`，`_compute_pi_cort` 返回 `torch.ones_like(c_slow, dtype=torch.float32)`。
  - 仅在理解侧内层 $K \le 8$ 块内（`L` 严格幂零，$L^8 = 0$）用精确无回代恒等式 $(I+L)^{-1} = (I-L)(I+L^2)(I+L^4)$ 替换 `solve_triangular`；表达侧 `[P, 256, 256]` 严格保留 `torch.linalg.solve_triangular`。
  - `rho_out` 改为 `g_sem * torch.sigmoid(alpha_out * (g_sem - theta_out))`（`g_sem == 0` 时严格等于 `0.0`），并同步更新 `model_flat.py` 流式路径与 `tests/test_flat_ws4_hippocampus.py` 教科书参考实现。
- **`dcpa-core-rs/src/flat/{state.rs, engine.rs}`**：
  - `FlatScratchPool` 新增 `car_slot_star`、`car_win_i`、`car_win_j`、`car_merge_active`，`step_carrier_single` 与 `step_segment` 同步执行精确的 `car_merge_active` 合并继承与 `car_slot_star` 归属更新，以及 `g_sem * sigmoid(...)` 的 `rho_out` 公式。

### 5. Cortical BF16 窗口注意力、平滑 L7–L8 门控与统一 `d_head = 64`（护栏 #4）
- **`dcpa-train-py/dcpa/modules/cortical_moe.py`**：
  - `PreG1CorticalLayer` 将 `Q @ K^T` 与 `Attn @ V` 移出 `fp32_island`，运行在原生 BF16 Tensor Core 上，仅掩码与 `softmax` 保留 FP32。
  - L7–L8 门控替换为连续平滑死区 `tanh(2.0 * F.relu(u_n - tau))`（训练、评估、流式及 Rust `engine.rs` 的 `tanhf(2.0 * (u_n - tau_think))` 全部对齐）。
- **`dcpa-train-py/dcpa/interfaces.py` & `configs/v3/dcpa_flat_{48m,206m,650m}_v3.yaml`**：
  - `lambda_halt: 1.0 -> 0.2`。
  - `flat_206m`: `n_heads: 8 -> 12`（`D=768 -> d_head=64`，CopyRing `d_s=192 -> d_k=16`）；`flat_650m`: `n_heads: 8 -> 16`（`D=1024 -> d_head=64`）；Rust `config.rs` 原生兼容无需改动。
  - `dcpa_flat_48m_v3.yaml`、`dcpa_flat_206m_v3.yaml` 开启 `hardware.compile_chunks: true`。

### 6. 训练器、Killgate 与插件校准加固（护栏 #5）
- **`dcpa-train-py/dcpa/model_flat.py` & `train/train_flat.py`**：
  - 新增 `enable_compiled_submodules()` / `disable_compiled_submodules()`；checkpoint 保存统一使用 `get_clean_state_dict(model)`（恢复时防御性剥离 `_orig_mod.` 前缀），并在权重导出与 Gate 验证前调用 `disable_compiled_submodules()`。
  - 接通 `build_static_grid_dataloader(num_workers, pin_memory)`（CUDA 自动启用 2–4 worker + `pin_memory=True` + `non_blocking=True` 异步 H2D）。
  - 移除每步双次 `synchronize()`（仅在日志/评估/保存边界同步）；`post_optimizer_step` 支持传入跨全部 `grad_accum` micro-batch 累积的 `expert_counts_override`。
  - 新增阶段切换后 500 步 `0.1 -> 1.0` 微热身以及每个阶段前 20% 窗口内 `cap_mix_prob` 线性爬坡。
- **`gates/run_flat_killgate_5k.py`**：
  - 改为流式 batch 迭代器（消除启动时 5,800 个 batch 预加载显存暴涨），开启 CUDA BF16 + 子模块编译并在 Gate B/E 前解包。
  - 对齐 Run A 与 Run C 的 padding `loss_weights` 掩码和真实逐泳道 `lang_ids`；拆分独立 `val_en_zh` 与 `val_code` 评估集；补齐 `Colab_DCPA_Flat_v3.ipynb` 所需的 `steady_kb_s` 与 `overflow_byte_ratio` 字段。
- **`dcpa-train-py/dcpa/train_plugin.py`**：
  - `_collect_layer_hidden_samples` 改用 `register_forward_pre_hook(..., with_kwargs=True)`，按 `sample_mask` 严格剔除无效尾段 padding 后再聚合原型与校准 `tau`。

---

## 三、新增 / 调整的参数与阈值速查（勿随意改动）

| 位置 | 参数 / 常量 | 默认值 / 条件 | 说明 |
| --- | --- | --- | --- |
| `dcpa/interfaces.py` | `DCPAFlatConfig.lambda_halt` | `0.2`（原 `1.0`） | 防止 PMD 停机惩罚过度抢占主语言梯度 |
| `dcpa/interfaces.py` & `configs/v3/` | `flat_206m.n_heads` / `flat_650m.n_heads` | `12` / `16`（原 `8`） | 统一 `d_head = 64` 适配 Tensor Core，CopyRing `d_k = 16` |
| `configs/v3/dcpa_flat_{48m,206m}_v3.yaml` | `hardware.compile_chunks` | `true` | CUDA 上启用子模块 `torch.compile`，保存/导出前自动解包 |
| `dcpa/modules/sgsc.py` & Rust `state.rs` | `SGSCFlat.conv_w` / `prev2_bytes` | `[3, d_s]` 初始化 `[1,0,0]` / `[-1,-1]` | 文档隔离 `k=3` 因果深度卷积，跨文档零泄漏 |
| `dcpa/modules/cortical_moe.py` & `engine.rs` | L7–L8 精修门控 | `tanh(2.0 * relu(u_n - tau_think))` | 阈值处连续无跳变，双栈位级公式一致 |
| `dcpa/modules/hippocampus_flat.py` & `engine.rs` | 表达侧 `rho_out` | `g_sem * sigmoid(alpha_out * (g_sem - theta_out))` | `g_sem == 0` 时严格为 `0.0`，消除空海马体底噪 |
| `dcpa/modules/hippocampus_flat.py` | 块内幂零逆阶数 | 仅用于理解侧 $K \le 8$ | 表达侧 `256×256` 严格保留 `solve_triangular` |
| `train/train_flat.py` | 阶段切换微热身 | `500` steps（`0.1 -> 1.0`） | 缓解 Stage 1→2 与 Stage 3→4 冷启动层梯度冲击 |
| `train/train_flat.py` | `cap_mix_prob` 爬坡期 | 阶段窗口前 `20%` 线性爬坡 | 防止控制字节分片阶跃切入引爆 `rho` |
| `train/train_flat.py` | CUDA `DataLoader num_workers` | `min(4, max(2, cpu_count // 2))` | 配合 `pin_memory=True` 与 `non_blocking=True` 消除喂数空泡 |

---

## 四、验证摘要

- **Rust `no_std` 与工作空间测试**：
  - `cargo check --no-default-features`（`dcpa-core-rs`）：**PASS**（0 warnings）
  - `cargo test --workspace`：**14/14 PASSED**
  - `cargo build --release`（`dcpa-cli` + `dcpa-sleep-daemon`）：**PASS**
- **Gate 6 双栈一致性与零分配验证（`gates/gate6_flat_v3_alignment.py`）**：
  - **PASS**：`heap_allocs = 0`；全部 17 个中间/输出张量 `cos_sim = 1.0000000`、`max_abs_err <= 1.192e-6`；插件零漂移与睡眠晋升验证通过。
- **5 条实现级护栏专项断言**：
  - **PASS**：`206M (H=12, d_head=64)` / `650M (H=16, d_head=64)`；WD 免除清单全绿；SGSC `k=3` 跨文档泄漏 `0.00e+00`、批/流差 `1.31e-06`；Unit-RMSNorm JEPA 初始 MSE `2.0625`（`O(1)` 量级）；`rho_out[0] == 0.0`。
- **Python 全量单元测试与冒烟验证**：
  - `pytest tests/test_flat_*.py`：**57/57 PASSED**（含同步参考实现后的 `tests/test_flat_ws4_hippocampus.py` 8/8）
  - `gates/run_flat_killgate_5k.py --smoke`：**PASS**
  - `train/train_flat.py --smoke`：**PASS**

---

## 五、二次交叉审计增量收尾（5k 门禁前必改项）

在 `504998f` 之后，针对第二轮深度复审确认的 4 组漏项与新发现的动力学不动点问题，完成了以下增量加固：

1. **`occ_relax = 0.995` + `full_gate_temp = 0.05` 根治 38 段静默抹除与“僵尸槽”不动点（Python / YAML / Rust 同步）**
   - 原 `occ_relax = 0.96` 会令未命中槽在 38 段（~360B）内跌破 `full_gate_center = 0.20` 被空槽分支静默覆盖且绕过海马体淘汰信号；调至 `0.995` 将寿命延长至 ~313 段（~3,000B）并保留归并打分器的时间新旧对比度。
   - **实测新发现**：单独把 `occ_relax` 调高至 `0.995` 时，原 `full_gate_temp = 0.10` 在 `min_free_rho = 0.603` 处仍保留 `1.75%` 的 Sigmoid 尾漏，正好与 `0.5%` 占用率衰减构成稳定不动点，持续向最冷槽混入随机向量并把范数压坍至解析值 `0.088`（5/15 随机种子在 512 步测试中触发 `< 0.15` 坍缩）。将 `full_gate_temp` 收紧至 `0.05`（最大斜率仍仅 `5.0`，尾漏降至 `0.033%`）后，15 个随机种子 × 512 步实测坍缩率从 `5/15` 降至 **`0/15`**，最差槽位范数由 `0.0762` 跃升至 **`0.6626`**。
   - 同步更新 [interfaces.py](../../dcpa-train-py/dcpa/interfaces.py)、4 份 `configs/v3/*.yaml` 与 Rust [config.rs](../../dcpa-core-rs/src/flat/config.rs)（一并补齐 Rust `default_lambda_halt = 0.2` 与 `flat_206m().n_heads = 12`）。

2. **`CorticalStackFlat` 方法级 `torch.compile` + 零同步精确有效段 `25%` 精修与第 75 百分位 `tau_think`**
   - 为 `CorticalStackFlat` 新增 `enable_compiled_methods()` / `disable_compiled_methods()`（独立编译 `_forward_pre_g1_impl` / `_forward_post_g1_impl` / `_forward_predict_and_refine_impl` 纯张量内核，零 `_orig_mod.` 键污染）并接入 `DCPAModelFlat.enable_compiled_submodules()`，补上占 GPU 算力 70%+ 的皮层编译缺口。
   - 训练态 `L7–L8` 保留静态 `k_ref = round(refine_frac * N_flat)`（绝不引入动态形状，也不因硬压 `0.17` 而在中文/代码高密段或 100% 有效单测中截断），在 GPU 上以零同步计算 `target_k = round(n_valid * refine_frac).clamp(1, k_ref)` 掩码 `sel_active = valid_sel & (arange(k_ref) < target_k)`，并用静态形状 1D `gather(0, (target_k - 1).unsqueeze(0))`（`fullgraph=True, dynamic=False` 原生零 unbacked symbol）更新精确的第 75 百分位 `tau_think`。

3. **`SGSCFlat` 断开 `s_ste_end` 伪梯度 + 嵌入/行归一化头 WD 豁免 + `StaticGridBatch.pin_memory()`**
   - [sgsc.py](../../dcpa-train-py/dcpa/modules/sgsc.py) 在 `norm_f(h_end + s_ste_end.detach() * agg)` 处断开残差尺度伪梯度，消除对 `theta_raw` / `log_temp_sgsc` 的噪声干扰。
   - [model_flat.py](../../dcpa-train-py/dcpa/model_flat.py) 将 `sgsc.{embed, w_out, lang_embed, style_embed}.weight` 纳入 `weight_decay = 0.0` 显式免除清单。
   - [interfaces.py](../../dcpa-train-py/dcpa/interfaces.py) 为 `StaticGridBatch` 补齐 `.pin_memory()`，真正激活 `DataLoader(pin_memory=True)` + `non_blocking=True` 异步 H2D。

4. **训练器与 `killgate_5k` 优化器/同步/微预热收口**
   - [train_flat.py](../../train/train_flat.py) 与 [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py) 统一启用 `AdamW(betas=(0.9, 0.95), fused=(device.type == "cuda"))`。
   - `train_flat.py` 将日志步双 `.item()` 合并为单次 `torch.stack(...).to("cpu")`，非日志 CUDA 步合并为单次 1 字节布尔归约并补齐 `grad_norm_t <= max_healthy_gn` 拦截（消除 9/10 步的 Watchdog 盲区）。
   - `run_flat_killgate_5k.py` 为 Run A / B / C 统一增加 200 步线性 LR 微预热（`0.1 -> 1.0`），并将 `opt` 构造前置到 `enable_compiled_submodules()` 之前。

5. **插件 `moe.norm` 度量空间对齐、`loss_rate` STE 纠偏与 `loss_var` 防缩放作弊（第三轮去重补漏，零 Rust/架构改动）**
   - [train_plugin.py](../../dcpa-train-py/dcpa/train_plugin.py)：`_collect_layer_hidden_samples` 显式先过 `mod.norm(x)` 再 L2 归一化（修复训练后 `norm.weight` 通道尺度分化导致原型/死区阈值与前向 `DecoupledPluggableMoE` 错位、破坏 Gate E 零漂移契约的隐患）；锚点采样改用全量收集（`max_per_layer=0`）消除前 1,024 截断盲区；默认锚点在 2 批固定网格内按泳道轮转铺满 `en / zh / formal / python / javascript` 5 个通用域（不增加耗时且不与 SQL 目标冲突）。
   - [model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)：`loss_rate` 改为直通估计 `spike_rate_ste = spike_rate_hard.detach() + (spike_rate_smooth - spike_rate_smooth.detach())`，消除 `tau_s=1.0` Sigmoid 尾部偏置导致的固定 16 字节退化。
   - [model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)：`loss_var` 改为作用在无参 `_unit_rmsnorm(x3)` 上，彻底封堵通过放大免 WD 的 `norm_l3_out.weight` 绕过方差铰链的漏洞。

### 留待 5k 门禁通过后、206M 五阶段大训前实施（不阻塞 5k 门禁）
- **Stage 4 海马体 35GB Autograd 显存炸弹排雷**：利用 `evict_weight` 严格仅 `(u*, v*)` 2 槽非零的数学性质，将理解侧缓冲与表达侧三角求解从 `K=8` 无损化简为 `2` 槽（显存降 4 倍、表达侧求解从 `256³` 降为 `64³`），叠加 `C=32` 块级 Checkpointing、删死张量 `prec_bu_seq`、以及 `is_assim` 保护高显著度 `elig_f`（同步 Rust `absorb_segment`）。
- **Stage 4 Window Dropout / 长距 Wug 混采** + **Stage 5 同步冻结 `sgsc.theta_raw` 与词干投影** + **Stage 4 海马体新解冻参数组 2x–3x LR 补偿**。

---

## 六、2026-11-29 上卡前实测专项排雷（6 项纯 Python 硬伤修复）

在切付费 GPU（L4 / A100 / RTX Pro 6000）跑 5k 门禁前，通过严格去噪实测审查定位并清除了以下 6 项确定性缺陷（全部纯 Python，零 Rust/权重格式改动）：

1. **修复 CUDA BF16 首步必崩（P0-1）** — [model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)
   - `with fp32_island(device):` 内 `self.jepa_pred(pred_out.z_hat)` 与 `self.jepa_pred(pred_out.z_hat_6.detach())` 显式补齐 `.float()`，彻底消除外层 BF16 autocast 切入 `cortex / hippocampus / full` 时的 `RuntimeError: BFloat16 != float`。
2. **修复 CUDA 导出截断破坏 `q_rot` 正交性与 Drive 漏传 `golden.safetensors`（P0-2）** — [train_flat.py](../../train/train_flat.py)
   - `export_flat_v3_and_golden` 固定 `export_dtype=torch.float32`，保住海马体正交投影矩阵 `q_rot/r_lex/r_sem` 精度与 Rust `dcpa-cli verify-golden-flat` `< 1e-5` 校验；Drive 同步清单补回 `"golden"`。
3. **补齐 5k Killgate 的 Run A 公平性与门禁裁决输出（P0-3）** — [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)
   - `_legacy_lane_inputs` 遮蔽内嵌文档拼接首字节 `doc_start_byte & (pos > 0)`；Run A 增加与 Run B/C 对等的 `eff_warmup` 步 `stage="A"` 同流预热并移除热循环每步 `.item()` 同步（省去 5,000 次阻塞 D2H）；JSON 报告新增 `gate_verdicts`（Gates A–E 达标布尔表）并断言非 NaN。
4. **修复 Colab `--resume auto` 重复喂首段语料与误触 500 步 LR 塌陷（P0-4）** — [train_flat.py](../../train/train_flat.py)
   - `_BatchStreamPool` 混入 `resume_salt = start_step * 9973` 使每次断点续训生成独立随机文档置换；`stage_enter_step` 改为 `resolve_stage_for_step(schedule, start_step).start_step`。
5. **扩大 `Carrier G1/G2` 检查点自动保护（P1-1，净省 ~30.2 GB）** — [train_flat.py](../../train/train_flat.py)、[run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)
   - `train_flat.py` 在 `hw.vram_gb < 45.0 or cfg.d_concept >= 768` 时自动开启 `use_checkpoint=True`（206M 在 A100 80G / RTX Pro 6000 96G 上净省 `30.16 GB` FP32 激活）；`run_flat_killgate_5k.py` 在 `< 45 GB` 显卡（如 L4 24GB）自动开启 `use_checkpoint=True` 防 5k OOM。
6. **消除 `update_balance_bias` 每步 8 次隐藏 GPU 同步（P1-2）** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)
   - 用纯设备端 `torch.where(total > 0.0, cand, ...)` 替代 `float(c.sum())`，100% 位级等价并省去 206M 训练期约 `2.44M` 次 `cudaStreamSynchronize`。

---

## 七、2026-11-29 L4/A100/96G 显存悬崖与 Gate E / Run A / Rust 快照闭环修复（5 项）

针对 5k 门禁上卡前的仿射精确显存审计，彻底消除连 80G/96G 显卡也会触发 OOM 的 Gate E 炸弹以及 L4 24GB 显存悬崖：

1. **修复 Gate E / `train_plugin.py` 触发 `30–357 GiB` 显存爆炸（P0-1）** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)、[train_plugin.py](../../dcpa-train-py/dcpa/train_plugin.py)
   - 为 `DecoupledPluggableMoE` 的逐行索引路径 `w_gu_f[e_ids]` 增加 `and not torch.is_grad_enabled() and N <= 256` 守卫（保住 Gate 6 单步/小流式对齐，把 `N=20,480` 全部切回只保存 `12 MiB` 权重视图的静态 BMM）；同时在插件早退检测加 `not torch.is_grad_enabled()` 消除插件训练每步 16 次 D2H 同步；`train_plugin.py` 在 CUDA 上透传 `use_checkpoint=True`。
2. **重构 Run A 旧基线为原生 `B=1` 变长微批 + 关 Trace/Sync（P0-2）** — [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)
   - 新增 `_pack_legacy_varlen_microbatches` 将 `StaticGridBatch` 按 8/16 车道微批无损展平为 `(raw_1d, doc_cu_seqlens, doc_lang_ids, doc_style_ids, loss_w_1d)` 并传入 `record_traces=False, sync_metrics=False`（配合 `bcg_grad_checkpointing=True`），激活显存从 `21.5–43.9 GiB` 降至 `3.5–6.9 GiB`，彻底消除 5,800 次同步与 76.6% 语种错配，使 Gate D 与 Run B/C 逐文档、逐字节 100% 公平对齐。
3. **`CorticalStackFlat` 补齐三段 `use_checkpoint` + 显式释放 `model_b`（P0-3）** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)、[model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)、[utils/device.py](../../utils/device.py)、[run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)
   - 为 `forward_pre_g1 / forward_post_g1 / forward_predict_and_refine` 接入 `torch.utils.checkpoint(..., use_reentrant=False)`，并将 `self.tau_think.copy_()` 原地 EMA 更新严格移至 checkpoint 外部（防反传重算双倍更新），`P=32` 动态激活从 `19.76 GiB` 降至 `5.64 GiB`；`utils/device.py` 新增 `empty_cache(device)`（遵守铁律 #1），Run B 结束后立即 `del model_b; empty_cache(device)`。
4. **对齐 Gate E 真实 SQL 分片与规格书门禁红线（P1-2）** — [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)
   - 传入 `--val-bin` 时从真实 `sql_struct`（`lang_id=4`）采样喂给 Gate E，增判 `target_bpc_after < target_bpc_before` 防死插件假通过；正式 5k `gate_verdicts` 与规格书/Colab 面板红线（`steady_kb_s >= 360`, `ovf < 0.001`, `ret64 >= 0.05`, `expert_cv <= 0.15`, `unc_nll_corr >= 0.40`）1-to-1 对齐。
5. **补齐 Rust `BrainSnapshotV3` 的 `FlatEligState` 快照字段（P1-1）** — [state.rs](../../dcpa-core-rs/src/flat/state.rs)、[engine.rs](../../dcpa-core-rs/src/flat/engine.rs)、[mod.rs](../../dcpa-core-rs/src/flat/mod.rs)
   - 在 `BrainSnapshotV3`、`capture_snapshot` 与 `restore_snapshot` 中纳入 `elig: FlatEligState`（调用预分配 `copy_from`，严格 `0 allocs/byte`，不改 `.safetensors` 权重格式），杜绝分支回滚后海马体资格迹跨分支错绑。

---

## 八、2026-11-29 封版上卡前最终 5 项收口（Gate E 显存/BF16、预热网格、诚实 BPC、全红线与 Worker 防泄漏）

在切付费 GPU 跑 5k 生死门前，完成最后一轮纯数学/显存/双栈收口并封版（以下 5 项全部完成定向实测与 Gate 6 复验）：

1. **修复 Gate E / `train_plugin.py` 因 `model.eval()` 静默绕过双 Carrier 检查点 + 漏接 BF16 Autocast（P0-1）** — [graph_carrier.py](../../dcpa-train-py/dcpa/modules/graph_carrier.py)、[train_plugin.py](../../dcpa-train-py/dcpa/train_plugin.py)
   - 将 `ContractiveGraphCarrier.forward_scan` 的检查点条件由 `use_checkpoint and self.training and is_grad_enabled()` 对齐为 `use_checkpoint and is_grad_enabled()`（`step_single` 前向无 `self.training` 依赖），彻底修复 `model.eval()` 下 G1/G2 共 1,280 步全驻留导致的 L4 24GB 终局步 OOM（实测 eval+plugin 保存激活由 `163.63 MB -> 16.30 MB`，**降低 90.0%**）。
   - `train_plugin.py` 全程接入 `amp_autocast`（命中 SM80+ BF16 `F.grouped_mm`），将 `base_anchor_logits` 卸载至 CPU 省 `512 MiB` 显存，并在训练后死区校准时对 `use_bf16=True` 叠加纯 FP32 锚点特征取 `max(a_max_bf16, a_max_fp32) + 0.01`，同时锁死 Python BF16 与 Rust FP32 双端 `0.0` 漂移。
2. **接通 5k 感官预热 `warmup_grid` 与诚实加权验证 BPC（P0-2）** — [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)、[train_flat.py](../../train/train_flat.py)
   - 5k 模式感官预热按 `dcpa_flat_48m_killgate.yaml` 使用 `warmup_grid: {P: 64, T: 2048, S: 512}`（保持同为 `128 KB/step` 预算且提供 `1.60x` 片段密度裕度，消除首步 ~69% 溢出），并让 Run A 的 `warmup_factory` 同步消费同一预热流（`warmup_lanes_per_micro=16/32` 保持微批字节一致）。
   - `_eval_flat_bpc` 与 `train_flat.py:evaluate_val_bpc` 改为按 `loss_weight` 精确加权，且对任何落入溢出垃圾桶槽的有效字节诚实按均匀回退 `ln(256)`（`8.0 BPC`）计罚，输出 `val_overflow_byte_ratio` 纳入 Gate A `< 0.001` 判据。
3. **补全 Gate C 非锚点满载槽权重、Gate D 800B OOV 复写探针与尾窗 50 步稳态统计（P1-1）** — [model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)、[run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)、[Colab_DCPA_Flat_v3.ipynb](../../notebooks/Colab_DCPA_Flat_v3.ipynb)
   - `model_flat.py` 在有效满载段（`(g1_occ > 0.20).sum(-1) >= min(K, max(6, K - 2))`）上零同步统计 `non_anchor_slot_weight` 规避前 1–3 段抽屉原理假阳性；`run_flat_killgate_5k.py` 新增分布内 Python 代码语境的 `_eval_oov_800b_copy_acc` 探针（拆分 6B 锚定前缀 `oov_head` + 10B 待测后缀 `oov_tail` 保证段级因果可辨识性、SGSC/RoPE 相位 100% 同步及 $\Delta s \le 128$ 窗口裕度），并用尾部 50 步 GPU 标量累计替代单步 `last_out`；Colab Cell 5 裁决单同步补齐 `val_ovf`、`non_anchor_slot_weight`、`oov_800b_copy_acc`、`unc_nll_corr` 与 `gate_verdicts` 展示。
4. **消除 `train_flat.py` `_BatchStreamPool` 跨阶段 Worker 泄漏与 32 进程膨胀（P1-2）** — [train_flat.py](../../train/train_flat.py)
   - 切换 `(P, T)` 网格时主动调用旧迭代器 `_shutdown_workers()` 并清理缓存；对仅占 3%–7% 采样的 `cap_*` 与 `sft` 辅助流固定 `num_workers=0, pin_memory=False`，常驻进程由最多 `32` 压回 `4`、`pin_memory` 线程由 `8` 压回 `1`，训练收尾调用 `stream_pool.close()`。
5. **双端收紧 `k_slots in [3, 12]` 与 Rust `car_h_star` 预清零（P1-3）** — [interfaces.py](../../dcpa-train-py/dcpa/interfaces.py)、[config.rs](../../dcpa-core-rs/src/flat/config.rs)、[engine.rs](../../dcpa-core-rs/src/flat/engine.rs)、[mod.rs](../../dcpa-core-rs/src/flat/mod.rs)
   - 依据 G2 锁定 `Slot-0` 需至少 `1 锚点 + 2 自由可合并槽` 的数学充要下界，Python 与 Rust 校验同步收紧为 `3 <= k_slots <= 12`，并在 `engine.rs` 预清零 `scratch.car_h_star`（不改 `48M/206M` 权重或 `BrainSnapshotV3` 布局）。

---

## 九、2026-11-29 PyTorch ≤ 2.9 `grouped_mm` 退化、L4 重算拆块与双栈/评测清零（4 项）

针对 Colab PyTorch 2.8/2.9 CUDA 环境与 L4 24GB 精确生命周期复核，完成最后 4 项性能、显存与双栈边界闭环：

1. **修复 PyTorch ≤ 2.9 缺少 `F.grouped_mm` 导致的 $8\times$/$12\times$ 稠密 BMM 退化（P0-1）** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)、[bcg_pc.py](../../dcpa-train-py/dcpa/modules/bcg_pc.py)、[cortical.py](../../dcpa-train-py/dcpa/modules/cortical.py)
   - 全栈统一解析 `_GROUPED_MM_OP = getattr(F, "grouped_mm", getattr(torch, "_grouped_mm", None))`（兼容 Colab PyTorch 2.8/2.9 `torch._grouped_mm` 与 PyTorch 2.10+ `F.grouped_mm`），将缓存写入包裹在 `not torch.compiler.is_compiling()` 下消除 Dynamo 副作用，并对掩码分支 `act_r` 补齐 `torch.where` 零掩码防尾行 `NaN * 0`；在 PyTorch 2.9.1 与 2.15.0 双环境实证有效行前反向对齐（`diff <= 0.0078`, 1 BF16 ULP）且单图零断裂。
2. **预计算 `k_g_unit` + 图注意力原生 Tensor Core 矩阵乘 + `L4–L5 / L6–L8` 两段拆块（P0-2）** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)
   - 在 `SharedGraphKV` / `_GraphKVProjection` 一次性计算共享 `k_g_unit = F.normalize(k_g, dim=-1, eps=1e-6)`，并将 `GraphCrossAttnCorticalLayer` / `UnifiedWindowGraphCorticalLayer` 的图得分与聚合从 FP32 `einsum` 改为 `orig_dtype` 原生 `torch.matmul`（保留 FP32 Softmax），消除 `3.28 GiB` 重复 FP32 图拷贝；同时将 `forward_predict_and_refine` 拆为 `_forward_predict_early_impl`（L4–L5）与 `_forward_predict_late_and_refine_impl`（L6 + L7–L8）两段独立编译/Checkpoint 块（`tau_think` EMA 仍在 checkpoint 外单次更新），实测保存激活由 `208.62 MB -> 51.69 MB`（相对未去拷贝初版 `311.5 MB` 降幅 **83.4%**），`loss_diff = 0.00e+00, tau_diff = 0.00e+00`，Gate 6 跨栈对齐维持 `cos_sim = 1.0000000`。
3. **修复 Rust `DcpaFlatEngine` 在 `s_idx == 0` 漏复位 `FlatRingState`（P1-1）** — [engine.rs](../../dcpa-core-rs/src/flat/engine.rs)
   - 在 `predict_segment_prior`（`s_idx == 0`）与 `absorb_segment`（`reset_s` 且位于 `push_stem` 之前）同步调用 `self.rings.reset()`（原地 `fill` 清零，严格 `0 allocs/byte`），杜绝不调 `reset_session()` 连续切换文档时前序文档词干/语义环槽位跨文档串扰。
4. **消除 16 次无用 eval Inductor 重编译、释放插件前残留梯度并清零 Run A 12.96 万次同步（P1-2）** — [run_flat_killgate_5k.py](../../gates/run_flat_killgate_5k.py)、[model_flat.py](../../dcpa-train-py/dcpa/model_flat.py)
   - `_train_flat_branch` 在主训计时结束后、9-batch eval 之前立即 `disable_compiled_submodules()` + `del opt; empty_cache(device)`，省去 Run B/C 共 16 次无收益 eval 编译并回收 `~384 MiB` 优化器显存；`freeze_base_for_plugin_training()` 先调 `self.zero_grad(set_to_none=True)` 回收 `~196 MiB` 残留梯度；`_make_batch_stream` 新增 `to_device` 开关，Run A 在 CPU 上完成 `_pack_legacy_varlen_microbatches` 切片后再做单次异步 H2D，彻底清零 129,600 次 GPU 同步。

---

## 十、2026-11-29 深层 Dense-MoE 规格（300M-16L / 650M-20L）、WSD 调度与 L > 8 两层细粒度 Checkpoint

在保持 `48M 5k Killgate` 与 `206M` 8 层路径 **100% 零改动** 的前提下，面向有限预算与旗舰深度扩展，补齐深层 Dense-MoE 双档配置、WSD 调度与深层细粒度显存控制：

1. **新增有限预算甜点档 `DCPA-Flat-300M-16L` Dense-MoE 与旗舰档 `DCPA-Flat-650M-20L` 双栈预设** — [dcpa_flat_300m_v3.yaml](../../configs/v3/dcpa_flat_300m_v3.yaml)、[dcpa_flat_650m_v3.yaml](../../configs/v3/dcpa_flat_650m_v3.yaml)、[interfaces.py](../../dcpa-train-py/dcpa/interfaces.py)、[config.rs](../../dcpa-core-rs/src/flat/config.rs)、[mod.rs](../../dcpa-core-rs/src/flat/mod.rs)、[train_flat.py](../../train/train_flat.py)
   - **`flat_300m` / `flat_300m_16l`（甜点主推）**：`16L (1+4+8+3)`、`D=768`（`D/L=48.0`）、`K=8`、`local_window_layers=(0, 5, 8, 11)`、`E=8 Top-2`（`shared=1024, routed=768`），实测 **`298.56M` 总可训 / `111.40M` 活跃（`37.3%`）**；`BrainSnapshotV3 = 114.4 KB`（与 8L 206M **严格 0 B 膨胀**）；配 `grad_accum=4`（`524 KB/step`）+ WSD `15%` 余弦退火、`120 GB` 起飞流（可中途零浪费续训至 `240 GB`）。
   - **`flat_650m` / `flat_650m_20l`（大预算旗舰）**：`20L (1+5+10+4)`、`D=1024`（`D/L=51.2`）、`K=10`、`local_window_layers=(0, 6, 9, 12, 15)`、`E=8 Top-2`（`shared=1280, routed=1024`），实测 **`655.10M` 总可训 / `237.45M` 活跃（`36.2%`）**、`BrainSnapshotV3 = 179,498 B (175.3 KiB)`；同步将配置注释对齐为与 `wsd_lr_multiplier` 实现一致的 `cosine-decay`，并在 `CorticalStackFlat` 启用 `n_layers > 8` 残差深度初始化缩放 `sqrt(8 / L)`（8L 路径保持 `1.0` 零漂移）。
   - 双栈配置校验同步支持可配置 `local_window_layers`（要求第 0 层与预测段层合法）、`top_k_experts <= 8`、`train_flat.py` 接入 `lr_schedule: wsd` 与 `grad_checkpoint: auto`（覆盖 `cfg.n_layers > 8`）。
2. **`CorticalStackFlat` 深层（`n_layers > 8`）每 2 层细粒度 Checkpoint 与 `fullgraph=True` 静态编译分块** — [cortical_moe.py](../../dcpa-train-py/dcpa/modules/cortical_moe.py)、[test_flat_v3_interfaces.py](../../tests/test_flat_v3_interfaces.py)
   - 当 `cfg.n_layers > 8` 时启用 `_deep_chunked_ckpt`：将 `post_g1` 与 `predict` 自动切分为静态 2 层块（16L 为 `post_g1: [(1,3),(3,5)]`、`pred: [(5,7),(7,9),(9,11),(11,13)]`；20L 为 `post_g1: [(1,3),(3,5),(5,6)]`、`pred: [(6,8),(8,10),(10,12),(12,14),(14,16)]`）+ 独立 `_forward_refine_only_impl` 精修块，确保任意块反向重算最多同时驻留 **2 层全量层 + 至多 1 层局部窗口层**，`tau_think` EMA 仍在 checkpoint 外单次更新；`n_layers <= 8`（`48M / 206M / micro`）走原 4 块路径 **100% 比特级零改动**。
   - **实测验证**：
     - `16L-micro` 保存激活：`85.36 MB -> 12.65 MB`（**-85.2%**），`loss_diff = 0.00e+00`，`tau_think` 与全参数梯度完全对齐，`torch.compile(backend="aot_eager", fullgraph=True, dynamic=False)` 零图断且零 `_orig_mod.` 键污染；
     - `20L-micro` 保存激活：`98.23 MB -> 12.72 MB`（**-87.1%**），`loss_diff = 0.00e+00`；
     - 全量回归：`cargo check -p dcpa-core-rs --no-default-features`（0 警告）、`cargo test --workspace`（14/14）、全套 pytest（**59/59**，含 `test_flat_300m_16l`、`test_flat_650m_20l`、`test_flat_ws1..ws6`、`test_sanity`）、Gate 6 跨栈对齐（`cos_sim=1.0000000`, `0 allocs/byte`, `anchor_drift=0.000e0`）、`run_flat_killgate_5k.py --smoke` 与 `train_flat.py --smoke --config configs/v3/dcpa_flat_300m_v3.yaml` 全数通过。
