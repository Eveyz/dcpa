# DCPA 双轨研究路线图（双轨 + 闸门版）

> **文档定位**：本文件是 DCPA 项目**唯一可执行路线真相源**（Single Source of Truth for execution），更新于 **2026-12-15**。
> 本版取代旧版 M0–M7 路线图（旧版原文保留在 git 历史 `v1.0-archive` / `4614f0a`）；**架构说明**仍在 [DCPA_V6_BRAIN.md](DCPA_V6_BRAIN.md)，**规模工程估算**仍在 [DCPA_SCALING_3B_7B_35B.md](DCPA_SCALING_3B_7B_35B.md)（后者降级为工程参考，不再是承诺）。
> **仓库状态**：`v1.0-archive`（[README.md](../README.md) 已归档）；当前研究分支 `feat/platonic-jepa-router`（`eac7da4`）。
> **关联文件**：[DCPA_V6_BRAIN.md](DCPA_V6_BRAIN.md) · [DCPA_SCALING_3B_7B_35B.md](DCPA_SCALING_3B_7B_35B.md) · [QWEN35_4B_T0_EXPERIMENT_REPORT.md](QWEN35_4B_T0_EXPERIMENT_REPORT.md) · [ZERO_DRIFT_SKILL_PACKS_REPORT.md](ZERO_DRIFT_SKILL_PACKS_REPORT.md) · [PLATONIC_RESEARCH_PLAN.md](PLATONIC_RESEARCH_PLAN.md) · [../paper/NEURIPS_GAP_ANALYSIS.md](../paper/NEURIPS_GAP_ANALYSIS.md)

---

## 0. 现状基线（先承认事实，再谈路线）

1. **原生 from-scratch 预训练线（Native v6）判定为 discontinued**（见 README §2）：`v6_48m` 53M 消融有工程与理论价值，但个人 GPU 预算下 200M–500M 原生模型无法与万亿 token 开源基座在日常推理上竞争。**M5–M7 全部挂起**，不再作为产品主线。
2. **嫁接冻结开源基座线（Graft）是当前唯一有真实算力足迹的线**，但其核心 claim 在 2026-12-15 的 1500 题/域证伪复验（`train/falsify_direction1.py` + `notebooks/Colab_Direction1_Falsification.ipynb`）中被显著削弱：
   - **R1 全败**：3-in-1 互扰无统计显著证据（原 "Legal 45%→35%" 的 60 题现象 p≈0.26）→ Direction 1 动机消失，不训 LeJEPA router；
   - **R2 缩水**：med `+1.27pp (p=0.132)`、fin `+0.07pp (p=1.0)`、legal `+5.20pp (p<0.001)`，原 60 题 "三域各 +8.3pp、Med/Fin 胜 LoRA" 的 headline 不成立；
   - **R5 实际**：med 与 LoRA 打平（LoRA `+0.47pp, p=0.55`）；finance DCPA `+6.13pp (p<0.001)` 但 finance LoRA `37.13% < bare 43.20%`，基线可疑；legal LoRA `+7.47pp (p<0.001)`；`derive_verdicts` 的 R5 输出 bug（`all(not_worse)=False` 被误报为 "worse on every domain"）已于 2026-12-15 修复并加回归测试，待用原始 payload 重导出 verdict；
   - **零漂移边界**：v1.0 NTP probe 在 held-out `anchors_general` 上 fire `33.3%`（drift `24.19`）、format trap `100%`（drift `33.88`）；frozen e5 gate 在 anchors/traps 上 FPR=0，但 `borderline_python` `2/2` 误触发（drift `21.69`）。**零漂移目前只在校准锚点内成立，瓶颈是门控 FPR。**
3. 因此本版路线图 = **两条轨 + 强制闸门 + 唯一允许引用的 Claims Register**。任何未过闸门的数字，不得写进 README / 报告 / 论文 / 对外材料。

---

## 1. 双轨定义与总规则

| 轨道 | 定位 | 当前状态 | 本轮预算上限 |
|---|---|---|---|
| **Track A · 嫁接线**（Graft） | 冻结开源强基座（`Qwen/Qwen3.5-4B`）+ 零漂移死区插件 + 离线睡眠 + $O(1)$ 混合记忆 / 0-VRAM Sidecar + Glass-Box 遥测 | **唯一活跃执行线** | 6 周，CPU + **≤ 6 L4-days** |
| **Track B · 原生线**（Native v6 Brain） | Byte-native $O(1)$ + True Ouro Full-BPTT + 中点 `EpisodicSlotBank` + 统一反射惊奇度 + 零同步 MoE | **研究赌注，暂停规模化** | **0 新增租卡**；仅用现有 2×T4 余量做 53M 廉价闸门 |

**总规则**

1. **Track A 闸门优先**：A0 未过不得开任何新实验；A1/A2 未出结论前不做 SDK、视觉、Serving 等新功能。
2. **Track B 只允许 53M 可证伪复验**：B1–B3 未全过，不得为 500M / 1.5B / 7B / 32B 申请任何算力或写任何对外主结果。
3. **任一时刻最多一条线消耗新增 GPU 预算**；当前分支唯一新实验资产是 Direction 2 `Code Good-View JEPA`（见 [PLATONIC_RESEARCH_PLAN.md](PLATONIC_RESEARCH_PLAN.md)）。
4. **每个闸门的判据在开跑前锁定**，不得事后调阈值；报告必须同时给出原始结果、种子数、置信区间/显著性。
5. **双轨不并行烧钱**：Track B 只用现有 2×T4 的空闲窗口；Track A 吃本轮新增预算。

---

## 2. Claims Register（唯一允许对外引用的主张清单）

| # | 主张 | 现有证据 | 状态 | 解锁条件 |
|---|---|---|---|---|
| C1 | 冻结 `Qwen3.5-4B` 上硬死区插件 "零漂移" | 校准锚点 / 通用 Python 上 `0.0e+00`；held-out anchors_general 上 NTP probe fire `33.3%`（drift `24.19`）、format trap `100%`（`33.88`）；e5 gate anchors/traps FPR=0 但 borderline_python `2/2` 误触发（`21.69`） | 🔴 **降级**：仅"校准集内保证"；held-out 不成立 | **A1** |
| C2 | 插件提升留出集准确率 / 胜过 LoRA | 60 题版（三域 `+8.3pp`、Med/Fin 胜 LoRA）已被 1500 题复验取代：med `+1.27pp (p=0.132)`、fin `+0.07pp (p=1.0)`、legal `+5.20pp (p<0.001)`；R5 med 与 LoRA 打平；finance LoRA 基线可疑 | 🔴 **撤回 headline** | **A2** + LoRA 基线复核 |
| C3 | 3-in-1 存在显著互扰（legal `45→35`） | 1500 题 R1 全败（p≈0.26） | 🔴 **撤回** | — |
| C4 | 严格 $O(1)$ 显存 50K tokens（`+0.0000 GB`）、0-VRAM Sidecar `0.32–0.48 ms` 覆写 | `Qwen3.5-4B` + L4 实测（`QWEN35_4B_T0_EXPERIMENT_REPORT.md`） | 🟢 **保留**（工程证据） | — |
| C5 | 原生 `v6_48m` 53M "双杀" `8L Flat` 与 Route A | `1.5431 / 1.5496 / 1.5389`，但吞吐 `97.8 / 91.5 / 52.2 KB/s`（约 `1.75–1.87×` 算力），1 seed、5k 步 | 🟡 **降级**：仅 iso-param / iso-step 下成立 | **B1** |
| C6 | 超窗冲突覆写 `val_ep_ow_bpb 0.7367 vs 6.0597` | 训练同模板、同 key 集的 `[MEM]/[UPDATE]/[QUERY]/[ANS]` in-template 探针；无 out-of-template 结果 | 🟡 **降级**：模板内探针 | **B2** |
| C7 | Theorem 3 的 $R$-hop 多跳关联检索能力 | 仅有理论证明；无任何基准 | ⚪ **未验证** | **B2** |
| C8 | `R=6` 稳定外推 | `R=6` 为 `1.5422`（较 `R=4` 退化 `+0.0033 bpb`），训练仅见过 `R=4` | 🟡 **改口**为 "R≤4 单调、R=6 轻微退化" | 尾段 `(4,6)` 混合训练后再评估 |
| C9 | `v6_200m` 320k 步 `val_bpb = 0.9474` | 内部指标；无同数据 / 同 BPB 口径外部基线 | 🟢 **保留为内部基线**；**不可对外横向比较** | B4 外部基线 |
| C10 | 睡眠巩固 `89 → 66 BPM`、清库召回 | 单基座、小样本 demo；真实基座上的 held-out 漂移 / 改写泛化 / 多夜容量未测 | 🟡 **降级**为可行性 demo | **A3** |

---

## 3. 闸门（Gates）

> 格式：`假设/问题 → 实验 → 通过判据（预注册，默认值）→ 未过动作 → 预算`。判据中的数字为**建议默认值，开跑前须锁定**；锁定后不得修改。

### 3.1 Track A · 嫁接线（6 周，唯一活跃执行线）

| 闸门 | 假设 / 问题 | 实验 | 通过判据 | 未过 → 动作 | 预算 |
|---|---|---|---|---|---|
| **A0 清账**（阻塞） | 文档与数字是否还诚实？ | `derive_verdicts` R5 bug 已修（`train/falsify_direction1.py`，2 条回归测试见 `tests/test_platonic_research.py`）→ 用原始 payload 重导出 verdict；复核 finance LoRA 基线（`37.13% < bare 43.20%` 是否 pipeline/LR 问题）；按 1500 题重写 `README.md` 与 `ZERO_DRIFT_SKILL_PACKS_REPORT.md`；显式撤回 60 题 headline | README、报告、原始 eval JSON 三处一致；无任何未过闸门数字对外；C1–C3 状态同步 | 未过不得开 A1 / A2 / A4 | 1–2 天 CPU |
| **A1 零漂移真实边界** | held-out 分布上 gate 还守得住吗？ | `anchors_general` 拆 calibration / held-out；新建覆盖**任务格式**的负锚集（通用 MCQA / 分类 / 摘要 / 抽取 / 代码 / 对话）；扩充 `borderline_python`；对比 v1.0 NTP probe、frozen e5 线性门、混合门 | held-out 锚点 **FPR ≤ 1%** 且 format-trap **FPR ≤ 1%** 且 borderline 误触 **≤ 2%**；未触发样本 drift 保持 bit-exact `0.0` | 放弃把 "zero-drift" 当主卖点，改称 *calibration-anchored*；不得进 SDK / 产品叙事 | ~1 L4-day |
| **A2 增益复现** | pack 增益是否统计成立？ | 1500 题/域 × 2 seeds；修复并验证 LoRA 基线（sanity：LoRA ≥ bare，否则作废该对照）；预注册主终点（accuracy / NLL）与 McNemar + 多重比较校正 | **≥ 2/3 域** `p < 0.05` 且 `Δ ≥ +2pp`；DCPA 相对有效 LoRA 基线不劣 | Direction 1 关闭；撤回 "pack helps / beats LoRA"；Track A 只保留 $O(1)$ 系统与 Glass-Box 遥测 | ~3 L4-days |
| **A3 睡眠容量** | 多夜压实 + 开放域是否稳？ | 50–100 条异质事实跨 10 夜连续压实；跨措辞问法召回；held-out 通用语料（WikiText / C4 切片）ΔNLL 与插件误触发率 | 跨措辞召回 **≥ 70%**；held-out 通用集 `ΔNLL ≤ 0.01`；误触发率 **≤ 1%** | 睡眠定位退回"离线批量编译工具"（post-mortem 结论），不做实时记忆 | ~2 L4-days |
| **A4 Code JEPA**（Direction 2） | H3：独立训练的 Python-only 与 C++-only encoder 是否显著高于随机对齐？ | 严格按 [PLATONIC_RESEARCH_PLAN.md](PLATONIC_RESEARCH_PLAN.md) §2：`jepa_good` vs `jepa_bad` / `bad_transform` / `supcon_good` / `ntp` / `ntp_grouped`；≥2 seeds；TF-IDF floor 对照 | H3 在 ≥2 seeds 成立，且过 TF-IDF floor + ntp_grouped 对照（非表面捷径） | 干净关闭 Direction 2，不追加投入 | 先审 ≤ 20 L4-h |

**Track A 决策表（A1 × A2 读出日）**

| A1 | A2 | 决策 |
| :---: | :---: | --- |
| 过 | 过 | Zero-drift packs 作为 Track A 主线；启动 `dcpa-plugin-sdk v0.1` 最小闭环（init/train/eval/export）；论文按 A1/A2 数据重写 |
| 未过 | 过 | 放弃 "zero-drift" 主卖点，改讲 *gate-bounded additive packs*；先解决门控 FPR 再谈 SDK |
| 任意 | 未过 | Direction 1 关闭：停止插件 / 路由器新投入；保留 $O(1)$ 记忆 + Glass-Box 遥测为工程资产；新预算全部转 A4 |
| 未过 | 未过 | 同上，并把 1500 题复验写成**负结果报告**归档 |

### 3.2 Track B · 原生线（0 新增租卡；仅 53M 廉价闸门）

| 闸门 | 假设 / 问题 | 实验 | 通过判据 | 未过 → 动作 | 预算 |
|---|---|---|---|---|---|
| **B1 iso-compute** | 旗舰收益是不是只是多花了 `1.75–1.87×` 算力？ | 同语料 53M：**14L Flat iso-FLOP 对照** + **8L Flat `1.87×` 步 iso-wallclock 对照**，3 seeds；主指标 `val_bpb`，次指标 `R1→R4` 曲线 | `v6_48m` 相对最佳 iso-compute 对照 `val_bpb` 低 **≥ 0.005** 且 3 seeds 同向；`R=1..4` 严格单调 | 冻结 v6 于 53M，按**消融 / 负结果论文**处理；永久关闭 500M / 1.5B / 7B / 32B | 现有 2×T4 |
| **B2 外延性** | 情景槽 / 多跳在模板外还成立吗？ | $H=1..4$ pointer chasing（线索间距 `> W_swa`）；out-of-template 自然语言覆写；$p_{\text{mix}} \in \{0\%,1\%,3\%\}$ 消融 | $H \ge 2$ 时相对最强扁平 / Route A 准确率 **≥ +10pp**；out-of-template `ep_ow_bpb` 仍 **≤ 对照一半**；$p_{\text{mix}}=0$ 能区分"学得检索"与"模板捷径" | Theorem 3 只保留理论；删去实证 claim；架构简化到有效子集 | 现有 2×T4 |
| **B3 归因** | 5 个变量各自贡献多少？ | 从旗舰单因素开关：Full BPTT、固定 $R$+aux 出口、满载 MoE、lane-mix+WSD、层分配；3 seeds | Ouro / Episodic 特异因子合计贡献 **≥ 总 Δbpb 的 50%**；单一混淆（如 lane-mix+WSD）不能把 Flat 抬到旗舰水平 | 只保留真正贡献的组件，砍掉其余 | 现有 2×T4 |
| **B4 规模审批** | 200M / 500M 是否值得追加预算？ | **仅 B1–B3 全过后**提交立项书：数据 / 算力报价（按 `DCPA_SCALING_3B_7B_35B.md`）、同语料外部基线（BPE Transformer / BLT / Mamba-2 / GatedDeltaNet-H2）、stop rule | 立项获批且预算封顶；外部基线协议锁定 | 维持 53M 研究资产，不扩规模 | 需单独立项 |

---

## 4. 6 周执行排期（2026-12-15 → 2027-01-26）

| 周 | Track A | Track B | 里程碑 / 评审 |
|---|---|---|---|
| **W1** | **A0 清账**：修 verdict bug；复核 finance LoRA；按 1500 题重写 README 与 ZERO_DRIFT 报告；冻结 Claims Register | 仅准备实验脚本，不跑 | A0 通过评审（阻塞点） |
| **W2–3** | **A1**（新负锚集 + 门控对比）与 **A2** seed-1 复验；约 4 L4-days | 若 2×T4 有空闲，跑 B1 的 14L Flat 对照 seed-1 | — |
| **W3 末** | **决策评审 #1**：按 A1 × A2 决策表执行 | — | 若 A1/A2 均未过 → 立即停插件线 |
| **W4–5** | 主线分支：① A1 过且 A2 过 → 启动 `dcpa-plugin-sdk v0.1` 最小闭环 + A3；② A1 未过且 A2 过 → 迭代门控 FPR（先修 gate 再谈 SDK）+ A3；③ A2 未过 → 全力 **A4 Code JEPA H3**（预注册） | 继续 B1（3 seeds）；有余量跑 B2 的 H=1..2 | 中期检查 |
| **W6** | 产出：更新 README / 报告 / 论文草稿中的 Claims Register 状态 | 产出 B1/B2/B3 结论（若跑到） | **决策评审 #2**：下一轮预算与 Track B 去留 |

**预算红线**：Track A 累计 ≤ 6 L4-days + CPU；Track B 0 新增租卡；任何超支需重新提交闸门立项。论文草稿 [../paper/dcpa_v6_neurips2026_draft.tex](../paper/dcpa_v6_neurips2026_draft.tex) 的 10 处 `[TBD]` 在对应闸门通过前不得填数。

---

## 5. 旧里程碑处置表（M0–M7 → 双轨去留）

| 旧里程碑 | 新状态 | 去向 |
|---|---|---|
| **M0** v1–v5 演化与统一惊奇度验证 | ✅ 已归档 | git 历史 + [DCPA_V5_SURPRISE.md](DCPA_V5_SURPRISE.md) |
| **M1** v6 Brain 核心架构 | ✅ 工程/理论完成；**对外主结果资格待 B1/B2/B3** | [DCPA_V6_BRAIN.md](DCPA_V6_BRAIN.md) |
| **M2** 离线睡眠闭环 | ✅ 工程闭环；**真实基座开放域验证并入 A3** | [sleep_v6.py](../dcpa-train-py/dcpa/sleep_v6.py) |
| **M3** v6_200m 完训 + Qwen T0 全家桶 | 🔀 **拆轨**：旧 M3.2 / M3.3 属 Track A 且随 **A1/A2** 重验；M3.1 → **B1**；M3.4 → **A3** | [QWEN35_4B_T0_EXPERIMENT_REPORT.md](QWEN35_4B_T0_EXPERIMENT_REPORT.md) |
| **M4** 真稀疏插件 + SDK v0.1 + 玻璃箱 | 🔀 Glass-Box / Sidecar 原型并入 Track A（A3 后）；原生真稀疏 MoE 与 SDK v0.1 挂起（**A1/A2 过才启**） | 本文件 Backlog |
| **M5** 原生训练法 + 500M/1.5B + 视觉前端 | ⏸ **暂停**（需 B1–B4 全过 + 新预算） | Backlog |
| **M6** 云端 Serving + GB 级插件 + SDK v1.0 + Rust v6 | ⏸ **暂停** | Backlog |
| **M7** 7B→32B 平台旗舰 + 插件生态 | ⏸ **暂停**（远期愿景） | Backlog |

---

## 6. Backlog（明确不属本轮承诺；恢复需单独闸门）

- **原生规模化**：`v6_500m / 1.5b / 7b / 32b` 预训练与渐进深度课程（`R=1→2→4→(4,6)`）；需要 B1–B4 通过 + 独立立项（缩放手册参考成本：3B Lean 约 `$3–4.5k` / 7–8 天，7B Lean 约 `$12–18k`，35B Full 约 `$380–500k`）。
- **产品/平台功能**：插件 SDK v1.0、两级门控插件、多插件并发、量化导出、请求级多租户 Serving、边界稀疏合批、CUDA Graph、`dcpa-core-rs` v6 迁移、跨档位插件编译器、插件市场。
- **视觉前端**：冻结 `SigLIP-2` + 2D 惊奇压缩 + 视觉插件。
- **玻璃箱扩展**：从现有 Heartbeat / 归因遥测扩展为完整合规审计账本。
- **旧版 §7 脑洞实验室**（胼胝体 / 杏仁核 / ACC / DMN / 基底节 / 小脑）：全部维持 `[BRAINSTORM / SPECULATIVE]`，非承诺；原文见 git 历史 `v1.0-archive`。

---

## 7. 附：旧版 ROADMAP 内容去向

| 旧版章节 | 去向 |
|---|---|
| §0 代际演进、§3 训练法与靶向数据、§4 能力扩展 | 架构/方法细节保留于 [DCPA_V6_BRAIN.md](DCPA_V6_BRAIN.md)；产品类条目移入本文件 §6 Backlog |
| §1 M1–M3 进展 | 压缩为本文件 §0 现状基线；M3 拆轨见 §5 |
| §2 五档缩放矩阵 | [DCPA_SCALING_3B_7B_35B.md](DCPA_SCALING_3B_7B_35B.md)（工程参考，非承诺） |
| §5 Serving / Rust 双栈 | 移入 §6 Backlog |
| §6 M0–M7 总表 | 见本文件 §5 旧里程碑处置表 |
| §7 远期脑洞 | 移入 §6 Backlog（原文在 git 历史） |

> 旧版原文可随时查看：`git show v1.0-archive:docs/DCPA_ROADMAP.md`。
