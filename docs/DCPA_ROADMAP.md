# DCPA 演进路线图：从 v1–v5 迭代归档到 DCPA v6 Brain 全栈蓝图

> **文档定位**：本文件是 DCPA（Developmental Concept-Predictive Architecture）的**单一真相源主路线图**（Single Source of Truth，更新于 `2026-12` / 分支 `feat/dcpa-v6-brain`）。历史 v1–v5 架构细节已分别归档于 [DCPA_FLAT_V3_3_SPEC.md](DCPA_FLAT_V3_3_SPEC.md)、[DCPA_V5_MINIMAL.md](DCPA_V5_MINIMAL.md)、[DCPA_V5_SURPRISE.md](DCPA_V5_SURPRISE.md)；当前全部研发与生态演进统一收敛到 **DCPA v6 Brain**。

---

## 0. 代际演进总览（v1 → v3.3 → v5 → v6）与核心第一性原理

| 代际与状态 | 核心架构范式 | 历史贡献与被 v6 继承的资产 |
| :--- | :--- | :--- |
| **v1 / v2** *(✅ 已归档)* | `SGSC + BCG-PC (K=8 概念图) + PMD` | 验证了 `V=256` 原生字节流、`0` 堆分配 Rust 引擎、Watchdog 自愈及 `<QIBBBB` `.bin/.idx/.loss_mask.bin` 数据契约（被 v6 100% 沿用） |
| **v3.3 Flat** *(✅ 已归档)* | 静态网格 `S+1` 垃圾槽 + 双收缩载体 + 局部 `W=128` + 加性死区插件契约 | 确立了 `S+1` 零溢出静态编译、加性死区插件 `0.0` 漂移原理与 Python ↔ `dcpa-core-rs` 双栈 `< 1e-5` 对齐范式 |
| **v5 Minimal / Surprise** *(✅ 已结项)* | 砍掉 90% 串行复杂度 → `LocalByteCodec + 3:1 GatedDeltaNet/SWA + DecoupledMoE + Unified Surprise` | 4 路同参消融证实**统一因果反射惊奇度**相对固定 6B 与 H-Net 全面 Pareto 占优（`-0.0469 / -0.0558 bpb` 且压缩率更高）；并行验证了开源强基座嫁接（MOHAWK 蒸馏 + MoE Upcycling）可行性 |
| **v6 Brain** *(🔄 **当前主线**)* | **True Ouro Full-BPTT 循环深度 × 中点 `EpisodicSlotBank` × 统一惊奇度 × 零同步 MoE × Milestone 2 离线睡眠 × 开源强基座 T0 嫁接** | **M1/M2** 结项；**`v6_200m`** 320k 步预训练完训（`val_bpb=0.9474`）；**`DCPA × Qwen3.5-4B` T0 全家桶**单卡 L4 全链路实证通过（详见 [QWEN35_4B_T0_EXPERIMENT_REPORT.md](QWEN35_4B_T0_EXPERIMENT_REPORT.md)） |

### DCPA v6 三条第一性原理铁律
1. **三轴动态变频（*Surprise Is All You Need*）**：用一条严格因果且 `detach` 的香农反射惊奇度信号 $s_t$（叠加深层循环变化率 `churn_z`）作为总触发器，在**时间轴**（~6× 字节跳步）、**宽度轴**（MoE 软斜坡升档 + 死区插件按需唤醒）和**深度轴**（Ouro `R=1..4` + `--auto-ponder` 睿频）同步动态分配算力。
2. **类 CPU 多级认知存储金字塔（严格 $O(1)$ 状态）**：告别随上下文线性爆炸的全局 KV Cache，按 **L0 `LocalByteCodec (W=32)` → L1 `SWA 环形小窗` → L2 `Gated DeltaNet 矩阵 M_t` → L3 `EpisodicSlotBank 关联槽（Tag+覆写+LRU）` → 外存翻书索引 → 只读基座 + 热插拔驱动 + 夜间刷盘** 构建完整分层体系。
3. **「Reasoning OS 基座」与「垂直知识插件」彻底解耦**：基座不和巨头卷冷门百科记忆，算力 100% 集中于最强逻辑、代码、指令遵循与记忆协同；重型垂直专业知识、私有企业资产与个人长期记忆全部封装进零漂移 **Pluggable MoE（`.dcpa_expert.safetensors`）** 生态。

---

## 1. v6 当前基线进展与先行硬验证大考（M1–M3）

### 已结项底座（M1 & M2，详见 [DCPA_V6_BRAIN.md](DCPA_V6_BRAIN.md)）
* **M1（核心架构与零同步工程 ✅）**：`0` 定制 Triton Kernel（SM80+ `(E+1)` 垃圾组 `F.grouped_mm` 根治尾 NaN；非 SM80 走 Time-Major 因果静态桶 `bmm`，实测 `drop = 0.000`）；全链路批训练 ↔ $O(1)$ 流式推理 `< 1e-4` 等价、多文档零泄漏。53.1M / 5k 步 2×T4 同台消融：`v6_48m` 达到 **`val_bpb = 1.5389`**（双杀 `8L Flat 1.5431` 与 `4L+Ep+4L 1.5496`），思考深度严格单调（`R1=1.5532 → R2=1.5426 → R3=1.5394 → R4=1.5389`），超窗（`> W=128`）冲突覆写探针 **`val_ep_ow_bpb = 0.7367`**（Flat 为 `6.0597`）。
* **M2（离线睡眠巩固与零漂移插件 ✅）**：[sleep_v6.py](../dcpa-train-py/dcpa/sleep_v6.py) + [train_sleep_plugin_v6.py](../train/train_sleep_plugin_v6.py) 打通「清醒 4 MB 高惊奇 `SleepReplayRing` 捕获 → 100% 冻结基座 → 跨全层/多深度白化 LDA 原型校准 → AMP+FP32 双精度硬锁 $\tau$ → Locked-$\tau$ 精修 → 单文件原子热替换」，Gate 5 验收严格 `0.0` 锚点漂移（`< 1e-6`）且清空 `EpisodicSlotBank` 后保留 Night-1 + Night-2 记忆。

### 1.2 开源强基座嫁接实证（`DCPA × Qwen3.5-4B` T0 全家桶 ✅，详见 [QWEN35_4B_T0_EXPERIMENT_REPORT.md](QWEN35_4B_T0_EXPERIMENT_REPORT.md)）
在单卡 Colab **L4 (24 GB)** 上，对 **100% 冻结**的 `Qwen/Qwen3.5-4B`（3:1 Gated DeltaNet + QSA，32L，`D=2560`）完整跑通 DCPA T0 全部 4 项支柱并同步成品至 `zniverse/dcpa`：
* **垂类零漂移插件（`medical_expert`, 125.9M, 400+80 步 `lr=1e-3` 余弦退火）**：留出验证集 `val_nll` **`2.4247 → 2.0159`（`+0.4088` nats）**，客观临床 MCQA（60 题）**`33.3% → 41.7%`（+8.3 pp / +25% 相对提分）**；通用锚点 `anchor_max_logit_drift = 0.0`；边界探针「医学味 Python 编程题」`0.7899519883039343 → 0.7899519883039343`（**16 位小数 bit-exact 零干扰**）。
* **个人离线睡眠与双插件正交热插拔（`personal_sleep` + `medical_expert` 并发挂载）**：私人暗号从盲测 `89 BPM (+1.2σ)` 思考卡死变为热挂后 `66 BPM (-0.1σ)` 直出 `PROJECT-FALCON-5183 / 9443`（**Kahneman System-2 → System-1 睡眠直觉编译实证**）；双插件同台严格正交（医学题 `0.272` / 私人暗号 `0.000 vs 0.386` / Python 编程 `0.000 vs 0.000`）。
* **严格 $O(1)$ 显存 50K 压测 + 0-VRAM Sidecar 冲突覆写**：流式吞入 **`2,078 → 50,046 tokens`**（28.3 s），GPU 显存全程死锁 **`8.478 GB`（漂移 `+0.0000 GB`）**；0-VRAM SQLite-FTS5 Sidecar **`0.32–0.48 ms` / `0 B` 显存** 精准完成远距召回、最新指令覆写（`QEN-TOR-7741` / `DRA-VEN-8892`）与未提及字段诚实拒答；同时经由 Glass-Box 反事实因果敲除（`因果KL`）确立了「Sidecar 精准命中时屏蔽合成训练神经槽残差、防数字偏置」的冻结嫁接铁律。

### 原生纯血基线进展与先行硬验证大考（M3）
原生 **`v6_200m`**（`210.2M` 总参 / `64.2M` 单步激活）已完成 `320k` 步全量预训练（**`val_bpb = 0.9474`**，思考深度单调 `R1=0.9946 → R2=0.9618 → R3=0.9508 → R4=0.9474`）及 `sft_200m_en` + 0-VRAM `ZeroVramEpisodicArchive` 集成验证；同时已将 7 项 500M 预备升级（`W=256`、`R=[4,6]`、`ep_write_threshold=0.25`、`val_ep_chat_bpb` 等）合入主干。后续大考清单：
* [ ] **M3.1 Iso-Wallclock 同墙钟算力对照**：在相同训练墙钟时间下（将 `v6_48m_flat_ep` 多跑约 `1.7×` 步数，并拉入同算力标准 BPE Transformer 基线），与 `v6_48m`（`R=4` Full-BPTT）对比 `val_bpb` 与推理准确率，量化循环深度的净算力回报。
* [x] **M3.2 医学垂直 MoE 插件 PoC 盲测** *(已在 `Qwen3.5-4B` T0 嫁接线上完整验收：`val_nll +0.4088`、MCQA `33.3% → 41.7%`、`0.0` 锚点漂移、16 位边界 Python 零干扰；待 `v6_500m+` 原生基座同步复测)*。
* [x] **M3.3 非模板自然语言长程回忆与覆写评测** *(已完成 6 族自然多轮/Slack 覆写 + 50K tokens `+0.0000 GB` O(1) 压测与 0-VRAM Sidecar 精确覆写闭环)*。
* [ ] **M3.4 多夜睡眠容量压测**：向 `SleepReplayRing` 连续注入 `50–100` 条异质事实（`10+ Nights` 连续压实）并用跨措辞问法评测，定位单级白化 LDA + 硬锁 $\tau$ 在「严格 `0.0` 漂移 vs 开放域泛化召回」间的容量拐点。

---

## 2. 五档规模与 `W_swa` 缩放规划（`200M → 32B` 平台基座蓝图）

> **设计原则**：所有配置严格满足 `grid_segs % swa_window == 0`、`grid_segs % 64 == 0` 与 $O(1)$ 状态约束（BF16 推理下 SWA 存 BF16、DeltaNet/Episodic 保持 FP32）。

| 档位与产品定位 | 总参 / 单次激活 | 骨干拓扑（3:1 `Δ:SWA`, `R=4`） | 宽度 $D$ & MoE | 训练窗口 `T` / `S` | **`W_swa`（单层精确窗）** | 多层接力跨度 | 海马体槽位 | 单会话 $O(1)$ 状态 | 适配插件规模 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **`v6_200m`**<br>*当前 PoC 验证机* | `210M` / **`64M`**<br>*(30.5%)* | `3 + 3×4 + 3` = **`18L`** | `D=768`, MHA<br>`E=16 (2→3)` | `4 KB` (`S=768`) | **`128`**<br>*(~0.75 KB / ~25行代码)* | `~4.6 KB` | `512` 槽 | **`5.4 MB`** | `10–100 MB` |
| **`v6_500m`**<br>*手机/轻量端侧 Edge* | `511M` / **`154M`**<br>*(30.1%)* | `4 + 4×4 + 4` = **`24L`** | `D=1024`, MHA<br>`E=16 (2→3)` | `4–8 KB` (`S=768/1536`) | **`256`**<br>*(~1.5 KB / ~50行代码 / 500汉字)* | `~9.2 KB` | `512` 槽 | **`11.6 MB`** | `20–150 MB` |
| **`v6_1.5b`**<br>*类 Codex 桌面免费本地档* | `1.55B` / **`323M`**<br>*(20.8%)* | `4 + 4×4 + 4` = **`24L`** | `D=1536`, **GQA 2:1**<br>`E=24 (2→3)` | `8 KB` (`S=1536`) | **`256`**<br>*(~1.5 KB / ~50行代码 / 500汉字)* | `~9.2 KB` | `768` 槽 | **`16.7 MB`** | `50–300 MB` |
| **`v6_7b`**<br>*云端主力高并发 Pro* | `6.90B` / **`1.06B`**<br>*(15.4%)* | `8 + 4×4 + 4` = **`28L`** | `D=2560`, **GQA 4:1**<br>`E=36 (2→3)`, `W_byte=64` | `16 KB` (`S=3072`) | **`512`**<br>*(~3.0 KB / ~100行代码 / 1000汉字)* | `~21.5 KB` | `1024` 槽 | **`38.8 MB`** | `200 MB – 2 GB` |
| **`v6_32b`**<br>*平台旗舰 Ultra (对标 30B-A3B)* | `32.0B` / **`3.35B`**<br>*(10.5%)* | `8 + 4×4 + 8` = **`32L`** | `D=3840`, **GQA 4:1**<br>`E=64 (3→4)`, `W_byte=64` | `32 KB` (`S=6144`) | **`1024`**<br>*(~6.0 KB / ~200行整文件 / 2000汉字)* | `~49.0 KB` | `2048` 槽<br>*(chunk=128)* | **`84.3 MB`** | `500 MB – 4 GB` |

### 缩放与双轨生态演进铁律
* **`S ≥ 3 × W_swa` 与 `W_swa ≤ 1024` 铁律**：确保训练时至少 2/3～5/6 跨度落在 SWA 窗外以持续训练 DeltaNet 与海马体；`W=1024 (~6 KB)` 封顶单层精确窗，更远跨度交给多层接力 + DeltaNet + 海马体 + 外部翻书索引。
* **纯血原生 vs 开源强基座嫁接（双轨互补）**：
  * **原生纯血线（`200M → 500M → 1.5B → 7B/32B`）**：守住无分词器统一惊奇度与 True Ouro 循环深度的终极架构天花板；
  * **生态加速线（可选验证）**：在 `200M` 验证完 Pluggable MoE 有效后，可将同一套零漂移插件与睡眠协议直接挂到现成开源强基座（如 Qwen3-8B / 30B，按需叠加 MOHAWK 线性化）快速检验商业产品体验与市场留存，待算力到位后无缝收敛回原生强基座。
* [ ] **SWA 支持 GQA（`2:1 / 4:1`）**：在 `1.5B+` 为 `CausalSlidingWindowAttn` 引入 GQA，将 `32B` 旗舰 SWA 缓存压缩 4 倍（总状态控在 `84.3 MB`，较同级 128K KV Cache 小 >100 倍）。
* [ ] **`v6_500m` 预设对齐升级**：正式启训 `v6_500m` 时从当前 `Top-1→2, W_swa=128` 同步升至 `Top-2→3, W_swa=256`。
* [ ] **LTS ABI 稳定与跨档位插件重编译（Cross-Tier Plugin Compiler）**：每代平台基座锁定至少 12–18 个月 `arch_fingerprint` ABI 不变；云端托管训练的插件支持基座升档/换代时一键自动蒸馏重编译至 `Local / Pro / Ultra` 多档权重，防止生态碎片化。

---

## 3. DCPA v6 架构原生定制训练法与靶向数据体系

> **核心原则**：摒弃老式多阶段硬冻结与标准 Transformer「第 0 步盲跑全深度」的粗放训法，采用 **「1 条三段式渐进预训练 → 1 轮轻 SFT → 无限冻结热插拔插件」**，每一阶段精准对齐 v6 器官发育节奏。

### 3.1 渐进深度与器官发育三段式预训练（Progressive Loop & Organ Curriculum）

| 训练阶段 | 步数占比 | Ouro 循环深度 `R` | 训练窗口 `T` | 核心训练目标与算力收益 |
| :--- | :---: | :---: | :---: | :--- |
| **Phase A：感官与骨架预热期** | `0% – 15%` | **`R = 1 → 2`** | 完整短中文档（`2K–4K B`） | 避开早期 Patcher 切分抖动时硬跑 `R=4` 的算力浪费（吞吐提速 `~1.7×`）；保持**全科多域均衡（含 `10–15%` 干净代码）**防 MoE 早期偏食并让切分器认准定界符；稳住 `LocalByteCodec`、`s_ema / b_rate` 与 `b_bal` |
| **Phase B：主干推理与条件反射期** | `15% – 80%` | **`R = 4` (Full BPTT)** | 渐进拉长完整长文（`4K → 16K/32K B`） | 全量激活无偏随机早退监督（`0.30`）、长程 `S ≥ 3×W_swa` 记忆压力（严禁腰斩长文档，锻造 DeltaNet 遗忘门 `gamma` 平衡），并以 **3%–8% 车道级平滑混合** 注入五大靶向数据（含 `1–2%` **2-Hop/3-Hop 多跳海马体数据**） |
| **Phase C：WSD 退火与推理 OS 精修期** | `80% – 100%` | **`R = 4` → 尾段 `80% R=4 + 20% R=6`** | 目标满窗 + 长文锚点 | 将合成混合率线性退火至 `0.25×` 保纯正语感，拉高精品教科书/推理链/干净代码占比；**尾段引入 `R=(4, 6)` 混合驯服 `--auto-ponder` 深度外推**，并收紧 `b_sink` 诚实拒答边界 |

### 3.2 五类 Surprise 条件反射与多跳靶向数据（200–500 MB 精品靶向库）

> **铁律**：保持 `s_t` 诚实预测误差且严格 `detach`；采用 **60% 开源白嫖 + 0 成本程序化合成 + 40% 廉价大模型基于真实种子改写与沙箱验真**（严禁裸生成），以定点 `.loss_mask.bin`（`10=1.0x / 15=1.5x / 30=3.0x`）精准训练模型收到惊奇后的条件反射：

| 靶向数据类型 | 重点激活的参数与机制 | 开源种子与低成本构建方案 | 锚点 Loss 权重策略 |
| :--- | :--- | :--- | :--- |
| **① 自然改口 / 隐式冲突覆写** | `w_beta_surp`、`alpha_surp`、`EpisodicSlotBank` 覆写 | 升级 `episodic_mixer.py / wug_generator.py`（Slack 改需求 / PR Review / 合同补充条款骨架）+ 廉价大模型润色成自然口语与隐式指代；辅以 `KnowEdit / CounterFact` | 铺垫区 `0.0–0.5x`，新值召回锚点 `3.0x` |
| **② 真·多跳关联检索（2-Hop / 3-Hop）** *(仅 Phase B `R=4` 开启后注入 `1–2%`)* | `True Ouro Core × 4` 多轮接力查 `EpisodicSlotBank` | 复用 `HotpotQA / MuSiQue / 2WikiMultiHopQA` 种子 + **0 成本 Python 合成**超窗分散线索长文（A→B 与 B→C 间隔 `> W_swa`），逼迫 `R=1→R=2→R=3` 接力查槽 | 铺垫区 `0.0–0.5x`，最终多跳结论锚点 `3.0x` |
| **③ 表面顺口、暗藏陷阱（逻辑 & Bug）** | 深层 `churn_z`、`arousal_w_churn`、`Ouro R1→R4` 翻盘 | 白嫖 `bigcode/commitpackft`（95% 正常 + 1 行致命 Bug）、`CRUXEval`、`FOLIO`、`ReClor`、`GSM-Symbolic`；+ 大模型对干净代码**反向注 Bug 并经本地单测沙箱验真** | 常规代码 `0.5x`，Bug 定位与修复关键行 `2.5–3.0x` |
| **④ 高惊奇垃圾干扰（抗诈惊）** | `EpisodicSlotBank` `w_sal`、`MoE` `arousal_u` | **0 美元纯 Python 合成**：往正常长文档/对话中程序化插入高惊奇但无关的随机 UUID / Hash 日志 / 杂音段，问题仅考主线事实，逼模型区分「真关键 vs 假噪声」 | 噪声段 `0.0x`，主线答案 `1.5–2.0x` |
| **⑤ “查无此人”诚实拒答** | `b_sink` 沉默汇、幻觉刹车本能 | 直接复用 **`SQuAD 2.0`**（天然含大量不可回答样本）+ 从 ① 中随机抽取 30% 文档未提及字段，监督模型诚实拒答或反问确认 | 拒答/边界表态词 `2.0x` |

### 3.3 高质量主力预训练语料资产与数据炼金规范（延续并升级）
* **全科主力数据源**（按 Reasoning OS 定位精炼：英文通用与教材 `FineWeb-Edu` / `Cosmopedia-v2` / `OpenStax` / `Nemotron-Science`，逻辑与数学 `FineMath-4plus` / `FOLIO` / `ProofWriter` / `ReClor` / `SYNTH`，高质量工程代码 `swallow-code-v2` / `CommitPackFT` / `OpenCodeReasoning-2` / `SWE-smith-py` / `sql-create-context`；未来拓展双语时叠加 `FineWeb-Edu-Chinese-V2.1/V3` / `Hello-Algo` / `OI-Wiki`，并按有效信息密度而非纯 UTF-8 字节体积配比）。
* **数据炼金与清洗硬标准**：全量保留 NFC 清洗、`_CLICHE_BLACKLIST_RE` 反塑料 AI 腔过滤、`tree-sitter` AST 语法/反模式门控；所有合成教材与注 Bug 样本必须走 **Seed-Conditioned + 沙箱/SymPy 硬验真**，严禁老师幻觉污染底座。
* **TODO**：
  * [ ] **渐进深度与长度调度器（`train_v6.py`）**：支持按训练进度自动切换 `loop_step_choices`（`R=1 → 2 → 4 → (4, 6)`）与完整长文窗口长度，实测墙钟加速比与 `R=6` 外推稳定性。
  * [ ] **Surprise 条件反射与多跳数据工坊（`data/build_surprise_reflex_mix.py`）**：整合 `CommitPackFT + SQuAD 2.0 + GSM-Symbolic + HotpotQA` + 2-Hop 合成 + 抗诈惊噪声注入 + 沙箱验真注 Bug 管线。

---

## 4. 四大下一代核心能力扩展（翻书、Pluggable MoE 生态、视觉、玻璃箱）

### 4.1 外部无限上下文翻书索引（`Episodic Memory Lookup`，0 GPU 显存 + 无限精确上下文）
* **解决物理短板**：GPU 内固定 $O(1)$ 状态（`SWA + DeltaNet + 512–2048 槽海马体`）对超长文档中当时极平淡、未触发高惊奇的随机角落细节（`100 KB – 10 MB` 大海捞针）存在容量上限。
* **类 CPU 缺页中断机制**：流式读长文时，将 `patch_h` 语义键 + 轻量字面倒排索引异步写入主机 RAM / NVMe（100 MB 原文仅占数十 MB Host RAM，**GPU 显存严格保持 $O(1)$**）；推理期当海马体沉默汇 `b_sink` 偏高且 `s_t / churn_z` 显示不确定性时，发起 `< 1 ms` Top-K 外部翻书查找，将召回片段直接注入 `EpisodicSlotBank` 读取槽位供 `True Ouro Core` 多跳推理。
* [ ] **Phase A（SFT 工具过渡）**：通过本地亚毫秒级内存 `lookup(query)` 工具先行解锁超长文档大海捞针。
* [ ] **Phase B（原生翻书模块 + Gate 11）**：实现原生 `b_sink` 驱动的外部翻书索引模块；验收 Gate 11（`100 KB – 1 MB` 无预兆随机针与跨文件引用在 $O(1)$ GPU 显存下 `>= 98%` 召回）。

### 4.2 Pluggable MoE 大规模扩展：真稀疏分发、GB 级「两级门控」插件与训练 SDK

#### 容量数学规律与黄金边界
跨全部唯一层 $L$、隐态维 $D$ 的单个 `PluginExpertPack` 参数量为 $N_{\text{plug}} \approx 3 \cdot L \cdot D \cdot E_p \cdot H_p$（`v6_200m` 单标准宽度专家约 `21 MB` BF16，`v6_500m` 约 `52 MB` BF16）。
* **扩容铁律**：**严禁拉宽单专家 $H_p$**（破坏稀疏性且撞死基座 $D$-维瓶颈）；必须通过**增加稀疏专家数 $E_p=16..64+$、保持激活 `Top-2`** 构建 `500 MB – 4 GB` 重型行业插件。受限于冻结基座的表征宽度 $D$，单个大插件建议控制在基座参数量的 **`1× ~ 4×`**。

#### 核心架构升级（解锁多插件并发叠挂与 GB 级超级插件）
* [ ] **插件分支真稀疏分发（消除稠密 OOM）**：重构 [moe.py#L275-L284](../dcpa-train-py/dcpa/modules/moe.py#L275-L284) 中 `for p in packs` 的全量 `expand + bmm` 稠密计算，改为仅对 `g_sel > 0` 活跃 `(token, plugin_expert)` 对执行零同步 `F.grouped_mm`，兑现挂数十个插件几乎零额外延迟。
* [ ] **「两级插件路由（Hierarchical Plugin MoE）」**（面向 $E_p \ge 8$ 的中大型专业插件）：
  * *外层域死区门（1–4 个域级白化 LDA 原型键）*：负责精准领域门禁，保证域外严格 `0.0` 零漂移并支持显式开关；
  * *内层细粒度 MoE 路由（复用主干无偏置 Soft-Cap Router + `b_bal` 无辅助损失均衡）*：域门激活后驱动内部 `16–64` 个子专家充分分工，根治大插件专家坍塌与过度封印。
* [ ] **多插件并发叠挂防串扰门禁**：为每层插件残差增加安全范数上限保护，建立「3–5 垂直插件并发叠挂 + 跨领域复合问题」验收测试。
* [ ] **冷热分层加载与量化交付**：路由几何张量维持 FP32 保零漂移精度，专家 FFN 权重支持 **BF16 / FP8 / Q4 量化（4× 压缩）**；`5–50 MB` 轻插件经 PCIe `< 1 ms` 按请求热挂，`500 MB – 4 GB` 行业大包采用云端常驻 LRU 缓存或端侧按激活专家 `mmap` 按需分页加载。

#### 面向开发者的 MoE 插件训练 SDK（`dcpa-plugin-sdk`）
彻底屏蔽 `StaticGridBatch`、`.idx`、`Ouro R=4`、`Whitened-LDA` 等底层细节，提供 **「原始文档/代码目录输入 → 1 条 CLI / 3 行 Python → 带 Gate 5 体检合格证的 `.dcpa_expert.safetensors`」**，并按去重有效语料量自动防呆匹配三档容量：

| 插件档位 | 适用有效语料规模 | 推荐规格与体量（BF16） | 路由架构 | 典型场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`micro / personal`** | `< 5 MB` | $E_p=1..2$，`5–20 MB` | 单级白化 LDA + 双精度硬死区锁 | 个人睡眠记忆、私有术语、轻量偏好 |
| **`domain`** | `50 MB – 1 GB` | $E_p=4..8$，`50–300 MB` | 单级或两级门控 + `b_bal` | 私有代码仓、垂类 SDK、企业知识库 |
| **`mega`** | `> 1 GB` | $E_p=16..64$，`500 MB – 4 GB`（Q4 可压至 `1 GB`） | 两级门控（域死区 + 内层 `b_bal` 稀疏 MoE） | 法律 / 金融 / 医学等重型行业专家包 |

* [ ] **SDK v0.1（轻量与标准垂直插件闭环）**：基于现有 `train/train_sleep_plugin_v6.py` 与 `dcpa/sleep_v6.py` 封装 `dcpa plugin init / train / eval / export / mount` CLI 与声明式 Python API；支持 Markdown/PDF/代码仓/JSONL 自动清洗打包、消费级单卡（4090 / T4 / Apple Silicon MPS）梯度检查点自适应及自动 **Gate 5 体检报告**（未见验证集 BPB 降幅、`0.0` 锚点漂移、专家利用率、`arch_fingerprint` 签名）。
* [ ] **SDK v1.0（GB 级超级插件与插件生态）**：集成两级门控稀疏训练器、BF16/FP8/Q4 一键量化导出、多插件冲突自动体检与云端插件注册表（Manifest + 权限隔离 + 按需冷热加载）。

### 4.3 仿生多模态视觉前端（`Visual Frontend`：2D 惊奇压缩 + 直载海马体 + 零伤纯文本插件）
* **天然汇流口**：v6 主干在 `DynamicBytePatcher` 之后只消费 `(patch_h [P, S, D], patch_surp [P, S])`，不依赖文本字节——新增平行视觉前端完全无需改动主干大脑。
* **核心机制**：
  1. 接入成熟冻结 2D 视觉主干（`SigLIP-2` / `DINOv2`），经 2D 空间坐标融合与 **2D 视觉惊奇压缩器**，将冗余背景大幅合并、把文字/图表/边缘高密度保留，压成 `32–96` 个视觉 patches 直入 `patch_h` 流（严禁将原始 RGB/PNG 字节喂进文本 `LocalByteEncoder`）。
  2. **高清图/图表直载海马体工作板**：对高分辨率截图或密集文档，将 `64–256` 个区域特征直接装载进 `EpisodicSlotBank`（绕过文本 `Top-2` 限额），供 `True Ouro Core × 4` 在多轮思考及多轮后续对话中反复回查，全程零 KV Cache 膨胀。
  3. **$O(1)$ 实时视频事件流**：利用帧间时间惊奇度跳过静态画面，仅对突变/新物体发射视觉脉冲，看数小时视频显存恒定几 MB。
* [ ] **Step 1 视觉投影对齐**：冻结视觉主干与 v6 语言基座，仅训 `~5M` `VisualProjector + 2D SurprisalCompressor`。
* [ ] **Step 2 零退化视觉插件**：挂载 `vision.dcpa_expert.safetensors`（纯文本输入时死区严格 `0.0` 激活，纯文本零退化），支持「视觉插件 + 医学/代码插件」组合推理。
* [ ] **Step 3 跨模态海马体“一眼认物”**：验证 One-Shot Visual Fast-Mapping 与长视频 $O(1)$ 事件追踪。

### 4.4 内置玻璃箱可解释性与 AI Safety 溯源体系（Glass-Box, Not Black-Box）

> **核心理念**：用零额外开销、1:1 忠实于真实前向张量的 5 组内置认知遥测取代事后外挂的 Faithfulness Detection 与脆弱 Guardrails；严禁使用 Prompt 让模型编造假 CoT 旁白，同时诚实区分「显式全透明三层（情景槽 + 外部翻书 + 死区插件）」与「连续灰箱区（DeltaNet 压缩态 + 慢权重）」。

| 遥测通道 | 底层真实张量（100% 忠实于前向计算） | App / UI 面向人类的实时呈现方式 | 解决的 AI Safety / 企业痛点 |
| :--- | :--- | :--- | :--- |
| **1. 惊奇度心电图（Surprise Heartbeat）** | `byte_surprise` / `patch_surp` + `churn_z` | 类真实心率波形：平静时 ~68 BPM 隐形呼吸；高惊奇时 R-Peak 瞬间蹦高、深度思考时心率加速，收敛后自然回落 | 极强“活人感”且不拿参数轰炸用户，直观暴露注意力触发点 |
| **2. 真·思考演化轴** | True Ouro `R=1..4` 早退解码 + `churn_z` + `--auto-ponder` | 仅在关键决策翻盘点（`argmax(R1) ≠ argmax(R4)`）展开 `R1` 第一直觉 → `R2` 查记忆修正 → `R4` 最终定稿 | 基于无偏早退监督头的真实 Logit Lens，**杜绝假 CoT 演戏** |
| **3. 翻书与记忆溯源（含因果核验）** | `EpisodicSlotBank` `probs` + Host 零显存 Metadata Sidecar + 轻量 `Coda` 反事实 Knock-out | 实时弹出引用卡片：`🔍 R=2 命中槽位 #47 (84% 因果✓) → 《指南》P.248 / 第 12 轮覆写` | 临时 mask 槽位重跑最后 `Coda` 核验 KL 变化，证明**因果采纳**（解决 Attention ≠ Explanation） |
| **4. 插件归因与隐私锁** | `DecoupledMoE` 死区门控激活值 `g_all` | 每段输出附带归因徽章（如 `Base + medical_v2: 0.76`，`personal_sleep: 0.00`） | **内生 Guardrails**：敏感上下文异常亮灯即刻拦截，数学证明个人隐私插件零泄露 |
| **5. 诚实幻觉预警灯** | `b_sink` 沉默汇概率（`> 95%`）+ 高 `s_t / churn_z` 联判 | 未命中记忆与外部文献且隐态震荡时，自动标黄提示“基于先验推测，无确切出处” | 取代外挂幻觉分类器，原生量化不确定性与诚实拒答边界 |

* [ ] **零 GPU 显存 Host Metadata Sidecar & 轻量因果核验**：维护主机端 `[N_slots]` 槽位元数据表（书名/页码/偏移/覆写历史）及高敏引用的 `Coda` 反事实 KL 核验。
* [ ] **结构化流式遥测协议（`GlassBoxTraceEvent`）与 Heartbeat UI**：推理引擎新增可选 `--emit-telemetry` 事件流，驱动类 Codex 桌面/Web App 实时渲染心跳波形与溯源侧边栏。
* [ ] **内置企业级 Safety Guardrails & 合规审计账本**：基于 `g_all` 阈值与 `b_sink` 实现实时策略拦截，为高敏输出生成可归档 JSON 归因凭证（Compliance Provenance Receipt）。

---

## 5. 云端高并发 Serving 与端侧 Rust 双栈演进

### 5.1 云端高并发 Serving 架构（无 KV Cache + $O(1)$ 有状态会话）
`v6_200m` 单会话状态仅 `5.4 MB`、`v6_7b` 仅 `38.8 MB`、`v6_32b` 仅 `84.3 MB`：单张 80G GPU 可常驻数千路超长会话，冷热会话 `< 1 ms` 序列化换入/换出至 Host RAM / NVMe / Redis 实现**零 Re-prefill**，共享 System Prompt 可预计算状态快照并微秒级 `memcpy` 克隆。落地生产高并发需补齐 4 项改造：
* [ ] **边界事件驱动稀疏合批（Sparse Sub-Batching）**：改造 `model_v6.py` 的 `is_boundary.any()` 全批掩码路径，每个字节步全批跑 `LocalByteDecoder`，仅将到达边界的 $\sim B/6$ 活跃请求压缩成紧凑子批送入主干，在高并发下完整兑现 `~6×` 跳步压缩红利。
* [ ] **CUDA Graph / 原生引擎字节解码**：将 2 层轻量字节编解码器包进 CUDA Graph（或 C++/Rust 推理栈），消除逐字节步进的小核 Launch Latency。
* [ ] **大并发 MoE 调度与变步长 `--auto-ponder` 队列**：以大并发池喂饱主干 `B/6` 活跃子批的 MoE Tensor Core，并对变深度思考请求做 step-level 连续批处理防长尾拖慢。
* [ ] **请求级多租户插件隔离路由**：将 `DecoupledMoE` 插件调度从全局挂载升级为按 `request_id` 索引的 S-LoRA / Punica 式分组调度，支持单 Batch 混跑成百上千租户的私人/企业插件。

### 5.2 端侧 Rust 运行时迁移（`dcpa-core-rs` → v6）
当前仓库内 `dcpa-core-rs` 与 `dcpa-sleep-daemon` 对齐的是归档版 `DCPA-Flat v3.3`。待 v6 基座架构与插件格式彻底定格为 LTS 版本后：
* [ ] **迁移 `dcpa-core-rs` 至 DCPA v6 引擎**：支持无分词器 `LocalByteCodec`、`3:1 DeltaNet/SWA`、`True Ouro` 可控步数、`EpisodicSlotBank` 与热插拔 `.dcpa_expert.safetensors`（路由 FP32 + 权重 Q4/Q8 量化 + `0` 堆分配流式推理），赋能本地类 Codex 桌面 App 与移动端离线运行。

---

## 6. 全局里程碑总表（M0 → M7）

| 里程碑 | 阶段目标 | 核心交付与验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **M0** | **v1–v5 架构演化与统一惊奇度验证** | 跑通字节流、静态网格、`0.0` 漂移插件原理，并经 4 路消融证实统一反射惊奇度 Pareto 占优 | ✅ 已结项归档 |
| **M1** | **v6 Brain 核心架构落地** | True Ouro Full-BPTT + 中点 `EpisodicSlotBank` + 零同步 MoE（`0` Triton Kernel）；53M 消融双杀 `8L Flat` 与 `4L+Ep+4L` | ✅ 已完成 |
| **M2** | **v6 Milestone 2 离线睡眠巩固闭环** | `dcpa/sleep_v6.py` + `chat_v6.py` 清醒捕获→离线睡眠→单文件多夜压实，Gate 5 严格 `0.0` 漂移 + 清空情景库召回 | ✅ 已完成 |
| **M3** | **`v6_200m` 完训 + `Qwen3.5-4B` T0 全家桶实证** | 完成 `v6_200m` 320k 步预训练（`val_bpb=0.9474`）；在 `Qwen3.5-4B` 冻结基座打通 **医学插件（MCQA `+8.3%` / `0.0` 漂移）**、双插件正交热插拔、**50K `+0.0000 GB` O(1) 压测** 与 0-VRAM Sidecar 覆写；剩余 M3.1 Iso-Wallclock 与 M3.4 多夜容量拐点 | 🔄 **核心大考已突破** |
| **M4** | **真稀疏插件 + SDK v0.1 + 玻璃箱 Heartbeat 原型** | 真稀疏死区插件、0-VRAM Sidecar 与 Glass-Box Heartbeat HTML/CLI 原型已在 `qwen4_graft.py` + `scripts/chat_qwen4_graft.py` 跑通；下一步补齐原生 `moe.py` `F.grouped_mm` 与 `dcpa-plugin-sdk v0.1` CLI/API | 🔄 **原型已落地** |
| **M5** | **v6 原生定制训练法 + `500M / 1.5B` 本地基座 + 视觉前端** | 落地渐进 `R=1→2→4→(4,6)` 训练法与五大 Surprise/多跳靶向数据工坊；训出桌面级 LTS 基座 `v6_1.5b`（GQA SWA）；接入冻结 `SigLIP-2` + 视觉插件 | ⏳ 规划完成 |
| **M6** | **云端高并发 Serving + GB 级插件 + SDK v1.0 + Rust v6** | 落地边界稀疏合批 + CUDA Graph + 请求级多租户插件路由；升级「两级门控」支持 `500 MB–4 GB` 行业超级插件与 Q4/FP8 导出；迁通 `dcpa-core-rs` v6 与类 Codex 端云一体 App | ⏳ 中期目标 |
| **M7** | **平台旗舰基座（`7B → 32B`）与 Pluggable MoE 生态发布** | 推出分档 Reasoning OS 旗舰基座（`Edge / Pro / Ultra`）、跨档位自动插件重编译（Cross-Tier Compiler）、开源插件市场与完整玻璃箱 AI Safety 审计体系 | ⏳ 远期愿景 |

---

## 7. 远期脑洞实验室：下一代仿生器官构想与冷静评估 `[BRAINSTORM / SPECULATIVE]`

> **归类说明**：本节仅记录基于 DCPA v6 底座（$O(1)$ 状态 + Surprise + Episodic + Pluggable MoE）延伸出的**前瞻性脑洞构想**，**不属于当前 M3–M7 主线开发承诺**。牢记 v1–v4 → v5/v6 的教训：**严禁为了堆概念把核心骨干再次复杂化**；只优先孵化「零侵入主干、靠外挂/推理编排即可生效」的高性价比构想。

| 脑洞器官 | 核心玩法构想 | 训练难度 & 数据量 | 主干复杂度增量 | 核心坏处 / 反噬风险 | 工程可行性排序 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **1. 脑胼胝体**<br>*海马体槽位隐态直传* | 同基座多大脑之间直接交换几百 KB `EpisodicSlotBank` 槽位（替代低效 Multi-Agent 写小作文聊天），或团队间空投项目踩坑记忆包 | **几乎零训练 / 零数据**<br>*(同基座隐空间天然对齐)* | **极低**<br>*(应用层合并逻辑)* | 存在跨人隐私泄漏与错误假设传染风险（需带来源签名 + 玻璃箱审核）；跨基座版本不可互通 | ⭐⭐⭐⭐⭐<br>*随时可在产品层试* |
| **2. 杏仁核**<br>*亚毫秒本能安全刹车* | 紧贴 `Prelude` 挂反向死区插件（`Dead-Zone Brake`），隐态撞入红线（私钥泄露、高危命令、致命剂量、注入攻击）即物理熔断 | **低**<br>*(数百–数千条负样本 + 复用白化 LDA 硬死区)* | **极低**<br>*(只读侧挂检测)* | **误杀风险（False Positive）**：正常讨论安全/毒理问题易被误拦截，需设计“黄灯确认”而非一刀切封死 | ⭐⭐⭐⭐☆<br>*适合企业 Safety 插件* |
| **3. 前扣带皮层 ACC**<br>*元认知四选一中枢* | 汇总 `s_t + churn_z + b_sink` 输出显式动作：`SPEAK / PONDER / LOOKUP / ASK`（主动反问缺失前提，不再强行胡编） | **中低**<br>*(SFT 阶段几千–几万条多轮决策样本)* | **低**<br>*(推理外围裁判头)* | **过度保守 / 话痨反问病**：阈值没调好时动不动停下来反问用户或反复空查工具，拖慢交互 | ⭐⭐⭐⭐☆<br>*可与 SFT 翻书合做* |
| **4. 默认模式网络 DMN**<br>*闲时后台碰撞做梦* | 锁屏/夜间闲置时抽跨项目历史记忆放进 `Ouro Core` 碰撞，主动发现潜在跨服务隐患或抽象规律 | **零模型重训**<br>*(纯后台推理工作流)* | **模型增量 = 0**<br>*(后台过滤工程 = 中)* | **95% 碰撞是牵强附会的“脑补废话”**，且后台耗电/烧算力；必须配极严置信度门槛与沙箱验真，宁缺毋滥 | ⭐⭐⭐☆☆<br>*考验产品克制力* |
| **5. 基底节 + 多巴胺**<br>*价值头 $V(h)$ + 快照 MCTS* | 极难题时微秒级 `fork` 8 份几 MB 状态平行推演，由价值头打分选优；区分“正向惊喜”与“负向踩坑” | **中高**<br>*(需数万–数十万条带单测/客观验真的结果轨迹)* | **中**<br>*(价值头 + 树搜索调度)* | 推理算力翻 4–8×；价值头不准时会**反向淘汰正确答案**；在线多巴胺改权重易触发 Reward Hacking | ⭐⭐⭐☆☆<br>*仅强基座+沙箱期考虑* |
| **6. 小脑**<br>*`R=0` 解码端肌肉反射* | 高频固定模板（JSON/脚手架）下沉到 `LocalByteDecoder` 旁路，主干 `R=0` 休眠极速输出 | **中**<br>*(需独立蒸馏与切换路由)* | **偏高**<br>*(破坏主干简洁性)* | **性价比最低且易翻车**：现有 ~6× 跳步 + `R=1` 已够快；引入 `R=0` 旁路易造成“顺手写漏上下文关键约束” | ⭐☆☆☆☆<br>*短期坚决不碰* |
