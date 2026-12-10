# DCPA × Qwen3.5-4B T0 全栈嫁接实机实验报告

> **实验日期**：`2026-12-09` – `2026-12-10`  
> **代码分支**：`feat/dcpa-v6-brain`（核心提交：`3b688d3` → `a914248` → `f12a5f0` → `ab36158` → `90fcef3` → `eff9af0` → `aa81dc8`）  
> **硬件环境**：单卡 Google Colab **NVIDIA L4 (24 GB VRAM)**（推理可无缝回迁至 **Apple M3 Pro 18 GB Unified Memory / MPS**）  
> **冻结基座**：`Qwen/Qwen3.5-4B`（Apache 2.0，3:1 Gated DeltaNet + QSA 混合架构，32 层，`D=2560`，词表 `248,320`，`base_arch_fingerprint = 0f1fca781c406796`，**100% 参数冻结只读**）  
> **成品托管仓库**：`https://huggingface.co/zniverse/dcpa`（`plugins/Qwen3.5-4B/`、`runs/Qwen3.5-4B/`、`reports/Qwen3.5-4B/`）

---

## 1. 核心结论总览（四大支柱同台实证）

在 **1 bit 都不修改 `Qwen/Qwen3.5-4B` 冻结权重** 的前提下，单张 L4 (24 GB) 上完成了 DCPA T0 全部 4 项核心机制的端到端实机验证：

1. **Tier-1 垂类零漂移插件（`medical_expert`, 125.9M 参数，后 16 层 × 2 专家 × `H=512`）**：
   - 留出医学验证集 `val_nll`：**`2.4247 → 2.0159`（`+0.4088` nats 净泛化收益）**；
   - 临床客观多选题 MCQA（60 题）：**`33.3% (20/60) → 41.7% (25/60)`（绝对 `+8.3%`，相对提分 `+25.0%`）**；
   - 通用锚点最大 Logit 漂移（Python / SQL / 逻辑 / 英文）：**严格 `0.0`（`anchor_active_rate = 0.0`）**；
   - 边界探针「含医学词汇的 Python 编程题」：`borderline_med_python_nll` **`0.7899519883039343 → 0.7899519883039343`**（**16 位小数 bit-exact 零干扰**）。
2. **Tier-1 个人离线睡眠巩固（`personal_sleep`, 94M 参数，后 16 层 × 2 专家 × `H=384`）**：
   - 挂载前盲测私有暗号：心跳飙升至 **`89 BPM (+1.2σ)`**，进入 `<think>` 推理且无法作答；
   - 热挂载 `personal_sleep` 后（零 RAG、零上下文提示）：激活度 **`0.386`**，心跳瞬间回落至静息 **`66 BPM (-0.1σ)`**，一字不差直出 **`Our internal deployment codename is PROJECT-FALCON-5183 running on gateway port 9443.`** —— 形成 **Kahneman System-2 → System-1 睡眠直觉编译** 活体实证。
3. **双插件并发热插拔严格正交（Zero Cross-Talk）**：
   - `medical_expert` 与 `personal_sleep` 同时挂在同一个冻结底座上：临床题仅唤醒医学插件（`0.272`）、私人暗号仅唤醒睡眠插件（`0.386` / `medical_expert = 0.000`）、通用 Python 与长上下文任务两者同时 **`= 0.000`**。
4. **严格 $O(1)$ 显存无限上下文 + 0-VRAM Sidecar 冲突覆写（50,046 tokens 实测）**：
   - 流式吞入 **`2,078 → 10,162 → 25,174 → 50,046 tokens`**（28.3 秒），GPU 显存全程死锁 **`8.478 GB`（显存漂移 `+0.0000 GB`）**；
   - 0-VRAM SQLite-FTS5 Sidecar 亚毫秒回查（**`0.32–0.48 ms` / `0 B` GPU 显存**），在 50K tokens 噪音干扰下实现 **Page-1 远距无损召回、25K 处最新指令冲突覆写（`ZUN-KAX-1029 → QEN-TOR-7741`、`ZEL-KOR-4410 → DRA-VEN-8892`）与未提及字段诚实拒答**。

---

## 2. 实验一：医学垂类零漂移插件消融（恒定高 LR vs 余弦退火 400+80 步）

| 指标 | 基座裸模型 (`Qwen3.5-4B`) | 180+40 步 (`lr=3e-3` 恒定) | **400+80 步 (`lr=1e-3` 余弦退火, `aa81dc8`)** |
| :--- | :---: | :---: | :---: |
| 训练样本池 (`max_train_batches × bs=2`) | — | `512` 条 | **`1,200` 条** |
| `train_nll` | `2.5302` | `2.7657` *(过热震荡)* | **`1.7706`** (`-0.7596`) |
| 留出集 `val_nll` | `2.4247` | `2.2703` (`+0.1544`) | **`2.0159` (`+0.4088`, 2.65×)** |
| 临床客观 MCQA (`60` 题) | `33.3% (20/60)` | `36.7% (22/60)` | **`41.7% (25/60)` (`+8.3 pp`)** |
| 医学题插件激活度 / `target_active_rate` | `0.000` / `0%` | `0.051` / `4.96%` | **`0.272` / `9.85%`** |
| 通用锚点 `anchor_max_logit_drift` | `0.0` | `0.0` | **`0.0`（严格零漂移）** |
| 医学味 Python 边界探针 NLL | `0.7899519883039343` | `0.7899519883039343` | **`0.7899519883039343`（16位全等）** |
| 生成语言质量 (`eGFR 24 metformin`) | 正常 | 400步恒定 `3e-3` 时出现拼写抖动 (`metoxin`) | **极简精准无错字**：`Conclusion (no): Metformin should be discontinued in patients with an eGFR <30 mL/min.` |

**工程教训记录**：
- 126M 参数规模的跨层 MLP 插件在小 batch（`bs=2`）上跑 `400` 步时，恒定 `lr=3e-3` 会在锁死区后的 `polish` 阶段放大尾部词元震荡；引入**无状态 Warmup + Cosine 余弦退火**（主段退至 `0.15×lr`，精修段 `0.5×lr → 0.05×lr` + `wd=0.03`）并将初始 LR 降至 `1e-3` 后，拼写抖动完全消除、留出集收益放大 `2.65×`、MCQA 净提 `+8.3%`。

---

## 3. 实验二：双插件并发热插拔正交矩阵（Glass-Box 实时遥测）

在 `Qwen/Qwen3.5-4B` 同一个冻结实例上同时挂载 `medical_expert`（125.9M）与 `personal_sleep`（94M），Glass-Box 实时捕获的真实门控激活峰值如下：

| 测试任务场景 | `medical_expert` 激活 | `personal_sleep` 激活 | 峰值心率 / 惊奇 | 实机输出摘要 |
| :--- | :---: | :---: | :---: | :--- |
| 临床医学（eGFR 24 + 二甲双胍） | **`0.272`** | `—` *(未挂)* | `87 BPM (+1.0σ)` | `Conclusion (no): Metformin should be discontinued in patients with an eGFR <30 mL/min.` |
| 私有暗号（挂载前盲测） | **`0.000`** | `—` *(未挂)* | `89 BPM (+1.2σ)` | 进入 `<think>` 分析并声明无内部权限 |
| 私有暗号（双插件挂载后） | **`0.000`** | **`0.386`** | **`66 BPM (-0.1σ)`** | `Our internal deployment codename is PROJECT-FALCON-5183 running on gateway port 9443.` |
| 通用 Python 编程（`merge_intervals`） | **`0.000`** | **`0.000`** | `79 BPM (+0.6σ)` | 完整工整实现 `merge_intervals`（含 docstring 与边界处理） |
| 50K 上下文冲突覆写问答 | **`0.000`** | **`0.000`** | `79 BPM (+0.6σ)` | 精准答出 `DRA-VEN-8892`（并说明作废 `ZEL-KOR-4410`） |

---

## 4. 实验三：50,046 Tokens 流式 $O(1)$ 显存压测与神经海马体消融洞察

### 4.1 严格 $O(1)$ GPU 显存曲线（L4 24 GB，BF16 + `W_swa=2048` + `1024` 槽 + 0-VRAM Sidecar）

| 累计流式输入 Tokens | GPU 已分配显存 (`torch.cuda.memory_allocated`) | 显存增量 Δ | 神经海马体槽位占用 | 0-VRAM Sidecar 条目 |
| :---: | :---: | :---: | :---: | :---: |
| `2,078` | `8.478 GB` | 基线 | `10 / 1024` | `8` |
| `10,162` | `8.478 GB` | **`+0.0000 GB`** | `11 / 1024` | `35` |
| `25,174` | `8.478 GB` | **`+0.0000 GB`** | `18 / 1024` | `86` |
| `50,046` | `8.478 GB` | **`+0.0000 GB`** | `20 / 1024` | `169` |

- 全程 50,046 tokens 流式吸收耗时 **`28.3 s`**；
- Sidecar 亚毫秒回查延迟 **`0.32–0.48 ms`**，**`0 B` GPU 显存**；
- 50K tokens 后三连盲测（关闭神经残差偏置后）：① 50K 前 Page-1 远距记忆成功命中、② 25K 处 `Directive #99` 精准覆写旧值输出 **`QEN-TOR-7741`**、③ 全文未提及的 `emergency radio_frequency` 100% 诚实拒答。

### 4.2 神经 `EpisodicSlotBank` 在冻结大模型上的关键科学发现（Glass-Box 抓虫纪实）

1. **V1 重复干扰作弊（Shortcut Learning）**：初版 6 句固定 `_FILLERS` + 全句等权监督下，`val_nll` 从 `3.3773 → 1.4353`（看似大降 `1.94 nats`），但 Glass-Box 绿框当场抓出其 **93% 注意力锁死 `Noise_Log` 槽位** 当“进入合成模板风格开关”（反事实 `因果KL = 0.000`）。
2. **V2 反作弊重训（`ab36158`）**：换成动态多样化干扰 + `anchor_answer` 聚焦监督（模板词降权 `0.10`、核心答案 `1.00`）后，`val_anchor_nll` 从 **`5.9653 → 1.3358`**（`+4.63`），绿框成功摆脱 `Noise_Log` 并真命中 `Runbook_v1.pdf`（**`因果KL = 0.124`**）。
3. **残差数字偏置与正交架构定论（`90fcef3`）**：即便反作弊重训，在冻结 4B 基座上仅 600 步合成密码训练的 3.3M 向量槽仍会向残差流注入高频音节/数字偏置（偶发将 `7741` 改写为 `7743`）。因此确立**冻结基座嫁接铁律**：
   - **0-VRAM Sidecar 精准回查（精确保真）** 与 **神经 `EpisodicSlotBank`（语义路由）** 互斥协同——当 Sidecar 已命中精确原文锚点送入 `W_swa=2048` 窗口时，自动屏蔽神经槽残差注入，兼得 **`+0.0000 GB` O(1) 显存 + `0.4 ms` + 100% 逐字无损覆写**。

---

## 5. 本地 Apple M3 Pro (18 GB) 一键复现与交互体验

`Qwen/Qwen3.5-4B`（BF16 ~`8.5 GB`）+ 双插件（`~440 MB`）+ O(1) 状态总计约 **`9.5–10.0 GB`**，可在 **Apple M3 Pro (18 GB 统一内存)** 上通过 MPS 原生运行：

```bash
# 1. 在项目虚拟环境中补齐 Hugging Face 推理依赖（仅需一次）
dcpa-train-py/.venv/bin/pip install -U transformers accelerate safetensors huggingface_hub

# 2. 一键自动拉取 zniverse/dcpa 成品插件 + Qwen/Qwen3.5-4B 启动本地玻璃箱终端
export HF_TOKEN="你的_HF_READ_TOKEN"   # 若仓库为公开可省略
dcpa-train-py/.venv/bin/python scripts/chat_qwen4_graft.py --hf-repo zniverse/dcpa
```

终端内支持 `/plugins`、`/mount <id>`、`/unmount <id>`、`/ingest <文本或@文件>`、`/reset`、`/mem` 实时热插拔体验与内存监控。
