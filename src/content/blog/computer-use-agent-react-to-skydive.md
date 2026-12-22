---
title: "从 ReAct 到 Skydive：Computer Use Agent 的学术脉络与实时化跃迁"
description: "梳理 Computer Use Agent 从 ReAct、OSWorld、CogAgent、SeeClick 到 Agent S、UI-TARS、UI-TARS-2 的学术主线，再对位分析 OpenAI Skydive、Cua Driver 与 MiniSkydive 如何把 CUA 从回合制截图推进到实时全双工协作。"
pubDate: 2026-12-22
tags: ["Computer Use Agent", "GUI Agent", "Skydive", "UI-TARS", "Agent S", "OSWorld", "GUI Grounding", "多轮 RL"]
---

> 2026 年 12 月的两周里，DeepSeek-V4.1-Flash、OpenAI Skydive、南京大学 MiniSkydive 接连落地，把 Computer Use Agent（CUA，计算机使用智能体）从「回合制截图」推进到「实时全双工协作」。但 Skydive 并非凭空出现：它背后是 2022 年以来从 ReAct、OSWorld、CogAgent、SeeClick，到 Agent S、UI-TARS、UI-TARS-2 的一条完整学术主线。本文先把学术坐标搭起来，再回看 Skydive 到底改变了什么。

## 一、先对齐概念与边界

| 名称                          | 定义                                                | 说明                                  |
| --------------------------- | ------------------------------------------------- | ----------------------------------- |
| **Computer Use Agent（CUA）** | 以屏幕（及音频）为观察、以键鼠为动作，直接在图形界面上完成开放任务的智能体             | 也写作 computer-use agent              |
| **GUI Grounding**           | 把自然语言指令映射到界面中具体元素或像素坐标                            | 学术界公认的核心瓶颈                          |
| **Computer Use Model**      | 接收观察、输出动作的模型本身                                    | 只是 CUA 的一个组件                        |
| **Agent Harness**           | 包在模型外的循环、上下文、权限、工具与沙箱                             | Claude Code / Codex 等；CUA 正成为它的一个工具 |
| **Skydive**                 | OpenAI 于 2026-12-14 发布、12-18 接入 Windows 的实时桌面操作界面 | 底层 GPT-6 系列 / GPT-6.1 Terra         |

另需消歧：`skydive-project/skydive` 是 Go 实现的**网络拓扑与流量分析器**，与 AI 智能体无关。

---

## 二、学术坐标系：CUA 的五条主线

### 2.1 范式起点：把推理与行动交织进同一个循环

CUA 的软件骨架并不是为 GUI 发明的，它继承自通用 Agent 的三篇奠基工作：

- **ReAct**（Yao et al., ICLR 2023, arXiv:2210.03629）：把 `Thought → Action → Observation` 交织进单一 prompt 循环，让模型既能规划又能根据环境反馈纠错。今天几乎所有 CUA 的「看一眼、想一下、点一下」都是它的变体。
- **Reflexion**（Shinn et al., NeurIPS 2023, arXiv:2303.11366）：失败后生成**文字反思**写入记忆，下一次 trial 带着教训重来——用语言代替梯度做「强化学习」。这是后来 Agent S 的自评估器、UI-TARS 的反思微调的思想源头。
- **Voyager**（Wang et al., 2023, arXiv:2305.16291）：在 Minecraft 中通过自动课程、**技能库**与自我验证实现终身学习，确立了「可复用经验比单次通关更重要」的路线。

更早的 WebGPT（2021）与 WebShop（NeurIPS 2022）则把这套循环放进了网页环境。

### 2.2 评测奠基：把考场搬进真实操作系统

没有可复现的考场，就没有方法学进步。这一条线上的里程碑：

| 基准                                          | 年份 / 会议                | 关键贡献                                                                                             |
| ------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------ |
| **Mind2Web**                                | NeurIPS 2023           | 跨网站真实网页任务，考察泛化                                                                                   |
| **WebArena**                                | ICLR 2024              | 自托管真实网站副本，端到端可自动判分                                                                               |
| **OSWorld**                                 | 2024（arXiv:2404.07972） | **CUA 的标准考场**：369 个真实桌面任务，跨 Ubuntu / Windows / macOS，按任务结束后**系统真实状态**判分；发布时人类 72.36%，最强模型 12.24% |
| **AndroidWorld / WindowsAgentArena**        | 2024                   | 把可验证评测扩展到移动端与 Windows                                                                            |
| **ScreenSpot / ScreenSpot-Pro / OSWorld-G** | 2024–2025              | 专门测 grounding 精度，把「点得准不准」从端到端成功率里拆出来                                                             |
| **OS-Harm / macOSWorld / TheAgentCompany**  | 2025                   | 分别测安全危害、macOS 原生应用差距、模拟软件公司的长程协作                                                                 |

评测本身也揭示了问题：NeurIPS 2025 的 macOSWorld 显示，专有 agent 在 macOS 任务上可达 30%+，开源模型却普遍低于 5%——**操作系统生态适配**本身就是一道护城河。

### 2.3 感知与 Grounding：真正的瓶颈

「看懂按钮在哪」比「决定点哪个按钮」更卡人。这条主线经历了从「借文本结构」到「纯视觉定位」的摆动：

- **Set-of-Mark（SoM）**（2023）：先在截图上给可交互元素打编号标记，再让 VLM 输出编号，绕开直接回归像素坐标的困难。
- **CogAgent**（Hong et al., CVPR 2024 Highlight, arXiv:2312.08914）：18B GUI 专用 VLM，以高分辨率分支与跨模块注意力处理屏幕细节，**确立了高分辨率屏幕理解对 GUI 的必要性**。
- **SeeClick**（Cheng et al., ACL 2024）：用 GUI grounding 预训练统一「元素定位」与「视觉问答」，是纯视觉定位的代表。
- **OmniParser**（Lu et al., 2024, arXiv:2408.00203，微软）：用 YOLO + Florence-2 把任意屏幕解析成结构化元素框与功能描述，**以纯视觉解析替代 DOM / 无障碍树**，让闭源通用 VLM 也能获得精确落点。
- **OS-Atlas**（ICLR 2025）、**ShowUI**（CVPR 2025, arXiv:2411.17465）、**R-VLM**（ACL 2025）：分别推进跨平台基础动作模型、UI 引导的视觉 token 选择、区域感知精确定位。
- **GUI-Actor / GUI-G1（SE-GUI）**（2025）：前者探索无坐标的视觉 grounding，后者用自进化强化学习，仅 **3K 训练样本**就把 3B 模型推到 ScreenSpot 90.3%、ScreenSpot-Pro 37.1%，在后者上超过 UI-TARS-72B 达 24.2%。

Grounding 的杠杆有多大？NeurIPS 2025 一篇「UI 分解与合成」工作构建了 OSWorld-G（564 样本）与 Jedi（400 万合成样本）数据集，**仅靠改善 grounding 就把 OSWorld 成绩从 23% 拉到 51%**。这也是为什么 Cua Driver 仍把「AX 树 → 像素坐标 → 抬窗」的动作阶梯写得如此仔细。

### 2.4 架构之争：模块化框架 vs 端到端原生模型

这是 2024–2025 年最核心的分歧，两边都产出了经典工作。

**路线 A：模块化框架（设计驱动）**

- **Cradle**（Tan et al., arXiv:2403.03186）：提出 **GCC（General Computer Control）** 设定——只给截图与键鼠，不依赖任何内置 API。六个模块：信息收集、自我反思、任务推断、技能策划、动作规划、记忆。它在《荒野大镖客 2》中完成了长达 **40 分钟**的主线任务，也在《星露谷物语》《城市：天际线》和 Chrome / Outlook / 剪映等软件上验证了泛化。
- **Agent S**（ICLR 2025, arXiv:2410.08164）：核心是**经验增强的分层规划**。Manager 结合在线 web 知识与 Narrative Memory（高层抽象经验）拆分子任务；Worker 从 Episodic Memory（含具体落点的完整步骤）检索相似经验；Self-Evaluator 把成功轨迹总结成「文字奖励」回写记忆；ACI（Agent-Computer Interface）提供视觉增强的无障碍树与有界动作空间。
- **Agent S2**（arXiv:2504.00906）：把职责拆给通用模型与专用模型，提出 **Mixture-of-Grounding**（视觉专家 UI-TARS-72B-DPO / OCR 文本专家 Tesseract / 结构专家 UNO 表格接口）与 **Proactive Hierarchical Planning**（每完成一个子目标就主动重规划，而非失败后才改）。成绩：OSWorld 15 步 27.0%、50 步 34.5%，WindowsAgentArena 29.8%，AndroidWorld 54.3%。

**路线 B：端到端原生模型（数据驱动）**

- **UI-TARS**（Qin et al., ByteDance Seed & 清华, arXiv:2501.12326）：只吃截图、输出键鼠动作，把感知、grounding、推理、记忆内化进**单一模型**。四项关键设计：大规模 GUI 截图增强感知（含 Set-of-Mark、空间关系与布局描述）、跨平台统一动作空间、**System-2 推理**（6M GUI 教程 + 在每步动作前生成显式 `thought`，覆盖任务分解、里程碑识别、试错反思）、以及基于数百台虚拟机的**在线轨迹反思训练**（在线轨迹 bootstrapping → 反思微调 → Agent DPO）。OSWorld 15 步 22.7%（Claude 14.9%、Operator 19.7%），50 步 24.6%（Operator 32.6%，暴露了长程 test-time scaling 的短板）；AndroidWorld 46.6%（GPT-4o 34.5%）。
- **UI-TARS-2**（arXiv:2509.02544）：补上多轮强化学习。用**数据飞轮**协同持续预训练 / SFT / 拒绝采样 / RL；用**异步有状态环境 + 流式更新**解决长尾 rollout 阻塞；用增强 PPO（解耦 GAE、长度自适应）稳定长序列训练；用 **GUI-SDK** 把终端命令与 MCP 工具纳入同一轨迹（混合 GUI/非 GUI 执行）。采用 532M 视觉编码器 + 230B MoE（23B 激活），OSWorld 47.5%、WindowsAgentArena 50.6%、AndroidWorld 73.3%、Online-Mind2Web 88.2%、SWE-Bench Verified 68.7%，15 款游戏平均达人类水平约 60%。一个很有意思的训练动态：**随着 RL 推进，平均单步思考长度持续下降**——推理被逐步内化，不再需要冗长的显性思维链。
- **OpenCUA**（NeurIPS 2025 Spotlight）：开源基础模型路线，发布跨 3 个操作系统、200+ 应用与网站的大规模演示数据集 **AgentNet**，72B 模型在 OSWorld-Verified 达 45%。

| 维度   | 模块化框架（Agent S2）                 | 端到端原生模型（UI-TARS / 2）    |
| ---- | ------------------------------- | ----------------------- |
| 设计哲学 | 设计驱动，按认知职责拆分通用/专用模型             | 数据驱动，把组件内化进单一策略         |
| 优势   | 可插拔、可解释、专用 grounding 精度高、易接私有工具 | 端到端优化、跨任务迁移强、迭代自学习潜力大   |
| 代价   | 编排复杂、提示与模块间损耗、延迟叠加              | 训练数据与 RL 基础设施成本极高、可解释性弱 |
| 工程启示 | 混合定位、经验记忆、主动重规划                 | 快慢推理、混合动作空间、数据飞轮        |

### 2.5 训练范式：从 SFT 饱和到多轮 RL

早期 CUA 主要靠人类演示做 SFT，但很快遇到饱和：演示数据贵、覆盖窄、模型只会模仿不会从错误中恢复。2025 年后的共识是转向**多轮 agent RL**：在可验证沙箱里反复试错，用任务完成状态（或 VLM 作为结果奖励模型，UI-TARS-2 的 ORM F1 达 83.8）提供奖励。难点在于奖励稀疏、长序列信用分配、环境易崩，因此异步 rollout、有状态环境、统一沙箱平台成了和模型本身同等重要的基础设施——Cua Fleets 的「预热沙箱池」解决的正是同一个吞吐问题。

---

## 三、2026 的效率转向：Skydive 在学术坐标系里的位置

### 3.1 一个被正式提出的新评价维度

2026 年 9 月，EMNLP 2026 收录的系统综述 **《Efficient GUI Agents: A Systems Survey of Observation, Memory, Action, and Runtime Optimization》**（Bai et al., arXiv:2609.02309）明确提出：领域不能只报任务成功率，必须同时核算**上下文、计算、动作预算与运行时开销**。综述归纳出五条收敛的设计原则：

1. 选择性读取而非全量灌入上下文
2. 全局到局部的视觉注意力分配
3. 可恢复的记忆，而非原始历史重放
4. 验证感知的控制（每步确认是否真的生效）
5. 可在 GUI 与非 GUI 执行之间切换的混合运行时

**Skydive 正是这条「效率线」在实时交互层面的极致工程化。** 它延续的不是某篇单篇论文，而是上述几条原则汇流后的产物。

### 3.2 Skydive 改了什么

1.0 的标准循环是 `请求截屏 → 传图 → 推理 → 输出一个动作 → 再请求截屏`。屏幕被压成离散帧，语音必须等整句说完、静音判断、云端 ASR、长 CoT 走完，动辄 4–6 秒才点第一下。

Skydive 从底层重构了整条链路：把整个桌面的**实时视频流**持续送进模型，执行动作期间也在持续看屏；语音以 **audio token 流**直接入模。于是人还没描述完需求，它已经走完第一步；中途改口、插话、圈选屏幕都能接住，还能用屏幕叠加层回文字、画图、标注。

官方以同一模型 GPT-6.1 Terra 对照旧版 ChatGPT Computer Use：

- **响应动作速度**：默认档 **17×**，最快档 **26×**
- **OSWorld 2.1 真实任务耗时**：约 **11 分钟 → 约 2 分钟**（>5×），准确率相近；人类中位数约 **1.6 小时**
- **额度账**：Pro 100 约 5 小时/周，Pro 200 约 10 小时/周，Pro 500 默认 25 小时/周，最快档仅 2.7 小时/周

### 3.3 后台化与「Computer-Use 2.0」

比速度更早松动的限制是**独占控制权**。2026 年 4 月，基于 OpenAI 收购的 Sky 团队（原 Apple Shortcuts / Workflow 班底）技术，Codex 上线**后台 Computer Use**：核心是 macOS 的 **AX Tree（无障碍层级树）**，把任意窗口的控件结构直接作为结构化上下文喂给模型，截图与坐标点击退为兜底，并配虚拟光标支持多 agent 并行。

六天后，Cua 开源了 **Cua Driver**，把这套做法做成跨 macOS / Windows / Linux 的窗口级驱动，并形式化出一条**动作阶梯**：AX 语义动作优先 → 像素坐标兜底 → 才短暂抬窗完成点击并恢复焦点；每步回报「已确认 / 无法验证 / 大概率无效果」。v0.8 引入合成多光标与 session id，使多个 agent 可绑定互不重叠的窗口集并发工作；其回归矩阵覆盖 500+ 条行为检查、5 个平台与 Electron / Tauri / 原生控件。CuaBot 更进一步，用 Docker + Xpra 把 agent 桌面窗口流式投射到宿主桌面，实现人与多 agent 共存。

由此引出 **Computer-Use 2.0** 的核心判断：**computer use 的最佳位置不是独立产品，而是编码 agent 与通用 agent 按需调用的一个工具**。主 agent 掌握任务，遇到「没有 API 的 GUI」才借用桌面；必要时直接读日志、改配置、跑代码，不必把整个任务压进截图循环。这与 UI-TARS-2 引入 GUI-SDK、Agent S2 引入 UNO 结构接地、Efficient GUI Agents 综述提出的「混合运行时」，是同一个方向的不同表达。

### 3.4 开源侧的对位实现：MiniSkydive

12 月 16 日，南京大学 MiG 组开源 **MiniSkydive**（Apache-2.0），**不微调权重**，靠重做客户端全双工架构把 DeepSeek-V4.1-Flash-1214 改造成实时桌面助手。它几乎把学术论文里的经典概念逐一翻译成了低时延工程：

- **流式提前行动**：本地 Silero VAD + 端侧 SenseVoice-Small int8 流式 ASR，说话满 300ms 后每 250ms 出增量文本；半句只放行低风险动作，删除/发送/付款等仍等完整指令；快档关掉思考链，从第一个 token 起逐行派发动作，坐标映射到 0–1000 归一化网格，峰值 **5 次/秒**、响应约 **320ms**。
- **快慢双速共享 128K KV-Cache**：这是对「System-2 / 双系统」最有意思的工程改写——快档与慢档复用同一份 System Prompt 与纯追加多模态前缀，避免切换时重算 Prefill；85% 空闲主动 rollover、90% 强制压缩，跑通 **200+ 轮**轨迹。
- **Computer Memory**：热窗口 + 冷归档（`history.txt` / `events.jsonl` / `frames/`），可视为 Agent S 叙事/情景记忆的本地持久化版本。
- 已封装为 **MCP Server / Skill 插件**，一键接入 Codex、Cursor、Claude Code。

生态中还有 `open-skydive`（MIT，约 4.6k stars，支持复用现有模型订阅）、Cua-Bench（130 个可验证任务、42 个环境、5 个平台）等。

### 3.5 一张对照表：学术概念 → 工程实现

| 学术概念                          | 代表工作                                   | 在 Skydive / MiniSkydive / Cua Driver 中的对应 |
| ----------------------------- | -------------------------------------- | ----------------------------------------- |
| Thought–Action–Observation 循环 | ReAct                                  | 流式持续观察 + 逐行派发动作                           |
| 言语反思 / 从错误中学习                 | Reflexion、UI-TARS                      | 慢档验收规划 + 反思微调 / Agent DPO                 |
| 叙事记忆与情景记忆                     | Agent S / S2                           | Computer Memory 热窗口 + 冷归档                 |
| GUI Grounding / 动作阶梯          | SeeClick、OmniParser、OS-Atlas、GUI-Actor | AX Tree 语义动作 → 像素坐标 → 短暂抬窗                |
| 双系统 / 快慢推理                    | UI-TARS System-2                       | 快档关 CoT 逐行执行，慢档低思考验收，共享 KV-Cache          |
| 混合 GUI / 非 GUI 运行时            | UI-TARS-2、Efficient GUI Agents         | Computer-Use 2.0：主 agent 调桌面，也能读日志改代码     |
| 验证感知控制                        | Cua-Bench、Efficient GUI Agents         | 每步回报「已确认 / 无法验证 / 无效果」                    |

> 口径提醒：MiniSkydive 的「约 320ms」与 OpenAI 的「17–26 倍」测量定义不同，不能据此断言谁更快。

---

## 四、安全、局限与冷静判断

**速度把老问题放大成了新问题。** 学术侧已有清晰预警：OS-Harm 构建了覆盖「用户主动滥用、提示注入、模型失当」三类共 150 个任务的安全基准；WASP 显示简单提示注入就能骗过顶级模型 **86%** 的情况。更根本的是，CUA **不带自己的账号，它借用你的登录状态**——对网站而言，它和用户本人身份无法区分，提示注入、权限越界、不可逆操作都是结构性问题，无法只靠更快的拦截器根治。

Skydive 的应对是重做实时安全栈：在 agent 即将说出或执行动作前即时检查并拦截；用户始终优先，移动鼠标即可接管；发送消息、永久删除文件前暂停数秒请求复核；不保存屏幕图像、视频与麦克风音频（安全告警时可能保留提示词文字记录、屏幕文字摘要与操作日志）。企业侧则把 DLP、审计与人在环作为核心卖点（如微软 Copilot Studio）。

局限同样明确：仍受应用与网页响应速度约束；部分应用限制操作速率；Skydive 初期未向 EEA / 英国 / 瑞士 Pro 用户开放；地理围栏与订阅额度都是实际门槛。

**三点判断：**

1. **2026 年的分水岭不是准确率，而是效率与时延工程。** 从 ReAct 的离散循环到 Skydive 的流式双工，从 UI-TARS 的显式思考到 UI-TARS-2 中「思考长度随 RL 下降」，主线始终是「把延迟从链路里一节节拆掉」。EMNLP 2026 综述把这件事正式写成了评价维度。
2. **学术界与工业界正在收敛到「混合运行时 + 分层记忆 + 双速决策」。** Agent S2 的混合定位、UI-TARS-2 的 GUI-SDK、Cua Driver 的动作阶梯、MiniSkydive 的共享 KV-Cache 快慢双档，说的是同一件事的不同方言。
3. **CUA 的终局更可能是基础设施而非独立入口。** 它叠上跨软件的本地记忆与原生视觉叠加，再通过 MCP / Skill 挂进你本来就在用的 coding agent，才不再是适合录 Demo 的玩具。

---

## 五、给入门者的经典阅读路线

按「先建立循环与考场，再攻 grounding，最后看框架与模型之争」的顺序，比直接追最新产品有效得多：

1. **ReAct**（arXiv:2210.03629）+ **OSWorld**（arXiv:2404.07972）——搞清 agent loop 和它怎么被判分
2. **CogAgent**（2312.08914）→ **SeeClick**（ACL 2024）→ **OmniParser**（2408.00203）——理解 grounding 为什么是瓶颈
3. **Cradle**（2403.03186）→ **Agent S**（2410.08164）→ **Agent S2**（2504.00906）——模块化框架与经验记忆的工程巅峰
4. **UI-TARS**（2501.12326）→ **UI-TARS-2**（2509.02544）——端到端模型与多轮 RL
5. **Efficient GUI Agents**（2609.02309）+ **Skydive 官方发布** + **Cua Computer-Use 2.0**——把学术概念对位到 2026 年的实时工程
6. 想动手：MiniSkydive / Cua Driver / UI-TARS-desktop，读代码比读 Demo 更能学到东西

---

## 参考来源

**奠基与评测**

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
- Shinn et al., *Reflexion: Language Agents with Verbal Reinforcement Learning*, NeurIPS 2023, [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
- Wang et al., *Voyager*, 2023, [arXiv:2305.16291](https://arxiv.org/abs/2305.16291)
- Xie et al., *OSWorld*, 2024, [arXiv:2404.07972](https://arxiv.org/abs/2404.07972)；Zhou et al., *WebArena*, [arXiv:2307.13854](https://arxiv.org/abs/2307.13854)
- [NeurIPS 2025: 45 Computer-Use Agent Papers You Should Know About](http://trycua.com/blog/neurips-2025-cua-papers)（含 OS-Harm、macOSWorld、OpenCUA、GUI-G1 等）

**感知、Grounding 与框架/模型**

- Hong et al., *CogAgent*, CVPR 2024, [arXiv:2312.08914](https://arxiv.org/abs/2312.08914)；Cheng et al., *SeeClick*, ACL 2024；Lu et al., *OmniParser*, [arXiv:2408.00203](https://arxiv.org/abs/2408.00203)
- Tan et al., *Cradle*, [arXiv:2403.03186](https://arxiv.org/abs/2403.03186)；Agashe et al., *Agent S*, ICLR 2025, [arXiv:2410.08164](https://arxiv.org/abs/2410.08164)；*Agent S2*, [arXiv:2504.00906](https://arxiv.org/abs/2504.00906)
- Qin et al., *UI-TARS*, [arXiv:2501.12326](https://arxiv.org/abs/2501.12326)；*UI-TARS-2*, [arXiv:2509.02544](https://arxiv.org/abs/2509.02544)
- Bai et al., *Efficient GUI Agents: A Systems Survey*, EMNLP 2026, [arXiv:2609.02309](https://arxiv.org/abs/2609.02309)

**产品与工程**

- OpenAI, [Meet Skydive](https://openai.com/index/meet-skydive/)（2026-12-14，12-18 更新 Windows）
- Cua, [Computer-Use 2.0](https://cua.ai/blog/computer-use-2-ai-engineer-worlds-fair)、[What is computer use](https://cua.ai/docs/cua-driver/what-is-computer-use)、[Multi-Player Computer-Use](http://trycua.com/blog/clawcon-multiplayer)
- [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) / [项目主页](https://miniskydive.github.io/)；[open-skydive](https://github.com/Anil-matcha/open-skydive)
- MacStories, [OpenAI's Codex App Has the Best 'Computer Use' Feature I've Ever Tested](https://www.macstories.net/tag/hybrid-automation)
