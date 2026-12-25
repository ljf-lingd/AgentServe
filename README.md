# AgentServe

AgentServe 是面向已登记数据集的只读经营分析助手。用户可以在同一会话里追问订单和零售数据、调整查询条件，并查看执行的 SQL、结果表和引用的业务规则。项目围绕**多轮条件继承、业务证据检索、Token 用量和端到端推理耗时**做基线对照，将验证过的方案接入同一套 Task API 和工作台。

AgentServe is a research-oriented SQL agent for studying session memory, evidence-grounded retrieval, and end-to-end latency with speculative decoding.

[研究设计与源码](docs/research.md) · [评测与复现](docs/evaluation.md) · [V10.1 复现与演示](docs/v9-v10-reproduction.md) · [安装与启动](docs/getting-started.md) · [接入自己的模型和数据](docs/customization.md)

## 当前版本 · V10.2

零售追问遇到多个有效专题时，工作台先给出具体选项，收到选择后从对应的同会话来源恢复查询。在 Qwen2.5-7B 的 120 段配对留出中，整段通过 **60/120 → 113/120**，澄清和选择恢复各 **40/40**，无新增整段或共用轮退化。正式请求从 369 降至 264，总 Token 从 564,289 降至 376,658。共同通过的 61 项目标用量下降 26.10%。

使用 [V10.2 工作台配置](configs/app.v102.json) 显式开启澄清。[验收结果](docs/v10.2-validation.md) · [复现与回退](docs/v10.2-reproduction.md)

## V9.2 与 V10.1 配对结果

先查丹麦 2011 年 4 月的销售额，再插问两个超出数据范围的日期。此时最近两轮只有日期提示。输入“按上次成功查询的分析，期间改为 2011 年 11 月。”，工作台会从第 1 轮恢复丹麦和销售额口径，显示来源、月份及结果 **£2,699.57**。

| 受控对照 | 工作流通过 | 每通过一轮消耗的 Token |
| --- | --- | ---: |
| [V10.1 零售追问](docs/v10-retail-validation.md) · 在 V9 历史投影上关闭 → 开启 `retail_followup` | 68/75 → **72/75**，整段 17/24 → **21/24** | 1,500.66 → **1,217.36**（−18.9%） |
| [V9.2 订单记忆](docs/v9-memory-results.md) · 固定 V8 回答策略，原历史 R0 → 按需投影 R3 | 2,060/2,064 → **2,064/2,064**，其中长链回退 20/24 → **24/24** | 126.07 → **77.97**（−38.2%） |

两项实验均使用 RTX 4090 和 Qwen2.5-7B-Instruct。每通过一轮的用量按整组输入与输出 Token 合计除以通过轮数，包含失败和重试。两行题集不同，只在行内比较。V9.2 每组有 2,016/2,064 轮（97.7%）无需调用模型。

V10.1 的模型请求从 68 次降至 59 次，总 Token 从 102,045 降至 87,650（−14.1%）。将同一总量除以整段全对的会话数，每成功会话从 6,002.65 降至 **4,173.81 Token（−30.5%）**。

**已知限制**　V10.1 在 8 类零售会话中各测 3 段。需要澄清专题的 3 次追问全部失败。上述用量变化不能直接换算成费用、节电量或提速幅度。[分母与限制](docs/evaluation.md)

使用 [V10.1 工作台配置](configs/app.v101.json) 启用按需历史和受限零售条件继承。快速运行、无 GPU 小样、真机对照和三分钟演示见 [V9–V10 复现与演示](docs/v9-v10-reproduction.md)。

### V8 推理基线

V8 工作台默认使用跨请求 Suffix，并提供可切换的 Suffix + AgSpec 反馈和 Session-SAM 基线。在同一张 RTX 4090、同一 Qwen2.5-7B-Instruct 的 UCI 四并发对照中，原生跨请求 Suffix 相比 Session-SAM 的任务 JCT P95 低 **39.3%–39.6%**，正确任务吞吐高 **34.4%–35.8%**。四组各轮正确数均为 71/72。 [V8 启动](docs/v8-release.md) · [配对评测与复现](docs/v8-suffix-evaluation.md)

应用侧实现了任务调度、会话记忆、证据检索、只读 SQL 和步骤恢复。推理集成使用 vLLM、Qwen2.5-7B-Instruct 和 ArcticInference 的原生 Suffix，项目实现了 Session-SAM 基线及可选的请求内接受反馈。

部署使用单应用进程。跨请求 Suffix 缓存在同一推理进程内共享，应只用于允许共享缓存的请求范围。BIRD Mini-Dev SQLite 的历史结果为 36/500，产品适用范围是配置过库表和业务口径的受控分析。 [评测条件](docs/evaluation.md)

## 架构

```mermaid
flowchart TD
    UI["工作台 / 会话 CLI"] --> API["FastAPI Task API"]
    API --> Ledger[("SQLite 持久化账本<br/>任务 / 步骤 / 尝试 / 会话")]
    Ledger --> Dispatch["Dispatcher<br/>领取、取消、恢复"]
    Dispatch --> Service["TaskService"]
    Service --> Memory["Memory<br/>冻结会话上下文"]
    Memory --> Agent["SQL Agent"]
    Service --> Agent
    Service --> RAG["RAG<br/>检索业务规则和验证引用"]
    Service --> Report["版本化指标 / 简报"]
    Agent --> Model["OpenAI 兼容客户端"]
    RAG --> Model
    Model --> VLLM["vLLM + Qwen<br/>Suffix / Session-SAM"]
    Agent --> SQL["只读 SQL Executor"]
    Report --> SQL
    SQL --> Data[("已登记的业务 SQLite")]
    Service -->|提交步骤、结果与记忆| Ledger
```

## 三条研究主线

| 研究问题 | 对照与实现 | 代表结果 |
| --- | --- | --- |
| **同会话长程记忆** | V9.2 保留可回查的条件版本，按需投影给模型。V10.1 在零售追问中核验成功来源，切换指标时重建过滤条件。 | 订单长链输入 **218,278 → 123,550 Token**（−43.4%）。零售隔两轮恢复来源的目标轮 **0/3 → 3/3**。 |
| **业务规则 RAG（V3）** | 比较固定证据、BM25、稠密检索和 RRF 融合。按数据集和生效日期筛条款，再核对问题所需属性与引用原文。 | 正式集固定证据 → BM25，有据回答 **8/24 → 23/24**。两组缺证据题均 **24/24** 正确弃答。 |
| **全阶段推测解码（V6）** | 用后缀自动机从当前请求和同会话已提交的输出中找草稿，由目标模型验证。覆盖记忆规划、SQL 生成与修复、规则问答、最终回答。 | RTX 4090、Qwen2.5-7B、每组 40 个混合任务。仅回答阶段启用 → 全生成阶段启用，服务端 **JCT P95 从 17.286 降至 10.207 秒（约 41%）**。 |

[V2.2.1 历史对照](docs/research.md#v2-同会话长程记忆)在合成订单上比较两轮窗口和版本化状态，记忆相关轮次从 48/120 提高到 120/120，44 轮整段从 0/12 提高到 12/12。V9.2 两组复测这套旧题均为 672/672。

JCT（Job Completion Time）从任务创建计到终态提交，包含排队、模型调用和工具执行。 [研究设计与判分口径](docs/research.md)

路线图 V5 的扩展对照每组每块运行 239 条，三组四块共 2,868 次提交。全阶段 SAM 比纯 AR 的块内 JCT P95 下降 14.4%–20.6%。并发 1 的吞吐上升，并发 4 的吞吐下降。分母、知识生成覆盖、只读恢复和原生 Suffix 的同栈复现均见 [V5 真机运行手册](docs/v5-reproduction.md)。

## 执行可靠性

V10.1 首版把一笔正确的发票数从 15 改成 16，尽管总体多通过两轮，仍未达到采用门槛。修订版只继承国家和月份，按新指标重建过滤条件，在另一份留出中修复 4 轮、没有新增失败。[错答定位与修订验收](docs/v10-retail-validation.md)

V5 通过真实模型与故障注入验证了模型响应超时、进程退出后恢复、重复提交、取消和 SQL / 知识权限。重启测试在只读查询执行后、步骤提交前结束进程，恢复时沿用原任务和截止时间，并复用已提交的两条模型输出。零售端另有一个可复现的业务错误案例：SQL 执行成功，但把去重客户数算成了去重发票数。 [工程验证与复盘](docs/v5-reliability.md)

## 项目演进

| 阶段 | 主要进展 |
| --- | --- |
| V1 | 建立只读 SQL 问答基线，支持任务持久化、取消和恢复。 |
| V2 | 对比近期窗口、混合检索和查询事件，将条件存成可追溯、可恢复的会话状态。 |
| V3–V4 | 比较业务规则检索方案。V3.2 将版本化口径用于指标查询，V4 用一条参数化 SQL 在同一读快照中计算月度简报的两项指标。 |
| V5–V6 | 从回答阶段扩展到各模型生成阶段的推测解码，用工作台混合任务比较端到端 JCT。 |
| V7–V7.1 | 接入 UCI 零售数据进行跨数据集验证，修复全量库中已复现的日期查询超时。 |
| V8 | 接入原生跨请求 Suffix 和可选的基于验证反馈的草稿长度调整，保留 Session-SAM 供配对评测。 |
| V9 | 增加任务账本的用量归因和记忆计时，按任务类型读取会话历史并加入可选的历史投影。 |
| V10–V10.1 | 加入受限的零售月度来源恢复、日期覆盖提示和指标切换，保留现有 V8 行为供配对比较。 |
| V10.2 | 在受限零售专题歧义中先询问再恢复，记录工作流质量、实际请求和 Token。 |

[更新日志](CHANGELOG.md)

## 工作台与应用接口

| 能力 | 使用方式 |
| --- | --- |
| 多轮查数 | 生成受控 SQLite 查询，返回结果与证据。追问在同一会话内继承适用条件。 |
| 业务规则问答 | 检索按数据集和有效日期登记的资料，回答可附出处。证据不足时可以弃答。 |
| 经营指标与简报 | 中文订单示例提供成交营收、完成订单量和月度经营简报，可下载 Markdown、CSV 和 SVG。 |
| 工作台与试用账号 | 数据集切换、历史、取消、失败重跑、报表下载和运行概览。试用模式有登录及任务归属。 |
| 执行控制 | 单进程队列、幂等提交、状态持久化、步骤审计、重启恢复，以及 SQL 时间、行数和结果大小限制。 |
| 模型服务 | 通过 OpenAI 兼容的 Chat Completions 工具协议接入自托管模型。Qwen 是主要验证配置，可选 vLLM 会话推测解码。 |

中文订单数据由种子生成。UCI Online Retail II 是可选公开数据示例。你可以直接登记其他 SQLite 文件和查询 schema。接入 PostgreSQL、MySQL 等数据库需要新增只读执行适配器并验证取消、超时和 SQL 方言。新业务指标需要登记统计口径并实现查询。 [扩展步骤](docs/customization.md)

## 快速开始

需要 Python 3.11 或更高版本。合成数据准备和后端测试可以在 CPU 上完成，实际问答需要兼容的模型服务。工作台构建还需要 Node.js 24，多轮会话需要配套的 tokenizer 资源服务。

~~~bash
git clone https://github.com/ljf-lingd/AgentServe.git
cd AgentServe
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[web,test]"
python scripts/setup/prepare_public_demo.py
python -m pytest -q
~~~

已运行兼容模型服务时，把 [app.demo.json](configs/app.demo.json) 里的 `base_url` 和 `model` 改成服务返回的地址和模型名，或复制为自己的配置后使用 `--config`。随附示例指向 `http://127.0.0.1:8000/v1`、模型名 `agent-qwen`。

~~~bash
python -m agentserve --config configs/app.demo.json --database demo_orders --question "一共有多少位客户？"
~~~

合成数据库的金标是 **6 位客户**。工作台启动、合成订单和 UCI 示例见 [安装指南](docs/getting-started.md)。模型替换与私有数据接入见 [扩展指南](docs/customization.md)。

## 工作台历史验收（V7.1–V8）

V7.1 在 RTX 4090 上使用 Qwen2.5-7B-Instruct，UCI 零售固定正式集 **47/48 轮正确**、**8/8 段多轮会话全对**、**零 SQL 超时**。唯一错误是把去重客户数查成了去重发票数。13 个历史超时任务经改写后，在原 1 秒 SQL 预算下全部符合金标。

同系列实验中，UCI 全量数据为 1,067,371 条交易明细，规模对照为 215/216。V8 收尾覆盖了另一条多轮错答，修复后按原始明细独立复算了销售额。 [实验条件与复现入口](docs/evaluation.md) · [多轮条件回归](docs/v8-release.md#多轮条件回归)

## 目录

| 路径 | 内容 |
| --- | --- |
| [src/agentserve](src/agentserve) | API、任务应用层、模型协议、只读查询、会话、知识和分析 |
| [web](web) | React / TypeScript 浏览器工作台与 Playwright 测试 |
| [configs](configs) | API、模型与示例数据集配置 |
| [scripts](scripts) | 数据准备、模型探针、回放和验收 |
| [V9–V10.1 复现与演示](docs/v9-v10-reproduction.md) | 账本、长历史、零售配对验证与演示 |
| [V8 运行与评测](docs/v8-release.md) | 推理配置切换、数据准备及实验分母 |
| [serving/vllm](serving/vllm) | 可选 vLLM 启动器与推测解码实现 |
| [tests](tests) | API、执行边界、恢复和业务功能回归 |

维护者为 [ljf-lingd](https://github.com/ljf-lingd)。一般问题可以通过 GitHub Issues 反馈，贡献前请看 [CONTRIBUTING.md](CONTRIBUTING.md)。

项目自有代码采用 [MIT 许可证](LICENSE)。数据、模型和上游资料的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
