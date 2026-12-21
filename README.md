# tcm-rag

面向多来源中草药资料问答的可验证 RAG 工程系统，支持连续追问、按字段查证和从答案回到原始记录或 PDF 原页。

**技术栈** · Python 3.11+ / FastAPI / SQLite + FTS5 / LangGraph / PyMuPDF，可选 DeepSeek 与 BGE + Qdrant。

- **受控混合推理**：明确问句走本地模板，复杂问法可交给有预算的模型解析。宿主校验需求，固定工具执行查询。
- **多源证据追溯**：结构化字段保留来源指针，PDF 引文绑定页码和文本位置。逐字或句界校验失败时回退原文。
- **评测驱动演进**：用同版本检索对照区分召回与字段覆盖问题，用冻结原答回放隔离引用校验缺陷。
- **幂等与交付**：浏览器保存待确认请求，服务端按编号回放已记账结果。Docker 仅打包运行白名单内的文件。

## 系统架构与数据流

以“查询黄芪的 ETCM 药用部位和药典功能与主治”为例，系统将药材、字段与来源分别绑定。
继续问“它的性味呢？”时，只有能唯一确定指代才继承对象。对象不明时先澄清，指定来源缺项时明确显示缺失。

```mermaid
flowchart LR
    U["用户提问 / 连续追问"] --> API["FastAPI 路由与幂等账本"]
    API -->|新请求| S["会话对象范围与追问继承"]
    S --> T["确定性模板"]
    S --> M["可选有界模型理解<br/>W 最多 3 次请求 / 脱敏预检"]
    T --> R["统一字段与来源规则"]
    M --> R
    R -->|对象或来源不确定| Q["向用户澄清"]
    R -->|需求通过| X["固定只读执行器"]
    X --> E["ETCM 2.0 / SQLite"]
    X --> P["中国药典 / FTS5"]
    X -.独立评测.-> D["公开 PDF 适配器"]
    E --> C["宿主校验字段覆盖"]
    P --> C
    D --> C
    C -->|结构化结果及缺项| A["SQLite 答案库"]
    C -->|候选引文| V["证据 ID / 逐字匹配 / 句界"]
    V -->|通过| A
    V -->|失败| F["回退原文"]
    F --> A
    API -->|已记账请求回放| A
    A --> UI["前端历史回看与出处回查"]
```

**模型能决定什么？**

- 可选 W 策略生成类型化需求，宿主检查对象、字段、来源与交付能力。一次修正与复核计入同一请求预算。
- 工具预检只回传标量字段的可用状态，隐藏字段值、PDF 正文、路径和来源 ID。问句、名称与字段名仍会进入模型。
- 复核意见不一致时请求澄清。模型不能自行改写来源记录，也不能删掉缺失字段来满足覆盖检查。

**证据如何回查？**

- ETCM 记录可按来源文件指纹与 JSON Pointer 回查。成分和靶点关系分页返回，当前页只代表部分记录。
- 药典按药材范围定位字段。公开 PDF 评测独立建索引，复用引用管线，保留物理页、印刷页、原文块和偏移。
- 引文校验失败时展示来源原文，保留模型原答供排查。历史字段答案按会话归属读取，刷新无需重新调用模型。

## 快速开始与依赖选择

> **请勿运行根目录历史 277 行 `requirements.txt`。** 按目标选择以下依赖，外部克隆优先走路径 A。

| 依赖文件 | 使用场景 |
| --- | --- |
| [requirements-ci.txt](requirements-ci.txt) | 全仓离线 CI，包含主应用依赖，推荐外部克隆使用 |
| [requirements-research-chat.txt](requirements-research-chat.txt) | 主 Web 应用最小运行环境 |
| 其他专项 `requirements-*.txt` | 仅在复现相应可选实验时按文档安装 |

以下命令在 Linux / WSL 仓库根目录执行。确认 Python 3.11+ 与 SQLite FTS5 可用，在新克隆中创建环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 路径 A · 外部克隆，约 3 分钟验证

无需私有数据、API Key 或外部服务。首次安装可能需要联网，实际用时取决于下载速度与机器配置。

```bash
python -m pip install -r requirements-ci.txt
python -m scripts.run_offline_ci
python -m unittest -v tests/test_public_pdf_eval_adapter.py
```

全仓检查默认输出到 `var/ci`，本地核验记录为 **1,914 项全通过、0 跳过、0 外网请求**。
最后一条命令单独运行已纳入 CI 的合成样例，便于快速定位 PDF 适配器问题。

想观察同一条原答如何从回退变为通过，可读[公开 PDF 确定性回放](docs/PUBLIC_PDF_RAG_DEMO.md)和[评测协议](docs/PUBLIC_PDF_EVAL.md)。
完整回放需要另备原 PDF、索引和冻结记录，干净克隆不含本机 `var/` 产物。

### 路径 B · 完整本地知识库 Web 预览

先准备有权使用的 ETCM 原始快照、药材与关联侧库、药典 PDF、解析结果和修订数据。
按[发布说明](docs/DATA_RELEASE_BENCHMARK.md)核对[构建脚本](scripts/build_data_release.py)中 `defaults()` 的输入路径。

**迁移目录后请新建发布版本。** `sources.private.json` 记录本机绝对路径，旧发布可能仍指向迁移前的目录。
以下示例使用默认源位置。若源位置不同，在构建命令中追加 `--config /path/to/local-sources.json`。

```bash
python -m pip install -r requirements-research-chat.txt
release=var/data_releases/r1_local_$(date +%Y%m%d_%H%M%S)
python -m scripts.build_data_release --out "$release"
python -m scripts.build_data_release --check --out "$release"
```

构建会在新目录生成独立词法索引和发布清单，已有目录不能覆盖。只读核验通过后，在同一终端启动服务。

```bash
python -m scripts.preview_local_tasks \
  --port 7896 --state var/qa_preview \
  --research-selection fixed \
  --rag-release "$release"
```

打开 **http://127.0.0.1:7896/**。此命令默认关闭外部模型，可用明确模板验证资料查询。
如需同时查看引用资料页，在启动命令末尾追加 `--rag`，访问 `/rag`。

1. 输入“查询黄芪的 ETCM 药用部位和药典功能与主治”，核对两个字段的来源标签。
2. 打开出处，核对药材、字段和原文。遇到缺项时检查系统是否保留了该字段及其状态。
3. 刷新页面，检查已保存的字段答案能否在原消息位置恢复。

以上是开发走查问法。真实模型理解、向量检索与研究工作台的启用范围见[功能状态](docs/FEATURE_STATUS.md)。

## 量化评测与工程验证总表

每行对应独立的版本、样本和验收标准。离线 CI 使用合成数据和模型替身，真实模型首测与已暴露题回归分开记录。

| 验证对象 | 已核验结果 | 证据与适用范围 |
| --- | --- | --- |
| 离线 CI 门禁 | 671 个文件语法检查，218 个模块，**1,914 项单测全通过，0 跳过、0 外网请求** | 本地核验快照。[Git 基线](audits/qa_release_v1/README.md)为 217 模块、1,891 项 |
| ETCM 2.0 快照 | **2,076** 份药材快照、**211** 个靶点、**34,924** 行关联 | [数据审计](audits/data_rag_r1/README.md)核对来源指纹，关联行未逐条做科学验证 |
| 《中国药典》2025 年版一部 | **616** 个条目、**8,665** 个片段 | [不可变发布](docs/DATA_RELEASE_BENCHMARK.md)绑定源文件、索引和代码指纹 |
| 数据层与 HTTP 契约 | 30 项用例、66 份来源记录。SQLite **30/30**，Docker HTTP **30/30**，故障注入 **7/7** | [固定用例](eval/README.md)与[契约报告](audits/tcm_golden/report.md)按层检查字段、出处及错误响应 |
| 限定字段定位 | 24 题中默认守卫边界 **6/6**，跨药材错块 **0**。命中 **12/18 → 18/18**，Recall@5 **64.8% → 98.1%**，MRR@5 **0.667 → 1.000** | [已暴露题同题回归](docs/SCOPED_RECALL_EVALUATION.md)，命中允许部分字段仍缺失 |
| 四路检索消融 | 同版本保留题首测均 **9/10**，正例 Hit@5 均 **6/6** | [检索对照](docs/RAG_RETRIEVAL_COMPARISON.md)区分任务状态和证据召回 |
| 有界模型理解 | W 策略 **5/8**，单轮基线 G **4/8**。P95 分别为 **8.46 s** 和 **16.48 s** | [真实故障回归](audits/requirements_feedback_v1/live_regression_result.md)，两组各含 6 个业务场景与 2 个边界场景 |
| 连续追问 | 新表述首测 **3/4**。修复追问前缀后，**10 模块、112 项**离线回归通过 | [真实首测](audits/qa_live_acceptance_v1/README.md)保留原分，[修复回归](audits/qa_followup_fix_v1/README.md)单列 |
| 公开 PDF 句界 | NARA 36 CFR Part 1254 受控回放 **2/2** 从 `original_fallback` 转为 `composed` | [回放](docs/PUBLIC_PDF_RAG_DEMO.md)与[复测](docs/PUBLIC_PDF_EVAL.md)记录 `raw_exact: 2/2, final_exact: 2/2` |
| 请求幂等恢复 | **114 项**离线测试与 **7 组** Chromium 故障注入通过 | [请求恢复](audits/chat_request_recovery_v1/README.md)覆盖响应丢失、刷新和同编号重试 |
| 历史回看 | **47 项**离线测试与 **21 组**浏览器检查通过 | [历史恢复](audits/chat_history_recovery_v1/README.md)限会话内仍保留交付键的字段答案 |
| Docker 最小白名单 | **229** 份运行文件摘要一致，镜像检查发现 **0** 份私有数据或密钥 | [交付核验](audits/qa_followup_release_v1/README.md)仅覆盖该次本地镜像 |

### 为什么主链路保留确定性精确查询与 BM25？

同版本保留集的单题平均检索耗时如下。该组测量不含完整聊天交互，不能直接推算线上吞吐量。

| 精确字段 | BM25 | BGE-small-zh + Qdrant | BM25 与稠密检索的 RRF 融合 |
| ---: | ---: | ---: | ---: |
| **2.28 ms** | **11.67 ms** | **79.69 ms** | **86.56 ms** |

四路在同一道五味子问题上都取回了完整原文。覆盖检查却把“性味”和“性味与归经”两个可替代标签同时列为必需项，误报缺失。
因此优先修复字段别名规则，主链路保留精确字段定位与 BM25，向量和融合方案留作可选对照。

### 如何判断一次修复改善了什么？

- **追问继承**：先检查前缀解析是否保留上轮对象。对象丢失时，理解阶段就会要求补充信息，检索器没有执行机会。
- **引用句界**：固定模型原答、证据 ID 和坐标，只改变英文句点与节号末尾的判定规则。两例改善来自校验器。
- **交付恢复**：浏览器在发送前保存请求编号。响应丢失后，同问题同模式可手动复用编号，刷新只读取会话，避免重复提交。

## 目录结构与核心文档导航

| 位置 | 关注点 | 建议入口 |
| --- | --- | --- |
| `app.py`、`templates/`、`assets/` | FastAPI 会话、前端提交与恢复 | [应用入口](app.py) · [浏览器请求管理](assets/web/chat_requests.js) |
| `tcm/dataops/` | Agent 需求理解、工具预检与修正预算 | [反馈实现](tcm/dataops/requirements_feedback.py) · [策略边界](audits/requirements_feedback_v1/README.md) |
| `tcm/` | 知识发布、检索和引用校验 | [发布实现](tcm/data_release.py) · [检索](tcm/rag_retrieval.py) · [引用管线](tcm/rag_pipeline.py) |
| `scripts/` | 本地预览、离线检查与发布构建 | [启动脚本](scripts/preview_local_tasks.py) · [CI 入口](scripts/run_offline_ci.py) |
| `tests/`、`eval/` | 单测、冻结样本与回归契约 | [PDF 适配器](tests/test_public_pdf_eval_adapter.py) · [引文校验](tests/test_rag_model.py) |
| `audits/`、`docs/` | 版本化验收记录与操作指南 | [文档索引](docs/README.md) · [架构与进度](docs/TCM_PROJECT_ROADMAP.md) |

现场演示可从[业务案例](docs/PROJECT_DEMO.md)开始，沿[技术取舍与证据](docs/INTERVIEW_EVIDENCE.md)追到实现。
交付前可按[使用说明](docs/NEW_USER_GUIDE.md)与[小批量使用验收方案](docs/QA_USER_ACCEPTANCE.md)复核操作和失败提示。

## 来源与许可证

本项目基于Souvik Majumder的[Multi-Agent-Medical-Assistant](https://github.com/souvikmajumder26/Multi-Agent-Medical-Assistant)改造，保留原作者署名与[Apache-2.0许可证](LICENSE)。旧版影像/语音/联网组件暂留代码、默认关闭，见[可选功能](docs/OPTIONAL_FEATURES.md)和[原医疗组件资料来源](assets/extra_details.md)。代码许可证不自动授权重新分发PDF、ETCM记录或模型权重。

本项目用于本地开发与验证，不宣称已有商业用户、临床应用或生产规模运行。
名称映射和资料抽取不代表完成人工身份核验；缺项不以其他资料替代，不提供个体诊疗方案。
