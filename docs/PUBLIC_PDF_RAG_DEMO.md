# 3 分钟演示：同一条模型原答，为什么先回退、后通过？

**结论：**模型已选中正确原句。旧版拒绝的是引用边界，不是答案内容。修复后，同一份原答通过了确定性的引文校验；请求、模型原答、引用对象和原文坐标均未改变。

## 0:00–0:40 | 先看故障

系统要从 PDF 选出要求的完整句，并绑定到原文。模型交回句子和证据 ID，后端只接受来源 ID 合法、原文逐字匹配、起止位置符合句界的引文。任一检查失败，就展示原文 `original_fallback`，不自动重问模型。

- **D1，普通英文句点。**问题要求两条操作说明：不要移除装订物；如果它妨碍查阅，咨询工作人员。两条本来就是独立原句。旧规则不识别这处英文 `.`，把完整摘录拒掉。
- **F2，节号后的英文句点。**第一句以 `§§ 1254.36 and 1254.72.` 结束，第二句讲微缩胶片。基础英文修复不能把数字末尾的点当作句点，因此两条正确原句再次触发回退。

## 0:40–1:40 | 跑一遍受控回放

在 WSL 项目根目录运行。需要已有 `.venv` 和本机 `var/` 保存的公开 PDF、索引与评测记录；干净克隆不包含这些文件。命令不执行证据目录里的脚本，不加载密钥，也禁止联网。

```bash
.venv/bin/python -B -m scripts.demo_public_pdf_rag
```

预期关键输出（完整 SHA-256 也会打印）：

```text
D1 original_fallback -> composed | orientation-p15-b7 physical=15 printed=15 offsets=[[0, 40], [41, 125]]
F2 original_fallback -> composed | cfr-p9-b22 physical=9 printed=729 offsets=[[0, 77], [78, 148]]
Offline replay: 2/2 accepted, 0 real model calls.
```

左边是**修复前的真实调用记录**，不是本次重跑旧代码。右边由本机 FastAPI `POST /api/rag/answers` 回放旧模型原答实际生成。脚本还核对历史前后两次真实 DeepSeek Flash 调用的**完整请求体**和**模型原答文本**的 SHA-256，并重新提取 PDF 核对引用出处。偏移是归一化后文本的字符区间，右端不包含；不是 PDF 字节偏移。

## 1:40–2:30 | 解释改动与负例

`tcm.rag_pipeline._sentence_stop` 先承认普通英文句子的端点，再窄化支持带 `§` 或 `§§` 的行内节号：点号后须有空白和像下一句的开头，不能凭数字后有点就切分。没有放宽原文逐字、证据 ID、来源或偏移检查。小数 `1.5`、节号内点 `12.4.7`、`U.S.`、`Dr.`、编号或标题和被裁掉的否定/条件都有回归负例。

```bash
.venv/bin/python -B -m unittest -v \
  tests.test_rag_pipeline.PipelineTests.test_english_pdf_full_sentence_can_end_after_a_marked_dotted_section_reference \
  tests.test_rag_pipeline.PipelineTests.test_english_pdf_quote_rejects_mid_sentence_dots_at_both_edges
```

## 2:30–3:00 | 给出处，讲清边界

| 案例 | 官网原件 | 物理页 / 印刷页 | 本地前后证据（目录下的 `report.json` 和 `frozen.json`） |
| --- | --- | --- | --- |
| D1 | [NARA 研究员培训 PDF](https://www.archives.gov/files/research/start/researcher-orientation.pdf) | 15 / 15 | `var/rag_public_pdf_a41c7e329d58` → `var/rag_public_pdf_retest_867f724d39bf` |
| F2 | [GovInfo 2025 年版 36 CFR Part 1254](https://www.govinfo.gov/content/pkg/CFR-2025-title36-vol3/pdf/CFR-2025-title36-vol3-part1254.pdf) | 9 / 729 | `var/rag_public_pdf_accept_43a56af87bd2` → `var/rag_section_terminal_eval_IrrK415U` |

这是公开数字 PDF 实验：PyMuPDF 提取文字，独立的 SQLite FTS5/BM25 适配器提供证据，复用项目的 FastAPI 与引用校验。正式药典检索默认走 `ReleaseSearch`。独立评测中的计数词面准入不能判断语义是否充分；本演示不测 OCR、不代表全库召回率、医学准确率或整体系统提升。

## 简历备选

按实际参与范围二选一。若主要负责复跑和核对，选第二条，不写成独立实现。

- **负责实现：**完善 RAG 引文句界校验，用公开 PDF 和冻结的 DeepSeek 原答复现并修复英文句点、数字节号误拒，保留逐字及来源核对。
- **负责验证：**复跑公开 PDF 引用回归，将同一份 DeepSeek 原答通过 FastAPI 回放，核对误拒修复、官方原页和原文偏移。
