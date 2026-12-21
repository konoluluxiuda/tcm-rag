# 公开 PDF 引用评测

用本地 PyMuPDF 提取公开数字 PDF，建独立 SQLite FTS5/BM25 索引，再通过现有 FastAPI 路由和 `RagPipeline` 引用。它不走原生药典导入、不测试 OCR，也不把指定文档内的排名当作全库检索能力。

如果只看两个典型故障及前后对照，直接运行 [3 分钟引用演示](PUBLIC_PDF_RAG_DEMO.md)。

## 先做离线复查

在 WSL 的项目根目录运行，不需要 API key，也不会联网：

```bash
.venv/bin/python -B -m scripts.verify_public_pdf_eval var/rag_public_pdf_a41c7e329d58
.venv/bin/python -B -m scripts.verify_public_pdf_eval var/rag_public_pdf_accept_43a56af87bd2
```

该命令不执行结果目录里的脚本。它验证冻结清单、两个原 PDF 的 SHA-256、物理页和印刷页，重新提取原块并核对坐标、引文和归一化文本偏移。`verified_quote_spans` 统计模型原文和最终引文的出处位置，不是通过题数。`saved_*` 是已有指标，不是新生成结果。

要离线复跑新页的检索、原文和固定答案，先核对 `offline-check.py.txt` SHA-256 与 `frozen.json` 的 `offline_driver_sha256` 一致，然后运行已审查的本地脚本：

```bash
.venv/bin/python -B -c 'from pathlib import Path; p=Path("var/rag_public_pdf_accept_43a56af87bd2/offline-check.py.txt"); exec(compile(p.read_text(), str(p), "exec"))'
```

这个脚本绑定本次数据和源码版本。它重提取原块并核对索引，用固定答案复跑正例；无证据题用本地替身检测是否走到模型分支，不会发出真实请求。

## 复跑无证据准入

下面仍走真实 FastAPI 路由和引用管线。替身只记录生成分支是否触发，不请求真实模型：

```bash
PUBLIC_PDF_EVAL_ROOT=var/rag_public_pdf_accept_43a56af87bd2 \
  .venv/bin/python -B -m scripts.check_public_pdf_frozen
```

纯合成 fixture 单元测试（纳入离线 CI，无需冻结 PDF 目录）：

```bash
.venv/bin/python -B -m unittest -v tests.test_public_pdf_eval_adapter
```

现行 `scripts.public_pdf_eval_adapter.PdfSearch.rank` 保留原始 BM25 候选；只有 `search` 才决定哪些块可送入生成。仅当独立评测题以 `How many …` 问一个可识别的多词对象时，块须命中至少一个被计数对象的词干，不能只命中背景词。原拼图题仍能查到复印台候选，但 API 返回 `no_match`，生成分支未触发；真实 PDF 中的微缩胶片限额同义问法和来源范围测试仍能引用正确文段。该筛选不会证明文段包含所问数量，也不识别完全没有共享词的改写；不用于原生 `ReleaseSearch`。已有冻结报告不改动。

## 新一轮怎么做

1. 在 `var/` 新建目录。保留官网 URL、可复用依据、PDF 字节 SHA-256、物理页和印刷页。只索引许可清楚且与任务有关的正文，不收集个人记录或第三方插图。
2. 复用历史 `archive-adapter-final.py.txt` 的 `make_index(root, plan)` 建索引；加载新目录使用 `scripts.public_pdf_eval_adapter.PdfSearch`，并记录版本。`plan.json` 指定选页/块、题目、正确原句和出处、无证据题与请求上限。先手工核对原页和原文，再做离线预验；保留误召回，不在见到模型输出后改题或改分。
3. 新运行低风险且获批准后，先冻结 `plan.json`、`sources.json`、PDF、索引、适配器、`original.json`、精确请求哈希和源码 SHA。已有 `single-run.py.txt` 可作一次性 FastAPI 驱动参考；有 `started.json` 的运行不要再执行。每题一次、不自动重试；未知状态即停。仅使用本项目官方 DeepSeek 配置，密钥不进证据。
4. 分开查看 `*-result.json` 的原答、最终引用和 `report.json`。分别计检索、内容、出处、回退和无证据分支。`original_fallback` 不算严格通过。无证据误命中时在测试中拦住真实调用，但不要把拦截算成产品通过。

## 来源与验收边界

- [NARA 研究员培训 PDF](https://www.archives.gov/files/research/start/researcher-orientation.pdf)；[NARA 公开内容规则](https://www.archives.gov/files/about/policies/nara0807.pdf#page=6)。新页为物理/印刷 17–19。
- [GovInfo 2025 年版 36 CFR Part 1254 PDF](https://www.govinfo.gov/content/pkg/CFR-2025-title36-vol3/pdf/CFR-2025-title36-vol3-part1254.pdf)；[GovInfo 公版政策](https://www.govinfo.gov/about/policies#public-domain-copyright)。新页为物理 9–11，印刷 729–731。
- 只用官方档案流程文字。引文偏移针对逐块归一化后的文本，不是 PDF 字节偏移。PDF、索引、生成记录和密钥不进源码；本评测不提供现行办事或法律建议。
- 新页报告：`var/rag_public_pdf_accept_43a56af87bd2/report.json`。四次实际请求，原始内容 4/4，最终严格 3/4。数字节号后的英语句点仍可能导致保守回退。无证据题因 `board` 命中复制台段落，走到了生成分支；本地拦截阻断了真实请求，产品拒答计失败。
