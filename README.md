# Scientific Paper RAG System

A research-paper question answering system built with **FastAPI**, **Docling**, **Sentence Transformers**, **Hybrid Retrieval (Dense + BM25 + RRF)**, and **Cross-Encoder Reranking**. The system retrieves evidence from scientific PDFs and uses an OpenAI-compatible LLM API to generate grounded answers with source metadata.

## 本地运行与演示

本地已准备 Python 3.12、Windows 独立环境 .venv-win 和两套模型权重。已有基础索引时，双击 start-local.cmd 后打开 [Paper Desk](http://127.0.0.1:8766/)。启动脚本以 --shared-model 从同级 reliable_deep_research 的 .env 仅读取模型接口、模型名和密钥到当前进程。独立使用本项目 .env 时运行 `python serve_local.py`。

先选正文、混合检索和重排，检查返回的文献 ID、页码、片段与分数。再切换参考文献，输入“哪篇参考文献的标题提到了 CTCF architectural protein？”，勾选翻译后生成回答。点击 [1] 可以定位原文。问答会发送问题和召回的证据给配置的模型服务。查找证据在本地执行。

## 五篇论文的百题开发集

[100 道题与证据页码](evaluation/papers_100.json) · [建库脚本](scripts/build_paper_suite.py) · [离线评测](scripts/evaluate_papers.py)

原论文 155 段，新增 [BioBERT](https://arxiv.org/abs/1901.08746) 128 段、[PubMedBERT](https://arxiv.org/abs/2007.15779) 253 段、[SciBERT](https://arxiv.org/abs/1903.10676) 74 段、[SPECTER](https://arxiv.org/abs/2004.07180) 157 段。新增论文通过 PyMuPDF 按页提取，使用本地分词器按 114 Token 窗口、92 Token 步长切片，页码为 PDF 物理页。新增文献整页文本归入 body，未单独识别参考文献。原论文沿用 Docling 索引。共 767 段，检索范围为所有文献全文。

| 方案 | 已知证据 Hit@3 | MRR@5 | 已标注 Recall@5 | 跨文献两段均命中@5 |
|---|---:|---:|---:|---:|
| BM25 | 21/85 | 0.2488 | 0.3647 | 1/15 |
| Dense | 29/85 | 0.2580 | 0.3941 | 1/15 |
| 双路 RRF | 36/85 | 0.3504 | 0.4353 | 1/15 |
| 双路并集加重排 | 35/85 | 0.3835 | 0.4647 | 2/15 |

题目由助手根据片段编写并部分标注。20 道关键词、20 道改写、20 道中文、10 道数值或表格题各标一个已知片段，15 道跨文献题各标两个片段。Hit@3 只需命中其一。第 78 题的 BIOSSES 指标证据已校正，按原始排名重新计分。未做独立人工复标，未命中标注不等于没有相关证据。

另有 15 道预设无答案题，四组均返回非空候选。未调用生成模型，未测最终拒答率。中文题直接输入模型，RRF 命中 5/20，重排命中 2/20。数值题则从 8/10 到 9/10。后续可在独立样本上验证跨语言重排与跨文献覆盖策略。

使用基础索引和本地模型运行以下命令。首个脚本仅在缺少 PDF 时下载论文，已有附加索引将复用。第二个脚本输出 data/evaluation/papers_100.json，每一行含前五个片段标识和评分。

```powershell
.\.venv-win\Scripts\python.exe -m scripts.build_paper_suite
.\.venv-win\Scripts\python.exe -m scripts.evaluate_papers
```

## 单篇论文历史对照与复现

同一篇 DCMAGRN 论文，共 155 个片段。固定 24 个问题，每题只标注一个已知证据。前四题来自原开发集，新增 20 题由助手依据论文片段编写，包含中文和改写问题。多题可能指向同一片段。该集合用于诊断检索，不足以估计其他论文的表现。

| 方法 | 前 16 题 Hit@3 | 后 8 题 Hit@3 | 全部 Hit@3 | MRR@5 | 已标注 Recall@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 16/16 | 0/8 | 16/24 | 0.646 | 0.667 |
| Dense | 11/16 | 4/8 | 15/24 | 0.524 | 0.667 |
| 双路 RRF | 13/16 | 2/8 | 15/24 | 0.646 | 0.708 |
| 双路候选并集 + Cross-Encoder | 16/16 | 2/8 | 18/24 | 0.701 | 0.750 |

第 17 至 20 题为中文问题。直接使用中文时，双路候选并集加重排命中 0/4。使用 qwen3.8-flash 翻译后命中 3/4。翻译只在问答时按需启用，会增加一次模型调用。保存的译文可离线重放。编号校验只确认引用能定位到返回的片段，无法确认结论是否有原文支持。

```powershell
.\.venv-win\Scripts\python.exe -m pytest test -q
.\.venv-win\Scripts\python.exe -m scripts.compare_rankings
.\.venv-win\Scripts\python.exe -m scripts.compare_rankings --translated
```

[原始问题](evaluation/retrieval_checks.json) · [冻结译文](evaluation/translated_checks.json) · [评测实现](scripts/compare_rankings.py)

## 增加其他论文

将另一篇论文独立解析为带标签的 JSON 数组。每条包含 chunk_id、source、text、embed_text、content_type、pages 和 headings。基础索引保留旧 ID，额外文献使用文献 ID 加片段 ID。下面的命令先在临时目录生成和验证索引，再发布到 data/collections。重启后用 GET /rag/documents 查询，向 /rag/search 或 /rag/ask 传入 document_id 过滤。

```bash
python -m scripts.build_docling_embedding --input second_tagged.json --document-id paper2
```

使用双文档合成样例验证了重复局部 ID、同名 PDF、过滤隔离与不兼容模型拒绝。五篇语料上的跨论文检索结果见上表。正文和参考文献依赖已有标签，多栏排版可能导致正文被划入参考文献。

## Features

- **Document processing:** Docling-based parsing and structure-aware chunking, retaining page numbers, section headings, and content type.
- **Embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions).
- **Retrieval:** Dense cosine similarity, BM25 keyword retrieval, and Reciprocal Rank Fusion (RRF).
- **Optional reranking:** `cross-encoder/ms-marco-MiniLM-L6-v2` reorders a larger retrieved candidate pool.
- **Grounded question answering:** Prompt construction from retrieved chunks and answer generation through an OpenAI-compatible endpoint.
- **REST API:** `/rag/search` and `/rag/ask`, with input validation and optional `rerank` control.
- **Testing:** FastAPI route tests and small-scale retrieval/answer comparison experiments.

## Architecture

```text
                      Offline indexing
 PDF (one document) -> Docling parser -> Chunking -> chunks.json
                                                  |
                                                  v
                                          Embedding model
                                                  |
                                                  v
                              embeddings.npy + manifest.json

                       Online retrieval / QA
 User query -> FastAPI -> RetrievalService
                             |             |
                             |        scope filtering
                             |             |
                             +------ Dense + BM25 ------+
                                                        |
                                               RRF (rerank=false)
                                                        |
                              if rerank=true: candidate recall + union
                                                        |
                                               Cross-Encoder reranking
                                                        |
                                          Relevant chunks + metadata
                                                        |
                                 /rag/search: return evidence
                                 /rag/ask: PromptBuilder -> LLM -> answer
```

The offline pipeline creates an index ahead of time. API requests **do not parse or re-embed PDFs on every question**.

## Repository layout

```text
.
├── api/                        # FastAPI RAG routes
├── rag/                        # Retrieval, reranking, indexing, prompting
│   ├── index_store.py
│   ├── docling_retrieval.py
│   ├── docling_fusion.py
│   ├── embedding_service.py
│   ├── retrieval_service.py
│   ├── reranker.py
│   ├── prompt_builder.py
│   └── rag_service.py
├── schemas/                    # Request/response schemas
├── scripts/                    # Index builders and evaluation scripts
├── evaluation/                 # Small retrieval development set
├── requirements/               # Separate Docling environment definitions
├── test/                       # Automated tests
├── config.py                   # Settings and model defaults
├── main.py                     # FastAPI application
├── llm_service.py              # Basic chat API support
├── requirements.txt            # Main API/retrieval dependencies
└── .env.example                # Local API configuration template
```

Some legacy PDF-processing and retrieval modules are kept for experiments; the active Docling retrieval path uses `rag/index_store.py`, `rag/docling_retrieval.py`, and `rag/docling_fusion.py`.

## Setup

### 1. Clone and prepare Python

```bash
git clone https://github.com/Tamato/fastapi-rag-agent.git
cd fastapi-rag-agent

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Python **3.10** was used during development. The main requirements record the project's Python dependencies; PyTorch installation can vary by operating system and CPU/CUDA environment. For the separate Docling parsing environment, refer to `requirements/docling-conda.yml` and related files. **A clean-room installation on other machines has not yet been verified.**

### 2. Configure the LLM

```bash
cp .env.example .env
```

Edit `.env` locally:

```dotenv
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_MODEL=your_model_name
```

`LLM_MODEL` has a default in `config.py`. Replace it or override it to match a model offered by your API provider. **Never commit `.env` or API keys.**

### 3. Prepare the PDF

The current preprocessing scripts use **fixed input/output paths**, not CLI arguments. Place the sample paper at:

```text
data/papers/sample.pdf
```

If your checkout's scripts specify a different PDF input path, either use that exact path or update the path in the script before running it. The sample PDF and generated data are not included in the public repository; obtain a PDF you are permitted to use.

### 4. Build the chunks and embedding index

Run preprocessing in the appropriate environment (the Docling stage may require its separate environment):

```bash
python -m scripts.build_docling_chunks
python -m scripts.build_docling_embedding
```

Expected paths for the current setup:

```text
data/processed/docling/chunks.json
data/processed/docling/index/chunks.json
data/processed/docling/index/embeddings.npy
data/processed/docling/index/manifest.json
```

In the reference experiment, the pipeline produced **155 chunks** and a **155 × 384** normalized embedding matrix. Different documents may yield different counts.

> These scripts currently execute the build process even if called with `--help`; do not append `--help` expecting a usage screen.

### 5. Start the API

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` in the environment where the server is reachable. When running on a remote machine, use an appropriate SSH port forward or network configuration.

## API examples

### `POST /rag/search`

Retrieve evidence without calling the answer-generating LLM:

```bash
curl -X POST http://127.0.0.1:8000/rag/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Which datasets were used to benchmark DCMAGRN?",
    "method": "hybrid",
    "top_k": 3,
    "scope": "body",
    "rerank": true
  }'
```

Parameters:

| Field | Meaning |
| --- | --- |
| `query` | User question |
| `method` | `dense`, `bm25`, or `hybrid` |
| `top_k` | Number of returned chunks |
| `scope` | `body`, `reference`, or `all` |
| `rerank` | `false` for the original retrieval path; `true` to enable Cross-Encoder reranking |

The response includes ranked evidence with `chunk_id`, `content`, `pages`, `headings`, `source`, `score`, and `score_type`. In hybrid mode, `score_type` is `rrf` without reranking and `cross_encoder` with reranking.

### `POST /rag/ask`

Retrieve evidence, construct a prompt, and generate an answer:

```bash
curl -X POST http://127.0.0.1:8000/rag/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Which datasets were used to benchmark DCMAGRN?",
    "method": "hybrid",
    "top_k": 3,
    "scope": "body",
    "rerank": true
  }'
```

The response includes `query`, `answer`, `sources`, and `model`. The `/rag/ask` endpoint requires a valid LLM endpoint and API key. The basic chat routes in `main.py` are separate from the RAG-specific routes.

## Historical evaluation (before lexical filtering changes)

The project includes `evaluation/dcmagrn_retrieval_dev.json`, a **four-question development set** with partially annotated relevant evidence. These results are exploratory, not a statistically robust benchmark.

| Method | Known-evidence Hit@3 |
| --- | ---: |
| Hybrid RRF | 3/4 |
| Hybrid + Cross-Encoder | 4/4 |

For the question *“Which datasets were used to benchmark DCMAGRN?”*, an earlier Hybrid RRF run returned:

```text
docling_0044 -> docling_0048 -> docling_0051
```

With reranking enabled, it returned:

```text
docling_0060 -> docling_0005 -> docling_0018
```

The reranked evidence included the GEO accessions **GSE178341** and **GSE200997**, which the answer-generating model was then able to report. These IDs and chunk rankings are tied to the current indexed paper and configuration, not guaranteed for other PDFs.

Run the API regression suite:

```bash
python -m pytest test/test_reg_search_api.py -q
```

The original route suite contains 12 checks. Note that these API tests use a fake retrieval service; the actual retrieval/reranking behavior was also checked separately against the indexed document.

## Limitations and planned extensions

- The original base index covers one PDF. The expanded evaluation uses five papers.
- PDF parsing of multi-column scientific pages may introduce occasional reading-order errors.
- The original four-question set and the expanded 24-query diagnostic set are partially labeled.
- BM25 indexes are cached per scope within each service instance. Reload the service after rebuilding the offline index.
- Additional indexes load on restart. PDF parsing and tagging remain offline steps.
- API deployment, concurrency, authentication, and clean-environment reproducibility need further validation before production use.

The loader checks model identity and dimensions before combining document indexes.

## Security and data handling

- Keep `.env`, credentials, model weights, and generated indices out of Git.
- Do not upload copyrighted PDFs without redistribution permission.
- Review experimental outputs before publishing to avoid exposing private content or service endpoints.

## License

No license has been selected yet. Add a `LICENSE` file after choosing the terms under which you want to share this project.
