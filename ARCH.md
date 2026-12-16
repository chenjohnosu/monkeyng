# Monkey NG Architecture & Migration Guide

This document defines the unified architectural transformation of **Monkey v1** (`v0.8.3`–`0.9.1`, EN/ZH bilingual NLP & statistical network analysis) and **m4** (`v0.4.1`, hexagonal Qualitative Data Analysis & market-research workbench) into **`monkeyNG`** (`monkey-core` `v2.0.0`), integrated natively with **Open WebUI** and **Ollama**.

> Sections 1 and 2 describe the original design (version 2.0, 2026-12). Section 3.4 and section 4 describe the system as it runs today.

---

## 1. The Local LLM Scaffolding Model

Open-weight models (such as `llama3.x`, `gemma4`, `glm`, and `mistral`) running locally via Ollama only provide raw token prediction. Achieving a commercial-grade qualitative and bilingual research assistant requires seven layers of scaffolding:

1. **Context & Memory Management:** Sliding windows, persistent memory, and full-text context hygiene to prevent "context rot."
2. **Retrieval-Augmented Generation (RAG):** Document ingestion, semantic chunking, hybrid search (Dense Vector + BM25 RRF), cross-encoder reranking, and whole-corpus coverage strategies.
3. **Tool Use & External Execution:** Standardized function calling (Native Mode / MCP) and isolated analytical execution.
4. **Structured Output & Validation:** Grammar-constrained JSON sampling (`format` parameter) and Pydantic schema validation.
5. **Control Flow & Agentic Orchestration:** Bounded multi-step pipelines (Cognitive Architect, map-reduce corpus sweeps), role-based model routing, and resumable caching.
6. **Prompt & Template Governance:** Modular system prompts, reusable QDA/domain skills, and explicit context window (`num_ctx`) pinning.
7. **Guardrails, Provenance & Observability:** Human-in-the-loop (HITL) confirmations, live progress events, typed citations, and reproducible analysis metadata (`model_id`, `prompt_hash`, `retrieval_config`).

### How Open WebUI + Augmentations Cover the Stack
* **Built-In (~70–80%):** Open WebUI natively provides the chat interface, file uploads, Knowledge Bases (Hybrid Vector + BM25 + Cross-Encoder Reranking), persistent Memory, MCP tool integrations, Workspace Models, Skills, and Artifacts rendering.
* **Targeted Augmentations (The Final ~20–30%):** To deliver NVivo/Atlas.ti-grade qualitative research and bilingual policy analytics locally, `monkeyNG` layers on:
  * **Workspace Models + Full-Text Knowledge** (pinning `num_ctx` to `16384`–`32768`, enabling Hybrid + Cross-Encoder Reranking, and bypassing lossy chunking for core reference docs).
  * **Cognitive Architect (`cogarc`) Enrichment + Whole-Corpus Retrieval** (interview Q&A stratification, open coding, HyDE enrichment, document-diversity deduplication, and map-reduce sweeps over 50–500+ document corpora).
  * **Native Mode Tools & Valves** (exposing typed async Python tools over `__files__` and Open WebUI Knowledge Base collections, with Pydantic UI controls).
  * **Constrained JSON Output** (using Ollama's `format` schema enforcement for every structured extraction—replacing fragile regex JSON parsing from both `monkey` v1 and `m4`).
  * **Interactive Artifacts, Reports & Provenance** (emitting Mermaid/Plotly HTML visuals, versioned Markdown/HTML research reports with inline footnotes, and clickable source citations).

---

## 2. Unifying `monkey` v1 & `m4` into `monkeyNG`

Both predecessors carried heavy infrastructure boilerplate—`monkey` v1's custom REPL/batch runner and dual LlamaIndex/Haystack connectors, and `m4`'s Typer CLI, `prompt_toolkit` REPL, Textual TUI, background job runner, and standalone LanceDB/chat stack.

In `monkeyNG`, all UI and generic RAG infrastructure is offloaded to **Open WebUI**. Both lineages' genuine analytical IP is unified inside a **hexagonal, framework-agnostic Python analytical core (`monkey_core/`)** paired with a thin **Open WebUI Workspace Tool (`openwebui/monkey_tool.py`)** and unified **Skills (`openwebui/skills.md`)**.

### Module-by-Module Transformation Map

| Legacy Source (`monkey` v1 / `m4` v0.4.1) | Legacy Role | `monkeyNG` Replacement | Status |
| :--- | :--- | :--- | :--- |
| `monkey`: `cli.py`, `batch.py`, `output.py`, `logging.py`<br>`m4`: `interfaces/{cli,tui}/`, `adapters/jobs/`, `pyperclip` | Custom REPL, Typer CLI, Textual TUI, batch scripting, job runner, clipboard copy | **Open WebUI Native UI + `Valves` / `UserValves` + `__event_emitter__`** | **Removed** |
| `monkey`: `llama_index_connector.py`, `haystack_connector.py`, `storage.py`, `merge.py`<br>`m4`: `adapters/vector/lancedb_adapter.py`, `adapters/embedding/fastembed_adapter.py`, `app/chat.py` | Dual vector connectors, LanceDB + FastEmbed index, RAG dialogue loop | **Open WebUI Knowledge Bases** (Hybrid Dense + BM25 + Cross-Encoder Reranker) + Native Chat | **Removed** |
| `monkey`: `ollama_connector.py`<br>`m4`: `adapters/llm/ollama_adapter.py` | Custom HTTP/SDK wrappers with role routing | **Async `aiohttp` `OllamaClient` + Role Routing + Pydantic JSON Schema (`format`)** | **Replaced & Unified** |
| `monkey`: `utils.py`, `grind.py`<br>`m4`: `adapters/filereader/{pymupdf,docx,text}_reader.py` | `PyPDF2`, `pdfminer`, `PyMuPDF`, `python-docx`, `unstructured` | **Docling (`docling`)** in `monkey_core/parser.py` | **Replaced** |
| `monkey`: `core/language/{detector,processor,tokenizer}.py`, `lexicon/` | EN/ZH language detection, `jieba` segmentation, custom stopwords | **`monkey_core/language.py` (`BilingualTokenizer`)** | **Retained & Simplified** |
| `monkey`: `keywords.py`, `themes.py`, `diagnostics.py` | TF-IDF/YAKE keywords, co-occurrence graphs, network diagnostics | **`monkey_core/keywords_network.py` + Mermaid/Plotly Artifacts** | **Retained & Upgraded** |
| `monkey`: `core/modes/topic.py`<br>`m4`: `plugins/{anomaly,visualize}.py` | UMAP/HDBSCAN topics, `IsolationForest` outlier detection, 2-D t-SNE PNG map | **`monkey_core/topics.py`** (Multilingual **BERTopic** + `IsolationForest` anomalies + Interactive Plotly knowledge map) | **Replaced & Unified** |
| `m4`: `pipelines/cogarc/{stratify,structure,enrich,synthesis}.py` + `adapters/cache/disk_cache.py` | 4-stage Cognitive Architect QDA pipeline + content-hash stage cache | **`monkey_core/cogarc.py` + `monkey_core/cache.py`** (pure stages with Pydantic JSON + resumable disk cache) | **Ported & Upgraded** |
| `m4`: `plugins/base.py` (`enforce_doc_diversity`, `prefer_synthesis`, `corpus_sweep_rag_complete`) | Whole-corpus coverage (1-chunk-per-doc diversity, holistic summary ranking, map-reduce sweep) | **`monkey_core/retrieval.py`** (operates on `__files__`, cached summaries, or Open WebUI KB collections) | **Ported & Integrated** |
| `m4`: `plugins/{codebook,clustering,interpret,categorize}.py` | Grounded Theory QDA: codebook, hierarchical + axial coding, meta-synthesis, deductive categorization | **`monkey_core/qda.py`** (with Ollama constrained JSON schemas) | **Ported & Upgraded** |
| `m4`: `plugins/{quote_mining,compare,segment,timeline,entity}.py` | Market/qualitative research: verbatim quotes, sub-corpus comparison, personas, timelines, entities | **`monkey_core/practitioner.py`** (with Ollama constrained JSON schemas) | **Ported & Upgraded** |
| `monkey`: `core/modes/sentiment.py`<br>`m4`: `plugins/{sentiment,stance}.py` | DistilBERT/VADER sentiment, corpus sentiment, named-entity brand stance | **`monkey_core/sentiment.py`** (`DocumentSentiment`, `AspectSentiment`, `EntityStance` Pydantic models + `sweep` support) | **Unified & Upgraded** |
| `m4`: `app/report_builder.py`, `engine/domain/models.py` (`Citation`, `AnalysisResult`) | Versioned Markdown/HTML reports with footnotes, `<cite>`, `<details>` sources, reproducibility provenance | **`monkey_core/report_builder.py` + `monkey_core/models.py`** (emits downloadable Artifacts) | **Ported** |
| `monkey`: `guides.txt`<br>`m4`: `prompts.yaml`, `docs/02_methodology.md` | XML domain directives, 11 QDA prompts, Grounded Theory methodological framework | **`openwebui/skills.md` + `monkey_core/prompts.py`** | **Unified & Migrated** |
| `m4`: `ports/`, `.importlinter`, `tests/fakes/` | Hexagonal dependency boundaries & fast fake-backed unit tests | **`monkey_core/ports.py` + `.importlinter` + `tests/fakes/`** | **Adopted** |
| `m4`: `app/migrate_from_m3.py` | One-way project migration | **`scripts/migrate_m4_to_openwebui.py`** (exports `~/.m4/projects/` to Open WebUI KBs) | **Added** |

---

## 3. Key Architectural Pillars in `monkeyNG`

### 1. Clean Docling Markdown vs. Statistical Tokenization
* **Problem in `monkey` v1:** Stopword-stripped, lowercased text was fed into embeddings and LLMs, degrading semantic retrieval and comprehension.
* **Update in `monkeyNG`:** `monkey_core/parser.py` uses **Docling** to convert PDFs, DOCX, and HTML into clean, structure-preserving Markdown (retaining headings, tables, page numbers, and reading order). Unstripped Markdown is passed to Ollama, `cogarc`, and BERTopic embeddings, while `jieba` + `lexicon/` stopword stripping is isolated strictly inside `monkey_core/language.py` for statistical TF-IDF/YAKE and co-occurrence math.

### 2. Cognitive Architect (`cogarc`) Enrichment & Role-Based Model Routing
Ported from `m4`, `monkey_core/cogarc.py` implements four pure, composable enrichment stages backed by a content-hash disk cache `(content_hash, stage, model_id)`:
* **Stage 0 — `stratify` (Data Unitizing):** Splits interview transcripts into structured Q&A turns (`question`, `answer`) using Pydantic-enforced JSON. Non-interview documents pass through unchanged.
* **Stage 1 — `structure` (Open Coding):** Assigns 2–4 conceptual themes per chunk via constrained JSON.
* **Stage 2 — `enrich` (HyDE / Memoing):** Generates a concise hypothetical question per chunk (appended to `Chunk.embed_text` alongside themes and axial themes).
* **Stage 3 — `synthesis` (Holistic Summarization):** Produces a 3–5 sentence abstractive per-document `holistic_summary` stamped across document metadata for whole-corpus analyses.
* **Role-Based Model Routing:** `docker-compose.yml` sets `FAST_CHUNK_MODEL` (chunk stages `structure`/`enrich`) and `SYNTHESIS_MODEL` (everything else). Both are `gemma4:31b-it-qat` today.

### 3. Whole-Corpus Retrieval Strategies (Solving Standard RAG Blind Spots)
Standard top-*k* chunk retrieval (including Open WebUI's default RAG) often draws all results from 2–3 dominant documents. `monkey_core/retrieval.py` preserves `m4`'s three corpus-spanning strategies across uploaded `__files__` and Open WebUI Knowledge Base collections:
1. **Document-Diversity Enforcement (`enforce_doc_diversity=True`):** Over-fetches 3× candidates and collapses to the single highest-scoring chunk per document (used by `entity` and `categorize`).
2. **Selective Synthesis (`prefer_synthesis=True`):** Ranks *documents* by best-chunk similarity and feeds per-document `holistic_summary` instead of raw fragments (default for `summarize`, `sentiment`, `interpret`).
3. **Map-Reduce Corpus Sweep (`sweep=True`, `batch_size=15`):** Batches every document's summary through a MAP prompt and synthesizes intermediate outputs in a REDUCE pass—guaranteeing **100% corpus coverage** across 50–500+ documents.

### 4. Chat, Jobs and Reports
Chat goes first on the one GPU, and analyses run as background jobs when it is quiet:
* **`openwebui/monkey_tool.py`** lets the chat model submit one of 17 analyses and reports (`webapp/pipeline.py`) as a job. It uses the
  signed-in user's own login and returns a job number, never the result. Searching the attached documents is Open WebUI's own feature.
* **`webapp/`** is the report page and job service: a SQLite queue and one folder per job, one job at a time, with access checked and documents
  copied when the job is submitted. Finished reports also appear in the owner's Open WebUI Notes; deleting the note deletes the report.
* **`gateway/`** stands in front of Ollama. It answers chat requests one at a time, and gives a job the GPU after 60 seconds without chat.
* **`openwebui/queue_filter.py`** shows "Analysis Running" while a job has the GPU; held messages send themselves afterwards.
* **`openwebui/loader.js`** points the link to the report page at the address the user came in on, and keeps Notes in step.

### 5. Hexagonal Purity, Academic Provenance & Native UI Primitives
* **Hexagonal Guardrails (`.importlinter`):** `monkey_core/` is strictly isolated from Open WebUI imports, UI frameworks, and external I/O wrappers via `monkey_core/ports.py` `Protocol` definitions (`LLMProvider`, `CacheStore`, `CorpusSource`) and enforced in CI by `import-linter`, `ruff`, and `mypy`.
* **Reproducibility Provenance (`monkey_core/provenance.py`):** Every report has one JSON record (schema: `docs/provenance.schema.json`) with versions,
  the git commit, model fingerprints, every prompt and answer, cache reuse and checksums, plus a zip of the source documents and extracted text.
* **Whole documents and checked quotes:** Long documents are read in parts, never cut off silently, and `monkey_core/quote_check.py` looks up every printed
  quote in the source text without using the model.
* **Skills:** `openwebui/skills.md` merges `monkey` v1's domain directives with `m4`'s QDA methodology; adding them to Open WebUI is optional.

---

## 4. Target Directory Layout & Deployment Topology

```text
monkeyNG/
├── .importlinter                   # Enforces zero Open WebUI / UI imports inside monkey_core/
├── Dockerfile                      # Open WebUI (pinned) with monkeyNG; development tools in the dev stage
├── constraints.txt                 # Exact package versions of the tested image
├── docker-compose.yml              # The three services
├── pyproject.toml                  # Dependencies + dev gates (pytest, ruff, mypy, import-linter)
├── lexicon/                        # Preserved EN/ZH stopwords & sentiment lexicons
├── monkey_core/                    # Framework-agnostic, hexagonal Python analytical core
│   ├── __init__.py
│   ├── models.py                   # ParsedDocument, Chunk, Citation, AnalysisResult (provenance)
│   ├── ports.py                    # Protocol interfaces (LLMProvider, CacheStore, CorpusSource)
│   ├── prompts.py                  # Unified QDA & map-reduce prompt templates (from m4/prompts.yaml)
│   ├── llm_client.py               # Async Ollama adapter (Pydantic format + role routing)
│   ├── cache.py                    # Content-hash + stage + model_id resumable disk cache
│   ├── parser.py                   # Docling Markdown conversion + EN/ZH ratio detector
│   ├── language.py                 # BilingualTokenizer (jieba + EN/ZH stopwords)
│   ├── retrieval.py                # Doc-diversity, selective synthesis, map-reduce corpus sweep
│   ├── cogarc.py                   # 4-stage Cognitive Architect (stratify/structure/enrich/synthesis)
│   ├── keywords_network.py         # TF-IDF/YAKE + NetworkX diagnostics + Mermaid/Plotly graphs
│   ├── topics.py                   # Multilingual BERTopic + IsolationForest anomaly + Plotly map
│   ├── sentiment.py                # Constrained JSON DocumentSentiment, AspectSentiment, EntityStance
│   ├── qda.py                      # Codebook, hierarchical + axial coding, categorize, interpret
│   ├── practitioner.py             # Quote mining, sub-corpus compare, segment, timeline, entity
│   ├── report_builder.py           # Versioned Markdown & HTML deliverable generator with citations
│   ├── doctor.py                   # Runtime diagnostics (CUDA, ONNX, Ollama, lexicon, cache)
│   ├── provenance.py               # The record of every report, splitting and checksums
│   └── quote_check.py              # Checks quotes against the source text
├── openwebui/                      # Chat tool, "Analysis Running" filter, page script, skills
├── webapp/                         # Report page, job queue, executor, Notes link
├── gateway/                        # Chat queue and job lease in front of Ollama
├── scripts/                        # admin (the sudo command), backup, update, schedule_backup, m4 import
├── docs/                           # Roadmap, user guide, provenance schema
└── tests/
    ├── fakes/                      # In-memory port fakes (FakeLLMProvider, FakeCache, FakeKB)
    ├── fixtures/                   # EN doc, ZH doc, and sample interview transcript fixtures
    └── test_*.py                   # Per-phase unit + optional @pytest.mark.integration tests
```

### Deployment
See [INSTALL.md](INSTALL.md). Ollama runs on Windows; the services run in Docker and leave the GPU to Ollama.

---

## 5. Future Enhancements (Post-v2.0 Roadmap)
Items carried forward from `m4`'s Stage 3 roadmap for subsequent iterations once v2.0 is stable:
1. **Query Rewriting (MQR) & Query-Time HyDE:** Optional pre-retrieval expansion into 2–3 sub-queries fused via RRF for vague research prompts.
2. **Retrieval Eval Harness (`NDCG@10` / `MRR`):** Golden-query YAML benchmark runner to A/B embedding models (`bge-m3` vs. `bge-large-en-v1.5`) and chunk sizes on your own corpora.
3. **Transcript Diarization & Survey Blender:** Dedicated `.vtt`/`.srt`/Otter/Rev speaker-turn parser preserving `speaker` metadata, plus CSV closed-ended survey cross-referencing (NPS/CSAT driver analysis).
4. **Reversible PII Redaction Export:** Vault-keyed PII scrubbing on report/corpus export so qualitative deliverables can be shared safely.
5. **Local OpenTelemetry Traces:** JSONL span logging for multi-hour CogArc sweeps and token-budget auditing.
