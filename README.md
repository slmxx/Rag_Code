# 🛒 CodeRAG: a RAG assistant for e-commerce codebases (Java / TypeScript)

> Ask natural-language questions about a **Spring Boot + Angular** microservices architecture and get **sourced** answers, generated locally by **Mistral 7B**. The pipeline is **evaluated end to end**: retrieval (hit@5, recall@5, MRR), then generation (RAGAS).

**Keywords:** RAG · AST chunking (tree-sitter, cAST) · code embeddings · Voyage Code 4 · Gemini Embedding · ChromaDB · Reciprocal Rank Fusion · cross-encoder reranking · Mistral 7B · Ollama · RAGAS · LLM-as-a-judge · dev/test golden set · hit@5 / recall@5 / MRR · embedding cache · incremental indexing · Streamlit

---

## 🎬 Demo

> Demo of the Streamlit interface: code questions, multi-file questions, architecture questions and out-of-corpus questions (refusal).
> _The waiting time of Mistral 7B, which runs locally on CPU, has been shortened in the edit._

https://github.com/user-attachments/assets/6f3b7dc1-fb70-417f-b9c3-d4e45051cc3b

> **Note on language:** the project was built in French, so some words in the interface (labels, messages, the refusal sentence) and even in the code (comments, identifiers, prompts, log messages) may still be in French.

## ✨ What the project does

- **Ingestion** of a code repository: Java, TypeScript, HTML, YAML, properties, XML, SQL, GraphQL, conf, Markdown, shell.
- **Structural chunking**: splits along the structure of the code (classes, methods), not at a fixed length.
- **Vector indexing** in ChromaDB, with two embedding models that can be compared side by side.
- **Question → top-5 excerpts → Mistral 7B** (local, Ollama), with a prompt that forces a **refusal** when the context does not contain the answer.
- **Reproducible evaluation**: 40 annotated questions, dev/test split, retrieval metrics then RAGAS.
- **Streamlit interface** in Mistral colors.

## 🧱 Architecture

```
Git repository
   │
   ▼
Loader (LlamaIndex SimpleDirectoryReader + custom metadata, SHA-256, test files excluded)
   │
   ▼
Hybrid chunker ── Java / TypeScript: AST (cAST + tree-sitter)
   │              └ YAML, XML, HTML, MD, SQL, GraphQL, conf…: structure-based splitting
   ▼
Embeddings (Voyage Code 4 | Gemini Embedding)  ←── SQLite cache, rate limiting, retry
   │
   ▼
ChromaDB (one collection per embedder)
   │
   ▼
Retrieval ──(optional)──►  hybrid RRF  /  bge-reranker-v2-m3 reranker
   │
   ▼
Mistral 7B (Ollama, T = 0.1) ──► sourced answer or refusal
   │
   ▼
Evaluation: hit@5 · recall@5 · MRR  +  RAGAS (judge: Gemini 3.5 Flash Lite)
```

## 🔬 Technical choices

### Loading

LlamaIndex (`SimpleDirectoryReader`) with a custom metadata function: portable relative path, language, type (`code` / `template` / `config` / `doc`), service, `is_test`, and a **SHA-256** hash of the normalized content (BOM removed, line endings unified). Test files are excluded from the index so they do not pollute the top-k. Files larger than 100 KB (usually generated or data files) are ignored. Coverage checked against the Git file list: **264 files**.

### Structural chunking (AST)

- **Java / TypeScript**: AST-based splitting (`ASTChunker`, cAST) with `tree-sitter` to recover classes, methods and line numbers.
- **Other formats**: dedicated strategies (YAML keys, XML elements, Markdown headings, SQL statements, brace-delimited blocks, HTML tags, blank-line-separated blocks for `.properties` and `.sh`).
- **Sizes**: cap of 2,048 tokens (a Gemini constraint, so that both embedders receive exactly the same chunks), maximum of 1,500 non-whitespace characters, minimum of 150. This choice is based on an analysis of **432 methods**: 99.1% fit under 1,500 non-whitespace characters.
- **Methods that are too long**: split into several chunks, each keeping the **signature** in its header (`Début de` / `Suite de`, i.e. "Start of" / "Continuation of").
- **Header embedded with the code**: `Fichier / Service / Contexte / Symboles` (File / Service / Context / Symbols). Metadata (service, type, lines, hash) is used for filtering, not for the embedding.
- **Identifier** `path::number::hash` → **incremental** indexing: only modified chunks are re-embedded (SQLite cache).
- **22 tests** (15 on fabricated files, 7 on the 264 real files): no lost lines, signatures preserved, unique ids, cap respected.
  Result: **757 chunks**.

### Embeddings and search

Two models compared on the same chunks: **voyage-code-4** and **gemini-embedding-001**, plus an **RRF** (Reciprocal Rank Fusion) merge and a **local cross-encoder reranker** (`BAAI/bge-reranker-v2-m3`). The pipeline retrieves 20 candidates and passes **5** to the LLM. A SQLite cache and a rate limiter (Voyage free tier: 3 RPM / 10K TPM) make re-indexing cheap.

### Generation

Mistral 7B via Ollama, temperature 0.1. The prompt numbers the excerpts and enforces the refusal sentence _"Le contexte fourni ne contient pas cette information."_ ("The provided context does not contain this information.") when the answer is not in the context.

## 📏 Evaluation methodology

- **Golden set: 40 annotated questions** (architecture 7, code 17, multi-file 9, out-of-corpus 7), with exact relevant files and facts verified in the repository.
- **Dev (23) / test (17) split**, as in classic ML: **dev** is used to configure, compare and diagnose; **test** serves as the final check.
- **Retrieval evaluated on its own, without the LLM**: free, fast, and it isolates the effect of the embedding. Out-of-corpus questions are excluded from these metrics (19 dev questions, 14 test).
- **Generation evaluated afterwards with RAGAS** (judge: Gemini 3.5 Flash Lite): faithfulness, answer relevancy, context precision, context recall. Refusals on out-of-corpus questions are counted separately.

## 📊 Results

### Retrieval

| Dev (19 q.)                    | hit@5 | recall@5    | MRR         |
| ------------------------------ | ----- | ----------- | ----------- |
| Voyage Code 4                  | 0.947 | 0.868       | 0.745       |
| Gemini Embedding               | 1.000 | 0.904       | 0.688       |
| Hybrid RRF                     | 0.947 | 0.886       | 0.765       |
| + bge reranker (each embedder) | 0.842 | 0.72 – 0.75 | 0.55 – 0.56 |

| Test (14 q.)      | hit@5     | recall@5  | MRR       |
| ----------------- | --------- | --------- | --------- |
| **Voyage Code 4** | **1.000** | **0.917** | 0.824     |
| Gemini Embedding  | 0.714     | 0.637     | 0.548     |
| Hybrid RRF        | 0.929     | 0.815     | **0.839** |

**Combined, 33 questions:** Voyage hit@5 ≈ 97% / MRR ≈ 0.78 · Gemini ≈ 88% / 0.63 · Hybrid ≈ 94% / 0.80.

**Selected configuration: Voyage Code 4, no reranker, top-5.** Gemini is excellent on the dev set but clearly less stable on the test set; Voyage is the most consistent from one set to the other, and is simpler and cheaper than the hybrid, which brings no clear gain. The local reranker degraded retrieval and cost 45 to 87 s per query on CPU: discarded.

### Generation (RAGAS)

|                   | Dev (19 q.) | Test (14 q.) | Average (33 q.) |
| ----------------- | ----------- | ------------ | --------------- |
| Faithfulness      | 0.832       | 0.760        | 0.80            |
| Answer relevancy  | 0.833       | 0.749        | 0.80            |
| Context precision | 0.647       | 0.717        | 0.68            |
| Context recall    | 0.860       | 0.881        | 0.87            |

Same prompt, same model and same configuration between dev and test for generation. **Out-of-corpus questions refused 7 times out of 7** (4/4 dev, 3/3 test; keyword-based detection).

## 🧠 Lessons learned

1. **Evaluate retrieval alone before the LLM**: simpler, and the embedding is isolated.
2. **A ranking can flip from one sample to another** (Gemini: 1st on dev, last on test). This instability is information in itself; deciding on several sets is more reliable than on a single one.
3. **A general-purpose reranker is not automatically a gain** on code: here it degrades results (untested hypotheses: general-purpose model, French question against English code, truncated excerpts).
4. **Measure before optimizing**: question-by-question error analysis to know whether the problem comes from retrieval or from generation.

## ⚠️ Limitations

- 40 questions and a single repository: a gap of a few points is within the noise (on 19 questions, one question = 5 points).
- The RAGAS judge is a lightweight model: scores are indicative.
- Refusals are detected by keywords.
- The final configuration relies on the two sets combined (33 questions).
- Future work: GraphRAG / dependency graph to complement vector search on multi-file questions.

## 🚀 Installation and usage

**Prerequisites:** Python 3.11, [Ollama](https://ollama.com), a Voyage AI key and a Gemini key (free tiers are enough).

```bash
git clone https://github.com/slmxx/Rag_Code.git
cd Rag_Code
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt

# Corpus: the analyzed repository, to be cloned into data/ecommerce
git clone https://github.com/dancodingbr/ecommerce data/ecommerce

# API keys: copy .env.exemple to .env then fill in
#   VOYAGE_API_KEY=...
#   GEMINI_API_KEY=...

# Generation model
ollama pull mistral:7b
```

```bash
# 1. Index (embedder chosen by ACTIVE_EMBEDDER in rag_pipeline/config.py)
python -m rag_pipeline.ingestion.embedder

# 2. Interface
streamlit run app.py

# 3. Chunker and embedder tests
python -m pytest rag_pipeline/tests -v

# 4. Retrieval evaluation (no LLM)
python -m rag_pipeline.evaluation.run_eval --embedder voyage_code_4 --no-generation --split dev --label dev_voyage

# 5. Evaluation with generation, then RAGAS
python -m rag_pipeline.evaluation.run_eval --embedder voyage_code_4 --split test --label gen_test_voyage
python run_ragas.py judge gen_test_voyage
```

## 📚 Corpus and license

The analyzed corpus is the public repository [`dancodingbr/ecommerce`](https://github.com/dancodingbr/ecommerce) (MIT license), used only as a test base and not redistributed here. The code of this project is under the MIT license (see `LICENSE`).

## 👩‍💻 Author

**Salma** (@salmadd), Data Science and AI engineering student, looking for a final-year (PFE) internship in AI / NLP starting February 2027.
