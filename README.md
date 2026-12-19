# AI Agents Lab - RAG + LangChain Agent

A complete, self-contained course project: upload documents, ask questions, get
grounded answers with citations, and watch a LangChain agent choose between
retrieval, a calculator and a document listing.

Everything runs on your own machine. No paid API key is needed and no data leaves
the laptop. The default model is a small local one served by Ollama; an external
API can be switched on with a single environment variable.

---

## 1. What is in here

| Course requirement | Where it is implemented |
| --- | --- |
| Document ingestion (upload or local folder) | `rag/loader.py` - `.txt`, `.md`, `.pdf`; `app.py` file uploader + `data/` folder |
| Chunking | `rag/splitter.py` - recursive splitter, 800 chars, 120 overlap |
| Embeddings | `rag/store.py` - `sentence-transformers/all-MiniLM-L6-v2`, 384 dims, CPU |
| Vector store + retrieval | `rag/store.py` - Chroma, persisted to `storage/chroma` |
| Grounded answers with citations | `rag/pipeline.py` - numbered context, `[1]`-style citations, refuses when unsupported |
| Local inference via Ollama, default | `llm/factory.py` - `ChatOllama`, model `qwen2.5:3b` |
| External API option via env var | `llm/factory.py` - `AI_LAB_LLM_PROVIDER=openai` (any OpenAI-compatible endpoint) |
| Clean configuration | `config.py` + `.env` - one place, validated, no hard-coded keys |
| LangChain orchestration | `ChatPromptTemplate`, LCEL chains, `RunnableBranch`, `@tool`, `bind_tools` |
| Agentic pattern 1: conditional routing | `agent/router.py` + `RoutedRAGAgent` in `agent/agent.py` |
| Agentic pattern 2: tool calling | `ToolCallingAgent` in `agent/agent.py` (bounded ReAct-style loop) |
| Conversation memory | `agent/memory.py` - last 6 turns, trimmed by size |
| Web backend | Streamlit - `app.py` (single entry point, no separate server needed) |
| Minimal UI: query box + upload | `app.py` - chat box, file uploader, index controls |
| Sample documents | `data/course_handbook.md`, `data/ollama_and_hardware.md`, `data/rag_explained.md` |
| Setup + architecture docs | this file, plus `docs/walkthrough_ar.md` for the live demo |

---

## 2. Setup on Windows (exact steps)

You need roughly **5 GB of free disk space** (Python packages, PyTorch, and the
model) and **8 GB of RAM** to run the default model comfortably.

### Step 1 - Install Python 3.11

Download it from <https://www.python.org/downloads/release/python-3119/> and run
the installer.

**Tick "Add python.exe to PATH"** on the first screen of the installer. This is
the single most common cause of "python is not recognized" later.

Verify in a new PowerShell window:

```
python --version
```

It must print `Python 3.11.x`. If it prints a different version or opens the
Microsoft Store, the PATH was not set - reinstall and tick the box.

### Step 2 - Install Ollama

Download the Windows installer from <https://ollama.com/download> and run it.
It installs the `ollama` command and starts the server in the background.

Verify:

```
ollama --version
```

### Step 3 - Download the model

```
ollama pull qwen2.5:3b
```

About 1.9 GB, downloaded once. `ollama list` should now show `qwen2.5:3b`.
If you want a smaller model for a weak laptop, `ollama pull qwen2.5:1.5b` works
too, then set `AI_LAB_OLLAMA_MODEL=qwen2.5:1.5b` in `.env` (step 6).

### Step 4 - Get the project folder

Unzip the project, then in PowerShell:

```
cd path\to\ai_agents_lab
```

### Step 5 - Create a virtual environment and install

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Now install PyTorch as a **CPU-only** build first. This is optional but strongly
recommended: the default PyTorch download for Windows is around 2.5 GB because it
bundles CUDA, and this project never uses a GPU.

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then the rest:

```
pip install -r requirements.txt
```

This takes a few minutes. When it finishes, the prompt still shows `(.venv)`.

> In `cmd.exe` the activate command is `.venv\Scripts\activate.bat`.
> If PowerShell refuses to run the script, run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that window.

### Step 6 - Create the config file

```
copy .env.example .env
```

The defaults are already correct for the steps above, so you can leave it as is.
`.env` is where you change the model, chunk size, or switch to an external API.

### Step 7 - Check the installation

```
python scripts\check_setup.py
```

It prints a line per package plus the model server status. Everything should say
`[ok]`; if Ollama is not running you get one `[WARN]` with the exact command to
fix it.

### Step 8 - Run the app

```
streamlit run app.py
```

(Or double-click `run_windows.bat`, which activates the environment and starts
the app for you.)

Your browser opens at <http://localhost:8501>. The first start takes ~20 seconds
because the embedding model (~90 MB) is downloaded once and cached.

---

## 3. Using it

1. In the sidebar, click **Index samples**. Three documents are chunked,
   embedded and stored; the sidebar then shows `17 chunks in the index`.
2. Ask something in the chat box, for example:
   - `What percentage of the grade is the project?` -> document answer with `[1]` citation
   - `Which model should I use on an 8 GB laptop?` -> document answer
   - `What is 0.45 * 200?` -> the calculator tool, exact arithmetic
   - `Which documents do you have?` -> the listing tool
   - `What is the capital of France?` -> refuses, because it is not in the documents
3. Upload your own `.pdf` / `.md` / `.txt` and press **Index uploaded**.
4. Switch **Agentic pattern** between *Conditional routing* and *Tool calling* to
   compare the two behaviours on the same question.

The route taken, the tool calls, the retrieved passages and their similarity
scores are all shown under each answer. Nothing is hidden from you.

---

## 4. Project structure

```
ai_agents_lab/
├── app.py                  Streamlit UI (the only file you run)
├── config.py               all settings, read from .env / environment
├── requirements.txt
├── .env.example            copy to .env
│
├── llm/
│   └── factory.py          one place that builds the chat model (Ollama | OpenAI-compatible)
│
├── rag/
│   ├── loader.py           .txt/.md/.pdf -> Document objects
│   ├── splitter.py         recursive chunking with metadata
│   ├── store.py            embeddings + Chroma persistence
│   └── pipeline.py         retrieve, format context, grounded answer
│
├── agent/
│   ├── tools.py            search_documents, calculator, list_documents (+ safe AST evaluator)
│   ├── router.py           conditional routing: guards + LLM classifier
│   ├── memory.py           conversation memory
│   └── agent.py            RoutedRAGAgent (branching) and ToolCallingAgent (tool loop)
│
├── data/                   three sample documents
├── docs/walkthrough_ar.md  Arabic demo script
├── run_windows.bat         double-click launcher for Windows
├── scripts/
│   ├── check_setup.py      environment check
│   └── smoke_test.py       offline test of the RAG half
└── storage/chroma/         created on first index (safe to delete)
```

---

## 5. Architecture

### 5.1 The RAG pipeline

```
 user question
      |
      v
 [1] EMBED the question           all-MiniLM-L6-v2  ->  384-dim vector
      |
      v
 [2] RETRIEVE top-k chunks        Chroma, cosine similarity, k = 4
      |                          drop anything below AI_LAB_MIN_SCORE
      v
 [3] BUILD numbered context       "[1] source: course_handbook.md (passage 2/6) ..."
      |
      v
 [4] GENERATE with a strict       answer only from context, cite [n],
     prompt                        say "not in the documents" otherwise
      |
      v
 grounded answer + the passages it used
```

**Ingestion** (`rag/loader.py`, `rag/splitter.py`, `rag/store.py`) is the same
path in the other direction: read the file, split it into ~800-character chunks
with 120 characters of overlap, embed each chunk, and store the vector plus the
source metadata in Chroma.

Why each piece:

- **Chunking.** The embedding model has a fixed input limit, and small focused
  passages retrieve better than whole files. The 120-character overlap stops a
  sentence that falls on a boundary from being cut in half in every chunk.
- **Embeddings.** `all-MiniLM-L6-v2` is 384-dimensional, ~90 MB, and encodes a
  short passage in milliseconds on a CPU. That is the right size for a laptop and
  for a corpus of a few hundred pages.
- **Chroma.** It persists to disk, so the index survives a restart, and it needs
  no separate server. FAISS would be faster on huge corpora but has no built-in
  persistence or metadata filtering.
- **The prompt.** Retrieval can only put text in front of the model; the prompt
  is what stops the model from inventing. Three instructions do the work: use
  only the context, cite the passage number, and admit when the answer is absent.

### 5.2 The agentic layer

Two patterns, switchable in the sidebar, both over the same tools and memory.

**Pattern 1 - Conditional routing (`RoutedRAGAgent`)**

```
question
   |
   v
router (agent/router.py)
   |-- pure arithmetic?           -> math      (deterministic guard)
   |-- "what files do you have?"  -> list      (deterministic guard)
   |-- index empty?               -> chat      (deterministic guard)
   |-- otherwise: LLM classifier  -> documents | list | math | chat
   |
   v
RunnableBranch
   |-- documents -> retrieve -> grounded prompt -> answer with [n]
   |-- math      -> calculator tool -> phrase the tool result
   |-- list      -> list_documents tool -> phrase the tool result
   |-- chat      -> plain conversational answer
```

The routing decision is printed under every answer, so the branch taken is
visible during the demo. Guards come first on purpose: a 3B model is weakest at
exactly this kind of classification, and a misrouted question produces a wrong
answer. Arithmetic and file-listing therefore never depend on the model's
judgement, and if the classifier returns something unreadable the code falls back
to the document path instead of crashing.

**Pattern 2 - Tool calling (`ToolCallingAgent`)**

```
messages = [system, ...history, question]
loop (max 4 steps):
    response = llm.bind_tools(tools).invoke(messages)
    if response has no tool_calls:  return response.content   <- done
    for each tool call:
        result = tool.invoke(args)
        messages.append(ToolMessage(result, tool_call_id))
```

Here the model decides which tool to call and with which arguments; the code only
executes and feeds results back. This is the ReAct-style loop in its simplest
honest form, written out rather than hidden behind an executor, with a hard step
budget so a confused model cannot loop forever. If the model burns all its steps
without answering, one final call without tools forces plain text.

**The tools** (`agent/tools.py`)

| Tool | Purpose | Note |
| --- | --- | --- |
| `search_documents(query)` | RAG retrieval | returns the numbered context block |
| `calculator(expression)` | exact arithmetic | AST evaluator, never `eval()` |
| `list_documents()` | what is indexed | reads the live collection metadata |

The calculator parses the expression into an AST and allows only number literals,
`+ - * / // % **`, parentheses, `sqrt`, `abs`, `round`, `pi`, `e`. Names,
attribute access, imports and oversized exponents raise an error. Model output
must never reach `eval()`.

**Memory** (`agent/memory.py`) keeps the last 6 turns and also caps the history at
about 2000 characters, so a long conversation cannot overflow a 3B model's
context window. Streamlit stores one instance per browser session, so a page
refresh keeps the conversation and a new tab starts clean.

### 5.3 Configuration

Every value lives in `config.py` and is overridable by an environment variable or
a `.env` line. Nothing else in the code reads `os.environ`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AI_LAB_LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `AI_LAB_OLLAMA_MODEL` | `qwen2.5:3b` | any model you have pulled |
| `AI_LAB_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `AI_LAB_OPENAI_MODEL` | `gpt-4o-mini` | used when provider is `openai` |
| `AI_LAB_OPENAI_API_KEY` | empty | key for the external API |
| `AI_LAB_OPENAI_BASE_URL` | empty | empty = official OpenAI endpoint |
| `AI_LAB_TEMPERATURE` | `0.1` | low, for factual answers |
| `AI_LAB_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | embedding model |
| `AI_LAB_CHUNK_SIZE` | `800` | characters per chunk |
| `AI_LAB_CHUNK_OVERLAP` | `120` | characters shared between chunks |
| `AI_LAB_RETRIEVER_K` | `4` | passages retrieved per question |
| `AI_LAB_MIN_SCORE` | `0.0` | cosine-similarity floor; raise to 0.2-0.3 to be stricter |
| `AI_LAB_HISTORY_TURNS` | `6` | turns kept in memory |
| `AI_LAB_MAX_AGENT_STEPS` | `4` | tool-call budget per question |

### 5.4 Switching to an external API

Edit `.env`:

```
AI_LAB_LLM_PROVIDER=openai
AI_LAB_OPENAI_MODEL=gpt-4o-mini
AI_LAB_OPENAI_API_KEY=sk-...
```

Restart the app. Nothing else changes: the same chains, tools and prompts run
against the new model. Because the base URL is configurable, this also works with
any OpenAI-compatible provider (Groq, OpenRouter, Together, a university
gateway) by setting `AI_LAB_OPENAI_BASE_URL`.

Embeddings stay local in every case, so the index does not have to be rebuilt
when you switch the chat model. (If you *do* change `AI_LAB_EMBEDDING_MODEL`, you
must re-index: vectors from two different models are not comparable.)

---

## 6. Verifying it without asking questions

```
python scripts\check_setup.py     # packages, config, model server
python scripts\smoke_test.py      # indexes the samples in a temp folder and tests retrieval
```

`smoke_test.py` needs no model server. It checks that documents load, chunks are
produced, three known questions retrieve the correct source file, the router
sends each question type to the right place, the calculator computes correctly,
and the calculator rejects unsafe input.

---

## 7. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `python is not recognized` | PATH was not set during install. Reinstall Python and tick "Add python.exe to PATH". |
| `streamlit is not recognized` | The virtual environment is not active. Run `.venv\Scripts\activate` first. |
| Red banner: `Cannot reach Ollama at http://localhost:11434` | The server is not running. Open a separate PowerShell and run `ollama serve`, then click the refresh button in the sidebar. |
| `model 'qwen2.5:3b' is not installed` | Run `ollama pull qwen2.5:3b`. |
| First answer takes 30+ seconds | Normal: the model is loading into RAM. The second answer is much faster. |
| Answers are slow and the laptop freezes | The model is too big for the RAM. Use `AI_LAB_OLLAMA_MODEL=qwen2.5:1.5b`. |
| `pip install` is downloading gigabytes | You skipped the CPU-only PyTorch step. `pip uninstall torch`, then install it from the CPU index (step 5). |
| Tool calling mode gives strange or empty answers | Small models under ~2B are unreliable at tool calling. Use `qwen2.5:3b` or larger, or switch to auto routing. |
| The app answers from an old version of a file | The index is a snapshot. Press **Clear index**, then **Index samples** / **Index uploaded** again. |
| `chromadb` error about a locked database on Windows | Another Streamlit window is still running. Close all of them and start again. |

---

## 8. Known limits

- Retrieval is plain vector search: no re-ranking, no hybrid keyword search, no
  query rewriting. For a few hundred pages that is enough; for thousands it
  would need a re-ranker.
- Chunking is fixed-size with overlap. Table-heavy PDFs can split badly.
- Scanned PDFs have no text layer and are skipped (no OCR).
- The 3B model occasionally ignores the citation format or answers too briefly.
  Grounding still holds: an unsupported question gets a refusal rather than an
  invention.
- No authentication, no user accounts, no streaming output. This is a lab
  project, not a production service.

---

## 9. What was tested, and what was not

Tested while building this project, on a clean Python environment:

- `scripts/smoke_test.py`: 21/21 checks pass (loading, chunking, embeddings,
  retrieval against known questions, router guards, calculator safety).
- The agent layer was exercised end to end with a stub model: both the routing
  branch (documents / math / list / chat) and the tool-calling loop, including
  the empty-answer fallback.
- The real `ChatOllama` path was run against a protocol-compatible stub server
  that speaks Ollama's `/api/chat` NDJSON format: connection check, routing,
  grounded answer, `bind_tools` tool-call parsing, and tool-result round trip all
  behaved correctly (10/10 checks). The request/response wiring is therefore
  known-good; only the model's own text quality is unverified.
- `app.py` was executed headlessly through Streamlit's test runner: it starts
  without an exception, indexing the samples from the UI produces 17 chunks, and
  the sidebar and chat render correctly.
- The Ollama error path was verified: with no server running, the app shows the
  exact fix instead of crashing.
- Every pinned package was checked for a Windows / Python 3.11 wheel, including
  `chromadb` and the CPU build of `torch`.

**Not tested here:** the actual generation quality of `qwen2.5:3b`, because no
real Ollama server with that model was available in the build environment. That
is the one thing to confirm on your machine - run
`python scripts\check_setup.py`, then ask the five questions in section 3. If
those five work, the project is working.

---

## 10. Demo script for the live evaluation

See `docs/walkthrough_ar.md` (Egyptian Arabic) for a three-minute demo order and
the questions a professor is likely to ask, with short answers.
