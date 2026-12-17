# ⚽ FIFA World Cup Knowledge Assistant (Multi-Agent RAG + Memory)

An AI assistant that answers questions about every FIFA World Cup (1930–2026).
It reads **PDFs** and a **Google Sheet**, searches them with a **FAISS** vector
database, and answers with a **team of 5 AI agents** on Groq. It **remembers the conversation**, so
follow-up questions like *"who did they beat?"* work.

## The agent team

Each agent is a small Python class with **one job and its own prompt** (`agents.py`).
The orchestrator in `assistant.py` runs them in order. No extra framework is needed.

| Agent | Job | Model |
|---|---|---|
| 🧭 **Router** | Rewrites follow-ups using memory and picks who answers | `openai/gpt-oss-20b` |
| 📊 **Stats** | Answers from the results table (Google Sheet); **pandas** pre-computes the counts (titles per team, finals lost…) so the LLM never has to count | `openai/gpt-oss-120b` |
| 📚 **Research** | Answers from the Wikipedia PDFs with FAISS search (RAG) | `openai/gpt-oss-120b` |
| 💬 **Guide** | Greetings, "what can you do?", "what did I ask first?", off-topic questions | `openai/gpt-oss-120b` |
| ✅ **Reviewer** | Fact-checks the draft against the evidence and fixes wrong names/years/scores | `qwen/qwen3.8-27b` |

```
            ┌──────────── memory (buffer or summary) ────────────┐
            ▼                                                    │
 You ──► 🧭 Router ──STATS────► 📊 Stats ───┐                    │
                 ──RESEARCH─► 📚 Research ──┼──► ✅ Reviewer ──► answer
                 ──CHAT─────► 💬 Guide ─────┘     (fact-check)
                               │  Stats / Guide reply "HANDOFF" when they
                               └─ can't answer → the question goes to Research
```

- **Handoff:** if the Router picks the wrong agent, nothing breaks: Stats or Guide answer
  `HANDOFF` and Research takes over. The app shows this in the agent trail
  (e.g. 🧭 Router → 📊 Stats → 📚 Research → ✅ Reviewer).
- **Structured output:** the Router returns a Pydantic object (`question`, `route`),
  not free text, so its decision is always readable.
- **Why 3 models?** On Groq's free tier each model has its own limit of about
  **100 requests a day**. Giving the agents different models spreads the load, and a
  small model is enough for routing. All three can be changed in `.env`.
- The Reviewer can be switched off in the sidebar (or `USE_REVIEWER=false` in `.env`).
  If its model hits the daily limit, it is skipped instead of breaking the chat.

## How it works

```
 Wikipedia ──scrape.py──►  23 PDFs (one per tournament)  ─┐
          └─────────────►  results table ─► Google Sheet  ─┤
                                                           ▼
                                   build_index.py: load → chunk → embed (HuggingFace)
                                                           ▼
                                                  FAISS vector database
                                                           ▼
 You ──► assistant.py:  1 Router (rewrite + pick agent) → 2 Stats / Research / Guide
                        → 3 Reviewer fact-checks → 4 save to memory
```

| Requirement | Where |
|---|---|
| 1. Data integration (PDFs + Google Sheets → text) | `scrape.py`, `build_index.py` (`load_pdfs`, `load_sheet`, `sheet_to_documents`) |
| 2. Embeddings & FAISS index, semantic search | `build_index.py` (`BAAI/bge-small-en-v1.5`, `FAISS.from_documents`) |
| 3. RAG question answering (multi-agent) | `agents.py` (5 agents), `assistant.py` (`WorldCupAssistant.ask`) |
| 4. Memory: buffer + summary buffer (optional) | `assistant.py` (`ChatMemory`) |
| 5. Testing & evaluation | `evaluate.py` → `eval/results/` |

## Files

| File | What it does |
|---|---|
| `config.py` | All settings (paths, models, chunk size, memory type) |
| `scrape.py` | Downloads Wikipedia articles → PDFs, and the results table → CSV |
| `build_index.py` | Loads PDFs + Google Sheet, chunks, embeds, saves the FAISS index |
| `agents.py` | The 5 agents: Router, Stats, Research, Guide, Reviewer |
| `assistant.py` | Orchestrator that runs the agents + memory; also a terminal chat |
| `app.py` | Streamlit chat web page: agent trail under each answer, Reviewer switch, *Previous chats* sidebar |
| `chat_store.py` | Saves each chat as JSON in `chats/` so it can be reopened |
| `evaluate.py` | Accuracy, retrieval, relevance and agent-routing tests + memory follow-up test |
| `start.bat` | Windows shortcut: activates `.venv` and opens the app |
| `data/` | The 23 Wikipedia PDFs and the results table (CSV) |
| `index/` | The ready-built FAISS index, so the app works without re-running steps 1–2 |
| `docs/project-flow.pdf` | One-page diagram of the whole project flow |
| `eval/results/` | Saved evaluation runs (`run1_k6`, `run2_k8`, `run3_v1_final`) |

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env      # then paste your Groq key into .env
```

Get a free Groq key at <https://console.groq.com/keys>.

## Run

**Quick start:** the data and the FAISS index are already in the repo, so after the setup
you can go straight to `streamlit run app.py` (or double-click `start.bat` on Windows).

To rebuild everything from scratch:

```powershell
python scrape.py          # 1. collect data  -> data/pdfs, data/sheet
#    upload data/sheet/world_cup_results.csv to Google Sheets (see below)
python build_index.py     # 2. build the vector database -> index/
streamlit run app.py      # 3. chat in the browser   (or: python assistant.py)
python evaluate.py        # 4. evaluation -> eval/results/
```

### Connecting the Google Sheet

1. Go to <https://sheets.new>, then **File → Import → Upload** `data/sheet/world_cup_results.csv`.
2. **Share → General access → Anyone with the link → Viewer**.
3. Copy the link into `.env` as `GOOGLE_SHEET_URL=...` and run `python build_index.py` again.

The code downloads the sheet through its CSV export link, so no Google API keys are needed.
If `GOOGLE_SHEET_URL` is empty, it falls back to the local CSV.

## Questions it can't answer

The assistant never replies with a bare "I don't know". The Guide and Research agents
(`agents.py`) explain the scope instead, and never fall back on outside knowledge:

- **Outside the scope** (other sports, club football, the Women's World Cup, general knowledge):
  it says the question is outside its scope, explains that it covers the men's World Cups
  1930–2026 using Wikipedia articles and a results table, and suggests a World Cup question.
- **World Cup, but not in the sources** (e.g. the 2030 winner, or Germany's 2014 captain, which
  the articles don't mention): it says that detail isn't in its sources, explains why
  (data stops at 2026, or the articles don't cover it) and offers related facts it does have.
- **Greetings** ("hi, what can you do?"): it introduces itself and its scope.

## Memory

- **Buffer** (`MEMORY_TYPE=buffer`): the full conversation is sent to the LLM every turn.
- **Summary buffer** (`MEMORY_TYPE=summary`): only the last 6 messages are kept
  word-for-word; older ones are summarised by the LLM, so long chats stay short.

Before anything else, the Router agent rewrites a follow-up into a standalone question using
the memory (e.g. *"who did they beat?"* → *"Who did Spain beat in the 2010 World Cup final?"*),
so the vector search finds the right chunks.

### Chat history

The web page saves every chat to `chats/<id>.json` after each answer (the folder is
git-ignored). The sidebar lists them under **Previous chats**, grouped by day. Clicking one
reopens it: the messages, the sources behind each answer, and the assistant's memory
(messages + summary) are all restored, so follow-ups like *"who did they beat?"* still work,
even after the app is restarted. 🗑 deletes a chat; switching the memory type keeps the current chat.

## Results

**Multi-agent version:** run `python evaluate.py` to measure it. Besides the checks below it
now reports router accuracy, final-agent accuracy (after handoffs), how many handoffs happened
and how often the Reviewer corrected a draft, on 31 questions (adds counting questions for
the Stats agent and off-topic questions for the Guide). The full run needs about 50 requests
on `gpt-oss-120b`, so run it when the daily Groq limit has room.

**Single-pipeline version (v1, before the agents):**

| Metric | Value |
|---|---|
| Knowledge base | 23 PDFs (204 pages) + 23-row sheet → 1,011 vectors |
| Answer accuracy (23 test questions) | 100% (run 1: 95.7%) |
| Retrieval hit rate | 100% (run 1: 95.7%) |
| Average relevance (LLM judge, 1–5) | 5.0 (run 1: 4.83) |
| Memory follow-ups, buffer / summary | 5/5 and 5/5 (run 1: 5/5 and 4/5) |
| Answer time | 0.6–1.0 s |

Run 1 missed one retrieval (fixed by top-k 6 → 8) and one summary-memory question
(fixed by keeping the user's questions in the summary). Details: `eval/results/`
(`run3_v1_final` is the final v1 run).

## Data source

Text and tables from [Wikipedia](https://en.wikipedia.org/wiki/FIFA_World_Cup), licensed CC BY-SA 4.0.
