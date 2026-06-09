# 🔍 Corrective RAG — Self-Correcting Retrieval with Web Search Fallback using LangGraph

A production-grade **Corrective Retrieval-Augmented Generation (CRAG)** pipeline built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain). The system retrieves documents from a local vector store, grades each document individually for relevance, and automatically falls back to a live web search when the retrieved context is insufficient — ensuring answers are always grounded in high-quality, relevant information.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Workflow](#workflow)
- [Tech Stack](#tech-stack)
- [Knowledge Base](#knowledge-base)
- [State Schema](#state-schema)
- [Graph Nodes](#graph-nodes)
- [Conditional Edges (Decision Points)](#conditional-edges-decision-points)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Key Design Decisions](#key-design-decisions)

---

## Overview

Standard RAG pipelines blindly pass all retrieved documents to the generator — even irrelevant ones. **Corrective RAG (CRAG)** introduces a document-level evaluation step that filters out noise before generation and triggers a targeted web search when the vector store falls short.

Core capabilities:

- **Per-Document Grading** — every retrieved chunk is individually scored as `Relevant` or `Irrelevant`, rather than evaluating the batch as a whole.
- **Proportional Web Search** — the number of Tavily search results fetched is dynamically set to match the number of irrelevant documents discarded, maintaining context density.
- **Search-Optimized Query Rewriting** — before hitting the web, the original question is rewritten into a concise, search-engine-friendly query.
- **Strict Generation** — the final answer is produced using only the curated context, with no reliance on the LLM's prior knowledge.

---

## Architecture

```
                    ┌──────────────────────────────────┐
                    │            User Query            │
                    └─────────────┬────────────────────┘
                                  │
                        ┌─────────▼──────────┐
                        │   Retriever Node    │
                        │   (FAISS Vector     │
                        │    Store)           │
                        └─────────┬───────────┘
                                  │
                        ┌─────────▼──────────┐
                        │    Grader Node      │
                        │  Per-doc: Relevant  │
                        │  or Irrelevant      │
                        └────────┬────────────┘
                                 │
               ┌─────────────────┴──────────────────┐
               │  should_web_search?                 │
               │                                     │
        'no'   │                             'yes'   │
               │                                     │
    ┌──────────▼──────────┐           ┌──────────────▼────────┐
    │   Answer Generator  │           │   Query Rewriter Node  │
    │   (Context only)    │           │   (web-search prompt)  │
    └──────────┬──────────┘           └──────────────┬─────────┘
               │                                     │
             ┌─▼──┐                    ┌─────────────▼──────────┐
             │ END │                   │   Tavily Web Search     │
             └─────┘                   │   (count = # irrelevant)│
                                       └──────────────┬──────────┘
                                                      │
                                           ┌──────────▼──────────┐
                                           │   Answer Generator   │
                                           │   (Merged Context)   │
                                           └──────────┬───────────┘
                                                      │
                                                    ┌─▼──┐
                                                    │ END │
                                                    └─────┘
```

---

## Workflow

**Step 1 — Vector Store Retrieval**
The user's question is passed to a FAISS retriever that performs semantic similarity search over the indexed document chunks and returns the top-k results.

**Step 2 — Per-Document Relevance Grading**
An LLM grader (using structured output) evaluates each retrieved document individually. Documents graded as `Irrelevant` are discarded and counted. The count is stored in state for use in the web search step.

**Step 3a — Direct Generation (All Relevant)**
If all retrieved documents are relevant (`should_web_search = 'no'`), the pipeline proceeds directly to answer generation using the filtered context.

**Step 3b — Query Rewriting + Web Search (Any Irrelevant)**
If any document was graded irrelevant (`should_web_search = 'yes'`), the original question is first rewritten into a cleaner, more search-optimized form. Tavily then fetches a number of web results equal to the count of discarded documents, replacing them in the context. The pipeline then merges these web results with the remaining relevant vector store documents and proceeds to generation.

**Step 4 — Answer Generation**
The final answer is generated strictly from the curated context. The LLM is explicitly instructed not to use prior knowledge or make assumptions beyond what the context provides.

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Graph Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/) — `ChatOpenAI (gpt-4o-mini)` |
| Embeddings | [OpenAI](https://platform.openai.com/docs/guides/embeddings) — `text-embedding-3-small` |
| Vector Store | [FAISS](https://faiss.ai/) via `langchain-community` |
| Web Search | [Tavily Search API](https://tavily.com/) via `langchain-tavily` |
| Document Loading | `WebBaseLoader` (LangChain Community) |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Output Parsing | `StrOutputParser` |
| Structured Outputs | Pydantic v2 `BaseModel` with `with_structured_output()` |
| Config Management | `python-dotenv` |

---

## Knowledge Base

The vector store indexes three research blog posts from [Lilian Weng](https://lilianweng.github.io/):

| Topic | URL |
|---|---|
| LLM-powered Autonomous Agents | `lilianweng.github.io/posts/2023-06-23-agent/` |
| Prompt Engineering | `lilianweng.github.io/posts/2023-03-15-prompt-engineering/` |
| Adversarial Attacks on LLMs | `lilianweng.github.io/posts/2023-10-25-adv-attack-llm/` |

Documents are split into chunks of `500` tokens with `0` overlap, prioritizing precise, focused retrieval over broad context windows.

---

## State Schema

The pipeline uses a custom `TypedDict` state that tracks all information across nodes:

```python
class State(TypedDict):
    question: str                        # Original or rewritten user query
    retrieved_context: list[Document]    # Accumulated relevant documents
    generated_answer: str                # Final LLM-generated answer
    count: int                           # Number of irrelevant docs (drives web search depth)
    should_web_search: Literal['yes', 'no']  # Grader's web search decision
```

The `count` field is a key design element — it makes the web search proportional to how much context was lost during grading, keeping the total context size consistent.

---

## Graph Nodes

| Node | Function | Description |
|---|---|---|
| `retriever` | `retriever_node` | Queries FAISS vector store; returns top-k semantically similar document chunks |
| `grader` | `grader_node` | Grades each document individually; filters irrelevant ones; sets `should_web_search` and `count` |
| `rewriter` | `query_rewriter_node` | Rewrites the question into a web-search-optimized query using a system-prompted LLM |
| `web_searcher` | `web_search_node` | Queries Tavily API with `max_results=count`; appends results to existing context |
| `answer_generator` | `generate_answer_node` | Generates a grounded answer from the final curated context |

---

## Conditional Edges (Decision Points)

| Edge | Source | Possible Outcomes | Logic |
|---|---|---|---|
| `should_generate` | `grader` | `answer_generator` / `rewriter` | Routes based on `state['should_web_search']`; any irrelevant doc triggers the rewrite → web search path |

---

## Pydantic Schema

The grader uses a structured output model to guarantee typed, deterministic decisions for every document:

```python
class Grade(BaseModel):
    grade: Literal['Relevant', 'Irrelevant'] = Field(
        description="Grading each document in the context list by 'Relevant' or 'Irrelevant' to the user's question"
    )
```

---

## Getting Started

### Prerequisites

```bash
pip install langchain langchain-community langchain-openai langchain-tavily langgraph faiss-cpu pydantic python-dotenv
```

### Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-openai-key
TAVILY_API_KEY=your-tavily-key
```

### Run the Agent

```bash
python main.py
```

The agent starts an interactive REPL:

```
Corrective RAG Agent
Type 'quit' to exit.

Question: What are adversarial attacks on LLMs?
---Retriever_Node---
---Grading_Node---
    ---Grading_Node: Relevant---
    ---Grading_Node: Relevant---
    ---Grading_Node: Irrelevant---
    ---Generate_Answer--- (if all relevant)
    OR
    ---Should Rewrite and Web Search---
---Query_Rewriter---
---Tavily_Web_Search_Node---
---Generating_Answer_Node---

Result: ...
```

---

## Project Structure

```
corrective-rag/
├── main.py              # Full pipeline: indexing, nodes, graph assembly, REPL
├── .env                 # API keys (not committed)
├── requirements.txt
└── README.md
```

For a modular layout as the project scales:

```
corrective-rag/
├── vectorstore/
│   └── indexer.py       # Document loading, splitting, FAISS indexing
├── graph/
│   ├── state.py         # State TypedDict definition
│   ├── nodes.py         # All node functions
│   ├── edges.py         # should_generate conditional edge
│   └── builder.py       # Graph assembly and compilation
├── schemas/
│   └── grading.py       # Pydantic Grade model
├── main.py              # Entry point + interactive loop
├── .env
└── README.md
```

---

## Key Design Decisions

**Why grade documents individually instead of the full batch?**
Batch grading produces a single pass/fail for the entire retrieved set, which means one bad document can suppress an otherwise strong context — or one good document can let bad ones through. Per-document grading gives fine-grained control and allows partial context preservation.

**Why is `count` stored in state?**
The number of Tavily results is set to `count` — the number of irrelevant documents discarded by the grader. This ensures the total context size stays roughly constant regardless of how many documents were filtered out, avoiding both under- and over-retrieval.

**Why rewrite the query before web search?**
Vector store queries benefit from semantic similarity; web search engines benefit from concise, keyword-rich phrasing. A single rewriting step bridges this gap and significantly improves the relevance of Tavily results.

**Why `chunk_size=500` with `0` overlap?**
Smaller, non-overlapping chunks produce more precise retrieval — each chunk covers a tight topic rather than bleeding across multiple ideas. This is especially important for per-document grading, where larger chunks with mixed content are harder to grade accurately.

**Why separate the rewriter and web search into two distinct nodes?**
Keeping them separate maintains single-responsibility per node, making the graph easier to debug, test, and extend. For example, the rewriter could later be swapped for a HyDE (Hypothetical Document Embeddings) node without touching the web search logic.

---

## License

MIT License. See `LICENSE` for details.
