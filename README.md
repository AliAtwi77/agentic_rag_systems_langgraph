# 🧠 RAG Systems — A Collection of Advanced Retrieval-Augmented Generation Pipelines

A comprehensive repository of three production-grade **Retrieval-Augmented Generation (RAG)** architectures, each tackling a different set of challenges in grounded, reliable LLM response generation. Built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain), every pipeline in this repo goes beyond standard RAG by introducing self-correction, dynamic routing, and quality evaluation loops.

---

## 📁 Repository Structure

```
rag-systems/
│
├── Adaptive_RAG/               # Query routing + hallucination detection + self-correction
│   ├── main.py
│   ├── .env
│   └── README.md
│
├── Agentic_RAG/                # Tool-calling agent with dual knowledge bases
│   ├── main.py
│   ├── .env
│   └── README.md
│
├── Corrective_RAG/             # Per-document grading + proportional web search fallback
│   ├── main.py
│   ├── .env
│   └── README.md
│
├── requirements.txt
└── README.md                   ← You are here
```

---

## 📌 Table of Contents

- [Why Advanced RAG?](#why-advanced-rag)
- [Pipeline Comparison](#pipeline-comparison)
- [Adaptive RAG](#1-adaptive-rag)
- [Agentic RAG](#2-agentic-rag)
- [Corrective RAG](#3-corrective-rag)
- [Shared Tech Stack](#shared-tech-stack)
- [Getting Started](#getting-started)
- [Architecture Overview](#architecture-overview)

---

## Why Advanced RAG?

Standard RAG — retrieve documents, concatenate them, generate an answer — fails silently in several common scenarios:

| Failure Mode | Standard RAG | This Repo |
|---|---|---|
| Retrieved context is off-topic | Passes noise to generator | Grades and filters each document |
| Question is outside the knowledge base | Returns hallucinated answer | Falls back to live web search |
| Wrong retrieval source for the topic | Always uses same retriever | Routes to best source per query |
| Generated answer is hallucinated | No detection | Hallucination grading with regeneration loop |
| Retrieved context is poorly matched | No correction | Rewrites query and re-retrieves |
| Query needs real-time data | Not handled | Live Tavily web search integration |

Each pipeline in this repository addresses a distinct combination of these failure modes.

---

## Pipeline Comparison

| Feature | Adaptive RAG | Agentic RAG | Corrective RAG |
|---|:---:|:---:|:---:|
| Vector Store Retrieval | ✅ | ✅ | ✅ |
| Web Search Fallback | ✅ | ❌ | ✅ |
| Query Routing | ✅ (LLM router) | ✅ (tool-calling agent) | ❌ |
| Per-Document Grading | ✅ | ✅ | ✅ |
| Hallucination Detection | ✅ | ❌ | ❌ |
| Answer Quality Grading | ✅ | ❌ | ❌ |
| Query Rewriting | ✅ | ✅ | ✅ |
| Multiple Knowledge Bases | ❌ | ✅ (2 FAISS stores) | ❌ |
| Direct Answer (no retrieval) | ❌ | ✅ | ❌ |
| Self-Correction Loop | ✅ | ✅ | ✅ |
| State Schema | Custom `TypedDict` | `MessagesState` | Custom `TypedDict` |

---

## 1. Adaptive RAG

**Directory:** `Adaptive_RAG/`

### What it does
Routes each incoming query to the most appropriate information source — either a local vector store (for topics within the indexed knowledge base) or a live web search (for everything else). After generation, two independent graders check for hallucinations and answer quality, triggering regeneration or query rewriting as needed.

### Graph Flow
```
START → Router → Vector Store Retriever → Context Grader → [Rewrite | Generate]
                                                                        ↓
              Web Search ──────────────────────────────────────→ Answer Generator
                                                                        ↓
                                                             Hallucination Grader
                                                                        ↓
                                                        [END | Rewrite | Regenerate]
```

### Key Features
- **LLM-based query router** classifies queries as `vs_retriever` or `web_search` before any retrieval happens.
- **Batch context grading** filters the retrieved document list before generation.
- **Dual post-generation evaluation**: hallucination check + answer relevance check run in sequence.
- **Three-way exit** from the answer grader: `useful` (done), `not_useful` (rewrite), `not_supported` (regenerate).

### Knowledge Base
Three research posts from [Lilian Weng](https://lilianweng.github.io/): LLM Agents, Prompt Engineering, Adversarial Attacks on LLMs.

---

## 2. Agentic RAG

**Directory:** `Agentic_RAG/`

### What it does
Replaces the fixed retrieval pipeline with an autonomous **tool-calling LLM agent** that decides at runtime whether to retrieve, which knowledge base to query, or whether to answer directly without any retrieval at all. Two independent FAISS vector stores — one for LangChain docs, one for LangGraph docs — give the agent precise, targeted retrieval options.

### Graph Flow
```
START → Agent → [END (direct answer) | ToolNode]
                        ↓
               Context Grader → [Rewrite | Generate]
                                        ↓
                              Answer Generator → END
                    ↑
               Rewriter → back to Agent
```

### Key Features
- **Autonomous tool selection**: the agent calls `langchain_retriever_tool` or `langgraph_retriever_tool` based on query semantics, or skips retrieval entirely for out-of-scope questions.
- **Dual knowledge bases**: two separate FAISS indexes prevent cross-contamination between LangChain and LangGraph content.
- **`MessagesState`** integrates natively with LangGraph's `ToolNode` and `tools_condition` for clean tool call / result threading.
- **Dedicated generator node** enforces strict RAG grounding, separating final generation from the agent's reasoning loop.

### Knowledge Base
17 LangChain documentation pages + 14 LangGraph documentation pages, indexed into two independent FAISS vector stores.

---

## 3. Corrective RAG

**Directory:** `Corrective_RAG/`

### What it does
Implements the **CRAG (Corrective RAG)** pattern: every retrieved document is individually graded for relevance, irrelevant documents are discarded, and a proportional number of live web search results are fetched to replace them — ensuring consistent context density regardless of how many documents were filtered out.

### Graph Flow
```
START → Retriever → Per-Doc Grader → [Generate (all relevant) | Rewrite → Web Search → Generate]
                                                                                              ↓
                                                                                            END
```

### Key Features
- **Per-document grading**: each chunk is scored independently, allowing partial context preservation rather than all-or-nothing filtering.
- **Proportional web search**: `max_results` is set equal to the number of discarded documents, keeping context size consistent.
- **Web-optimized query rewriting**: a dedicated rewrite step reformulates the question for search engine retrieval before hitting Tavily.
- **Merged context**: relevant vector store documents and web results are combined before generation, making full use of both sources.

### Knowledge Base
Three research posts from [Lilian Weng](https://lilianweng.github.io/): LLM Agents, Prompt Engineering, Adversarial Attacks on LLMs.

---

## Shared Tech Stack

All three pipelines share a common foundation:

| Component | Library / Tool |
|---|---|
| Graph Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM (Adaptive RAG) | `ChatAnthropic` via `langchain-anthropic` |
| LLM (Agentic + Corrective RAG) | `ChatOpenAI (gpt-4o-mini)` via `langchain-openai` |
| Embeddings | `text-embedding-3-small` via `langchain-openai` |
| Vector Store | FAISS via `langchain-community` |
| Web Search | Tavily Search API via `langchain-tavily` |
| Document Loading | `WebBaseLoader` via `langchain-community` |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Structured Outputs | Pydantic v2 + `.with_structured_output()` |
| Config Management | `python-dotenv` |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/rag-systems.git
cd rag-systems
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Up Environment Variables

Each sub-project reads from a `.env` file. Create one in the project root or inside each subdirectory:

```env
OPENAI_API_KEY=your-openai-key
ANTHROPIC_API_KEY=your-anthropic-key      # Required for Adaptive RAG only
TAVILY_API_KEY=your-tavily-key            # Required for Adaptive RAG and Corrective RAG
```

### 4. Run a Pipeline

```bash
# Adaptive RAG
cd Adaptive_RAG && python main.py

# Agentic RAG
cd Agentic_RAG && python main.py

# Corrective RAG
cd Corrective_RAG && python main.py
```

Each pipeline launches an interactive REPL. Type `quit` or `exit` to stop.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG Systems Repo                         │
│                                                                 │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐       │
│  │  Adaptive RAG │  │  Agentic RAG  │  │ Corrective RAG│       │
│  │               │  │               │  │               │       │
│  │  Route first  │  │  Agent decides│  │  Grade each   │       │
│  │  → VS or Web  │  │  → which tool │  │  doc, replace │       │
│  │               │  │  → or direct  │  │  bad ones with│       │
│  │  Grade batch  │  │               │  │  web results  │       │
│  │               │  │  Dual FAISS   │  │               │       │
│  │  Post-gen:    │  │  stores       │  │  Proportional │       │
│  │  hallucination│  │               │  │  web search   │       │
│  │  + quality    │  │  MessagesState│  │               │       │
│  │  grading      │  │  + ToolNode   │  │  Merged       │       │
│  └───────────────┘  └───────────────┘  └───────────────┘       │
│                                                                 │
│            Shared: LangGraph · LangChain · FAISS                │
│                    OpenAI · Tavily · Pydantic                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## License

MIT License. See `LICENSE` for details.
