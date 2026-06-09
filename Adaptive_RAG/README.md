# 🧠 Adaptive RAG — Self-Correcting Retrieval-Augmented Generation with LangGraph

A production-grade **Adaptive Retrieval-Augmented Generation (RAG)** pipeline built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain). The system dynamically routes queries, grades retrieved context, detects hallucinations, and self-corrects — all without human intervention.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Workflow](#workflow)
- [Tech Stack](#tech-stack)
- [Graph Nodes](#graph-nodes)
- [Conditional Edges (Decision Points)](#conditional-edges-decision-points)
- [Pydantic Schemas](#pydantic-schemas)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)

---

## Overview

Traditional RAG pipelines retrieve documents and generate answers in a single pass — with no quality control. **Adaptive RAG** goes further by introducing a multi-stage evaluation loop:

- **Smart Routing** — decides whether a question is best answered via a vector store or a live web search.
- **Context Grading** — filters out irrelevant retrieved documents before generation.
- **Hallucination Detection** — verifies the answer is grounded in the retrieved context.
- **Answer Quality Check** — ensures the generated answer actually resolves the user's question.
- **Automatic Self-Correction** — rewrites the query or regenerates the answer when quality thresholds aren't met.

The result is a system that is **significantly more reliable and accurate** than standard RAG, while remaining fully automated.

---

## Architecture

```
                        ┌──────────────────────────────────┐
                        │            User Query            │
                        └─────────────┬────────────────────┘
                                      │
                          ┌───────────▼───────────┐
                          │    Router (LLM)        │
                          │  web_search vs         │
                          │  vs_retriever          │
                          └───────┬───────┬────────┘
                                  │       │
               ┌──────────────────▼─┐   ┌─▼──────────────────┐
               │    Web Search      │   │  Vector Store       │
               │    (Tavily API)    │   │  Retriever (FAISS)  │
               └──────────┬─────────┘   └────────┬────────────┘
                          │                       │
                          │             ┌─────────▼──────────┐
                          │             │  Context Grader     │
                          │             │  Relevant/Irrelevant│
                          │             └────┬──────────┬─────┘
                          │                  │          │
                          │           ┌──────▼──┐  ┌───▼───────────┐
                          │           │ Generate│  │ Rewrite Query  │
                          │           │ Answer  │  │ (LLM)          │
                          │           └────┬────┘  └───────┬────────┘
                          │                │               │
                          └────────────────▼               │
                                    ┌──────┴──────┐        │
                                    │  Hallucina- │        │
                                    │  tion Check │        │
                                    └──────┬──────┘        │
                                           │               │
                          ┌────────────────┼───────────────┘
                          │                │
                     ┌────▼────┐    ┌──────▼──────┐    ┌──────────────┐
                     │  END    │    │ Rewrite     │    │ Regenerate   │
                     │(useful) │    │ (not_useful)│    │(not_supported│
                     └─────────┘    └─────────────┘    └──────────────┘
```

---

## Workflow

The pipeline follows a conditional, self-correcting execution graph:

**Step 1 — Query Routing**
The user's question is classified by an LLM router. If the topic falls within the scope of the vector store (agents, prompt engineering, adversarial attacks), it routes to the retriever. Otherwise, it triggers a live web search.

**Step 2a — Vector Store Path**
Documents are retrieved via FAISS similarity search and then passed to a context grader that filters irrelevant chunks. If no relevant context remains, the question is rewritten and retrieval is retried.

**Step 2b — Web Search Path**
The Tavily Search API fetches up to 3 live results. The combined content is passed directly to the answer generator (no context grading step, as web results are already targeted).

**Step 3 — Answer Generation**
An LLM generates an answer strictly grounded in the retrieved context. It is explicitly instructed not to use prior knowledge.

**Step 4 — Answer Evaluation**
Two graders run in parallel:
- **Hallucination Grader** — checks whether the answer is supported by the retrieved facts.
- **Answer Grader** — checks whether the answer actually resolves the user's question.

Based on the outcome, the system either returns the final answer, rewrites the question, or regenerates the answer.

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Graph Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | [LangChain Anthropic](https://python.langchain.com/docs/integrations/chat/anthropic/) — `ChatAnthropic` |
| Embeddings | [OpenAI](https://platform.openai.com/docs/guides/embeddings) — `text-embedding-3-small` |
| Vector Store | [FAISS](https://faiss.ai/) via `langchain-community` |
| Web Search | [Tavily Search API](https://tavily.com/) via `langchain-tavily` |
| Document Loading | `WebBaseLoader` (LangChain Community) |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Output Parsing | `StrOutputParser` |
| Structured Outputs | Pydantic v2 `BaseModel` with `with_structured_output()` |
| Prompt Management | `ChatPromptTemplate`, `PromptTemplate` |

---

## Graph Nodes

| Node | Function | Description |
|---|---|---|
| `web_searcher` | `web_search_node` | Queries Tavily API and formats results into a `Document` |
| `vs_retriever` | `vs_retriever_node` | Invokes FAISS retriever to fetch semantically similar chunks |
| `retrieved_context_grader` | `grade_retrieved_context_node` | Grades each retrieved document as Relevant or Irrelevant; filters the context list |
| `question_rewriter` | `rewrite_question_node` | Rewrites the user's question for improved vector store retrieval |
| `answer_generator` | `generate_answer_node` | Generates a grounded answer from the filtered context |

---

## Conditional Edges (Decision Points)

| Edge | Source | Possible Outcomes | Logic |
|---|---|---|---|
| `router_conditional_edge` | `START` | `web_searcher` / `vs_retriever` | LLM classifies query topic |
| `should_generate_conditional_edge` | `retrieved_context_grader` | `rewrite` / `generate` | Checks if any relevant context survived grading |
| `answer_grading_conditional_edge` | `answer_generator` | `useful` / `not_useful` / `not_supported` | Runs hallucination + answer quality checks |

---

## Pydantic Schemas

Structured outputs are enforced via Pydantic models, ensuring the LLM always returns a valid, typed decision:

```python
class Route_To_Select(BaseModel):
    route_decision: Literal['web_search', 'vs_retriever']

class Grade_Context(BaseModel):
    context_grade: Literal['Relevant', 'Irrelevant']

class Grade_Answer(BaseModel):
    grade: Literal['yes', 'no']

class Hallucination_Grading(BaseModel):
    grade: Literal['hallucinate', 'not_hallucinated']
```

Each model is used with LangChain's `.with_structured_output()` to guarantee deterministic, parseable responses from the LLM at every decision node.

---

## Getting Started

### Prerequisites

```bash
pip install langchain langchain-community langchain-anthropic langchain-openai langchain-tavily langgraph faiss-cpu pydantic
```

### Environment Variables

```bash
export ANTHROPIC_API_KEY="your-anthropic-key"
export OPENAI_API_KEY="your-openai-key"
export TAVILY_API_KEY="your-tavily-key"
```

### Define Your State

```python
from typing import TypedDict, List
from langchain_core.documents import Document

class State(TypedDict):
    question: str
    context: List[Document]
    generated_answer: str
```

### Build and Run the Graph

```python
urls = [
    "https://example.com/doc1",
    "https://example.com/doc2",
]

# Index documents
docs = [WebBaseLoader(url).load() for url in urls]
doc_list = [doc for sublist in docs for doc in sublist]
chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100).split_documents(doc_list)
vector_store = FAISS.from_documents(chunks, OpenAIEmbeddings(model='text-embedding-3-small'))
retriever = vector_store.as_retriever()

# Compile and invoke the graph
graph = agent_builder.compile()
result = graph.invoke({"question": "What is prompt injection?"})
print(result["generated_answer"])
```

---

## Project Structure

```
adaptive-rag/
├── graph/
│   ├── state.py            # State TypedDict definition
│   ├── nodes.py            # All node functions
│   ├── edges.py            # All conditional edge functions
│   └── schemas.py          # Pydantic structured output schemas
├── vectorstore/
│   └── indexer.py          # Document loading, splitting, FAISS indexing
├── main.py                 # Graph assembly and compilation
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

**Why LangGraph?**
LangGraph provides first-class support for stateful, cyclical computation graphs — essential for a self-correcting pipeline where nodes may be revisited (e.g., looping back through the retriever after a question rewrite).

**Why FAISS?**
FAISS offers fast, local approximate nearest-neighbor search with no external dependencies, making it ideal for development and small-to-medium corpora.

**Why Tavily?**
Tavily is purpose-built for LLM use cases, returning clean, structured search results without the noise of raw HTML scraping.

**Why structured outputs?**
Using Pydantic models with `.with_structured_output()` eliminates brittle string parsing and ensures the LLM's routing and grading decisions are always valid and typed.

---

## License

MIT License. See `LICENSE` for details.
