# 🤖 Agentic RAG — Tool-Calling Agent with Self-Correcting Retrieval using LangGraph

A production-grade **Agentic Retrieval-Augmented Generation (RAG)** system built with [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain). Unlike traditional RAG pipelines, this system uses a **tool-calling LLM agent** to decide *when* and *which* retriever to invoke, evaluates the relevance of retrieved context, and self-corrects by rewriting queries when the context falls short.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Workflow](#workflow)
- [Tech Stack](#tech-stack)
- [Knowledge Base](#knowledge-base)
- [Graph Nodes](#graph-nodes)
- [Conditional Edges (Decision Points)](#conditional-edges-decision-points)
- [Retrieval Tools](#retrieval-tools)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Key Design Decisions](#key-design-decisions)

---

## Overview

Standard RAG pipelines retrieve documents mechanically and generate answers in a single pass. **Agentic RAG** replaces the rigid retrieval step with a **reasoning agent** that autonomously decides how to handle each query:

- **Agent-Driven Retrieval** — an LLM agent decides whether retrieval is needed and which tool to call (LangChain docs vs. LangGraph docs).
- **Dual Knowledge Bases** — two independent FAISS vector stores, one per documentation source, allowing precise, targeted retrieval.
- **Context Relevance Grading** — retrieved context is evaluated before generation; irrelevant results trigger a query rewrite rather than a hallucinated answer.
- **Iterative Self-Correction** — the agent loops back to rewrite and re-retrieve until it has quality context to work with.
- **Direct Answering** — for questions outside both knowledge bases, the agent answers directly without unnecessary retrieval.

---

## Architecture

```
                    ┌──────────────────────────────────┐
                    │            User Query            │
                    └─────────────┬────────────────────┘
                                  │
                        ┌─────────▼──────────┐
                        │    Agent Node       │
                        │  (LLM + Tools)      │
                        └────┬──────────┬─────┘
                             │          │
                    Tools?   │          │  No Tools Needed
                             │          │
              ┌──────────────▼──┐     ┌─▼───┐
              │  Retrieval Tools│     │ END │
              │  (ToolNode)     │     └─────┘
              │                 │
              │ ┌─────────────┐ │
              │ │  LangChain  │ │
              │ │  Retriever  │ │
              │ └─────────────┘ │
              │ ┌─────────────┐ │
              │ │  LangGraph  │ │
              │ │  Retriever  │ │
              │ └─────────────┘ │
              └────────┬────────┘
                       │
             ┌─────────▼──────────┐
             │   Context Grader   │
             │ Relevant / Not     │
             └───────┬────────┬───┘
                     │        │
             ┌───────▼──┐  ┌──▼──────────────┐
             │ Generate  │  │ Rewrite Query   │
             │  Answer   │  │   (LLM)         │
             └─────┬─────┘  └────────┬────────┘
                   │                 │
                 ┌─▼──┐         Back to Agent
                 │ END │
                 └─────┘
```

---

## Workflow

**Step 1 — Agent Reasoning**
The user's question is passed to an LLM agent with two retrieval tools bound to it. The agent reasons over the question and decides:
- Call `langchain_retriever_tool` for LangChain-related questions.
- Call `langgraph_retriever_tool` for LangGraph-related questions.
- Answer directly if the question is unrelated to either knowledge base.

**Step 2 — Tool Execution**
If the agent calls a tool, LangGraph's built-in `ToolNode` executes it. The selected FAISS retriever performs semantic similarity search and returns the most relevant document chunks.

**Step 3 — Context Grading**
An LLM grader evaluates whether the retrieved context is semantically relevant to the original query. This acts as a quality gate before generation.

**Step 4a — Answer Generation (Relevant)**
If the context is relevant, a dedicated generator node produces a grounded answer using only the retrieved context — no hallucination from prior knowledge.

**Step 4b — Query Rewriting (Not Relevant)**
If the context is not relevant, a rewriter node uses the LLM to produce a clearer, more semantically precise version of the question. The rewritten question is sent back to the agent, restarting the retrieval loop.

---

## Tech Stack

| Component | Library / Tool |
|---|---|
| Graph Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM | [LangChain OpenAI](https://python.langchain.com/docs/integrations/chat/openai/) — `ChatOpenAI (gpt-4o-mini)` |
| Embeddings | [OpenAI](https://platform.openai.com/docs/guides/embeddings) — `text-embedding-3-small` |
| Vector Store | [FAISS](https://faiss.ai/) via `langchain-community` |
| Tool Execution | `ToolNode` + `tools_condition` (LangGraph prebuilt) |
| Document Loading | `WebBaseLoader` (LangChain Community) |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Output Parsing | `StrOutputParser` |
| Structured Outputs | Pydantic v2 `BaseModel` with `with_structured_output()` |
| State Management | `MessagesState` (LangGraph built-in) |
| Prompt Management | `PromptTemplate` |
| Config Management | `python-dotenv` |

---

## Knowledge Base

The system indexes two separate documentation sources into independent FAISS vector stores:

### LangChain Documentation
17 pages covering core concepts including overview, quickstart, agents, models, messages, tools, memory, streaming, structured output, middleware, guardrails, context engineering, MCP, human-in-the-loop, and multi-agent systems.

### LangGraph Documentation
14 pages covering graph orchestration concepts including overview, quickstart, workflows and agents, persistence, durable execution, streaming, interrupts, time travel, memory, subgraphs, and the graph API.

Both stores use `chunk_size=1500` with `chunk_overlap=200` for thorough, context-preserving splits.

---

## Graph Nodes

| Node | Function | Description |
|---|---|---|
| `agent` | `agent_node` | LLM with bound tools; reasons over the query and decides whether to retrieve or answer directly |
| `retrieval_tools` | `ToolNode(tools)` | LangGraph prebuilt executor; runs whichever retrieval tool the agent selected |
| `rewriter` | `rewriter_node` | Rewrites the original question for improved semantic clarity and retrieval performance |
| `answer_generator` | `answer_generator_node` | Generates a context-grounded answer using a strict RAG prompt |

---

## Conditional Edges (Decision Points)

| Edge | Source | Possible Outcomes | Logic |
|---|---|---|---|
| `tools_condition` | `agent` | `retrieval_tools` / `END` | LangGraph prebuilt; checks if the agent emitted a tool call |
| `grade_context` | `retrieval_tools` | `generate` / `rewrite` | LLM grades retrieved context as Relevant or Not Relevant |

---

## Retrieval Tools

Both tools are decorated with `@tool` and registered with the agent via `llm.bind_tools()`. The docstrings serve as the tool descriptions the LLM uses to decide which to call.

```python
@tool
def langchain_retriever_tool(query: str) -> str:
    """Retrieve LangChain-related context from a vector store retriever."""
    context = langchain_retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in context)

@tool
def langgraph_retriever_tool(query: str) -> str:
    """Retrieve LangGraph-related context from a vector store retriever."""
    context = langgraph_retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in context)
```

---

## Pydantic Schema

The context grader uses a structured output schema to ensure deterministic, typed grading decisions:

```python
class Grade(BaseModel):
    context_grade: Literal['Relevant', 'Not Relevant'] = Field(
        description="Relevance Score either 'Relevant' or 'Not Relevant'"
    )
```

---

## Getting Started

### Prerequisites

```bash
pip install langchain langchain-community langchain-openai langgraph faiss-cpu pydantic python-dotenv
```

### Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-openai-key
```

### Run the Agent

```bash
python main.py
```

The agent starts an interactive REPL:

```
Agentic RAG Agent
Type 'quit' to exit.

Question: What is LangGraph persistence?
    ---Agent Node---
    ---langgraph_retriever_tool---
    ---Context Relevant to Query---
    ---Generator Node---

Result: ...
```

---

## Project Structure

```
agentic-rag/
├── main.py                  # Full pipeline: indexing, nodes, graph assembly, REPL
├── .env                     # API keys (not committed)
├── requirements.txt
└── README.md
```

For a modular layout as the project scales:

```
agentic-rag/
├── vectorstores/
│   ├── langchain_index.py   # LangChain doc loading + FAISS indexing
│   └── langgraph_index.py   # LangGraph doc loading + FAISS indexing
├── tools/
│   └── retrieval_tools.py   # @tool definitions
├── graph/
│   ├── nodes.py             # agent_node, rewriter_node, answer_generator_node
│   ├── edges.py             # grade_context conditional edge
│   └── builder.py           # Graph assembly and compilation
├── main.py                  # Entry point + interactive loop
├── .env
└── README.md
```

---

## Key Design Decisions

**Why an agent instead of a fixed router?**
A fixed router classifies queries via a separate LLM call with a hardcoded prompt. An agent with bound tools is more flexible — it can call multiple tools in sequence, skip retrieval entirely for general questions, and adapt its behavior based on the full conversation context in `MessagesState`.

**Why two separate vector stores?**
Keeping LangChain and LangGraph documents in separate indexes prevents cross-contamination of embeddings and improves retrieval precision. The agent's tool selection becomes a lightweight, semantic routing mechanism.

**Why `MessagesState`?**
`MessagesState` is LangGraph's built-in state schema for message-list-based agents. It integrates natively with `ToolNode` and `tools_condition`, removing the need for custom state management and enabling clean tool call / tool result message threading.

**Why a dedicated generator node?**
Separating the final answer generation from the agent node enforces a strict RAG contract — the generator is explicitly instructed to use only the retrieved context, preventing the agent's general knowledge from leaking into the final answer.

---

## License

MIT License. See `LICENSE` for details.
