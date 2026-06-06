# 🚀 Agentic & Adaptive RAG System with LangGraph

An advanced **agentic + adaptive Retrieval-Augmented Generation (RAG)** system built using **LangGraph**, combining routing, hybrid retrieval, self-grading, and iterative reasoning loops.

---

# 🧠 Adaptive RAG (Key Innovation)

This system implements **Adaptive RAG**, meaning the pipeline dynamically adjusts based on query complexity and context quality.

Instead of a fixed pipeline:

Query → Retrieve → Generate

It becomes:

Query → Route → Retrieve → Grade → Rewrite (if needed) → Generate → Evaluate → Retry (if needed)

### Key capabilities:
- Dynamic routing (Web vs Vector Store)
- Context relevance grading
- Query rewriting for better retrieval
- Hallucination detection
- Self-healing generation loop

---

# 🏗️ Architecture

<p align="center">
  <img src="assets/architecture.png" width="850"/>
</p>

---

# 🧠 Key Features

- Intelligent query routing (Web / Vector)
- FAISS semantic retrieval
- Tavily web search integration
- Context grading with LLM
- Grounded answer generation
- Hallucination detection
- Self-correcting loops
- LangGraph state machine orchestration

---

# 🧰 Tech Stack

- LangGraph
- LangChain ecosystem
- FAISS vector database
- OpenAI Embeddings
- Anthropic Claude
- Tavily Search API
- Pydantic structured outputs

---

# ⚙️ How It Works

User Query → Router → Retrieval → Grading → Generation → Evaluation → Loop

---

# ▶️ Run

```bash
pip install -r requirements.txt
```

Set environment variables:

```bash
OPENAI_API_KEY=your_key
ANTHROPIC_API_KEY=your_key
TAVILY_API_KEY=your_key
```

---

# 🚀 Why This Project Matters

- Demonstrates production-grade RAG architecture
- Shows Adaptive reasoning systems
- Uses LLM-as-a-judge evaluation loops
- Implements multi-agent style workflow
- Goes beyond basic prompt engineering

---

# 📌 Future Improvements

- Long-term memory system
- Multi-agent debate system
- FastAPI deployment
- UI integration (Streamlit / React)
