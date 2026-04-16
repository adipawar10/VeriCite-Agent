# 🧬 VeriCite-Agent
**Autonomous, Self-Correcting Knowledge Extraction for Scientific Literature**

VeriCite-Agent is a multi-agent AI system built to tackle the "Hallucination Problem" in scientific research. Instead of a standard chatbot, it uses an iterative **Researcher-Drafter-Auditor** loop to ensure every claim is 100% verifiable against source documents.

## 🚀 The Problem
Scientific literature requires absolute precision. Standard RAG (Retrieval-Augmented Generation) pipelines often suffer from "subtle hallucinations"—where an LLM mixes facts or ignores negative constraints. 

## 🧠 Architecture
This project implements a **state-machine architecture** using **LangGraph**:

1. **Researcher Agent:** Performs semantic search across a local Vector Store (ChromaDB) to retrieve high-context medical chunks.
2. **Drafter Agent:** Synthesizes an initial answer based *strictly* on retrieved context.
3. **Auditor Agent:** Acts as the "Hallucination Killer." It performs a line-by-line audit using **Pydantic Structured Outputs**. 
   - If the Auditor detects a hallucination, it generates specific feedback.
   - The graph **routes back** to the Drafter for an automatic rewrite.
   - This loop continues until the Auditor issues a `verified` flag.

## 🛠️ Tech Stack
- **Framework:** LangGraph / LangChain
- **LLM:** Gemini 2.5 Flash (via Google AI Studio)
- **Vector DB:** ChromaDB
- **Parsing:** PyMuPDF
- **Frontend:** Streamlit

## 📈 Learning Journey
I built this project to explore the intersection of **Agentic Workflows** and **Document Management Systems**. Key engineering challenges solved:
- **Rate-Limit Engineering:** Implemented a batch-processing ingestion pipeline with exponential backoff to handle API constraints.
- **State Management:** Handled shared memory states across multiple nodes in a cyclical graph.
- **Verification Logic:** Designed a structured auditing persona to minimize LLM drift.

## ⚙️ Setup
1. Clone the repo: `git clone <your-repo-link>`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your `GEMINI_API_KEY` to a `.env` file.
4. Run the UI: `streamlit run app.py`
