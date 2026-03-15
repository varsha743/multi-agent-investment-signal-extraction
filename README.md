# Multi-Agent System for Investment Signal Extraction

An AI-powered multi-agent system that analyzes unstructured financial documents (SEC filings, earnings call transcripts) to extract meaningful investment signals using LLMs, RAG, and LangGraph.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

Pull the default model:

```bash
ollama pull phi3:mini
```

For faster inference on CPU, consider a smaller model:

```bash
ollama pull qwen2.5:1.5b
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Launch the app

```bash
streamlit run app.py
```

### 2. Ingest data

Click **Ingest Data** in the sidebar to download and index the financial datasets (first run only). This loads:

- **Earnings call transcripts** from `lamini/earnings-calls-qa`
- **SEC IPO filings** (risk factors, prospectus summaries) from `gtfintechlab/ipo-text`

### 3. Analyze

Enter a query about a company in the dataset. Example queries:

> What are the key investment signals for Qualcomm?

> Analyze risk factors and growth outlook for Skyworks Solutions

> What is the revenue outlook for American Tower?

**Companies available in the earnings dataset include:**
QCOM (Qualcomm), SWKS (Skyworks), CCI (Crown Castle), AMT (American Tower),
ERIC (Ericsson), GDS (GDS Holdings), HIMX (Himax), VIAV (Viavi Solutions),
CEVA, CRNT (Ceragon), TSEM (Tower Semiconductor)

### 4. Pipeline

The system runs five specialized agents in sequence:

| Agent | Role |
|-------|------|
| Retriever | Finds relevant documents by company and time period |
| Reader | Extracts top passages via RAG |
| Sentiment | Detects tone shifts, risk disclosures, forward-looking statements |
| Critic | Cross-validates signals across documents |
| Memo | Generates a structured analyst report |

## Configuration

All settings can be overridden via environment variables, by editing `config.py`, or through the Streamlit sidebar:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `phi3:mini` | Ollama model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer embedding model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `TOP_K_PASSAGES` | `5` | Number of passages to retrieve per query |
| `CHUNK_SIZE` | `1000` | Document chunk size in characters |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `MAX_DOCS_PER_DATASET` | `500` | Max documents to load per dataset |

## Performance Tips

- **Switch to a smaller model** for faster CPU inference. In the sidebar, change the model to `qwen2.5:1.5b` or `gemma3:1b` (pull them via Ollama first).
- **Reduce Top-K Passages** in the sidebar to 3 for shorter prompts and faster LLM responses.
- **GPU acceleration**: If you have an NVIDIA GPU, Ollama uses it automatically -- expect 5-10x speedup over CPU.

## Project Structure

```
├── app.py                      Streamlit entry point
├── config.py                   Central configuration
├── requirements.txt            Python dependencies
├── data/
│   └── loader.py               HuggingFace dataset download and preprocessing
├── vectorstore/
│   ├── embeddings.py           Sentence-transformer embedding wrapper
│   └── store.py                ChromaDB collection management
├── agents/
│   ├── state.py                Shared LangGraph state schema
│   ├── graph.py                LangGraph workflow definition
│   ├── llm.py                  Shared cached LLM instance
│   ├── retriever_agent.py      Document retrieval agent
│   ├── reader_agent.py         RAG passage extraction agent
│   ├── sentiment_agent.py      Sentiment and signal analysis agent
│   ├── critic_agent.py         Cross-document validation agent
│   └── memo_agent.py           Report generation agent
└── prompts/
    └── templates.py            All LLM prompt templates
```
