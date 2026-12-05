# Financial Research Copilot — Deployment Guide

## Google Colab

Start with a fresh Colab runtime. Run the following cells in order.

### 1. Clone the project branch

```python
%cd /content
!git clone -b feature/finance-ai-agent-v2 https://github.com/nycujack/Machine_Learning_Projects2.git
%cd /content/Machine_Learning_Projects2/finance_ai_agent_v2
```

If the repository is already present in the current runtime, do not clone it again; instead run:

```python
%cd /content/Machine_Learning_Projects2
!git pull origin feature/finance-ai-agent-v2
%cd /content/Machine_Learning_Projects2/finance_ai_agent_v2
```

### 2. Install project dependencies

```python
%pip install -q -r requirements.txt
```

If Colab asks for a runtime restart after installation, restart it and rerun the setup cells from the project directory.

### 3. Launch Gradio

```python
import os
os.environ["GRADIO_SHARE"] = "true"
!python app.py
```

Open the public Gradio URL printed in the output. Keep the cell running. The URL and Colab runtime are temporary and are not production hosting.

## Hugging Face Spaces (recommended persistent demo)

1. Create a new Space and select **Gradio** as the SDK.
2. Copy the contents of this directory (`finance_ai_agent_v2/`) into the Space repository root.
3. Ensure the Space repository root contains `app.py` and `requirements.txt`.
4. In Space Settings → Variables and secrets, add:
   - Secret: `GROQ_API_KEY`
   - Variable (optional): `GROQ_MODEL` (default: `openai/gpt-oss-120b`)
5. Wait for the Space build to finish, then open the app.

Do not commit API keys or other secrets to GitHub. If the selected Groq model is unavailable to your account, choose a model enabled in your Groq Console.

## Local

From this directory:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860. Set `GROQ_API_KEY` and optionally `GROQ_MODEL` in the environment first.

## Runtime configuration

- `GROQ_API_KEY`: required for AI chat; can also be entered in the UI for a temporary session.
- `GROQ_MODEL`: optional Groq model identifier.
- `PORT`: optional server port; defaults to 7860.
- `GRADIO_SHARE=true`: enable a temporary Gradio share URL (useful in Colab).

## Architecture

Gradio UI → FinanceAgent → Groq native function calling → allowlisted Python functions.
Market tools → yfinance. PDF RAG → pypdf → Sentence Transformers embeddings → cosine similarity.
Tool traces preserve tool names, arguments, and results. PDF retrieval results include source filenames and page numbers.

## Limitations

- Yahoo Finance data may be delayed, incomplete, or revised; statement coverage varies by ticker.
- PDF indexing supports text-extractable PDFs. Scanned PDFs need OCR.
- Uploaded documents and embeddings are held in process memory and are not persisted after restart.
- The embedding model downloads on first use and may take time.
- This is a research/education demo, not investment advice. Verify important figures against issuer filings.
