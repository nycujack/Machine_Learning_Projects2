# Financial Research Copilot

A Gradio-based financial research assistant combining deterministic market-data tools, Groq native function calling, PDF retrieval-augmented generation (RAG), and inspectable agent traces.

## Product modules

- **AI Research Assistant** — natural-language financial research with Groq function calling.
- **Financial Report RAG** — upload text-based PDF reports, retrieve relevant passages, and preserve filename/page provenance.
- **Market Analytics** — adjusted-price history, period return, and annualized volatility.
- **Stock Comparison** — compare two tickers over common trading dates with normalized performance charts.
- **Agent Execution Trace** — inspect tool names, arguments, and returned data.

## Architecture

```text
Gradio UI
   |
FinanceAgent
   |
Groq Native Function Calling
   |
Allowlisted Python Tools
   |----------------------|
Market Data             PDF RAG
yfinance                pypdf
                        Sentence Transformers
                        cosine similarity
```

The language model decides which approved tool to call; Python functions retrieve market data and calculate metrics. The model is instructed not to invent market figures and to cite retrieved PDF passages with filename and page number.

## Run in Google Colab

Open a new Colab notebook and run:

```python
%cd /content
!git clone -b feature/finance-ai-agent-v2 https://github.com/nycujack/Machine_Learning_Projects2.git
%cd /content/Machine_Learning_Projects2/finance_ai_agent_v2
%pip install -q -r requirements.txt
```

Then launch Gradio with a temporary share URL:

```python
import os
os.environ["GRADIO_SHARE"] = "true"
!python app.py
```

Keep the cell running while using the app. Colab runtimes and share URLs are temporary. For repeat sessions, see [COLAB_SETUP.md](COLAB_SETUP.md).

## Run locally

From this directory:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set `GROQ_API_KEY` and optionally `GROQ_MODEL`, then run:

```bash
python app.py
```

Open http://localhost:7860.

## Deploy to Hugging Face Spaces

1. Create a Space and select **Gradio** as the SDK.
2. Copy the contents of `finance_ai_agent_v2/` into the Space repository root.
3. Ensure the Space root contains `app.py` and `requirements.txt`.
4. Add `GROQ_API_KEY` as a Space Secret and optionally `GROQ_MODEL` as a Variable.
5. Wait for the build to finish and open the Space.

Never commit API keys. If the configured Groq model is unavailable to your account, choose a model enabled in your Groq Console.

## Tests

From `finance_ai_agent_v2/`:

```bash
pytest -q
```

## Limitations

- Yahoo Finance data may be delayed, incomplete, or revised; financial-statement coverage varies by ticker.
- PDF ingestion currently supports text-extractable PDFs. Scanned PDFs require OCR.
- Uploaded files and embeddings remain in process memory and are not persisted after restart.
- The embedding model downloads on first use and may take time.
- This is a research and education demo, not investment advice. Verify important figures against issuer filings.

## Token-budget safeguards

The agent bounds recent chat history, truncates oversized questions, limits PDF retrieval to three concise passages, caps tool-result payloads, and limits completion tokens. These safeguards reduce the chance of exceeding Groq's per-minute token budget. If a request is still rejected, wait for the rate-limit window to reset and ask a narrower question (for example, one company and one reporting period at a time).
