# Financial Research Copilot

An interactive AI financial-research application built with **Gradio**, **Groq native function calling**, deterministic market-data tools, and PDF retrieval-augmented generation (RAG).

## Product capabilities

- **AI Research Chat** — ask questions about companies, market data, stock performance, and uploaded financial reports.
- **Market Overview** — inspect adjusted-price history, period return, and annualized volatility.
- **Stock Comparison** — compare two tickers using normalized adjusted prices over common trading dates.
- **Financial Report RAG** — upload text-extractable PDF reports and retrieve relevant passages with filename/page provenance.
- **Agent Execution Trace** — inspect tool names, arguments, and returned results to make agent behavior auditable.

## Architecture

    Gradio Blocks UI
          |
          v
    FinanceAgent (Groq Native Function Calling)
          |
          +---- Allowlisted market-data tools ---- yfinance / pandas
          |
          +---- Financial-report search ---------- pypdf / Sentence Transformers
          |
          v
    Answer + Tool Execution Trace + Source Provenance

The LLM selects tools and explains results. Financial metrics such as returns and volatility are calculated by deterministic Python functions rather than invented by the model.

## Run in Google Colab

Open a Colab notebook and run:

    %cd /content
    !git clone -b feature/finance-ai-agent-v2 https://github.com/nycujack/Machine_Learning_Projects2.git
    %cd /content/Machine_Learning_Projects2/finance_ai_agent_v2
    %pip install -q -r requirements.txt

Then launch the app with a public Gradio share link:

    import os
    os.environ["GRADIO_SHARE"] = "true"
    !python app.py

Keep the cell running while using the temporary share URL. Colab runtimes and share links are temporary; restart requires reinstalling dependencies and launching again.

## Run locally

From this directory:

    python -m venv .venv
    # Windows: .venv\\Scripts\\activate
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

Set GROQ_API_KEY and optionally GROQ_MODEL as environment variables, then run:

    python app.py

Open http://localhost:7860.

## Deploy

For a persistent public demo, use **Hugging Face Spaces (Gradio SDK)**. Upload the contents of finance_ai_agent_v2/ as the Space repository root, set the Space SDK to Gradio, and configure GROQ_API_KEY (and optionally GROQ_MODEL) as Space secrets. See DEPLOYMENT.md.

## Dependencies

See requirements.txt. Plotly is pinned to 5.24.1 to avoid depending on internal validator modules that changed across major versions.

## Limitations

- Yahoo Finance data may be delayed, incomplete, or revised; statement coverage varies by ticker.
- PDF indexing supports text-extractable PDFs. Scanned documents require OCR.
- Uploaded files and embeddings are held in process memory and are not persisted after restart.
- The embedding model downloads on first use and may take time.
- This is a research/education demo, not investment advice. Verify important figures against issuer filings.
