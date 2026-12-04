# Financial Research Copilot v2

A modular financial research assistant combining native LLM tool calling, deterministic market-data calculations, and PDF retrieval with page-level citations.

## Improvements over the original notebook

- Replaces regex-parsed Thought/Action text with native JSON tool calling and an explicit tool allowlist.
- Separates market data, PDF retrieval, agent orchestration, and UI into modules.
- Uses Python for calculations; the LLM explains results rather than inventing numeric values.
- Adds page-level PDF source metadata, validation, error handling, and tests.
- Removes conflicting, repeated notebook-level package upgrades and separates secrets into environment variables.

## Run

1. Create a virtual environment and install requirements.txt.
2. Copy .env.example to .env and set GROQ_API_KEY.
3. Run streamlit run app.py.
4. Run tests with pytest -q.

Market data uses Yahoo Finance via yfinance and may be delayed or incomplete. PDF retrieval requires text-based PDFs; scanned files need OCR. This is a research tool, not investment advice.

## Architecture

Streamlit UI -> FinanceAgent -> Groq native tool calling -> allowlisted Python tools.
Market tools -> yfinance. PDF RAG -> pypdf -> sentence-transformer embeddings -> cosine retrieval -> filename/page citations.
