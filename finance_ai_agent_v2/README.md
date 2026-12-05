# Financial Research Copilot v2

A deployable Streamlit financial-research demo combining deterministic market-data tools, Groq native function calling, PDF RAG, and inspectable tool traces.

## Features
- Stock overview, adjusted-price history, return and volatility calculations.
- Cross-stock comparison using common trading dates.
- Income statement, balance sheet, and cash-flow snapshots where Yahoo Finance coverage exists.
- PDF ingestion and semantic retrieval with filename/page provenance.
- Groq native function calling with an explicit allowlist and visible tool execution traces.
- Streamlit UI with market overview, AI chat, comparison, and architecture tabs.

## Run locally
From this directory:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Set `GROQ_API_KEY` and optionally `GROQ_MODEL` in the environment, then:
```bash
streamlit run app.py
```
Run tests from this directory:
```bash
pytest -q
```

## Deploy to Streamlit Community Cloud
1. Create an app from this GitHub repository and select branch `feature/finance-ai-agent-v2`.
2. Set the main file path to `finance_ai_agent_v2/app.py`.
3. Add `GROQ_API_KEY` and optionally `GROQ_MODEL` under the app's Secrets settings. Example:
   ```toml
   GROQ_API_KEY = "your-key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
4. Deploy. If the selected model is unavailable to your Groq account, choose a model enabled in your Groq Console.

See [DEPLOYMENT.md](DEPLOYMENT.md) for the full deployment guide.

## Architecture
Streamlit UI -> FinanceAgent -> Groq native tool calling -> allowlisted Python functions.
Market tools -> yfinance. PDF RAG -> pypdf -> SentenceTransformer embeddings -> cosine similarity -> filename/page citations.

## Limitations
- Yahoo Finance data may be delayed, incomplete, or revised; some tickers have limited financial-statement coverage.
- PDF indexing currently supports text-extractable PDFs. Scanned PDFs need OCR.
- Uploaded documents and embeddings are held in Streamlit session memory and are not persisted after the session ends.
- The embedding model downloads on first use and may take time.
- This is a research/education demo, not investment advice. Verify important figures against issuer filings.
