# Financial Research Copilot v2 — Deployment Guide

## Included features
- Stock overview, adjusted-price history, return and volatility calculations.
- Cross-stock comparison using common trading dates.
- Financial statement snapshots where Yahoo Finance coverage exists.
- PDF ingestion and semantic retrieval with filename/page provenance.
- Groq native function calling with an explicit tool allowlist and visible execution traces.

## Run locally
From the repository root:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd finance_ai_agent_v2
streamlit run app.py
```
Set `GROQ_API_KEY` and optionally `GROQ_MODEL` as environment variables before launching. To run unit tests:
```bash
cd finance_ai_agent_v2
pytest -q
```

## Deploy to Streamlit Community Cloud
1. Create an app from this GitHub repository.
2. Select branch `feature/finance-ai-agent-v2`.
3. Set the main file path to `finance_ai_agent_v2/app.py`.
4. The repository-root `requirements.txt` contains the deployment dependencies.
5. Add secrets in the app settings:
   ```toml
   GROQ_API_KEY = "your-key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
6. Deploy. If the selected Groq model is unavailable to your account, choose a model enabled in your Groq Console.

## Architecture
Streamlit UI -> FinanceAgent -> Groq native tool calling -> allowlisted Python functions.
Market tools -> yfinance. PDF RAG -> pypdf -> SentenceTransformer embeddings -> cosine similarity -> filename/page citations.

## Limitations
- Yahoo Finance data may be delayed, incomplete, or revised; some tickers have limited financial-statement coverage.
- PDF indexing supports text-extractable PDFs. Scanned PDFs need OCR.
- Uploaded documents and embeddings are held in Streamlit session memory and are not persisted after the session ends.
- The embedding model downloads on first use and may take time.
- This is a research/education demo, not investment advice. Verify important figures against issuer filings.
