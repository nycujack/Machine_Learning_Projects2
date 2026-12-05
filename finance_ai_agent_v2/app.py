"""Streamlit interface for Financial Research Copilot."""
import os
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf
from dotenv import load_dotenv

from src.finance_agent.agent import FinanceAgent
from src.finance_agent.market_data import normalize_ticker
from src.finance_agent.rag import ReportIndex

load_dotenv()
st.set_page_config(page_title="Financial Research Copilot", page_icon="📈", layout="wide")
st.title("📈 Financial Research Copilot")
st.caption("以可追溯資料與工具調用為核心的 AI 財務研究助理｜研究用途，不構成投資建議")

with st.sidebar:
    st.header("工作區設定")
    api_key = st.text_input("Groq API Key", value=os.getenv("GROQ_API_KEY", ""), type="password")
    model_name = st.text_input("Groq Model", value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    st.divider()
    st.subheader("財報知識庫（RAG）")
    uploads = st.file_uploader("上傳文字型 PDF 財報", type=["pdf"], accept_multiple_files=True)
    if "report_index" not in st.session_state:
        st.session_state.report_index = ReportIndex()
    if st.button("建立 / 重建 PDF 索引", disabled=not uploads, use_container_width=True):
        index = ReportIndex()
        progress = st.progress(0)
        status = st.empty()
        for i, uploaded in enumerate(uploads):
            status.write(f"正在處理：{uploaded.name}")
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                temp_path = tmp.name
            try:
                count = index.add_pdf(temp_path)
                st.write(f"{uploaded.name}：已建立 {count} 個文字區塊")
            finally:
                Path(temp_path).unlink(missing_ok=True)
            progress.progress((i + 1) / len(uploads))
        st.session_state.report_index = index
        st.session_state.indexed_files = [f.name for f in uploads]
        st.success(f"索引完成，共 {len(index.chunks)} 個文字區塊")
    if st.session_state.get("indexed_files"):
        st.caption("已索引：" + "、".join(st.session_state.indexed_files))
    st.caption("索引僅存在目前工作階段；掃描型 PDF 請先 OCR。")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_trace" not in st.session_state:
    st.session_state.last_trace = []

overview_tab, chat_tab, compare_tab, about_tab = st.tabs(
    ["市場總覽", "AI 研究助理", "股票比較", "架構與限制"]
)

with overview_tab:
    st.subheader("個股市場資料")
    c1, c2 = st.columns([2, 1])
    with c1:
        symbol_input = st.text_input("股票代碼 / 公司名稱", "2330.TW", key="overview_ticker")
    with c2:
        period = st.selectbox("觀察期間", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)
    if st.button("取得市場資料", type="primary", key="load_overview"):
        try:
            symbol = normalize_ticker(symbol_input)
            hist = yf.Ticker(symbol).history(period=period, auto_adjust=True)
            if hist.empty:
                st.warning("目前沒有可用的價格資料。")
            else:
                first, last = float(hist["Close"].iloc[0]), float(hist["Close"].iloc[-1])
                ret = (last / first - 1) * 100
                daily = hist["Close"].pct_change().dropna()
                vol = daily.std() * (252 ** 0.5) * 100 if len(daily) > 1 else float("nan")
                m1, m2, m3 = st.columns(3)
                m1.metric("最新收盤價", f"{last:,.2f}")
                m2.metric("區間報酬率", f"{ret:+.2f}%")
                m3.metric("年化波動度", f"{vol:.2f}%" if pd.notna(vol) else "N/A")
                fig = px.line(hist.reset_index(), x="Date", y="Close", title=f"{symbol}｜調整後價格")
                st.plotly_chart(fig, use_container_width=True)
                with st.expander("檢視原始資料"):
                    st.dataframe(hist.tail(20), use_container_width=True)
                st.caption("來源：Yahoo Finance via yfinance；資料可能延遲、缺漏或修訂。")
        except Exception as exc:
            st.error(f"資料取得失敗：{exc}")

with chat_tab:
    st.subheader("與財務研究 Agent 對話")
    st.write("可詢問公司概況、歷史價格、股票比較，或針對已索引 PDF 財報進行檢索。")
    for item in st.session_state.messages:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    prompt = st.chat_input("例如：比較台積電與 NVIDIA 過去六個月的報酬，並說明差異")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            if not api_key:
                answer = "請先在左側輸入 Groq API Key。"
                st.warning(answer)
            else:
                try:
                    agent = FinanceAgent(api_key, model_name)
                    with st.spinner("Agent 正在判斷任務並調用資料工具…"):
                        answer = agent.answer(
                            prompt,
                            st.session_state.messages[:-1],
                            st.session_state.report_index,
                        )
                    st.markdown(answer)
                    st.session_state.last_trace = agent.last_trace
                except Exception as exc:
                    answer = f"執行失敗：{type(exc).__name__}: {exc}"
                    st.error(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    if st.session_state.last_trace:
        with st.expander("查看 Agent 工具執行紀錄", expanded=False):
            for item in st.session_state.last_trace:
                st.markdown(f"**{item['tool']}**")
                st.json({"arguments": item["arguments"], "result": item["result"]})

with compare_tab:
    st.subheader("雙股票績效比較")
    c1, c2, c3 = st.columns(3)
    with c1:
        ticker_a = st.text_input("股票 A", "2330.TW")
    with c2:
        ticker_b = st.text_input("股票 B", "NVDA")
    with c3:
        compare_period = st.selectbox("比較期間", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=2)
    if st.button("比較績效", type="primary"):
        try:
            a, b = normalize_ticker(ticker_a), normalize_ticker(ticker_b)
            data = yf.download([a, b], period=compare_period, auto_adjust=True, progress=False)
            close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
            close = close.dropna(how="any")
            if close.empty or a not in close.columns or b not in close.columns:
                st.warning("兩檔股票沒有足夠的共同交易日資料。")
            else:
                indexed = close.div(close.iloc[0]).mul(100)
                chart_data = indexed.rename_axis("Date").reset_index().melt(
                    id_vars="Date", var_name="Ticker", value_name="Index (Start=100)"
                )
                st.plotly_chart(px.line(chart_data, x="Date", y="Index (Start=100)", color="Ticker"),
                                use_container_width=True)
                results = ((close.iloc[-1] / close.iloc[0] - 1) * 100).round(2)
                st.dataframe(results.rename("Return (%)").to_frame(), use_container_width=True)
        except Exception as exc:
            st.error(f"比較失敗：{exc}")

with about_tab:
    st.subheader("系統架構")
    st.markdown("""
    `Streamlit UI → FinanceAgent → Groq Native Function Calling → Allowlisted Python Tools`

    - **Market data**：yfinance 取得市場資料，Python 計算報酬率與波動度。
    - **RAG**：pypdf 逐頁抽取、Sentence Transformers 向量化、cosine similarity 檢索。
    - **Traceability**：保留工具名稱、輸入參數與工具結果；PDF 檢索結果附檔名及頁碼。
    - **Secrets**：本機使用環境變數；部署時使用 Streamlit Secrets，不要把 API Key 寫入程式碼。
    """)
    st.warning("本工具僅供研究與教育展示。Yahoo Finance 資料可能延遲或不完整；PDF 擷取可能漏掉表格與掃描文字。AI 輸出仍須核對原始資料，不構成投資建議。")
    if st.button("清除對話與工具紀錄"):
        st.session_state.messages = []
        st.session_state.last_trace = []
        st.rerun()
