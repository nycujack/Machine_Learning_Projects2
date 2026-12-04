"""Streamlit UI for the Financial Research Copilot."""
import os
import tempfile
from pathlib import Path
import streamlit as st
import yfinance as yf
import plotly.express as px
from dotenv import load_dotenv
from src.finance_agent.agent import FinanceAgent
from src.finance_agent.market_data import normalize_ticker
from src.finance_agent.rag import ReportIndex

load_dotenv()
st.set_page_config(page_title="Financial Research Copilot",page_icon="📊",layout="wide")
st.title("📊 Financial Research Copilot")
st.caption("LLM tool calling + market data + PDF retrieval | 研究輔助，不構成投資建議")

with st.sidebar:
    st.subheader("模型設定")
    api_key=st.text_input("Groq API Key",value=os.getenv("GROQ_API_KEY",""),type="password")
    model=st.text_input("Model",value=os.getenv("GROQ_MODEL","openai/gpt-oss-120b"))
    files=st.file_uploader("上傳 PDF 財報",type=["pdf"],accept_multiple_files=True)
    if "report_index" not in st.session_state: st.session_state.report_index=ReportIndex()
    if st.button("建立財報索引",disabled=not files):
        idx=ReportIndex()
        for uploaded in files:
            with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue()); path=tmp.name
            try: st.write(f"{uploaded.name}: {idx.add_pdf(path)} 個文字區塊")
            finally: Path(path).unlink(missing_ok=True)
        st.session_state.report_index=idx
        st.success("索引已建立（僅保留於目前工作階段）。")
    st.caption("掃描型 PDF 請先 OCR。索引在工作階段結束後不會保留。")

if "messages" not in st.session_state: st.session_state.messages=[]
for item in st.session_state.messages:
    with st.chat_message(item["role"]): st.markdown(item["content"])
prompt=st.chat_input("例如：比較台積電與 NVIDIA 過去六個月的股價表現")
if prompt:
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("user"): st.markdown(prompt)
    with st.chat_message("assistant"):
        if not api_key: answer="請先輸入 Groq API Key。"
        else:
            try:
                agent=FinanceAgent(api_key,model)
                with st.spinner("正在分析資料…"):
                    answer=agent.answer(prompt,st.session_state.messages[:-1],st.session_state.report_index)
            except Exception as exc: answer=f"執行失敗：{exc}"
        st.markdown(answer)
    st.session_state.messages.append({"role":"assistant","content":answer})

st.divider()
st.subheader("歷史價格視覺化")
c1,c2,c3=st.columns([2,1,1])
with c1: ticker_input=st.text_input("股票代碼 / 名稱","2330.TW")
with c2: period=st.selectbox("期間",["1mo","3mo","6mo","1y","2y","5y"],index=2)
with c3: run=st.button("繪製走勢",type="primary")
if run:
    try:
        ticker=normalize_ticker(ticker_input)
        frame=yf.Ticker(ticker).history(period=period,auto_adjust=True)
        if frame.empty: st.warning("沒有可用價格資料。")
        else:
            fig=px.line(frame.reset_index(),x="Date",y="Close",title=f"{ticker} Adjusted Close")
            st.plotly_chart(fig,use_container_width=True)
            ret=(frame["Close"].iloc[-1]/frame["Close"].iloc[0]-1)*100
            st.metric("區間報酬率",f"{ret:+.2f}%")
            st.caption("來源：Yahoo Finance via yfinance；可能延遲或缺漏。")
    except Exception as exc: st.error(str(exc))

with st.expander("資料限制與使用說明"):
    st.write("市場資料可能延遲、缺漏或修訂；PDF 表格與掃描文件可能無法正確擷取。重要數字請核對公司正式財報。本工具不會自動下單，也不構成投資建議。")
