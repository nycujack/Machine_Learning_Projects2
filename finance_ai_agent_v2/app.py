"""Gradio interface for Financial Research Copilot."""
from __future__ import annotations

import json
import os

import gradio as gr
import pandas as pd
import plotly.express as px
import yfinance as yf
from dotenv import load_dotenv

from src.finance_agent.agent import FinanceAgent
from src.finance_agent.market_data import normalize_ticker
from src.finance_agent.rag import ReportIndex

load_dotenv()

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto !important;}
.hero {padding: 26px 28px; border: 1px solid var(--border-color-primary);
       border-radius: 18px; background: linear-gradient(120deg, #101d35, #183b59);
       color: #f8fafc; margin-bottom: 14px;}
.hero h1 {font-size: 2rem; margin: 0 0 8px 0;}
.hero p {color: #d7e4f2; margin: 0;}
.section-note {color: var(--body-text-color-subdued); font-size: .92rem;}
"""

PERIODS = ["1mo", "3mo", "6mo", "1y", "2y", "5y"]


def add_user_message(message, history):
    history = list(history or [])
    if message and message.strip():
        history.append({"role": "user", "content": message.strip()})
    return "", history


def run_agent(history, api_key, model_name, report_index):
    history = list(history or [])
    if not history or history[-1].get("role") != "user":
        return history, []
    if not (api_key or "").strip():
        history.append({"role": "assistant", "content": "請先在上方設定區輸入 Groq API Key。"})
        return history, []

    question = history[-1].get("content", "")
    prior_messages = history[:-1]
    try:
        agent = FinanceAgent(api_key.strip(), (model_name or "openai/gpt-oss-120b").strip())
        answer = agent.answer(question, prior_messages, report_index)
        history.append({"role": "assistant", "content": answer})
        return history, agent.last_trace
    except Exception as exc:
        history.append({
            "role": "assistant",
            "content": f"執行失敗：{type(exc).__name__}: {exc}",
        })
        return history, []


def build_report_index(files):
    if not files:
        return None, "請先選擇至少一份 PDF。"
    index = ReportIndex()
    successes, failures = [], []
    for path in files:
        try:
            count = index.add_pdf(path)
            successes.append(f"- {os.path.basename(path)}：{count} 個文字區塊")
        except Exception as exc:
            failures.append(f"- {os.path.basename(path)}：{type(exc).__name__}: {exc}")
    if not successes:
        return None, "沒有成功建立索引。\n" + "\n".join(failures)
    message = f"已建立索引，共 {len(index.chunks)} 個文字區塊。\n" + "\n".join(successes)
    if failures:
        message += "\n\n未成功處理：\n" + "\n".join(failures)
    return index, message


def analyze_stock(ticker, period):
    try:
        symbol = normalize_ticker(ticker)
        hist = yf.Ticker(symbol).history(period=period, auto_adjust=True)
        if hist.empty or "Close" not in hist:
            return f"找不到 {symbol} 的價格資料。", None, pd.DataFrame()
        close = hist["Close"].dropna()
        if close.empty:
            return f"{symbol} 沒有有效收盤價。", None, pd.DataFrame()
        first, last = float(close.iloc[0]), float(close.iloc[-1])
        total_return = (last / first - 1) * 100 if first else float("nan")
        daily = close.pct_change().dropna()
        volatility = daily.std() * (252 ** 0.5) * 100 if len(daily) > 1 else float("nan")
        summary = (
            f"### {symbol}\n"
            f"- 最新調整後收盤價：**{last:,.2f}**\n"
            f"- 觀察期間報酬率：**{total_return:+.2f}%**\n"
            f"- 年化波動度：**{volatility:.2f}%**\n"
            f"- 資料期間：{close.index[0].date()} 至 {close.index[-1].date()}\n"
            f"- 資料來源：Yahoo Finance via yfinance"
        )
        frame = hist.reset_index()
        date_col = "Date" if "Date" in frame.columns else frame.columns[0]
        fig = px.line(frame, x=date_col, y="Close", title=f"{symbol}｜調整後價格")
        fig.update_layout(template="plotly_white", height=390, margin=dict(l=20, r=20, t=55, b=20))
        table = hist.tail(20).reset_index()
        return summary, fig, table
    except Exception as exc:
        return f"資料取得失敗：{type(exc).__name__}: {exc}", None, pd.DataFrame()


def compare_stock_performance(ticker_a, ticker_b, period):
    try:
        a, b = normalize_ticker(ticker_a), normalize_ticker(ticker_b)
        if a == b:
            return "請輸入兩個不同的股票代碼。", None, pd.DataFrame()
        data = yf.download([a, b], period=period, auto_adjust=True, progress=False)
        if data.empty or "Close" not in data:
            return "目前無法取得比較資料。", None, pd.DataFrame()
        close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
        if not isinstance(close, pd.DataFrame) or a not in close.columns or b not in close.columns:
            return "資料來源未回傳兩檔股票的完整價格序列。", None, pd.DataFrame()
        close = close[[a, b]].dropna(how="any")
        if close.empty:
            return "兩檔股票沒有足夠的共同交易日資料。", None, pd.DataFrame()
        indexed = close.div(close.iloc[0]).mul(100)
        chart_data = indexed.rename_axis("Date").reset_index().melt(
            id_vars="Date", var_name="Ticker", value_name="Index (Start=100)"
        )
        fig = px.line(chart_data, x="Date", y="Index (Start=100)", color="Ticker",
                      title=f"{a} vs. {b}｜累積績效比較")
        fig.update_layout(template="plotly_white", height=420, margin=dict(l=20, r=20, t=55, b=20))
        returns = ((close.iloc[-1] / close.iloc[0] - 1) * 100).round(2)
        table = returns.rename("Return (%)").rename_axis("Ticker").reset_index()
        return (
            f"比較期間：{close.index[0].date()} 至 {close.index[-1].date()}。"
            "以共同交易日的調整後收盤價，將起點標準化為 100。",
            fig,
            table,
        )
    except Exception as exc:
        return f"比較失敗：{type(exc).__name__}: {exc}", None, pd.DataFrame()


with gr.Blocks(
    title="Financial Research Copilot",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="cyan", neutral_hue="slate"),
    css=CSS,
) as demo:
    gr.HTML(
        """
        <div class="hero">
          <h1>Financial Research Copilot</h1>
          <p>AI-powered financial research · Market analytics · PDF report intelligence</p>
        </div>
        """
    )
    gr.Markdown(
        "以可追溯資料與工具調用為核心的 AI 財務研究助理。"
        "市場資料可能延遲或修訂；AI 輸出須核對原始資料，僅供研究與教育用途。"
    )

    with gr.Accordion("連線設定", open=True):
        with gr.Row():
            api_key = gr.Textbox(
                label="Groq API Key",
                value=os.getenv("GROQ_API_KEY", ""),
                type="password",
                placeholder="輸入 Groq API Key",
                scale=2,
            )
            model_name = gr.Textbox(
                label="Groq Model",
                value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                scale=2,
            )
        gr.Markdown("API Key 僅用於目前執行階段；請勿將金鑰寫入程式碼或提交至 GitHub。")

    report_index_state = gr.State(value=None)

    with gr.Tabs():
        with gr.Tab("AI Research Assistant"):
            gr.Markdown("### 與財務研究 Agent 對話")
            gr.Markdown(
                "可詢問公司概況、歷史價格、股票比較與財務報表；"
                "若已建立 PDF 索引，也可以針對上傳文件提問。"
            )
            chatbot = gr.Chatbot(type="messages", height=480, show_copy_button=True, label="研究對話")
            with gr.Row():
                message = gr.Textbox(
                    placeholder="例如：比較台積電與 NVIDIA 過去六個月的報酬，並說明差異",
                    label="輸入研究問題",
                    lines=2,
                    scale=8,
                )
                send = gr.Button("送出", variant="primary", scale=1)
                clear = gr.Button("清除", scale=1)
            with gr.Accordion("Agent 工具執行紀錄", open=False):
                trace_output = gr.JSON(label="Tool calls / arguments / results", value=[])

            message.submit(
                add_user_message, [message, chatbot], [message, chatbot], queue=False
            ).then(
                run_agent, [chatbot, api_key, model_name, report_index_state],
                [chatbot, trace_output],
            )
            send.click(
                add_user_message, [message, chatbot], [message, chatbot], queue=False
            ).then(
                run_agent, [chatbot, api_key, model_name, report_index_state],
                [chatbot, trace_output],
            )
            clear.click(lambda: ([], []), outputs=[chatbot, trace_output])

        with gr.Tab("Financial Report RAG"):
            gr.Markdown("### 財報 PDF 知識庫")
            gr.Markdown(
                "上傳可選取文字的 PDF 年報或季報，建立本次工作階段的語意索引。"
                "掃描型 PDF 請先 OCR；索引不會永久保存。"
            )
            pdf_files = gr.File(
                label="上傳財報 PDF（可多選）",
                file_count="multiple",
                file_types=[".pdf"],
                type="filepath",
            )
            build_button = gr.Button("建立 / 重建 PDF 索引", variant="primary")
            index_status = gr.Markdown()
            build_button.click(
                build_report_index, inputs=[pdf_files],
                outputs=[report_index_state, index_status],
            )

        with gr.Tab("Market Analytics"):
            gr.Markdown("### 個股市場資料")
            with gr.Row():
                market_ticker = gr.Textbox(label="股票代碼 / 公司名稱", value="2330.TW")
                market_period = gr.Dropdown(PERIODS, value="6mo", label="觀察期間")
            market_button = gr.Button("取得市場資料", variant="primary")
            market_summary = gr.Markdown()
            market_chart = gr.Plot(label="調整後價格走勢")
            market_table = gr.Dataframe(label="最近 20 筆價格資料", interactive=False)
            market_button.click(
                analyze_stock, [market_ticker, market_period],
                [market_summary, market_chart, market_table],
            )

        with gr.Tab("Stock Comparison"):
            gr.Markdown("### 雙股票績效比較")
            with gr.Row():
                ticker_a = gr.Textbox(label="股票 A", value="2330.TW")
                ticker_b = gr.Textbox(label="股票 B", value="NVDA")
                compare_period = gr.Dropdown(PERIODS, value="6mo", label="比較期間")
            compare_button = gr.Button("比較績效", variant="primary")
            compare_summary = gr.Markdown()
            compare_chart = gr.Plot(label="標準化績效走勢")
            compare_table = gr.Dataframe(label="區間報酬率", interactive=False)
            compare_button.click(
                compare_stock_performance,
                [ticker_a, ticker_b, compare_period],
                [compare_summary, compare_chart, compare_table],
            )

        with gr.Tab("System & Limitations"):
            gr.Markdown(
                """
                ### 系統架構

                `Gradio UI → FinanceAgent → Groq Native Function Calling → Allowlisted Python Tools`

                - **Market data**：yfinance 取得市場資料，由 Python 計算報酬率與波動度。
                - **RAG**：pypdf 擷取 PDF 文字、Sentence Transformers 產生 embeddings、cosine similarity 檢索。
                - **Traceability**：顯示工具名稱、輸入參數及工具結果；PDF 檢索保留檔名與頁碼。
                - **Secrets**：使用環境變數或介面輸入 API Key，不要將金鑰提交至 GitHub。

                ### 已知限制

                - Yahoo Finance 資料可能延遲、不完整或修訂；不同股票的財報欄位涵蓋率不同。
                - PDF 表格、圖片與掃描文字可能無法完整擷取。
                - PDF 索引只保存在目前執行程序的記憶體中，重新啟動後需要重建。
                - 首次建立 RAG 索引時需要下載 embedding model，可能耗時較久。
                - 本工具僅供研究與教育展示，不構成投資建議。
                """
            )

    gr.Markdown(
        '<div class="section-note">Built with Gradio · Groq · yfinance · Sentence Transformers · Plotly</div>'
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        show_error=True,
    )
