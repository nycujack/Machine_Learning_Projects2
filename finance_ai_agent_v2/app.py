"""Gradio interface for Financial Research Copilot."""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.express as px
import yfinance as yf
from dotenv import load_dotenv

from src.finance_agent.agent import FinanceAgent
from src.finance_agent.market_data import normalize_ticker
from src.finance_agent.rag import ReportIndex

load_dotenv()
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
DEFAULT_API_KEY = os.getenv("GROQ_API_KEY", "")

CSS = """
.gradio-container {max-width: 1240px !important; margin: 0 auto !important;}
#hero {padding: 22px 26px; border: 1px solid var(--border-color-primary); border-radius: 18px;
       background: linear-gradient(120deg, var(--background-fill-secondary), var(--background-fill-primary));}
#hero h1 {margin-bottom: 6px;}
.muted {color: var(--body-text-color-subdued);}
"""

def _history_for_agent(history):
    clean = []
    for item in history or []:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                clean.append({"role": item["role"], "content": content})
    return clean[-12:]


def chat_reply(message, history, api_key, model_name, report_index):
    history = list(history or [])
    if not message or not message.strip():
        return history, [], "請先輸入問題。", ""
    if not api_key or not api_key.strip():
        answer = "請先在左側設定區輸入 Groq API Key，再開始提問。"
        history.extend([{"role": "user", "content": message},
                        {"role": "assistant", "content": answer}])
        return history, [], "尚未設定 API Key。", ""
    try:
        agent = FinanceAgent(api_key.strip(), (model_name or DEFAULT_MODEL).strip())
        answer = agent.answer(message.strip(), history=_history_for_agent(history),
                              report_index=report_index)
        history.extend([{"role": "user", "content": message},
                        {"role": "assistant", "content": answer}])
        return history, agent.last_trace, f"完成｜本次工具呼叫 {len(agent.last_trace)} 次", ""
    except Exception as exc:
        answer = f"執行失敗：{type(exc).__name__}: {exc}"
        history.extend([{"role": "user", "content": message},
                        {"role": "assistant", "content": answer}])
        return history, [], "執行失敗，請檢查 API Key、模型名稱與服務狀態。", ""


def build_report_index(files):
    if not files:
        return None, "請先選擇至少一份 PDF。"
    index = ReportIndex()
    completed, errors = [], []
    for file_obj in files:
        path = getattr(file_obj, "name", file_obj)
        try:
            count = index.add_pdf(str(path))
            completed.append(f"- **{Path(path).name}**：{count} 個文字區塊")
        except Exception as exc:
            errors.append(f"- **{Path(path).name}**：{type(exc).__name__}: {exc}")
    if not completed:
        return None, "PDF 索引建立失敗：\n" + "\n".join(errors)
    message = "### PDF 知識庫已建立\n" + "\n".join(completed)
    if errors:
        message += "\n\n### 未成功處理\n" + "\n".join(errors)
    message += f"\n\n共建立 **{len(index.chunks)}** 個文字區塊。索引保存在目前執行階段記憶體中。"
    return index, message


def market_overview(ticker_input, period):
    try:
        symbol = normalize_ticker(ticker_input)
        frame = yf.Ticker(symbol).history(period=period, auto_adjust=True)
        if frame.empty or "Close" not in frame:
            return "目前沒有可用的價格資料，請確認股票代碼。", None, None
        close = frame["Close"].dropna()
        if close.empty:
            return "目前沒有可用的收盤價資料。", None, None
        first, last = float(close.iloc[0]), float(close.iloc[-1])
        total_return = (last / first - 1) * 100
        daily = close.pct_change().dropna()
        volatility = daily.std() * (252 ** 0.5) * 100 if len(daily) > 1 else None
        vol_text = f"{volatility:.2f}%" if volatility is not None and pd.notna(volatility) else "N/A"
        summary = (
            f"### {symbol} 市場概覽\n"
            f"| 指標 | 數值 |\n|---|---:|\n"
            f"| 最新調整後收盤價 | {last:,.2f} |\n"
            f"| 區間報酬率 | {total_return:+.2f}% |\n"
            f"| 年化波動度 | {vol_text} |\n"
            f"| 資料期間 | {close.index[0].date()} 至 {close.index[-1].date()} |\n\n"
            "資料來源：Yahoo Finance via yfinance。資料可能延遲、缺漏或修訂。"
        )
        chart = px.line(x=close.index, y=close.values,
                        labels={"x": "Date", "y": "Adjusted Close"},
                        title=f"{symbol}｜調整後價格")
        chart.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20))
        return summary, chart, frame.tail(20).reset_index()
    except Exception as exc:
        return f"資料取得失敗：{type(exc).__name__}: {exc}", None, None


def compare_performance(ticker_a, ticker_b, period):
    try:
        a, b = normalize_ticker(ticker_a), normalize_ticker(ticker_b)
        if a == b:
            return "請輸入兩個不同的股票代碼。", None
        data = yf.download([a, b], period=period, auto_adjust=True, progress=False)
        if data.empty or "Close" not in data:
            return "無法取得比較資料，請確認股票代碼。", None
        close = data["Close"]
        if isinstance(close, pd.Series):
            close = close.to_frame(name=a)
        close = close.dropna(how="any")
        if close.empty or a not in close.columns or b not in close.columns:
            return "兩檔股票沒有足夠的共同交易日資料。", None
        indexed = close.div(close.iloc[0]).mul(100)
        chart_data = indexed.rename_axis("Date").reset_index().melt(
            id_vars="Date", var_name="Ticker", value_name="Normalized Price (Start=100)")
        chart = px.line(chart_data, x="Date", y="Normalized Price (Start=100)",
                        color="Ticker", title=f"{a} vs. {b}｜績效比較（起點 = 100）")
        chart.update_layout(hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20))
        returns = ((close.iloc[-1] / close.iloc[0] - 1) * 100).round(2)
        rows = "\n".join(f"| {ticker} | {value:+.2f}% |" for ticker, value in returns.items())
        summary = (f"### 比較結果（{period}）\n| 股票 | 區間報酬率 |\n|---|---:|\n{rows}\n\n"
                   "計算方式：共同交易日的調整後收盤價；兩檔股票皆以期間首日設為 100。"
                   "\n\n資料來源：Yahoo Finance via yfinance。")
        return summary, chart
    except Exception as exc:
        return f"比較失敗：{type(exc).__name__}: {exc}", None


with gr.Blocks(title="Financial Research Copilot", theme=gr.themes.Soft(), css=CSS) as demo:
    report_state = gr.State(None)
    gr.Markdown(
        "<div id='hero'><h1>📈 Financial Research Copilot</h1>"
        "<p>AI-powered financial analysis and research assistant</p>"
        "<p class='muted'>結合市場資料、Groq Function Calling 與 PDF 財報檢索的研究助理。</p></div>"
    )
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("### ⚙️ 工作區設定")
            api_key = gr.Textbox(label="Groq API Key", value=DEFAULT_API_KEY, type="password",
                                 placeholder="輸入 Groq API Key",
                                 info="僅在目前執行階段使用，請勿提交至 GitHub。")
            model_name = gr.Textbox(label="Groq Model", value=DEFAULT_MODEL)
            gr.Markdown("---")
            gr.Markdown("### 📄 財報知識庫（RAG）")
            pdf_files = gr.File(label="上傳文字型 PDF 財報", file_count="multiple",
                                file_types=[".pdf"], type="filepath")
            index_button = gr.Button("建立 / 重建 PDF 索引", variant="secondary")
            index_status = gr.Markdown("尚未建立索引。")
            index_button.click(build_report_index, inputs=[pdf_files],
                               outputs=[report_state, index_status])
            gr.Markdown("<p class='muted'>支援可抽取文字的 PDF。掃描型文件需先 OCR。"
                        "索引暫存在目前執行階段，重啟後需重新上傳。</p>")
        with gr.Column(scale=3, min_width=500):
            with gr.Tabs():
                with gr.Tab("💬 AI Research Chat"):
                    gr.Markdown("### 與財務研究 Agent 對話")
                    gr.Markdown("可詢問公司概況、歷史價格、股票比較，或針對已索引 PDF 財報提問。")
                    chatbot = gr.Chatbot(label="Research Conversation", type="messages",
                                         height=480, show_copy_button=True,
                                         placeholder="輸入問題，開始你的財務研究…")
                    with gr.Row():
                        message = gr.Textbox(label="問題",
                                             placeholder="例如：比較台積電與 NVIDIA 過去六個月的報酬",
                                             lines=2, scale=8)
                        send = gr.Button("送出", variant="primary", scale=1)
                    clear = gr.Button("清除對話", size="sm", variant="secondary")
                    chat_status = gr.Markdown()
                    with gr.Accordion("🔍 Agent Tool Execution Trace", open=False):
                        trace_output = gr.JSON(label="本次工具呼叫紀錄")
                    chat_inputs = [message, chatbot, api_key, model_name, report_state]
                    chat_outputs = [chatbot, trace_output, chat_status, message]
                    send.click(chat_reply, inputs=chat_inputs, outputs=chat_outputs)
                    message.submit(chat_reply, inputs=chat_inputs, outputs=chat_outputs)
                    clear.click(lambda: ([], [], "對話已清除。", ""), outputs=chat_outputs)

                with gr.Tab("📊 Market Overview"):
                    gr.Markdown("### 個股市場資料")
                    with gr.Row():
                        overview_ticker = gr.Textbox(label="股票代碼 / 公司名稱", value="2330.TW")
                        overview_period = gr.Dropdown(["1mo", "3mo", "6mo", "1y", "2y", "5y"],
                                                      value="6mo", label="觀察期間")
                    overview_button = gr.Button("取得市場資料", variant="primary")
                    overview_summary = gr.Markdown()
                    overview_plot = gr.Plot(label="Adjusted Price History")
                    with gr.Accordion("檢視最近 20 筆原始資料", open=False):
                        overview_table = gr.Dataframe(interactive=False)
                    overview_button.click(market_overview, inputs=[overview_ticker, overview_period],
                                          outputs=[overview_summary, overview_plot, overview_table])

                with gr.Tab("⚖️ Stock Comparison"):
                    gr.Markdown("### 雙股票績效比較")
                    with gr.Row():
                        ticker_a = gr.Textbox(label="股票 A", value="2330.TW")
                        ticker_b = gr.Textbox(label="股票 B", value="NVDA")
                        compare_period = gr.Dropdown(["1mo", "3mo", "6mo", "1y", "2y", "5y"],
                                                     value="6mo", label="比較期間")
                    compare_button = gr.Button("比較績效", variant="primary")
                    compare_summary = gr.Markdown()
                    compare_plot = gr.Plot(label="Normalized Performance")
                    compare_button.click(compare_performance,
                                         inputs=[ticker_a, ticker_b, compare_period],
                                         outputs=[compare_summary, compare_plot])

                with gr.Tab("🧩 Architecture & Notes"):
                    gr.Markdown(
                        """
                        ### 系統架構

                        Gradio UI → FinanceAgent → Groq Native Function Calling → Allowlisted Python Tools

                        | 模組 | 技術與職責 |
                        |---|---|
                        | User Interface | Gradio Blocks、Chatbot、Plotly |
                        | Agent Orchestration | Groq native function calling、工具白名單 |
                        | Market Data | yfinance、pandas、確定性指標計算 |
                        | Document RAG | pypdf、Sentence Transformers、cosine similarity |
                        | Observability | Tool execution trace、PDF 檔名與頁碼 |

                        ### 可靠性與限制
                        - 市場數據來自 Yahoo Finance，可能延遲、缺漏或修訂。
                        - PDF RAG 支援可抽取文字的文件；掃描檔需先 OCR。
                        - 上傳文件與向量索引暫存在記憶體，服務重啟後不會保留。
                        - AI 回答應回到原始資料核對；本工具僅供研究與教育展示，不構成投資建議。
                        """
                    )
    gr.Markdown("<center>Financial Research Copilot · Built with Gradio, Groq, yfinance & RAG</center>")


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").strip().lower() == "true"
    demo.queue(default_concurrency_limit=2).launch(
        server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), share=share
    )
