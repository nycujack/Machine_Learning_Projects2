"""Groq native function-calling agent with bounded context and traceable tools."""
from __future__ import annotations

import json

from groq import Groq
from .market_data import (
    get_stock_overview,
    get_price_history,
    compare_stocks,
    calculate_growth_rate,
    get_financial_statements,
)

# Keep tool schemas concise: tool definitions are included in every model request.
BASE_TOOLS = [
    {"type": "function", "function": {"name": "get_stock_overview",
     "description": "Get a compact company profile and valuation/financial ratios.",
     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "get_price_history",
     "description": "Get adjusted-price period return and annualized volatility.",
     "parameters": {"type": "object", "properties": {
         "ticker": {"type": "string"},
         "period": {"type": "string", "enum": ["1mo", "3mo", "6mo", "1y", "2y", "5y"]}},
         "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "compare_stocks",
     "description": "Compare adjusted returns for two tickers on common trading dates.",
     "parameters": {"type": "object", "properties": {
         "ticker_a": {"type": "string"}, "ticker_b": {"type": "string"},
         "period": {"type": "string", "enum": ["1mo", "3mo", "6mo", "1y", "2y", "5y"]}},
         "required": ["ticker_a", "ticker_b"]}}},
    {"type": "function", "function": {"name": "calculate_growth_rate",
     "description": "Calculate percentage growth between two numeric values.",
     "parameters": {"type": "object", "properties": {
         "current_value": {"type": "number"}, "previous_value": {"type": "number"}},
         "required": ["current_value", "previous_value"]}}},
    {"type": "function", "function": {"name": "get_financial_statements",
     "description": "Get compact income statement, balance sheet and cash flow snapshots.",
     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "search_financial_report",
     "description": "Search uploaded PDF reports; use for questions about their contents.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                    "required": ["query"]}}},
]

SYSTEM_PROMPT = (
    "你是嚴謹的繁體中文財務研究助理。市場數字必須由工具取得，不可編造。"
    "問題涉及使用者上傳的 PDF 時必須搜尋 PDF，並引用 [檔名，第 N 頁]。"
    "區分事實與推論，標示資料期間、來源及限制；不提供保證報酬或個人化買賣指令。"
)

MAX_HISTORY_MESSAGES = 4
MAX_HISTORY_CHARS = 900
MAX_QUESTION_CHARS = 3000
MAX_TOOL_RESULT_CHARS = 4200
MAX_COMPLETION_TOKENS = 1100


def _report_search(query, index):
    if index is None:
        return {"error": "尚未建立 PDF 財報索引。"}
    # Three concise passages are usually enough to support an answer and avoid
    # sending an entire report into the model context.
    hits = index.search(query, top_k=3)
    return {
        "query": query[:300],
        "sources": [
            {
                "text": str(hit.get("text", ""))[:1000],
                "source": hit.get("source"),
                "page": hit.get("page"),
                "similarity": hit.get("similarity"),
            }
            for hit in hits
        ],
    }


def _compact_result(result):
    """Bound tool payloads before adding them to the model conversation."""
    if isinstance(result, dict) and isinstance(result.get("statements"), dict):
        compact = {"ticker": result.get("ticker"), "source": result.get("source"),
                   "statements": {}}
        for name, statement in result["statements"].items():
            rows = statement.get("rows", []) if isinstance(statement, dict) else []
            compact["statements"][name] = {
                "available": statement.get("available", False),
                "rows": rows[:22],
            }
        result = compact
    serialized = json.dumps(result, ensure_ascii=False, default=str)
    if len(serialized) > MAX_TOOL_RESULT_CHARS:
        serialized = serialized[:MAX_TOOL_RESULT_CHARS] + '…[工具結果已截斷以符合模型上下文限制]'
    return serialized


class FinanceAgent:
    def __init__(self, api_key, model="openai/gpt-oss-120b"):
        if not api_key:
            raise ValueError("請設定 GROQ_API_KEY。")
        self.client = Groq(api_key=api_key)
        self.model = model
        self.last_trace = []
        self.dispatch = {
            "get_stock_overview": get_stock_overview,
            "get_price_history": get_price_history,
            "compare_stocks": compare_stocks,
            "calculate_growth_rate": calculate_growth_rate,
            "get_financial_statements": get_financial_statements,
        }

    def answer(self, question, history=None, report_index=None):
        self.last_trace = []
        question = str(question or "").strip()[:MAX_QUESTION_CHARS]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Do not replay an unlimited chat transcript. Keep only the latest two
        # exchanges and cap each message to bound input tokens per request.
        recent = []
        for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
            role, content = item.get("role"), item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                recent.append({"role": role, "content": content.strip()[-MAX_HISTORY_CHARS:]})
        messages.extend(recent)
        messages.append({"role": "user", "content": question})

        for _ in range(4):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=BASE_TOOLS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=MAX_COMPLETION_TOKENS,
            )
            msg = response.choices[0].message
            if not msg.tool_calls:
                return msg.content or "目前無法產生回答。"
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                args = {}
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if call.function.name == "search_financial_report":
                        result = _report_search(args.get("query", ""), report_index)
                    elif call.function.name in self.dispatch:
                        result = self.dispatch[call.function.name](**args)
                    else:
                        result = {"error": "不允許執行的工具。"}
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                self.last_trace.append({
                    "tool": call.function.name,
                    "arguments": args,
                    "result": result,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": _compact_result(result),
                })
        return "已達工具呼叫上限，請縮小問題範圍或分開詢問。"
