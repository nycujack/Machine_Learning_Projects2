"""Groq native function-calling agent with an explicit tool allowlist."""
import json
from groq import Groq
from .market_data import get_stock_overview, get_price_history, compare_stocks, calculate_growth_rate

def _report_search(query, index):
    if index is None:
        return {"error":"尚未上傳財報 PDF。"}
    return {"query":query,"sources":index.search(query,top_k=5)}

BASE_TOOLS = [
 {"type":"function","function":{"name":"get_stock_overview","description":"取得公司基本資料與財務比率","parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}},
 {"type":"function","function":{"name":"get_price_history","description":"取得歷史價格、區間報酬與波動度","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"period":{"type":"string","enum":["1mo","3mo","6mo","1y","2y","5y"]}},"required":["ticker"]}}},
 {"type":"function","function":{"name":"compare_stocks","description":"比較兩檔股票共同交易日期的調整後報酬","parameters":{"type":"object","properties":{"ticker_a":{"type":"string"},"ticker_b":{"type":"string"},"period":{"type":"string","enum":["1mo","3mo","6mo","1y","2y","5y"]}},"required":["ticker_a","ticker_b"]}}},
 {"type":"function","function":{"name":"calculate_growth_rate","description":"計算兩期數值成長率","parameters":{"type":"object","properties":{"current_value":{"type":"number"},"previous_value":{"type":"number"}},"required":["current_value","previous_value"]}}},
 {"type":"function","function":{"name":"search_financial_report","description":"搜尋已上傳財報，回傳段落、檔名、頁碼及相似度","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}
]

class FinanceAgent:
    def __init__(self, api_key, model="openai/gpt-oss-120b"):
        if not api_key: raise ValueError("請設定 GROQ_API_KEY。")
        self.client=Groq(api_key=api_key)
        self.model=model
        self.dispatch={"get_stock_overview":get_stock_overview,"get_price_history":get_price_history,
                       "compare_stocks":compare_stocks,"calculate_growth_rate":calculate_growth_rate}

    def answer(self, question, history=None, report_index=None):
        messages=[{"role":"system","content":(
            "你是嚴謹的財務研究助理，使用繁體中文。市場數字必須呼叫工具取得，不可自行編造。"
            "涉及已上傳財報時必須呼叫 search_financial_report，並引用 [檔名，第 N 頁]。"
            "區分事實與推論，指出資料期間、來源與限制，不提供保證報酬或個人化買賣指令。"
        )}]
        for item in (history or [])[-8:]:
            if item.get("role") in ("user","assistant") and item.get("content"):
                messages.append({"role":item["role"],"content":item["content"]})
        messages.append({"role":"user","content":question})
        for _ in range(6):
            response=self.client.chat.completions.create(model=self.model,messages=messages,
                tools=BASE_TOOLS,tool_choice="auto",temperature=0.1)
            msg=response.choices[0].message
            if not msg.tool_calls:
                return msg.content or "目前無法產生回答。"
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                try:
                    args=json.loads(call.function.arguments or "{}")
                    if call.function.name=="search_financial_report":
                        result=_report_search(args["query"],report_index)
                    elif call.function.name in self.dispatch:
                        result=self.dispatch[call.function.name](**args)
                    else:
                        result={"error":"不允許執行的工具。"}
                except Exception as exc:
                    result={"error":str(exc)}
                messages.append({"role":"tool","tool_call_id":call.id,
                                 "content":json.dumps(result,ensure_ascii=False,default=str)})
        return "已達工具呼叫上限，請縮小問題範圍。"
