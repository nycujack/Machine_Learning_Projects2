"""Groq native function-calling agent with an explicit tool allowlist."""
import json
from groq import Groq
from .market_data import get_stock_overview, get_price_history, compare_stocks, calculate_growth_rate

TOOLS = [
 {"type":"function","function":{"name":"get_stock_overview","description":"取得公司基本資料與財務比率","parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}},
 {"type":"function","function":{"name":"get_price_history","description":"取得歷史價格、區間報酬與波動度","parameters":{"type":"object","properties":{"ticker":{"type":"string"},"period":{"type":"string","enum":["1mo","3mo","6mo","1y","2y","5y"]}},"required":["ticker"]}}},
 {"type":"function","function":{"name":"compare_stocks","description":"比較兩檔股票共同交易日期的調整後報酬","parameters":{"type":"object","properties":{"ticker_a":{"type":"string"},"ticker_b":{"type":"string"},"period":{"type":"string","enum":["1mo","3mo","6mo","1y","2y","5y"]}},"required":["ticker_a","ticker_b"]}}},
 {"type":"function","function":{"name":"calculate_growth_rate","description":"計算兩期數值成長率","parameters":{"type":"object","properties":{"current_value":{"type":"number"},"previous_value":{"type":"number"}},"required":["current_value","previous_value"]}}}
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
            "需要解讀已上傳財報時，使用下方提供的檢索結果；引用時標明檔名及頁碼。"
            "區分事實與推論，指出資料期間、來源與限制，不提供保證報酬或個人化買賣指令。"
        )}]
        for item in (history or [])[-8:]:
            if item.get("role") in ("user","assistant") and item.get("content"):
                messages.append({"role":item["role"],"content":item["content"]})
        if report_index is not None:
            messages.append({"role":"system","content":"可用財報檢索工具：當問題涉及使用者上傳財報時，請以以下檢索結果為依據。"})
        messages.append({"role":"user","content":question})
        for _ in range(6):
            response=self.client.chat.completions.create(model=self.model,messages=messages,
                tools=TOOLS,tool_choice="auto",temperature=0.1)
            msg=response.choices[0].message
            if not msg.tool_calls:
                return msg.content or "目前無法產生回答。"
            messages.append(msg.model_dump(exclude_none=True))
            for call in msg.tool_calls:
                try:
                    args=json.loads(call.function.arguments or "{}")
                    result=self.dispatch[call.function.name](**args)
                except Exception as exc:
                    result={"error":str(exc)}
                messages.append({"role":"tool","tool_call_id":call.id,
                                 "content":json.dumps(result,ensure_ascii=False,default=str)})
        return "已達工具呼叫上限，請縮小問題範圍。"
