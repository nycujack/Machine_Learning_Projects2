"""Deterministic market-data functions. The LLM never calculates financial metrics."""
from __future__ import annotations
import yfinance as yf
import pandas as pd

ALIASES = {"台積電": "2330.TW", "tsmc": "TSM", "輝達": "NVDA", "nvidia": "NVDA",
           "蘋果": "AAPL", "apple": "AAPL", "微軟": "MSFT", "microsoft": "MSFT",
           "聯發科": "2454.TW", "鴻海": "2317.TW"}

def normalize_ticker(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("請輸入公司名稱或股票代碼。")
    raw = value.strip()
    ticker = ALIASES.get(raw.lower(), ALIASES.get(raw, raw.upper()))
    if len(ticker) > 15 or any(c.isspace() for c in ticker):
        raise ValueError("股票代碼格式不正確。")
    return ticker

def get_stock_overview(ticker: str) -> dict:
    symbol = normalize_ticker(ticker)
    info = yf.Ticker(symbol).info or {}
    if not info or not (info.get("longName") or info.get("shortName")):
        raise ValueError(f"找不到 {symbol} 的公司資料。")
    fields = {"company":"longName", "currency":"currency", "sector":"sector",
              "industry":"industry", "country":"country", "market_cap":"marketCap",
              "trailing_pe":"trailingPE", "forward_pe":"forwardPE",
              "profit_margin":"profitMargins", "operating_margin":"operatingMargins",
              "revenue_growth":"revenueGrowth", "debt_to_equity":"debtToEquity",
              "return_on_equity":"returnOnEquity", "dividend_yield":"dividendYield"}
    result = {k: info.get(v) for k, v in fields.items()}
    result["company"] = result["company"] or info.get("shortName") or symbol
    result["ticker"] = symbol
    result["source"] = "Yahoo Finance via yfinance"
    return result

def get_price_history(ticker: str, period: str = "6mo") -> dict:
    if period not in {"1mo","3mo","6mo","1y","2y","5y"}:
        raise ValueError("不支援的觀察期間。")
    symbol = normalize_ticker(ticker)
    frame = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    close = frame["Close"].dropna() if not frame.empty else pd.Series(dtype=float)
    if close.empty:
        raise ValueError(f"無法取得 {symbol} 的歷史價格。")
    daily = close.pct_change().dropna()
    return {"ticker":symbol, "period":period, "start_date":str(close.index[0].date()),
            "end_date":str(close.index[-1].date()), "latest_close":round(float(close.iloc[-1]),4),
            "total_return_pct":round(float((close.iloc[-1]/close.iloc[0]-1)*100),2),
            "annualized_volatility_pct":round(float(daily.std()*252**0.5*100),2) if len(daily)>1 else None,
            "source":"Yahoo Finance adjusted close"}

def compare_stocks(ticker_a: str, ticker_b: str, period: str = "6mo") -> dict:
    if period not in {"1mo","3mo","6mo","1y","2y","5y"}:
        raise ValueError("不支援的觀察期間。")
    a,b = normalize_ticker(ticker_a),normalize_ticker(ticker_b)
    data = yf.download([a,b], period=period, auto_adjust=True, progress=False)
    if data.empty or "Close" not in data:
        raise ValueError("無法取得比較資料。")
    prices = data["Close"].dropna(how="any")
    if a not in prices or b not in prices or prices.empty:
        raise ValueError("兩檔股票沒有足夠的共同交易日資料。")
    returns = (prices.iloc[-1]/prices.iloc[0]-1)*100
    return {"period":period,"results":{a:round(float(returns[a]),2),b:round(float(returns[b]),2)},
            "method":"Adjusted close; common trading dates","source":"Yahoo Finance"}

def get_financial_statements(ticker: str) -> dict:
    """Return compact statement snapshots; provider coverage varies by ticker."""
    symbol = normalize_ticker(ticker)
    stock = yf.Ticker(symbol)
    output = {"ticker": symbol, "source": "Yahoo Finance via yfinance", "statements": {}}
    for label, attr in (("income_statement", "income_stmt"),
                        ("balance_sheet", "balance_sheet"),
                        ("cash_flow", "cashflow")):
        frame = getattr(stock, attr)
        if frame is None or frame.empty:
            output["statements"][label] = {"available": False, "rows": []}
            continue
        frame = frame.iloc[:, :4].copy()
        frame = frame.where(pd.notna(frame), None)
        rows = []
        for metric, values in frame.iterrows():
            row = {"metric": str(metric)}
            for date, value in values.items():
                key = str(date.date()) if hasattr(date, "date") else str(date)
                if pd.isna(value):
                    row[key] = None
                else:
                    row[key] = value.item() if hasattr(value, "item") else value
            rows.append(row)
        output["statements"][label] = {"available": True, "rows": rows[:80]}
    return output

def calculate_growth_rate(current_value: float, previous_value: float) -> dict:
    if float(previous_value) == 0:
        raise ValueError("前期數值不可為 0。")
    return {"growth_rate_pct":round((float(current_value)-float(previous_value))/abs(float(previous_value))*100,2)}
