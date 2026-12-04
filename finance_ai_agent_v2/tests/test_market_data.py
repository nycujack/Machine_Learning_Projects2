import pytest
from src.finance_agent.market_data import normalize_ticker, calculate_growth_rate

def test_aliases():
    assert normalize_ticker("台積電") == "2330.TW"
    assert normalize_ticker("nvidia") == "NVDA"

def test_empty_ticker():
    with pytest.raises(ValueError):
        normalize_ticker(" ")

def test_growth_rate():
    assert calculate_growth_rate(125,100)["growth_rate_pct"] == 25

def test_zero_base():
    with pytest.raises(ValueError):
        calculate_growth_rate(10,0)
