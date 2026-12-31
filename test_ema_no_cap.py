#!/usr/bin/env python3
"""
Test EMA Strategy WITHOUT profit cap
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest

result = run_backtest(
    symbol="XAUUSD",
    data_path="data/XAUUSD_2024_M5.csv",
    strategy="ema",
    use_profit_cap=False  # Disable profit cap
)

print("\n" + "="*60)
print("EMA STRATEGY RESULTS (NO PROFIT CAP)")
print("="*60)
print(f"Total Trades: {result.total_trades}")
print(f"Win Rate: {result.win_rate*100:.1f}%")
print(f"Net Profit: ${result.net_profit:.2f}")
print(f"Profit Factor: {result.profit_factor:.2f}")
print(f"Expected Payoff: ${result.expected_payoff:.2f}")
print(f"Max Drawdown: ${result.max_drawdown:.2f}")
print("="*60)
