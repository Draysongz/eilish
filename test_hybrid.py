#!/usr/bin/env python3
"""
Test Hybrid Strategy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest

result = run_backtest(
    symbol="XAUUSD",
    data_path="data/XAUUSD_2024_M5.csv",
    strategy="hybrid",
    use_profit_cap=False
)

print("\n" + "="*60)
print("HYBRID STRATEGY RESULTS")
print("="*60)
print(f"Total Trades: {result.total_trades}")
print(f"Win Rate: {result.win_rate*100:.1f}%")
print(f"Net Profit: ${result.net_profit:.2f}")
print(f"Profit Factor: {result.profit_factor:.2f}")
print("="*60)
