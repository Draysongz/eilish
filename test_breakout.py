#!/usr/bin/env python3
"""
Quick test of Breakout Strategy
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest

# Test with breakout strategy
result = run_backtest(
    symbol="XAUUSD",
    data_path="data/test_XAUUSD.csv",  # Use existing test data
    spread_pips=5.0,
    initial_balance=10000.0,
    session_start_hour=10,
    session_end_hour=20,
    strategy="breakout"  # Use breakout strategy
)

print("\n" + "="*60)
print("BREAKOUT STRATEGY RESULTS")
print("="*60)
print(f"Total Trades: {result.total_trades}")
print(f"Win Rate: {result.win_rate*100:.1f}%")
print(f"Net Profit: ${result.net_profit:.2f}")
print(f"Profit Factor: {result.profit_factor:.2f}")
