#!/usr/bin/env python3
"""Test alternative strategies"""
import sys
sys.path.insert(0, '.')
from src.backtester import run_backtest

# Test all 3 strategies on January 2025
strategies = ['trend_following', 'scalping', 'mean_reversion']

for strat in strategies:
    print(f"\n{'='*60}")
    print(f"Testing: {strat.upper()}")
    print('='*60)
    
    try:
        result = run_backtest(
            symbol='XAUUSD',
            data_path='data/XAUUSD_M5.csv',
            strategy=strat,
            use_profit_cap=False,
            start_date='2025-01-01',
            end_date='2025-01-31'
        )
        
        print(f"\n📊 {strat.upper()} RESULTS:")
        print(f"  Total Trades:    {result.total_trades}")
        print(f"  Win Rate:        {result.win_rate*100:.1f}%")
        print(f"  Net Profit:      ${result.net_profit:,.2f}")
        print(f"  Profit Factor:   {result.profit_factor:.2f}")
        print(f"  Max Drawdown:    ${result.max_drawdown:,.2f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
