#!/usr/bin/env python3
"""
Test individual video strategies
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest


def test_single_strategy(strategy_name: str, description: str):
    """Test a single strategy"""
    print(f"\n{'='*60}")
    print(f"Testing: {description}")
    print(f"Strategy: {strategy_name}")
    print(f"{'='*60}")
    
    try:
        result = run_backtest(
            symbol="XAUUSD",
            data_path="data/XAUUSD_M5.csv",
            spread_pips=5.0,
            initial_balance=10000.0,
            start_date="2025-02-01",
            end_date="2025-02-28",
            session_start_hour=0,  # 24/7 trading for testing
            session_end_hour=23,
            strategy=strategy_name,
            use_profit_cap=True
        )
        
        print(f"\n📊 RESULTS:")
        print(f"   Total Trades: {result.total_trades}")
        print(f"   Win Rate: {result.win_rate*100:.1f}%")
        print(f"   Net Profit: ${result.net_profit:,.2f}")
        print(f"   Profit Factor: {result.profit_factor:.2f}")
        print(f"   Max Drawdown: {result.max_drawdown_percent:.2f}%")
        
        return result
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    strategies = [
        ("liquidity_sweep", "Liquidity Sweep Strategy"),
        ("sl_hunt", "Stop-Loss Hunt Strategy"),
        ("pin_bar", "Pin Bar Reversal Strategy"),
        ("ema9_pullback", "9 EMA Pullback Strategy"),
        ("supply_demand", "Supply/Demand Zones Strategy"),
        ("session_sweep", "Session Liquidity Sweep"),
        ("break_retest", "Break and Retest Strategy"),
        ("fvg", "Fair Value Gap Strategy"),
    ]
    
    print("=" * 60)
    print("VIDEO STRATEGIES TEST SUITE")
    print("=" * 60)
    print(f"Testing {len(strategies)} strategies from the video")
    print("=" * 60)
    
    results = []
    for strategy_name, description in strategies:
        result = test_single_strategy(strategy_name, description)
        if result:
            results.append((strategy_name, result))
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Strategy':<25} {'Trades':<8} {'Win%':<8} {'Profit':<12} {'P.Fact':<8}")
    print("-" * 60)
    
    for name, result in sorted(results, key=lambda x: x[1].net_profit, reverse=True):
        print(f"{name:<25} {result.total_trades:<8} {result.win_rate*100:<8.1f} "
              f"${result.net_profit:<11,.2f} {result.profit_factor:<8.2f}")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
