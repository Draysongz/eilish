#!/usr/bin/env python3
"""
Backtest all video strategies and compare results
"""
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest


def run_strategy_comparison(
    symbol: str = "XAUUSD",
    data_path: str = "data/XAUUSD_M5.csv",
    spread_pips: float = 5.0,
    initial_balance: float = 10000.0,
    start_date: str = None,
    end_date: str = None,
    session_start_hour: int = 10,
    session_end_hour: int = 20
):
    """
    Run all strategies from the video and compare results
    """
    
    # All video strategies
    strategies = [
        # Existing strategies for comparison
        ("ema", "EMA Crossover (Original)"),
        ("breakout", "Breakout Strategy"),
        ("hybrid", "Hybrid Strategy"),
        
        # New video strategies
        ("liquidity_sweep", "Liquidity Sweep"),
        ("sl_hunt", "Stop-Loss Hunt"),
        ("pin_bar", "Pin Bar Reversal"),
        ("ema9_pullback", "9 EMA Pullback"),
        ("supply_demand", "Supply/Demand Zones"),
        ("session_sweep", "Session Liquidity Sweep"),
        ("break_retest", "Break and Retest"),
        ("fvg", "Fair Value Gap"),
    ]
    
    results = []
    
    print("=" * 80)
    print("STRATEGY COMPARISON - ALL VIDEO STRATEGIES")
    print("=" * 80)
    print(f"Symbol: {symbol}")
    print(f"Data: {data_path}")
    print(f"Spread: {spread_pips} pips")
    print(f"Initial Balance: ${initial_balance:,.2f}")
    if start_date:
        print(f"Start Date: {start_date}")
    if end_date:
        print(f"End Date: {end_date}")
    print(f"Session: {session_start_hour:02d}:00 - {session_end_hour:02d}:00")
    print("=" * 80)
    print()
    
    for strategy_name, strategy_desc in strategies:
        print(f"\n{'='*80}")
        print(f"Testing: {strategy_desc} ({strategy_name})")
        print(f"{'='*80}")
        
        try:
            result = run_backtest(
                symbol=symbol,
                data_path=data_path,
                start_date=start_date,
                end_date=end_date,
                spread_pips=spread_pips,
                initial_balance=initial_balance,
                session_start_hour=session_start_hour,
                session_end_hour=session_end_hour,
                strategy=strategy_name,
                use_profit_cap=True
            )
            
            results.append({
                "strategy": strategy_name,
                "description": strategy_desc,
                "total_trades": result.total_trades,
                "winning_trades": result.profitable_trades,
                "losing_trades": result.losing_trades,
                "win_rate": result.win_rate * 100,
                "net_profit": result.net_profit,
                "profit_factor": result.profit_factor,
                "expected_payoff": result.expected_payoff,
                "max_drawdown": result.max_drawdown,
                "max_drawdown_percent": result.max_drawdown_percent,
                "final_balance": result.balance[-1][1] if result.balance else initial_balance,
                "success": True
            })
            
        except Exception as e:
            print(f"\n[ERROR] Strategy {strategy_name} failed: {e}")
            results.append({
                "strategy": strategy_name,
                "description": strategy_desc,
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0,
                "net_profit": 0,
                "profit_factor": 0,
                "expected_payoff": 0,
                "max_drawdown": 0,
                "max_drawdown_percent": 0,
                "final_balance": initial_balance,
                "success": False,
                "error": str(e)
            })
    
    # Print comparison table
    print("\n" + "=" * 120)
    print("RESULTS COMPARISON")
    print("=" * 120)
    
    # Header
    print(f"{'Strategy':<25} {'Trades':<8} {'Win%':<8} {'Net Profit':<12} {'P.Factor':<10} {'Max DD%':<10} {'Final Bal':<12}")
    print("-" * 120)
    
    # Sort by net profit
    sorted_results = sorted(results, key=lambda x: x["net_profit"], reverse=True)
    
    for r in sorted_results:
        if r["success"]:
            print(f"{r['strategy']:<25} {r['total_trades']:<8} {r['win_rate']:<8.1f} "
                  f"${r['net_profit']:<11,.2f} {r['profit_factor']:<10.2f} "
                  f"{r['max_drawdown_percent']:<10.2f} ${r['final_balance']:<11,.2f}")
        else:
            print(f"{r['strategy']:<25} {'ERROR':<8} {'-':<8} {'-':<12} {'-':<10} {'-':<10} {'-':<12}")
    
    print("=" * 120)
    
    # Best performers
    print("\n" + "=" * 80)
    print("TOP PERFORMERS BY CATEGORY")
    print("=" * 80)
    
    if sorted_results:
        # Best net profit
        best_profit = sorted_results[0]
        print(f"\n🏆 Best Net Profit: {best_profit['strategy']} (${best_profit['net_profit']:,.2f})")
        
        # Best win rate (min 5 trades)
        valid_win_rates = [r for r in results if r["success"] and r["total_trades"] >= 5]
        if valid_win_rates:
            best_win_rate = max(valid_win_rates, key=lambda x: x["win_rate"])
            print(f"🏆 Best Win Rate: {best_win_rate['strategy']} ({best_win_rate['win_rate']:.1f}%)")
        
        # Best profit factor (min 5 trades)
        if valid_win_rates:
            valid_pf = [r for r in valid_win_rates if r["profit_factor"] > 0]
            if valid_pf:
                best_pf = max(valid_pf, key=lambda x: x["profit_factor"])
                print(f"🏆 Best Profit Factor: {best_pf['strategy']} ({best_pf['profit_factor']:.2f})")
        
        # Lowest drawdown
        valid_dd = [r for r in results if r["success"] and r["total_trades"] > 0]
        if valid_dd:
            best_dd = min(valid_dd, key=lambda x: x["max_drawdown_percent"])
            print(f"🏆 Lowest Drawdown: {best_dd['strategy']} ({best_dd['max_drawdown_percent']:.2f}%)")
    
    print("=" * 80)
    
    # Save results to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"strategy_comparison_{symbol}_{timestamp}.csv"
    
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    print(f"\n📊 Results saved to: {output_file}")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare all video strategies")
    parser.add_argument("--symbol", default="XAUUSD", help="Symbol to backtest")
    parser.add_argument("--data", required=True, help="Path to CSV data file")
    parser.add_argument("--spread", type=float, default=5.0, help="Spread in pips")
    parser.add_argument("--balance", type=float, default=10000.0, help="Initial balance")
    parser.add_argument("--start", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", help="End date (YYYY-MM-DD)")
    parser.add_argument("--session-start", type=int, default=10, help="Session start hour")
    parser.add_argument("--session-end", type=int, default=20, help="Session end hour")
    
    args = parser.parse_args()
    
    run_strategy_comparison(
        symbol=args.symbol,
        data_path=args.data,
        spread_pips=args.spread,
        initial_balance=args.balance,
        start_date=args.start,
        end_date=args.end,
        session_start_hour=args.session_start,
        session_end_hour=args.session_end
    )


if __name__ == "__main__":
    main()
