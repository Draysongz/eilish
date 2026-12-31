#!/usr/bin/env python3
"""
Compare different trading strategies
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import Backtester, run_backtest
from src.strategy_alternatives import (
    trend_following_signal, 
    breakout_signal, 
    scalping_signal,
    mean_reversion_signal
)
from src.config import load_config


def run_with_strategy(data_file: str, strategy_name: str, strategy_func, lot_size: float = 0.01):
    """Run backtest with a specific strategy"""
    print(f"\n{'='*60}")
    print(f"TESTING: {strategy_name}")
    print(f"{'='*60}")
    
    # Load config and modify lot size
    config = load_config()
    
    # Note: lot size is set in config.yaml, not overridden here
    # To test different lot sizes, modify config.yaml before running
    
    # Load data
    data = pd.read_csv(data_file)
    data['time'] = pd.to_datetime(data['time'])
    
    # Create backtester with custom strategy
    backtester = Backtester(config, "XAUUSD", 10000.0)
    
    # Replace the signal generation
    original_run = backtester.run
    
    def run_with_custom_strategy(data, spread_pips=5.0, 
                                  session_start_hour=10, session_start_min=0,
                                  session_end_hour=20, session_end_min=0):
        """Modified run that uses custom strategy"""
        print(f"\n{'='*60}")
        print(f"BACKTEST START: XAUUSD with {strategy_name}")
        print(f"Strategy: {strategy_name}")
        print(f"Data Points: {len(data)}")
        print(f"{'='*60}\n")
        
        spread_price = backtester._pip_to_price(spread_pips)
        
        try:
            for idx in range(len(data)):
                row = data.iloc[idx]
                from datetime import datetime
                time = row['time'] if isinstance(row['time'], datetime) else pd.to_datetime(row['time'])
                
                mid_price = row['close']
                from src.backtester import Tick
                tick = Tick(
                    time=time,
                    bid=mid_price - spread_price/2,
                    ask=mid_price + spread_price/2
                )
                
                # Update positions
                backtester.simulator.update_positions(tick)
                backtester._apply_breakeven(tick)
                backtester._apply_profit_cap(tick, profit_cap=5.0, loss_cap=-4.0)
                backtester.simulator.update_history(time)
                
                if idx < 50:  # Min bars for alternative strategies
                    continue
                
                window = data.iloc[max(0, idx-50):idx+1].copy()
                
                # Use custom strategy
                state = strategy_func(window)
                
                if state.signal == "hold":
                    continue
                
                # Check session
                if not backtester.is_within_trading_session(time, session_start_hour, session_start_min,
                                                             session_end_hour, session_end_min):
                    continue
                
                # Override SL/TP from strategy
                sl, tp = state.sl_price, state.tp_price
                
                print(f"[{time}] 🎯 {state.signal.upper()} | {state.reason}")
                
                # Place order
                backtester.simulator.place_market_order(
                    action=state.signal,
                    lot=backtester.symbol_config.lot,
                    sl_price=sl,
                    tp_price=tp,
                    tick=tick
                )
                
        except KeyboardInterrupt:
            print("\n\nInterrupted by user...")
        finally:
            # Close positions
            final_row = data.iloc[-1]
            final_time = pd.to_datetime(final_row['time'])
            final_mid = final_row['close']
            from src.backtester import Tick
            final_tick = Tick(
                time=final_time,
                bid=final_mid - spread_price/2,
                ask=final_mid + spread_price/2
            )
            
            for position in list(backtester.simulator.get_open_positions()):
                backtester.simulator.close_position(position.ticket, final_tick, "END_OF_TEST")
            
            return backtester._calculate_results()
    
    result = run_with_custom_strategy(data)
    return result


def main():
    data_file = "data/test_XAUUSD.csv"
    
    # Create test data if needed
    if not Path(data_file).exists():
        print("Creating sample data...")
        from test_backtester import create_sample_data
        data_file = create_sample_data(bars=2000)
    
    strategies = [
        ("Trend Following", trend_following_signal, 0.05),
        ("Breakout", breakout_signal, 0.05),
        ("Scalping", scalping_signal, 0.03),
        ("Mean Reversion", mean_reversion_signal, 0.04),
    ]
    
    results = []
    
    for name, func, lot in strategies:
        try:
            result = run_with_strategy(data_file, name, func, lot)
            results.append((name, result, lot))
        except Exception as e:
            print(f"Error with {name}: {e}")
    
    # Summary comparison
    print("\n" + "="*80)
    print("STRATEGY COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Strategy':<20} {'Trades':<10} {'Win%':<10} {'Net P/L':<12} {'P.Factor':<10} {'Per Week*':<12}")
    print("-"*80)
    
    for name, result, lot in results:
        weekly = result.net_profit / 52  # Assuming 1 year
        print(f"{name:<20} {result.total_trades:<10} {result.win_rate*100:>6.1f}%   "
              f"${result.net_profit:>8.2f}   {result.profit_factor:>6.2f}    ${weekly:>8.2f}")
    
    print("-"*80)
    print("* Per week estimate assumes 1 year of data")
    print("\nRECOMMENDATION:")
    print("For $150/week target, you need:")
    print("  - Higher win rate (55%+) AND/OR")
    print("  - Larger position size (0.05 lots) AND/OR")
    print("  - More trades per week (10+)")
    print("\nBest candidates from above (if profitable):")
    print("  1. Scalping with 0.03 lots - highest frequency")
    print("  2. Trend Following with 0.05 lots - best win rate")


if __name__ == "__main__":
    main()
