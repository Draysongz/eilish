#!/usr/bin/env python3
"""
Example script to run MT5-style backtest

Video Strategies Available:
  - liquidity_sweep    : Price sweeps highs/lows then reverses
  - sl_hunt            : Stop-loss hunting at S/R levels
  - pin_bar            : Pin bar reversal patterns
  - ema9_pullback      : Pullback to 9 EMA in trend
  - supply_demand      : Fresh supply/demand zones
  - session_sweep      : London/NY session sweeps
  - break_retest       : Break and retest of levels
  - fvg                : Fair Value Gap fills
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest


def main():
    """
    Example backtest configuration
    Modify these parameters as needed
    """
    
    # === CONFIGURATION ===
    SYMBOL = "XAUUSD"
    DATA_PATH = "data/XAUUSD_M5.csv"  # Your price data
    SPREAD_PIPS = 5.0  # Spread in pips
    INITIAL_BALANCE = 10000.0
    
    # Optional: Filter by date range
    START_DATE = "2025-01-01"  # Set to None to use all data
    END_DATE = "2025-12-31"    # Set to None to use all data
    
    # Optional: Custom config
    CONFIG_PATH = None  # Set to "config.yaml" to use custom config
    
    # Trading Session (Broker Time)
    # Default: 10:00-20:00 for Headway GMT+3 (8 AM - 6 PM Nigeria GMT+1)
    SESSION_START_HOUR = 10
    SESSION_END_HOUR = 20
    
    # Strategy Selection
    # Options: "ema" | "breakout" | "hybrid" | "liquidity_sweep" | "sl_hunt" |
    #          "pin_bar" | "ema9_pullback" | "supply_demand" | "session_sweep" |
    #          "break_retest" | "fvg"
    STRATEGY = "ema"  # Default EMA crossover
    
    # Risk Management
    USE_PROFIT_CAP = True   # Enable profit/loss caps
    PROFIT_CAP = 5.0        # Close trade when profit reaches $5
    LOSS_CAP = -4.0         # Close trade when loss reaches -$4
    # =====================
    
    print("Starting Backtest...")
    print(f"Symbol: {SYMBOL}")
    print(f"Data: {DATA_PATH}")
    print(f"Spread: {SPREAD_PIPS} pips")
    print(f"Strategy: {STRATEGY}")
    print(f"Profit Cap: ${PROFIT_CAP:.2f}" if USE_PROFIT_CAP else "Profit Cap: Disabled")
    print(f"Loss Cap: ${LOSS_CAP:.2f}" if USE_PROFIT_CAP else "Loss Cap: Disabled")
    print()
    
    try:
        result = run_backtest(
            symbol=SYMBOL,
            data_path=DATA_PATH,
            config_path=CONFIG_PATH,
            start_date=START_DATE,
            end_date=END_DATE,
            spread_pips=SPREAD_PIPS,
            initial_balance=INITIAL_BALANCE,
            session_start_hour=SESSION_START_HOUR,
            session_end_hour=SESSION_END_HOUR,
            strategy=STRATEGY,
            use_profit_cap=USE_PROFIT_CAP,
            profit_cap=PROFIT_CAP,
            loss_cap=LOSS_CAP
        )
        
        # Print final metrics summary FIRST
        print("\n" + "="*60)
        print("📊 FINAL METRICS")
        print("="*60)
        print(f"Total Trades:      {result.total_trades}")
        print(f"Winning Trades:    {result.profitable_trades}")
        print(f"Losing Trades:     {result.losing_trades}")
        print(f"Win Rate:          {result.win_rate*100:.1f}%")
        print(f"Net Profit:        ${result.net_profit:,.2f}")
        print(f"Profit Factor:     {result.profit_factor:.2f}")
        print(f"Expected Payoff:   ${result.expected_payoff:.2f}")
        print(f"Max Drawdown:      ${result.max_drawdown:,.2f} ({result.max_drawdown_percent:.2f}%)")
        print(f"Final Balance:     ${result.balance[-1][1] if result.balance else INITIAL_BALANCE:,.2f}")
        print("="*60)
        
        # Show detailed trade list
        print("\n" + "="*60)
        print("DETAILED TRADE LIST (Last 10)")
        print("="*60)
        
        # Get all exit deals (completed trades)
        exit_deals = [d for d in result.deals if d.entry.value == 1]  # DealEntry.OUT
        
        if exit_deals:
            for i, deal in enumerate(exit_deals[-10:], 1):  # Last 10 trades
                print(f"{i}. {deal.time} | {deal.deal_type} | "
                      f"Vol: {deal.volume} | Profit: ${deal.profit:.2f} | "
                      f"Reason: {deal.comment}")
        else:
            print("No trades executed.")
        
    except FileNotFoundError as e:
        print(f"\n[ERROR] Data file not found: {e}")
        print("\nPlease create sample data first:")
        print("  python -m src.data_builder --symbol XAUUSD --timeframe M5 --bars 5000")
        print("\nOr update DATA_PATH to point to your CSV file.")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
