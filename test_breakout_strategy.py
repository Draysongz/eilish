#!/usr/bin/env python3
"""
Test Breakout Strategy with yearly data
This is the best performing strategy from our tests
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import Backtester, run_backtest
from src.strategy_alternatives import breakout_signal
from src.config import load_config


def create_yearly_data(filename="data/XAUUSD_2024_M5.csv", bars=75000):
    """
    Create ~1 year of M5 data (75,000 bars = ~260 trading days)
    Uses realistic gold price patterns
    """
    print(f"Creating yearly test data: {filename}")
    print(f"Target: {bars} bars (~1 year of M5 data)")
    
    np.random.seed(42)
    
    # Gold price base and parameters
    base_price = 2050.0
    volatility = 2.5  # Gold volatility
    trend_strength = 0.3
    
    # Generate timestamps (M5 = 5 minutes)
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    timestamps = []
    
    # Trading hours only (skip weekends roughly)
    current = start_time
    bar_count = 0
    while bar_count < bars:
        # Skip weekends (rough approximation)
        if current.weekday() < 5:  # Monday=0 to Friday=4
            timestamps.append(current)
            bar_count += 1
        current += timedelta(minutes=5)
    
    # Generate price data with realistic patterns
    data = []
    price = base_price
    
    for i in range(len(timestamps)):
        # Add trend component (cycles)
        trend = trend_strength * np.sin(i / 500)  # Longer cycles
        
        # Add volatility
        noise = np.random.normal(0, volatility)
        
        # Occasional breakout moves
        breakout_prob = 0.02  # 2% chance of breakout bar
        if np.random.random() < breakout_prob:
            breakout = np.random.choice([-1, 1]) * np.random.uniform(5, 15)
        else:
            breakout = 0
        
        # Calculate OHLC
        open_price = price
        close_price = price + trend + noise + breakout
        
        # High and low
        high_price = max(open_price, close_price) + abs(np.random.normal(0, volatility * 0.5))
        low_price = min(open_price, close_price) - abs(np.random.normal(0, volatility * 0.5))
        
        data.append({
            'time': timestamps[i],
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2)
        })
        
        price = close_price
    
    df = pd.DataFrame(data)
    
    # Save
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filename, index=False)
    
    print(f"\n✅ Data created: {len(df)} bars")
    print(f"   Date range: {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    print(f"   Price range: ${df['low'].min():.2f} - ${df['high'].max():.2f}")
    print(f"   Total movement: ${df['close'].iloc[-1] - df['close'].iloc[0]:.2f}")
    
    return filename


def run_breakout_backtest(data_file: str, lot_size: float = 0.01):
    """Run backtest with Breakout strategy"""
    
    print("\n" + "="*70)
    print("BREAKOUT STRATEGY BACKTEST")
    print("="*70)
    print(f"Strategy: Breakout (20-bar lookback, 1:2 RR)")
    print(f"Symbol: XAUUSD")
    print(f"Lot Size: {lot_size}")
    print(f"Session: 10:00-20:00 (Headway GMT+3)")
    print(f"Caps: $5 profit, $4 loss")
    print("="*70)
    
    # Load config
    config = load_config()
    
    # Load data
    data = pd.read_csv(data_file)
    data['time'] = pd.to_datetime(data['time'])
    
    print(f"\n📊 Loaded {len(data)} bars")
    print(f"   From: {data['time'].iloc[0]}")
    print(f"   To: {data['time'].iloc[-1]}")
    
    # Create backtester
    backtester = Backtester(config, "XAUUSD", 10000.0)
    
    # Run with breakout strategy
    spread_pips = 5.0
    spread_price = backtester._pip_to_price(spread_pips)
    
    try:
        for idx in range(len(data)):
            row = data.iloc[idx]
            time = row['time'] if isinstance(row['time'], datetime) else pd.to_datetime(row['time'])
            
            # Create tick
            from src.backtester import Tick
            mid_price = row['close']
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
            
            if idx < 50:
                continue
            
            # Get window
            window = data.iloc[max(0, idx-50):idx+1].copy()
            
            # Use Breakout strategy
            state = breakout_signal(window, lookback=20, min_bars=50)
            
            if state.signal == "hold":
                continue
            
            # Check session
            if not backtester.is_within_trading_session(time, 10, 0, 20, 0):
                continue
            
            # Place order with strategy SL/TP
            ticket = backtester.simulator.place_market_order(
                action=state.signal,
                lot=lot_size,
                sl_price=state.sl_price,
                tp_price=state.tp_price,
                tick=tick
            )
            
            # Progress update every 10k bars
            if idx % 10000 == 0 and idx > 0:
                print(f"   Progress: {idx}/{len(data)} bars ({idx/len(data)*100:.1f}%)")
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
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
        
        # Calculate results
        result = backtester._calculate_results()
        return result, backtester


def print_detailed_report(result, backtester, lot_size, data_file):
    """Print comprehensive report"""
    
    # Load data to get date range
    data = pd.read_csv(data_file)
    data['time'] = pd.to_datetime(data['time'])
    days = (data['time'].iloc[-1] - data['time'].iloc[0]).days
    weeks = days / 7
    
    print("\n" + "="*70)
    print("📊 DETAILED BACKTEST REPORT - BREAKOUT STRATEGY")
    print("="*70)
    
    # Performance Metrics
    print("\n💰 PERFORMANCE METRICS")
    print("-"*70)
    print(f"Initial Balance:        $10,000.00")
    print(f"Final Balance:          ${result.balance[-1][1]:,.2f}")
    print(f"Net Profit:             ${result.net_profit:,.2f}")
    print(f"Return %:               {(result.net_profit/10000)*100:.2f}%")
    print(f"Trading Period:         {days:.0f} days ({weeks:.1f} weeks)")
    
    if weeks > 0:
        weekly_profit = result.net_profit / weeks
        monthly_profit = weekly_profit * 4.33
        print(f"Weekly Average:         ${weekly_profit:.2f}")
        print(f"Monthly Average:        ${monthly_profit:.2f}")
    
    # Trade Statistics
    print("\n📈 TRADE STATISTICS")
    print("-"*70)
    print(f"Total Trades:           {result.total_trades}")
    print(f"Winning Trades:         {result.profitable_trades}")
    print(f"Losing Trades:          {result.losing_trades}")
    print(f"Win Rate:               {result.win_rate*100:.2f}%")
    print(f"Profit Factor:          {result.profit_factor:.2f}")
    print(f"Expected Payoff:        ${result.expected_payoff:.2f} per trade")
    
    if weeks > 0:
        trades_per_week = result.total_trades / weeks
        print(f"Trades per Week:        {trades_per_week:.1f}")
    
    # Risk Metrics
    print("\n⚠️  RISK METRICS")
    print("-"*70)
    print(f"Max Drawdown:           ${result.max_drawdown:,.2f}")
    print(f"Max Drawdown %:         {result.max_drawdown_percent:.2f}%")
    
    # Profit/Loss Analysis
    exit_deals = [d for d in result.deals if hasattr(d, 'entry') and d.entry.value == 1]
    if exit_deals:
        profits = [d.profit for d in exit_deals if d.profit > 0]
        losses = [d.profit for d in exit_deals if d.profit < 0]
        
        if profits:
            avg_win = sum(profits) / len(profits)
            max_win = max(profits)
            print(f"\n💚 WINS")
            print(f"   Average Win:         ${avg_win:.2f}")
            print(f"   Largest Win:         ${max_win:.2f}")
            print(f"   Total Wins:          ${sum(profits):.2f}")
        
        if losses:
            avg_loss = sum(losses) / len(losses)
            max_loss = min(losses)
            print(f"\n❌ LOSSES")
            print(f"   Average Loss:        ${avg_loss:.2f}")
            print(f"   Largest Loss:        ${max_loss:.2f}")
            print(f"   Total Losses:        ${sum(losses):.2f}")
    
    # Projection to $150/week
    print("\n🎯 PROJECTION TO $150/WEEK TARGET")
    print("-"*70)
    if weeks > 0 and result.net_profit != 0:
        current_weekly = result.net_profit / weeks
        needed_multiplier = 150 / current_weekly if current_weekly > 0 else float('inf')
        needed_lots = lot_size * needed_multiplier
        
        print(f"Current Weekly:         ${current_weekly:.2f}")
        print(f"Target Weekly:          $150.00")
        print(f"Required Multiplier:    {needed_multiplier:.1f}x")
        print(f"Current Lot:            {lot_size}")
        print(f"Required Lot:           {needed_lots:.2f}")
        
        if needed_lots <= 0.05:
            print(f"   ✅ ACHIEVABLE with 0.05 lots!")
        elif needed_lots <= 0.10:
            print(f"   ⚠️  POSSIBLE with 0.10 lots (higher risk)")
        else:
            print(f"   ❌ NOT RECOMMENDED - requires {needed_lots:.2f} lots (too risky)")
            print(f"   Suggestion: Improve win rate or trade frequency instead")
    
    # Recent trades
    print("\n📋 LAST 10 TRADES")
    print("-"*70)
    exit_deals = [d for d in result.deals if hasattr(d, 'entry') and d.entry.value == 1]
    for i, deal in enumerate(exit_deals[-10:], 1):
        emoji = "💚" if deal.profit > 0 else "❌"
        print(f"{i:2}. {deal.time} | {emoji} ${deal.profit:>7.2f} | {deal.comment}")
    
    print("\n" + "="*70)


def main():
    data_file = "data/XAUUSD_2024_M5.csv"
    
    # Create data if needed
    if not Path(data_file).exists():
        data_file = create_yearly_data(data_file, bars=75000)
    else:
        print(f"Using existing data: {data_file}")
        df = pd.read_csv(data_file)
        print(f"   {len(df)} bars loaded")
    
    # Run with different lot sizes
    lot_sizes = [0.01, 0.03, 0.05]
    
    for lot in lot_sizes:
        result, backtester = run_breakout_backtest(data_file, lot_size=lot)
        print_detailed_report(result, backtester, lot, data_file)
        
        if lot != lot_sizes[-1]:
            print("\n" + "="*70)
            print(f"NEXT: Testing with {lot_sizes[lot_sizes.index(lot)+1]} lots...")
            print("="*70 + "\n")


if __name__ == "__main__":
    main()
