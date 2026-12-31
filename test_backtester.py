#!/usr/bin/env python3
"""
Quick test of the backtester with synthetic data
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent))

from src.backtester import run_backtest


def create_sample_data(filename="data/test_XAUUSD.csv", bars=500):
    """Create synthetic OHLC data for testing"""
    print(f"Creating sample data: {filename} ({bars} bars)")
    
    # Generate synthetic price data with some trend
    np.random.seed(42)
    
    # Start price
    price = 2050.0
    
    # Generate timestamps
    start_time = datetime(2024, 1, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=5*i) for i in range(bars)]
    
    data = []
    for i in range(bars):
        # Add some trend and noise
        trend = 0.1 * np.sin(i / 50)  # Cyclical trend
        noise = np.random.normal(0, 0.5)
        
        open_price = price
        close_price = price + trend + noise
        high_price = max(open_price, close_price) + abs(np.random.normal(0, 0.3))
        low_price = min(open_price, close_price) - abs(np.random.normal(0, 0.3))
        
        data.append({
            'time': timestamps[i],
            'open': round(open_price, 2),
            'high': round(high_price, 2),
            'low': round(low_price, 2),
            'close': round(close_price, 2)
        })
        
        price = close_price
    
    df = pd.DataFrame(data)
    
    # Ensure directory exists
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filename, index=False)
    
    print(f"Sample data created: {len(df)} bars")
    print(f"Date range: {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    print(f"Price range: {df['low'].min():.2f} - {df['high'].max():.2f}")
    
    return filename


def main():
    # Create sample data
    data_file = create_sample_data(bars=500)
    
    print("\n" + "="*60)
    print("RUNNING BACKTEST WITH SAMPLE DATA")
    print("="*60 + "\n")
    
    try:
        result = run_backtest(
            symbol="XAUUSD",
            data_path=data_file,
            spread_pips=5.0,
            initial_balance=10000.0,
            session_start_hour=10,  # 10:00 AM (Headway GMT+3)
            session_end_hour=20     # 8:00 PM (6 PM Nigeria time)
        )
        
        print("\n" + "="*60)
        print("FINAL RESULTS")
        print("="*60)
        print(f"Total Trades: {result.total_trades}")
        print(f"Net Profit: ${result.net_profit:.2f}")
        print(f"Win Rate: {result.win_rate*100:.1f}%")
        
        if result.total_trades == 0:
            print("\n⚠️  No trades were executed!")
            print("This could mean:")
            print("  - No EMA crossover signals in the test data")
            print("  - Spread too high relative to price movement")
            print("  - Strategy filters blocking all signals")
            print("\nTry increasing the number of bars or adjusting config.")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
