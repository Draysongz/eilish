# MT5-Style Python Backtester

A comprehensive backtesting engine that replicates MetaTrader 5's Strategy Tester behavior in Python.

## Features

- **Exact MT5 Logic**: Uses the same EMA crossover strategy and filters as the MQL5 EA
- **Realistic Simulation**: Simulates spreads, commission, slippage, and margin
- **Position Management**: Full SL/TP handling, breakeven, and profit cap logic
- **MT5-Style Reports**: Same metrics and output format as MT5 Strategy Tester
- **Deal History**: Complete trade log matching MT5's deal history

## Quick Start

```bash
python run_backtest.py
```

Or with custom parameters:

```bash
python -m src.backtester --symbol XAUUSD --data data/XAUUSD_M5.csv --spread 5.0
```

## Usage Examples

### Basic Backtest

```python
from src.backtester import run_backtest

result = run_backtest(
    symbol="XAUUSD",
    data_path="data/XAUUSD_M5.csv",
    spread_pips=5.0,
    initial_balance=10000.0
)

print(f"Net Profit: ${result.net_profit:.2f}")
print(f"Win Rate: {result.win_rate*100:.1f}%")
```

### With Date Range

```python
result = run_backtest(
    symbol="XAUUSD",
    data_path="data/XAUUSD_M5.csv",
    start_date="2024-01-01",
    end_date="2024-06-30",
    spread_pips=5.0
)
```

### Advanced Usage

```python
from src.backtester import Backtester
from src.config import load_config
import pandas as pd

# Load config and data
config = load_config()
data = pd.read_csv("data/XAUUSD_M5.csv")

# Create backtester
backtester = Backtester(
    config=config,
    symbol="XAUUSD",
    initial_balance=10000.0
)

# Run backtest
result = backtester.run(data, spread_pips=5.0)

# Access detailed results
for deal in result.deals:
    print(f"{deal.time}: {deal.deal_type} Profit=${deal.profit:.2f}")
```

## Data Format

Your CSV file should have these columns:

```csv
time,open,high,low,close
2024-01-01 00:00:00,2050.50,2051.20,2050.30,2050.80
2024-01-01 00:05:00,2050.80,2051.50,2050.60,2051.20
...
```

### Column Names

| Column | Description |
|--------|-------------|
| `time` | Timestamp (any parseable format) |
| `open` | Open price |
| `high` | High price |
| `low` | Low price |
| `close` | Close price |

Alternative column names are also supported:
- `datetime`, `Date` + `Time`
- `Open`, `High`, `Low`, `Close` (case insensitive)

## Configuration

The backtester uses your existing `config.yaml`:

```yaml
trade:
  max_positions: 1
  magic: 20250212
  per_symbol:
    XAUUSD:
      lot: 0.01
      max_spread_pips: 50
      sl_pips: 150
      tp_pips: 150
      sl_mode: atr
      atr_sl_multiplier: 1.5
      rr_ratio: 1.8

strategy:
  ema_fast: 6
  ema_slow: 16
  use_rsi: true
  rsi_period: 14
  # ... etc

breakeven:
  enabled: true
  activation_ratio: 0.8
```

## Output Metrics

The backtester reports the same metrics as MT5 Strategy Tester:

| Metric | Description |
|--------|-------------|
| Total Trades | Number of completed trades |
| Winning Trades | Profitable trades count |
| Losing Trades | Losing trades count |
| Win Rate | Percentage of winning trades |
| Gross Profit | Total profit from winners |
| Gross Loss | Total loss from losers |
| Net Profit | Gross Profit + Gross Loss |
| Profit Factor | Gross Profit / \|Gross Loss\| |
| Expected Payoff | Average profit per trade |
| Max Drawdown | Largest balance drop |
| Max Drawdown % | Largest drawdown as percentage |

## How It Works

### Simulation Flow

1. **Tick Generation**: Converts OHLC data to bid/ask ticks with spread
2. **Signal Generation**: Runs EMA crossover strategy on each bar
3. **Order Execution**: Simulates market orders with realistic fill prices
4. **Position Management**: Tracks SL, TP, breakeven, and profit cap
5. **Deal Recording**: Logs all trades like MT5's deal history

### Position Lifecycle

```
Signal Generated
      ↓
Order Placed (market price + spread)
      ↓
Position Opened
      ↓
SL/TP Monitoring (every tick)
      ↓
Breakeven Check (when profit >= 80% of risk)
      ↓
Profit Cap Check (when profit >= $5)
      ↓
Position Closed (SL, TP, or manual)
      ↓
Deal Recorded
```

### Spread Simulation

The backtester simulates realistic spreads:

```python
# Bid/Ask calculated from close price
spread_price = spread_pips * pip_size
tick.bid = close - spread_price/2
tick.ask = close + spread_price/2
```

## Comparison with MQL5 EA

| Feature | MQL5 EA | Python Backtester |
|---------|---------|-------------------|
| Strategy Logic | ✅ Identical | ✅ Identical |
| EMA Crossover | ✅ | ✅ |
| RSI Filter | ✅ | ✅ |
| ATR Filter | ✅ | ✅ |
| Entry Refinement | ✅ | ✅ |
| Breakeven | ✅ | ✅ |
| Profit Cap ($5) | ✅ | ✅ |
| Session Filter | ✅ | ❌ (Use date filter instead) |
| Spread Check | ✅ | ✅ (Fixed spread) |
| SL/TP Execution | ✅ | ✅ |
| Deal History | ✅ | ✅ |
| Multi-symbol | ❌ | ❌ (Single symbol per test) |

## Tips for Accurate Backtesting

1. **Use Quality Data**: Use tick data or 1-minute data for best accuracy
2. **Set Realistic Spread**: Use your broker's average spread (e.g., 5 pips for XAUUSD)
3. **Include Commission**: Add commission per lot if applicable
4. **Test Multiple Periods**: Run tests on different market conditions
5. **Walk-Forward Analysis**: Test on out-of-sample data

## Differences from Real MT5

1. **No Tick Data**: Uses OHLC with simulated spreads (not actual tick-by-tick)
2. **No Slippage**: Orders fill at exact bid/ask (no slippage simulation)
3. **Fixed Spread**: Spread is constant (not variable like real market)
4. **No Requotes**: All orders execute immediately
5. **No Partial Fills**: All orders fill completely

## Troubleshooting

### "No trades executed"

- Check that your data has enough bars (need min_bars from config)
- Verify spread isn't too high (try lower spread_pips)
- Check date range isn't too narrow

### "Data file not found"

```bash
# Generate sample data
python -m src.data_builder --symbol XAUUSD --timeframe M5 --bars 5000
```

### Different results from MT5

- MT5 uses tick data (this uses OHLC)
- Spread modeling differs
- Check that configs are identical
- Ensure same date range

## Future Enhancements

- [ ] Variable spread simulation
- [ ] Slippage modeling
- [ ] Tick data support
- [ ] Multi-currency backtest
- [ ] Optimization mode (like MT5's genetic algorithm)
- [ ] Visual chart output
- [ ] Equity curve plotting
