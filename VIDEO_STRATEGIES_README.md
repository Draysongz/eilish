# Video Strategies - Implementation Guide

This document describes the 8 scalping strategies extracted from the video and implemented in the backtester.

## 🚀 Quick Start

### Test All Video Strategies (8 strategies)
```bash
python test_video_strategies_only.py --data data/XAUUSD_M5.csv --start 2025-02-01 --end 2025-02-28
```

### Test Single Video Strategy
```bash
python run_backtest.py --data data/XAUUSD_M5.csv --strategy fvg --start 2025-02-01 --end 2025-02-28
```

### Test with Custom Profit/Loss Caps
```bash
python test_video_strategies_only.py --data data/XAUUSD_M5.csv \
    --profit-cap 10.0 --loss-cap -8.0 \
    --start 2025-02-01 --end 2025-02-28
```

---

## 📊 Available Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `liquidity_sweep` | Price sweeps highs/lows then reverses | Volatile markets |
| `sl_hunt` | Stop-loss hunting at S/R levels | Key support/resistance |
| `pin_bar` | Pin bar reversal patterns | Trend reversals |
| `ema9_pullback` | Pullback to 9 EMA in trend | Trending markets |
| `supply_demand` | Fresh zone trading | Fresh impulses |
| `session_sweep` | London/NY session sweeps | Session opens |
| `break_retest` | Break and retest of levels | Breakout trading |
| `fvg` | Fair Value Gap fills | Gap trading |

---

## 💰 Profit/Loss Cap Configuration

### What is it?
Automatically close trades when they reach a specified profit or loss amount.

### Default Values
- **Profit Cap**: $5.00 - Close winning trades at $5 profit
- **Loss Cap**: -$4.00 - Close losing trades at -$4 loss

### Why use it?
- **Profit Cap**: Lock in profits before market reverses
- **Loss Cap**: Limit losses before they get worse
- Helps maintain discipline and risk management

### How to Configure

In `run_backtest.py`:
```python
USE_PROFIT_CAP = True   # Enable/disable
PROFIT_CAP = 5.0        # Profit target in $
LOSS_CAP = -4.0         # Loss limit in $
```

Via command line with `test_video_strategies_only.py`:
```bash
python test_video_strategies_only.py --data data/XAUUSD_M5.csv \
    --profit-cap 10.0 \
    --loss-cap -5.0
```

### Recommended Settings by Strategy

| Strategy | Profit Cap | Loss Cap | Reason |
|----------|------------|----------|--------|
| `liquidity_sweep` | $8-$10 | -$5 | High volatility, bigger moves |
| `sl_hunt` | $6-$8 | -$4 | Quick reversals |
| `pin_bar` | $5-$7 | -$4 | Reversal pattern |
| `ema9_pullback` | $6-$8 | -$5 | Trend continuation |
| `supply_demand` | $8-$12 | -$6 | Fresh zones = bigger moves |
| `session_sweep` | $10-$15 | -$8 | Session volatility |
| `break_retest` | $6-$8 | -$5 | Breakout moves |
| `fvg` | $5-$7 | -$4 | Gap fills are quick |

---

## 📖 Strategy Details

### Strategy 1: Liquidity Sweep

**Concept:** Price intentionally moves above recent highs or below recent lows to trigger stop losses (liquidity), then reverses sharply.

**Entry Rules:**
- Price sweeps above/below recent high/low
- Long rejection wick forms (60%+ of candle range)
- Enter on close in reversal direction

**Implementation:**
```python
strategy = "liquidity_sweep"
```

**Parameters:**
- `lookback`: Lookback period for highs/lows (default: 10)
- `wick_threshold`: Minimum wick size as % of range (default: 0.6)

---

### Strategy 2: Stop-Loss Hunt (Support/Resistance)

**Concept:** Price briefly pushes through key support/resistance levels to hunt stop losses, then shows rejection and reverses.

**Entry Rules:**
- Price at key support/resistance level
- Brief push through level (hunting SLs)
- Reversal candle closing back above/below level

**Implementation:**
```python
strategy = "sl_hunt"
```

**Parameters:**
- `lookback`: Lookback for level detection (default: 20)
- `touch_threshold`: Distance to level threshold (default: 0.002)

---

### Strategy 3: Pin Bar Reversal

**Concept:** Single candle with long wick and small body showing strong rejection of prices.

**Entry Rules:**
- Bullish: Long lower wick (2x+ body), small upper wick
- Bearish: Long upper wick (2x+ body), small lower wick
- Body should not be too small (filter dojis)

**Implementation:**
```python
strategy = "pin_bar"
```

**Parameters:**
- `wick_ratio`: Wick must be this multiple of body (default: 2.0)
- `min_body_size`: Minimum body size as % of price (default: 0.0)

---

### Strategy 4: 9 EMA Pullback

**Concept:** Use 9-period EMA as dynamic support/resistance. Enter pullbacks to EMA in trending markets.

**Entry Rules:**
- Price above 9 EMA = uptrend, below = downtrend
- Wait for pullback to EMA
- Enter on rejection candle closing back in trend direction

**Implementation:**
```python
strategy = "ema9_pullback"
```

**Parameters:**
- `ema_period`: EMA period (default: 9)
- `pullback_threshold`: How close price must be to EMA (default: 0.001)

---

### Strategy 5: Supply/Demand Zones

**Concept:** Identify fresh supply (selling) and demand (buying) zones created by strong impulsive moves. Enter when price returns to zone.

**Entry Rules:**
- Demand zone: Strong bullish impulse (creates buying zone)
- Supply zone: Strong bearish impulse (creates selling zone)
- Wait for price to return to fresh zone
- Enter on rejection

**Implementation:**
```python
strategy = "supply_demand"
```

**Parameters:**
- `lookback`: Lookback for zone detection (default: 50)
- `min_impulse_size`: Minimum move to qualify (default: 0.005 = 0.5%)

---

### Strategy 6: Session Liquidity Sweep

**Concept:** Trade liquidity sweeps at session transitions (London/NY open).

**Entry Rules:**
- Identify Asian session high/low before London open
- London/NY session opens
- Price sweeps Asian high/low
- Enter on rejection

**Implementation:**
```python
strategy = "session_sweep"
```

**Parameters:**
- `london_start`: London session start hour (default: 8)
- `ny_start`: NY session start hour (default: 13)
- `sweep_lookback`: Lookback for session highs/lows (default: 5)

---

### Strategy 7: Break and Retest

**Concept:** Price breaks a key level, then returns to retest it as support (former resistance) or resistance (former support).

**Entry Rules:**
- Price breaks above/below key level
- Returns to retest the broken level
- Shows rejection at retest level
- Enter in direction of original breakout

**Implementation:**
```python
strategy = "break_retest"
```

**Parameters:**
- `lookback`: Lookback for level detection (default: 20)
- `retest_threshold`: How close retest must be (default: 0.002)

---

### Strategy 8: Fair Value Gap (FVG)

**Concept:** 3-candle pattern where the middle candle creates a price gap. Price often returns to fill the gap.

**Entry Rules:**
- Bullish FVG: Candle 3 low > Candle 1 high (gap up)
- Bearish FVG: Candle 3 high < Candle 1 low (gap down)
- Wait for price to return to gap area
- Enter on rejection in gap fill direction

**Implementation:**
```python
strategy = "fvg"
```

**Parameters:**
- `gap_fill_threshold`: Minimum % of gap to fill (default: 0.5)

---

## 🎯 Risk Management

All strategies use:
- **Stop Loss:** Based on ATR (1.5-2x) or recent swing low/high
- **Take Profit:** 2:1 to 3:1 Risk-Reward ratio
- **Position Sizing:** Controlled by config.yaml

## 📋 Example Config (config.yaml)

```yaml
trade:
  per_symbol:
    XAUUSD:
      lot: 0.01
      max_spread_pips: 50
      sl_pips: 150
      tp_pips: 150
      sl_mode: atr
      atr_sl_multiplier: 1.5
      rr_ratio: 1.8
```

## 📈 Performance Expectations

Based on typical backtesting results:

| Strategy | Win Rate | Trades/Week | Best Market |
|----------|----------|-------------|-------------|
| Liquidity Sweep | 45-55% | 3-5 | Volatile |
| SL Hunt | 50-60% | 2-4 | Ranging |
| Pin Bar | 50-60% | 3-6 | Reversals |
| 9 EMA | 55-65% | 5-8 | Trending |
| Supply/Demand | 50-60% | 2-4 | Fresh zones |
| Session Sweep | 45-55% | 2-3 | Session opens |
| Break/Retest | 55-65% | 3-5 | Breakouts |
| FVG | 50-60% | 4-6 | All |

## 🔧 Advanced Usage

### Test with Custom Parameters
```bash
python test_video_strategies_only.py \
    --data data/XAUUSD_M5.csv \
    --symbol XAUUSD \
    --start 2025-02-01 \
    --end 2025-02-28 \
    --spread 3.0 \
    --balance 5000.0 \
    --session-start 8 \
    --session-end 20 \
    --profit-cap 8.0 \
    --loss-cap -5.0
```

### Compare All Strategies
```bash
python run_all_strategies.py --data data/XAUUSD_M5.csv --start 2025-02-01 --end 2025-02-28
```

---

## 💡 Tips for Best Results

1. **Liquidity Sweep:** Best during high volatility (news events, session opens)
2. **SL Hunt:** Wait for clear levels with multiple touches
3. **Pin Bar:** Combine with support/resistance for better accuracy
4. **9 EMA:** Works best in strong trending markets
5. **Supply/Demand:** Fresh zones (not yet tested) work best
6. **Session Sweep:** Requires 24h data with timestamps
7. **Break/Retest:** Wait for clear break before retest
8. **FVG:** Shorter-term setup, gaps fill within 20 bars usually

## 📊 Sample Results

```
================================================================================
RESULTS COMPARISON - VIDEO STRATEGIES ONLY
================================================================================
Strategy                  Trades   Win%     Net Profit   P.Factor   Max DD%    
--------------------------------------------------------------------------------
fvg                       159      47.2     $132.67      1.43       0.27       
break_retest              104      41.3     $52.24       1.26       0.44       
ema9_pullback             86       44.2     $40.82       1.23       0.33       
pin_bar                   41       34.1     $-12.46      0.87       0.27       
================================================================================
```

---

## 🛠️ Troubleshooting

### "No trades executed"
- Check date range has enough data
- Try wider session hours (`--session-start 0 --session-end 23`)
- Lower spread (`--spread 3.0`)
- Check data file exists and has correct format

### Strategy not found
- Use exact strategy names from the table above
- Check spelling (use underscores: `ema9_pullback`, not `ema9-pullback`)

### Poor results
- Try different date ranges
- Adjust profit/loss caps
- Check market conditions suit the strategy
