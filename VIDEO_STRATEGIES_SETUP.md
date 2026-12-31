# Video Strategies - Complete Setup Guide

## ✅ What Has Been Implemented

### 1. Python Backtester (8 Video Strategies)

**Strategies:**
1. `liquidity_sweep` - Price sweeps highs/lows, then reverses
2. `sl_hunt` - Stop-loss hunting at support/resistance
3. `pin_bar` - Pin bar reversal patterns
4. `ema9_pullback` - Pullback to 9 EMA in trend
5. `supply_demand` - Fresh supply/demand zone trading
6. `session_sweep` - London/NY session liquidity sweeps
7. `break_retest` - Break and retest of key levels
8. `fvg` - Fair Value Gap fills

**Files Created:**
- `src/video_strategies.py` - All 8 strategy implementations
- `test_video_strategies_only.py` - Test all 8 strategies
- `run_all_strategies.py` - Compare all strategies

### 2. MQL5 Expert Advisor (MT5)

**File:**
- `VideoStrategies_EA.mq5` - Complete EA for MT5

**Features:**
- All 8 strategies selectable via input
- ✅ Working Profit Cap (closes at $ profit)
- ✅ Working Loss Cap (closes at $ loss)
- ✅ Break Even (moves SL to entry at 80% profit)
- Session filtering
- ATR-based SL/TP

## 🚀 How to Use

### Option 1: Python Backtester (Quick Testing)

```bash
# Test all 8 video strategies
python test_video_strategies_only.py \
    --data data/XAUUSD_M5.csv \
    --start 2025-02-01 \
    --end 2025-02-28 \
    --profit-cap 5.0 \
    --loss-cap -4.0
```

```bash
# Test single strategy
python run_backtest.py \
    --data data/XAUUSD_M5.csv \
    --strategy fvg \
    --start 2025-02-01 \
    --end 2025-02-28
```

### Option 2: MT5 EA (Live/Forward Testing)

1. Copy `VideoStrategies_EA.mq5` to `MQL5/Experts/` folder
2. Press F7 to compile
3. Drag EA onto chart
4. Select strategy from dropdown
5. Set profit/loss caps
6. Enable "Allow Algo Trading"

## 💰 Profit/Loss Cap Configuration

### Python Backtester
```python
# In run_backtest() call
result = run_backtest(
    ...,
    use_profit_cap=True,
    profit_cap=5.0,    # Close when +$5 profit
    loss_cap=-4.0      # Close when -$4 loss
)
```

### MT5 EA (Inputs)
```
InpUseProfitCap = true
InpProfitCap = 5.0      // Close at $5 profit
InpLossCap = -4.0       // Close at -$4 loss
```

## 📊 Test Results Example

```
=== RESULTS ===
Total trades: 41
Net profit: $-12.46

=== CLOSURE REASONS ===
💰 Profit Cap: 7 trades (avg $5.34 profit)
🛑 Loss Cap: 0 trades (SL hit first)
SL: 27 trades
TP: 7 trades
```

## 🎯 Recommended Settings

| Strategy | Profit Cap | Loss Cap | Best Timeframe |
|----------|------------|----------|----------------|
| Liquidity Sweep | $8-$10 | -$5 | M5-M15 |
| SL Hunt | $6-$8 | -$4 | M5 |
| Pin Bar | $5-$7 | -$4 | M5-M15 |
| 9 EMA Pullback | $6-$8 | -$5 | M5 |
| Supply/Demand | $10-$15 | -$8 | M15-H1 |
| Session Sweep | $12-$20 | -$10 | M5 (London/NY open) |
| Break/Retest | $8-$10 | -$5 | M5-M15 |
| FVG | $6-$8 | -$4 | M5 |

## 🔧 Troubleshooting

### Python Backtester
**Issue:** No trades executed
- ✅ Fixed: Ensure enough data bars (min_bars from config)
- Check session hours (use 0-23 for 24/7)
- Lower spread if needed

**Issue:** Profit/Loss cap not working
- ✅ Fixed: Now recalculates profit on every tick
- Check use_profit_cap=True is set

### MT5 EA
**Issue:** EA not trading
- Check "Allow Algo Trading" button is green
- Verify magic number doesn't conflict
- Check for compilation errors (F7)

**Issue:** Wrong signals
- Increase InpMinBars for more history
- Verify timeframe matches strategy

## 📈 Optimization Tips

### Python Backtester
1. Test on multiple date ranges
2. Optimize profit/loss caps per strategy
3. Use walk-forward analysis
4. Compare results across strategies

### MT5 Strategy Tester
1. Use "Every tick based on real ticks" mode
2. Enable forward testing (1/3 of data)
3. Optimize SL/TP multipliers
4. Test on multiple symbols

## 📁 File Structure

```
├── src/
│   ├── video_strategies.py      # 8 strategy implementations
│   └── backtester.py            # Updated with video strategies
├── VideoStrategies_EA.mq5       # MT5 Expert Advisor
├── test_video_strategies_only.py # Test all 8 strategies
├── run_all_strategies.py        # Compare strategies
├── VIDEO_STRATEGIES_README.md   # Python backtester docs
├── MT5_EA_README.md            # MT5 EA docs
└── VIDEO_STRATEGIES_SETUP.md   # This file
```

## 🎓 Next Steps

1. **Test in Python:** Run `test_video_strategies_only.py` to see which strategy works best
2. **Forward Test:** Use MT5 EA on demo account for 1-2 weeks
3. **Optimize:** Adjust profit/loss caps based on results
4. **Go Live:** When consistent profitability is shown

## ⚠️ Risk Warning

- Test all strategies thoroughly before live trading
- Past performance doesn't guarantee future results
- Use proper position sizing (max 1-2% risk per trade)
- Monitor EA performance regularly
- Keep MT5 running 24/5 or use VPS

## 📞 Support

**Python Issues:**
- Check logs in console output
- Verify data file format (time, open, high, low, close)
- Ensure all dependencies installed

**MT5 Issues:**
- Check Experts tab for error messages
- Verify compilation succeeded (no errors)
- Check Journal tab for system messages
- Test in Strategy Tester first
