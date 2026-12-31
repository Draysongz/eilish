# MT5 Expert Advisor - Video Strategies

Complete MQL5 EA with all 8 video strategies for MetaTrader 5.

## 📁 Files

- `VideoStrategies_EA.mq5` - Main EA file (copy to MT5 MQL5/Experts folder)

## 🚀 Installation

### Step 1: Copy EA to MT5
1. Open MetaTrader 5
2. Click **File** → **Open Data Folder**
3. Navigate to `MQL5/Experts`
4. Copy `VideoStrategies_EA.mq5` to this folder
5. Press **F7** to compile (or right-click → Compile)

### Step 2: Attach to Chart
1. In MT5 Navigator, find **VideoStrategies_EA** under Expert Advisors
2. Drag and drop onto your chart (XAUUSD M5 recommended)
3. Enable "Allow Algo Trading" (green button in toolbar)
4. Configure inputs and click OK

## ⚙️ Input Parameters

### Strategy Selection
| Parameter | Description | Options |
|-----------|-------------|---------|
| `InpStrategy` | Trading Strategy | Liquidity Sweep, SL Hunt, Pin Bar, 9 EMA Pullback, Supply/Demand, Session Sweep, Break & Retest, FVG |
| `InpMagicNumber` | Unique EA identifier | Default: 20250302 |

### Risk Management
| Parameter | Description | Default |
|-----------|-------------|---------|
| `InpLotSize` | Trade lot size | 0.01 |
| `InpSLMultiplier` | ATR multiplier for SL | 1.5 |
| `InpTPMultiplier` | ATR multiplier for TP | 3.0 (1:2 RR) |
| `InpUseProfitCap` | Enable profit cap | true |
| `InpProfitCap` | Close at $ profit | 5.0 |
| `InpLossCap` | Close at $ loss | -4.0 |
| `InpUseBreakEven` | Move SL to BE | true |
| `InpBEActivation` | BE at % of risk | 0.8 (80%) |

### Session Settings
| Parameter | Description | Default |
|-----------|-------------|---------|
| `InpSessionStart` | Trading start hour | 0 |
| `InpSessionEnd` | Trading end hour | 23 |
| `InpLondonStart` | London session hour | 8 |
| `InpNYStart` | NY session hour | 13 |

### Strategy Parameters
| Parameter | Description | Default |
|-----------|-------------|---------|
| `InpATRPeriod` | ATR calculation | 14 |
| `InpLookback` | Bars for S/R levels | 20 |
| `InpMinBars` | Minimum bars needed | 30 |

## 📊 Recommended Settings by Strategy

### 1. Liquidity Sweep
```
InpStrategy = STRAT_LIQUIDITY_SWEEP
InpProfitCap = 8.0
InpLossCap = -5.0
InpLookback = 10
```

### 2. Stop-Loss Hunt
```
InpStrategy = STRAT_SL_HUNT
InpProfitCap = 6.0
InpLossCap = -4.0
InpLookback = 20
```

### 3. Pin Bar
```
InpStrategy = STRAT_PIN_BAR
InpProfitCap = 5.0
InpLossCap = -4.0
```

### 4. 9 EMA Pullback
```
InpStrategy = STRAT_EMA9_PULLBACK
InpProfitCap = 6.0
InpLossCap = -5.0
```

### 5. Supply/Demand Zones
```
InpStrategy = STRAT_SUPPLY_DEMAND
InpProfitCap = 10.0
InpLossCap = -6.0
InpLookback = 50
```

### 6. Session Liquidity Sweep
```
InpStrategy = STRAT_SESSION_SWEEP
InpProfitCap = 12.0
InpLossCap = -8.0
InpSessionStart = 8
InpLondonStart = 8
InpNYStart = 13
```

### 7. Break and Retest
```
InpStrategy = STRAT_BREAK_RETEST
InpProfitCap = 8.0
InpLossCap = -5.0
```

### 8. Fair Value Gap (FVG)
```
InpStrategy = STRAT_FVG
InpProfitCap = 6.0
InpLossCap = -4.0
```

## 🧪 Testing in Strategy Tester

1. Press **Ctrl+R** to open Strategy Tester
2. Select **VideoStrategies_EA** from Expert Advisor dropdown
3. Select Symbol (e.g., XAUUSD)
4. Select Timeframe (M5 recommended)
5. Set Date Range
6. Select **"Every tick based on real ticks"** for best accuracy
7. Click **Start**

### Example Test Settings
```
Symbol: XAUUSD
Period: M5
Spread: Current
Date: 2025.02.01 - 2025.02.28
Execution: Every tick
```

## 💰 Profit/Loss Cap Explained

### How it works:
- On EVERY tick, EA checks open positions
- If profit >= `InpProfitCap` → Close position immediately
- If profit <= `InpLossCap` → Close position immediately

### Why use it?
- **Profit Cap**: Lock in gains before market reverses
- **Loss Cap**: Cut losses before they get worse
- Maintains discipline automatically

### Example:
```
InpProfitCap = 5.0    // Close when +$5 profit
InpLossCap = -4.0     // Close when -$4 loss
```

## 🛡️ Break Even Explained

When profit reaches 80% of initial risk, SL moves to entry price.

Example:
- Entry: 2000.00
- SL: 1995.00 (risk = $5)
- When profit = $4 (80% of $5), SL moves to 2000.00

## 📈 Strategy Tester Optimization

You can optimize parameters in Strategy Tester:

1. Set **Optimization** to "Slow complete algorithm"
2. Select parameters to optimize:
   - `InpStrategy` (all strategies)
   - `InpProfitCap` (3.0 to 15.0, step 1.0)
   - `InpLossCap` (-10.0 to -2.0, step 1.0)
   - `InpSLMultiplier` (1.0 to 3.0, step 0.5)
   - `InpTPMultiplier` (2.0 to 5.0, step 0.5)

3. Select Forward testing (1/2 or 1/3 of data)
4. Click **Start**

## 🚨 Important Notes

1. **Always test on demo first!**
2. Use "Every tick" mode in backtesting for accuracy
3. Monitor CPU usage - 8 strategies can be intensive
4. Keep MT5 running 24/5 for live trading
5. Check journal for error messages

## 🔧 Troubleshooting

### EA not trading
- Check "Allow Algo Trading" button is green
- Check you have no errors in Experts/Journal tab
- Verify session hours are correct for your broker
- Check ATR buffer has enough bars

### Wrong signals
- Increase `InpMinBars` for more history
- Adjust `InpLookback` for different market conditions
- Check timeframe matches your strategy (M5 for scalping)

### Profit cap not working
- Verify `InpUseProfitCap = true`
- Check EA is running on correct chart
- Check magic number matches

## 📊 Performance Monitoring

Check these metrics in Strategy Tester Report:

| Metric | Good | Excellent |
|--------|------|-----------|
| Profit Factor | >1.3 | >1.5 |
| Expected Payoff | >$0.50 | >$1.00 |
| Max Drawdown | <10% | <5% |
| Recovery Factor | >2 | >3 |
| Sharpe Ratio | >0.5 | >1.0 |

## 📝 Log Messages

EA prints detailed logs:
```
🎯 SIGNAL: BUY | Strategy: FVG | Reason: FVG BUY | Gap:2000.50-2000.80
✅ Trade opened successfully
💰 PROFIT CAP: Closing position 12345 with profit $5.2
🛑 LOSS CAP: Closing position 12346 with loss $-4.0
[BREAKEVEN] Ticket=12347 SL moved to 2000.00
```

## ⚠️ Risk Warning

- Past performance doesn't guarantee future results
- Always use proper risk management
- Never risk more than you can afford to lose
- Test thoroughly before going live
- Monitor EA performance regularly

## 📞 Support

Check logs in MT5:
- **Experts** tab - EA activity
- **Journal** tab - System messages
- **Strategy Tester** - Backtest results
