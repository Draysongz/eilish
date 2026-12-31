# EMACrossScalper EA

A comprehensive MQL5 Expert Advisor that implements the EMA Crossover scalping strategy from the Python Forex Scalp Bot.

## Overview

This EA converts all features from the Python codebase (except AI filter and Shadow Testing) into a native MQL5 Expert Advisor for MetaTrader 5.

## Features Included

### Core Strategy
- **EMA Crossover Signal Generation**: Fast EMA crossing above/below Slow EMA
- **Entry Delay**: Configurable delay bars to confirm crossover
- **Signal Filtering**: Only takes one trade per signal (prevents overtrading)

### Indicator Filters
- **RSI Filter**: Prevents buying in overbought conditions, selling in oversold
- **ATR Filter**: Ensures minimum volatility before entering trades
- **ATR-based SL/TP**: Dynamic stop loss and take profit based on ATR

### Entry Refinement Filters
1. **Expansion Candle Filter**: Skips trades if current candle body is too large
2. **Distance from EMA Filter**: Skips trades if price is too extended from slow EMA
3. **ATR Spike Filter**: Avoids entering during volatility spikes
4. **Break Structure Filter**: Only enters on confirmed break of recent highs/lows

### Risk Management
- **Spread Filter**: Won't trade if spread exceeds maximum
- **Max Positions**: Limits concurrent positions per symbol
- **SL Cap**: Maximum stop loss in points to prevent oversized stops
- **Risk/Reward Ratio**: Configurable RR ratio for TP calculation

### Position Management
- **Profit Cap**: Hard stop at $5 profit - closes position immediately when reached
- **Breakeven**: Moves SL to entry price when profit reaches activation ratio  
- **Profit Take Filter**: Monitors positions and closes based on risk evaluation:
  - EMA trend reversal
  - RSI weakness
  - Candle color against position
  - Distance to SL vs TP

### Symbol Auto-Detection
- Automatically detects symbol type (Forex vs Commodity)
- Applies appropriate settings:
  - Spread limits
  - SL/TP pips
  - ATR thresholds

### Session Trading
- **Time-based filtering** for London/NY sessions
- Configurable start/end times (broker time)
- Outside session: manages existing positions but doesn't open new trades
- Perfect for gold scalping (typically 8:00-21:00 UTC)

## Input Parameters

### Trading Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpTimeframe` | PERIOD_M5 | Trading timeframe (set in Strategy Tester or chart) |
| `InpMagicNumber` | 20250212 | Magic number for position identification |
| `InpMaxPositions` | 1 | Maximum positions per symbol |
| `InpPollingSeconds` | 10 | Main loop polling interval |

### Session Trading (Broker Time)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseSessionFilter` | true | Enable session filter |
| `InpSessionStartHour` | 10 | Trading start hour (0-23) - **Optimized for Headway GMT+3** |
| `InpSessionStartMin` | 0 | Trading start minute (0-59) |
| `InpSessionEndHour` | 20 | Trading end hour (0-23) - **Stops at 6 PM Nigeria time** |
| `InpSessionEndMin` | 0 | Trading end minute (0-59) |

### EMA Strategy Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpEMAFast` | 6 | Fast EMA period |
| `InpEMASlow` | 16 | Slow EMA period |
| `InpMinBars` | 80 | Minimum bars required for calculation |
| `InpAllowShort` | true | Enable sell signals |
| `InpEntryDelayBars` | 1 | Bars to wait after crossover before entry |

### RSI Filter Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseRSI` | true | Enable RSI filter |
| `InpRSIPeriod` | 14 | RSI calculation period |
| `InpRSIOverbought` | 68.0 | RSI overbought threshold |
| `InpRSIOversold` | 32.0 | RSI oversold threshold |

### ATR Filter Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseATR` | true | Enable ATR filter |
| `InpATRPeriod` | 14 | ATR calculation period |
| `InpATRMinThreshold` | 0.2 | Min ATR for XAUUSD |
| `InpATRMinThresholdFX` | 0.00002 | Min ATR for forex pairs |

### Entry Refinement Filters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseExpansionCandleFilter` | false | Skip large expansion candles |
| `InpExpansionLookback` | 10 | Candles to calculate average body |
| `InpExpansionMultiplier` | 1.5 | Max body multiplier vs average |
| `InpUseDistanceFromEMAFilter` | false | Filter extended price from EMA |
| `InpDistanceFromEMAMultiplier` | 1.2 | Max distance as ATR multiplier |
| `InpUseATRSpikeFilter` | false | Filter ATR volatility spikes |
| `InpATRSpikeLookback` | 20 | ATR lookback for average |
| `InpATRSpikeMultiplier` | 1.5 | Max ATR multiplier vs average |
| `InpUseBreakStructureFilter` | false | Require structure break |
| `InpBreakStructureLookback` | 5 | Bars to check for high/low |

### Symbol Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpLotSize` | 0.01 | Trading lot size |
| `InpMaxSpreadPips` | 50 | Max spread for XAUUSD |
| `InpMaxSpreadPipsFX` | 5 | Max spread for forex pairs |
| `InpSLPips` | 150 | Fixed SL for XAUUSD |
| `InpSLPipsFX` | 15 | Fixed SL for forex pairs |
| `InpTPPips` | 150 | Fixed TP for XAUUSD |
| `InpTPPipsFX` | 15 | Fixed TP for forex pairs |
| `InpSLCalculationMode` | SL_ATR | SL calculation mode (Fixed/ATR) |
| `InpATRSLMultiplier` | 1.5 | ATR multiplier for SL |
| `InpRiskRewardRatio` | 1.8 | Risk:Reward ratio for TP |
| `InpMaxSLCapPoints` | 400 | Maximum SL in points |

### Breakeven Settings
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseBreakeven` | true | Enable breakeven functionality |
| `InpBreakevenActivation` | 0.8 | Activate BE at 80% of risk |

### Profit Take Filter
| Parameter | Default | Description |
|-----------|---------|-------------|
| `InpUseProfitTake` | true | Enable profit take filter |
| `InpProfitTriggerUSD` | 6.0 | Minimum profit to trigger evaluation |
| `InpRiskThreshold` | 0.5 | Risk score to close position |
| `InpProfitCheckInterval` | 1 | Seconds between checks |

## Installation

1. Copy `EMACrossScalper.mq5` to your MetaTrader 5 `MQL5/Experts` folder
2. Restart MetaTrader 5 or refresh the Navigator panel
3. Compile the EA (F7)
4. Attach to a chart

## Usage

### Backtesting in Strategy Tester
1. Open MT5 Strategy Tester (Ctrl+R)
2. Select the EA: `EMACrossScalper`
3. Choose the symbol to test (e.g., XAUUSD)
4. Select the timeframe (e.g., M5)
5. Set date range and other test parameters
6. Click "Start"

### Live Trading
1. Open a chart for your trading symbol
2. Drag the EA onto the chart
3. Configure inputs as needed
4. Enable "Allow Algo Trading"

### Symbol Auto-Detection
The EA automatically detects whether the current symbol is:
- **Forex pair** (e.g., EURUSD): Uses FX spread/SL/TP settings
- **Commodity/Index** (e.g., XAUUSD): Uses commodity spread/SL/TP settings

## Logging

The EA outputs detailed logs including:
- Signal generation with indicator values
- Filter rejections with reasons
- Order execution details
- Breakeven activations
- Profit take filter decisions

View logs in: **Toolbox → Experts** tab

## Timezone Information

**Important: MT5 uses your BROKER's time, not UTC or your local time!**

### How to check your broker time:
1. Look at the Market Watch window in MT5
2. The time shown is broker time
3. Compare with UTC: [time.is/UTC](https://time.is/UTC)

### Common Session Times (adjust to broker time):
| Session | UTC | Example Broker (UTC+2) |
|---------|-----|------------------------|
| London Open | 8:00 | 10:00 |
| London Close | 16:00 | 18:00 |
| New York Open | 13:00 | 15:00 |
| New York Close | 21:00 | 23:00 |
| **Gold Best Hours** | **8:00-21:00** | **10:00-23:00** |

### Default Settings (Optimized for Headway GMT+3, Nigeria GMT+1)
The EA defaults are pre-configured for Nigerian traders using Headway:
- **Start**: 10:00 GMT+3 = 8:00 AM Nigeria (London open)
- **End**: 20:00 GMT+3 = 6:00 PM Nigeria (your stop time)

### Setting Session Hours for Other Brokers
| Broker Timezone | London Open | 6 PM Nigeria | 6 PM GMT |
|-----------------|-------------|--------------|----------|
| UTC/GMT | 8:00 | 18:00 | 18:00 |
| UTC+2 (most EU) | 10:00 | 20:00 | 18:00 |
| **UTC+3 (Headway)** | **10:00** | **20:00** | **17:00** |

## Risk Management Best Practices

1. **Always test on demo first**
2. Start with `InpLotSize = 0.01`
3. Use conservative settings for live accounts
4. Monitor spread during news events
5. Adjust `InpMaxSpreadPips` based on your broker
6. **Set session hours correctly for your broker's timezone**

## Comparison with Python Bot

| Feature | Python Bot | MQL5 EA |
|---------|-----------|---------|
| EMA Crossover | ✅ | ✅ |
| RSI Filter | ✅ | ✅ |
| ATR Filter | ✅ | ✅ |
| Entry Refinement Filters | ✅ | ✅ |
| Breakeven | ✅ | ✅ |
| Profit Take Filter | ✅ | ✅ |
| Spread Filter | ✅ | ✅ |
| AI Filter (XGBoost) | ✅ | ❌ (MQL5 limitation) |
| Shadow Testing | ✅ | ❌ (MQL5 limitation) |
| Session Filter | ✅ (via data_builder) | ✅ (Built-in) |
| Trade Tracking | ✅ CSV | ✅ MT5 built-in |

## Troubleshooting

### "Insufficient data" error
- Increase `InpMinBars`
- Check that chart has enough historical data

### Orders not placing
- Verify "Algo Trading" is enabled
- Check spread is below max threshold
- Check account has sufficient margin

### Spread too high
- Adjust `InpMaxSpreadPips` for your broker
- Avoid trading during high-volatility periods

## License

This EA is provided as-is for educational and trading purposes. Use at your own risk.
