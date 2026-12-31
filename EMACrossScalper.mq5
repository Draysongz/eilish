//+------------------------------------------------------------------+
//|                                            EMACrossScalper.mq5   |
//|                        Copyright 2025, Forex Scalp Bot             |
//|                                             https://www.mql5.com |
//+------------------------------------------------------------------+
#property copyright "Copyright 2025, Forex Scalp Bot"
#property link      "https://www.mql5.com"
#property version   "1.00"
#property strict

//+------------------------------------------------------------------+
//| Enums and Constants                                               |
//+------------------------------------------------------------------+
enum ENUM_SL_MODE
{
   SL_FIXED = 0,
   SL_ATR = 1
};

enum ENUM_SIGNAL
{
   SIGNAL_HOLD = 0,
   SIGNAL_BUY = 1,
   SIGNAL_SELL = 2
};

//+------------------------------------------------------------------+
//| Input Parameters                                                  |
//+------------------------------------------------------------------+
// Trading Settings
input group "=== Trading Settings ==="
input ENUM_TIMEFRAMES InpTimeframe = PERIOD_M5; // Timeframe
input int      InpMagicNumber = 20250212;      // Magic Number
input int      InpMaxPositions = 1;            // Max Positions per Symbol
input int      InpPollingSeconds = 10;         // Polling Interval (seconds)

// EMA Strategy Settings
input group "=== EMA Strategy Settings ==="
input int      InpEMAFast = 6;                 // Fast EMA Period
input int      InpEMASlow = 16;                // Slow EMA Period
input int      InpMinBars = 80;                // Minimum Bars Required
input bool     InpAllowShort = true;           // Allow Short/Sell Signals
input int      InpEntryDelayBars = 1;          // Entry Delay Bars

// RSI Filter Settings
input group "=== RSI Filter Settings ==="
input bool     InpUseRSI = true;               // Use RSI Filter
input int      InpRSIPeriod = 14;              // RSI Period
input double   InpRSIOverbought = 68.0;        // RSI Overbought Level
input double   InpRSIOversold = 32.0;          // RSI Oversold Level

// ATR Filter Settings
input group "=== ATR Filter Settings ==="
input bool     InpUseATR = true;               // Use ATR Filter
input int      InpATRPeriod = 14;              // ATR Period
input double   InpATRMinThreshold = 0.2;       // Minimum ATR Threshold (XAUUSD)
input double   InpATRMinThresholdFX = 0.00002; // Minimum ATR Threshold (Forex pairs)

// Entry Refinement Filters
input group "=== Entry Refinement Filters ==="
input bool     InpUseExpansionCandleFilter = false;   // Use Expansion Candle Filter
input int      InpExpansionLookback = 10;             // Expansion Lookback Period
input double   InpExpansionMultiplier = 1.5;          // Expansion Multiplier
input bool     InpUseDistanceFromEMAFilter = false;   // Use Distance from EMA Filter
input double   InpDistanceFromEMAMultiplier = 1.2;    // Distance from EMA Multiplier
input bool     InpUseATRSpikeFilter = false;          // Use ATR Spike Filter
input int      InpATRSpikeLookback = 20;              // ATR Spike Lookback
input double   InpATRSpikeMultiplier = 1.5;           // ATR Spike Multiplier
input bool     InpUseBreakStructureFilter = false;    // Use Break Structure Filter
input int      InpBreakStructureLookback = 5;         // Break Structure Lookback

// Symbol-Specific Settings (for first symbol)
input group "=== Symbol Settings ==="
input double   InpLotSize = 0.01;              // Lot Size
input double   InpMaxSpreadPips = 50.0;        // Max Spread (pips for XAUUSD)
input double   InpMaxSpreadPipsFX = 5.0;       // Max Spread (pips for Forex)
input int      InpSLPips = 150;                // Stop Loss (pips for XAUUSD)
input int      InpSLPipsFX = 15;               // Stop Loss (pips for Forex)
input int      InpTPPips = 150;                // Take Profit (pips for XAUUSD)
input int      InpTPPipsFX = 15;               // Take Profit (pips for Forex)
input ENUM_SL_MODE InpSLCalculationMode = SL_ATR; // SL Mode (Fixed/ATR)
input double   InpATRSLMultiplier = 1.5;       // ATR SL Multiplier
input double   InpRiskRewardRatio = 1.8;       // Risk:Reward Ratio
input int      InpMaxSLCapPoints = 400;        // Max SL Cap (points)

// Breakeven Settings
input group "=== Breakeven Settings ==="
input bool     InpUseBreakeven = true;         // Use Breakeven
input double   InpBreakevenActivation = 0.8;   // Breakeven Activation (0.8 = 80% of risk)

// Profit Take Filter Settings
input group "=== Profit Take Filter ==="
input bool     InpUseProfitTake = true;        // Use Profit Take Filter
input double   InpProfitTriggerUSD = 6.0;      // Profit Trigger (USD)
input double   InpRiskThreshold = 0.5;         // Risk Threshold for Close
input int      InpProfitCheckInterval = 1;     // Profit Check Interval (seconds)

// Profit Cap Settings
input group "=== Profit Cap (Hard Stop) ==="
input bool     InpUseProfitCap = true;         // Enable hard profit cap
input double   InpProfitCapUSD = 5.0;          // Close position at this profit (USD)

// Session Trading Settings (Broker Time)
// Default optimized for Headway (GMT+3) with Nigeria time (GMT+1)
// 10:00-20:00 GMT+3 = 08:00-18:00 Nigeria = London open to 6PM local
input group "=== Session Trading (Broker Time) ==="
input bool     InpUseSessionFilter = true;     // Enable session filter
input int      InpSessionStartHour = 11;       // Trading session start hour (0-23)
input int      InpSessionStartMin = 0;         // Trading session start minute (0-59)
input int      InpSessionEndHour = 20;         // Trading session end hour (0-23)
input int      InpSessionEndMin = 0;           // Trading session end minute (0-59)

struct SymbolConfig
{
   string   name;
   double   lot;
   double   maxSpreadPips;
   double   slPips;
   double   tpPips;
   ENUM_SL_MODE slMode;
   double   atrSLMultiplier;
   double   rrRatio;
   int      maxSLCapPoints;
   double   atrMinThreshold;
   double   point;
   double   pipSize;
   int      digits;
};

struct StrategyState
{
   ENUM_SIGNAL signal;
   double   emaFast;
   double   emaSlow;
   double   rsi;
   double   atr;
   string   reason;
};

struct TradeDecision
{
   string   symbol;
   ENUM_SIGNAL action;
   double   sl;
   double   tp;
   double   entryPrice;
   double   lots;
};

SymbolConfig g_symbolConfig;
datetime g_lastTradeCycle = 0;
datetime g_lastProfitCheck = 0;
int      g_loopSleepMs = 1000;

//+------------------------------------------------------------------+
//| Expert initialization function                                    |
//+------------------------------------------------------------------+
int OnInit()
{
   string symbol = Symbol();
   
   // Initialize symbol config for current symbol
   g_symbolConfig.name = symbol;
   
   // Determine if this is a forex pair or commodity/index
   string upperSymbol = symbol;
   StringToUpper(upperSymbol);
   bool isForex = (StringFind(upperSymbol, "USD") != -1 && StringLen(upperSymbol) == 6) ||
                  (StringFind(upperSymbol, "EUR") != -1) ||
                  (StringFind(upperSymbol, "GBP") != -1);
   
   if(isForex && StringFind(upperSymbol, "XAU") == -1 && StringFind(upperSymbol, "XAG") == -1)
   {
      g_symbolConfig.maxSpreadPips = InpMaxSpreadPipsFX;
      g_symbolConfig.slPips = InpSLPipsFX;
      g_symbolConfig.tpPips = InpTPPipsFX;
      g_symbolConfig.atrMinThreshold = InpATRMinThresholdFX;
   }
   else
   {
      g_symbolConfig.maxSpreadPips = InpMaxSpreadPips;
      g_symbolConfig.slPips = InpSLPips;
      g_symbolConfig.tpPips = InpTPPips;
      g_symbolConfig.atrMinThreshold = InpATRMinThreshold;
   }
   
   g_symbolConfig.lot = InpLotSize;
   g_symbolConfig.slMode = InpSLCalculationMode;
   g_symbolConfig.atrSLMultiplier = InpATRSLMultiplier;
   g_symbolConfig.rrRatio = InpRiskRewardRatio;
   g_symbolConfig.maxSLCapPoints = InpMaxSLCapPoints;
   
   // Get symbol info
   g_symbolConfig.point = SymbolInfoDouble(symbol, SYMBOL_POINT);
   g_symbolConfig.digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
   
   // Calculate pip size
   if(g_symbolConfig.digits == 3 || g_symbolConfig.digits == 5)
      g_symbolConfig.pipSize = g_symbolConfig.point * 10;
   else
      g_symbolConfig.pipSize = g_symbolConfig.point;
   
   // Calculate loop sleep in milliseconds
   g_loopSleepMs = (int)(MathMin(InpPollingSeconds, InpProfitCheckInterval) * 1000);
   
   Print("=== EMACrossScalper Initialized ===");
   Print("Symbol: ", symbol);
   Print("Timeframe: ", EnumToString(InpTimeframe));
   Print("Magic Number: ", InpMagicNumber);
   Print("Max Positions: ", InpMaxPositions);
   Print("Point: ", g_symbolConfig.point, " | PipSize: ", g_symbolConfig.pipSize, " | Digits: ", g_symbolConfig.digits);
   
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                  |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   Print("=== EMACrossScalper Deinitialized ===");
}

//+------------------------------------------------------------------+
//| Expert tick function                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   datetime now = TimeCurrent();
   string symbol = Symbol();
   
   // Check if within trading session
   if(InpUseSessionFilter && !IsWithinTradingSession(now))
   {
      // Outside session - just manage existing positions
      if(InpUseProfitTake && (now - g_lastProfitCheck) >= InpProfitCheckInterval)
      {
         ManageOpenPositions();
         g_lastProfitCheck = now;
      }
      return;
   }
   
   // Profit take filter check
   if(InpUseProfitTake && (now - g_lastProfitCheck) >= InpProfitCheckInterval)
   {
      ManageOpenPositions();
      g_lastProfitCheck = now;
   }
   
   // Main trading cycle
   if((now - g_lastTradeCycle) >= InpPollingSeconds)
   {
      g_lastTradeCycle = now;
      ProcessSymbol(symbol, g_symbolConfig);
   }
}

//+------------------------------------------------------------------+
//| Process a single symbol                                           |
//+------------------------------------------------------------------+
void ProcessSymbol(const string symbol, const SymbolConfig &config)
{
   // Get spread
   double spread = GetSpreadPips(symbol, config);
   
   // Get open positions count
   int openPositions = CountOpenPositions(symbol);
   
   // Risk check
   if(!ShouldTrade(spread, config.maxSpreadPips, openPositions, InpMaxPositions))
   {
      return;
   }
   
   // Get price data
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(symbol, InpTimeframe, 0, InpMinBars + 20, rates);
   
   if(copied < InpMinBars)
   {
      Print("[", symbol, "] Error: Insufficient data. Copied ", copied, " bars");
      return;
   }
   
   // Generate signal
   StrategyState state;
   GenerateSignal(rates, config, state);
   
   if(state.signal == SIGNAL_HOLD)
   {
      Print("[", symbol, "] signal=HOLD ema_fast=", DoubleToString(state.emaFast, 5), 
            " ema_slow=", DoubleToString(state.emaSlow, 5), 
            " rsi=", DoubleToString(state.rsi, 1),
            " atr=", DoubleToString(state.atr, 5),
            " reason=", state.reason);
      return;
   }
   
   // Build decision
   TradeDecision decision;
   if(!BuildDecision(symbol, config, state, decision))
   {
      Print("[", symbol, "] Error building decision");
      return;
   }
   
   // Log signal
   Print("[", symbol, "] signal=", (state.signal == SIGNAL_BUY ? "BUY" : "SELL"),
         " rsi=", DoubleToString(state.rsi, 1),
         " atr=", DoubleToString(state.atr, 5),
         " reason=", state.reason);
   
   // Log risk params
   Print("[", symbol, "] risk_params lot=", DoubleToString(config.lot, 4),
         " digits=", config.digits,
         " point=", DoubleToString(config.point, 10),
         " pip_size=", DoubleToString(config.pipSize, 10),
         " sl_mode=", (config.slMode == SL_ATR ? "atr" : "fixed"),
         " atr=", DoubleToString(state.atr, 5),
         " sl_pips=", DoubleToString(decision.sl / config.pipSize, 2),
         " tp_pips=", DoubleToString(decision.tp / config.pipSize, 2));
   
   // Place order
   PlaceOrder(symbol, decision, config);
}

//+------------------------------------------------------------------+
//| Generate trading signal                                           |
//+------------------------------------------------------------------+
void GenerateSignal(const MqlRates &rates[], const SymbolConfig &config, StrategyState &state)
{
   int bars = ArraySize(rates);
   int requiredBars = MathMax(InpMinBars, MathMax(InpEMASlow + InpEntryDelayBars + 2, 
                              MathMax(InpRSIPeriod + 2, InpATRPeriod + 2)));
   
   if(bars < requiredBars)
   {
      state.signal = SIGNAL_HOLD;
      state.reason = "Insufficient data";
      return;
   }
   
   // Calculate EMAs
   double fastEMA[], slowEMA[];
   ArrayResize(fastEMA, bars);
   ArrayResize(slowEMA, bars);
   
   CalculateEMA(rates, InpEMAFast, fastEMA);
   CalculateEMA(rates, InpEMASlow, slowEMA);
   
   state.emaFast = fastEMA[bars - 1];
   state.emaSlow = slowEMA[bars - 1];
   
   // Calculate RSI
   double rsiValues[];
   ArrayResize(rsiValues, bars);
   
   if(InpUseRSI)
   {
      CalculateRSI(rates, InpRSIPeriod, rsiValues);
      state.rsi = rsiValues[bars - 1];
   }
   else
   {
      state.rsi = 50.0;
   }
   
   // Calculate ATR
   double atrValues[];
   ArrayResize(atrValues, bars);
   
   if(InpUseATR)
   {
      CalculateATR(rates, InpATRPeriod, atrValues);
      state.atr = atrValues[bars - 1];
   }
   else
   {
      state.atr = 0.0;
   }
   
   // Check for crossover
   double prevFast, currFast, prevSlow, currSlow;
   
   if(InpEntryDelayBars > 0)
   {
      int idx = bars - 1 - InpEntryDelayBars;
      int prevIdx = idx - 1;
      
      if(prevIdx < 0 || idx < 0 || idx >= bars || prevIdx >= bars)
      {
         state.signal = SIGNAL_HOLD;
         state.reason = "Insufficient data for delay";
         return;
      }
      
      prevFast = fastEMA[prevIdx];
      currFast = fastEMA[idx];
      prevSlow = slowEMA[prevIdx];
      currSlow = slowEMA[idx];
      
      bool bullishCross = (prevFast <= prevSlow) && (currFast > currSlow) && (fastEMA[bars - 1] > slowEMA[bars - 1]);
      bool bearishCross = (prevFast >= prevSlow) && (currFast < currSlow) && (fastEMA[bars - 1] < slowEMA[bars - 1]);
      
      if(bullishCross)
      {
         // Check filters
         if(CheckBuyFilters(rates, config, state, slowEMA, atrValues))
         {
            state.signal = SIGNAL_BUY;
            state.reason = "EMA bullish cross + all filters passed";
         }
         else
         {
            state.signal = SIGNAL_HOLD;
         }
         return;
      }
      
      if(InpAllowShort && bearishCross)
      {
         // Check filters
         if(CheckSellFilters(rates, config, state, slowEMA, atrValues))
         {
            state.signal = SIGNAL_SELL;
            state.reason = "EMA bearish cross + all filters passed";
         }
         else
         {
            state.signal = SIGNAL_HOLD;
         }
         return;
      }
   }
   else
   {
      prevFast = fastEMA[bars - 2];
      currFast = fastEMA[bars - 1];
      prevSlow = slowEMA[bars - 2];
      currSlow = slowEMA[bars - 1];
      
      bool bullishCross = (prevFast <= prevSlow) && (currFast > currSlow);
      bool bearishCross = (prevFast >= prevSlow) && (currFast < currSlow);
      
      if(bullishCross)
      {
         // Check filters
         if(CheckBuyFilters(rates, config, state, slowEMA, atrValues))
         {
            state.signal = SIGNAL_BUY;
            state.reason = "EMA bullish cross + all filters passed";
         }
         else
         {
            state.signal = SIGNAL_HOLD;
         }
         return;
      }
      
      if(InpAllowShort && bearishCross)
      {
         // Check filters
         if(CheckSellFilters(rates, config, state, slowEMA, atrValues))
         {
            state.signal = SIGNAL_SELL;
            state.reason = "EMA bearish cross + all filters passed";
         }
         else
         {
            state.signal = SIGNAL_HOLD;
         }
         return;
      }
   }
   
   state.signal = SIGNAL_HOLD;
   state.reason = "No crossover";
}

//+------------------------------------------------------------------+
//| Check buy filters                                                 |
//+------------------------------------------------------------------+
bool CheckBuyFilters(const MqlRates &rates[], const SymbolConfig &config, 
                     StrategyState &state, const double &slowEMA[], const double &atrValues[])
{
   int bars = ArraySize(rates);
   
   // RSI filter
   if(InpUseRSI && state.rsi >= InpRSIOverbought)
   {
      state.reason = "RSI overbought (" + DoubleToString(state.rsi, 1) + " >= " + 
                     DoubleToString(InpRSIOverbought, 1) + ")";
      return false;
   }
   
   // ATR filter
   if(InpUseATR && state.atr < config.atrMinThreshold)
   {
      state.reason = "Low volatility (ATR " + DoubleToString(state.atr, 5) + " < " + 
                     DoubleToString(config.atrMinThreshold, 5) + ")";
      return false;
   }
   
   // Expansion candle filter
   if(InpUseExpansionCandleFilter)
   {
      if(!CheckExpansionCandleFilter(rates, state.reason))
      {
         return false;
      }
   }
   
   // Distance from EMA filter
   if(InpUseDistanceFromEMAFilter)
   {
      if(!CheckDistanceFromEMAFilter(rates, slowEMA[bars - 1], state.atr, state.reason))
      {
         return false;
      }
   }
   
   // ATR spike filter
   if(InpUseATRSpikeFilter)
   {
      if(!CheckATRSpikeFilter(atrValues, state.reason))
      {
         return false;
      }
   }
   
   // Break structure filter
   if(InpUseBreakStructureFilter)
   {
      if(!CheckBreakStructureFilter(rates, SIGNAL_BUY, state.reason))
      {
         return false;
      }
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Check sell filters                                                |
//+------------------------------------------------------------------+
bool CheckSellFilters(const MqlRates &rates[], const SymbolConfig &config, 
                      StrategyState &state, const double &slowEMA[], const double &atrValues[])
{
   int bars = ArraySize(rates);
   
   // RSI filter
   if(InpUseRSI && state.rsi <= InpRSIOversold)
   {
      state.reason = "RSI oversold (" + DoubleToString(state.rsi, 1) + " <= " + 
                     DoubleToString(InpRSIOversold, 1) + ")";
      return false;
   }
   
   // ATR filter
   if(InpUseATR && state.atr < config.atrMinThreshold)
   {
      state.reason = "Low volatility (ATR " + DoubleToString(state.atr, 5) + " < " + 
                     DoubleToString(config.atrMinThreshold, 5) + ")";
      return false;
   }
   
   // Expansion candle filter
   if(InpUseExpansionCandleFilter)
   {
      if(!CheckExpansionCandleFilter(rates, state.reason))
      {
         return false;
      }
   }
   
   // Distance from EMA filter
   if(InpUseDistanceFromEMAFilter)
   {
      if(!CheckDistanceFromEMAFilter(rates, slowEMA[bars - 1], state.atr, state.reason))
      {
         return false;
      }
   }
   
   // ATR spike filter
   if(InpUseATRSpikeFilter)
   {
      if(!CheckATRSpikeFilter(atrValues, state.reason))
      {
         return false;
      }
   }
   
   // Break structure filter
   if(InpUseBreakStructureFilter)
   {
      if(!CheckBreakStructureFilter(rates, SIGNAL_SELL, state.reason))
      {
         return false;
      }
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Expansion Candle Filter                                           |
//+------------------------------------------------------------------+
bool CheckExpansionCandleFilter(const MqlRates &rates[], string &reason)
{
   int bars = ArraySize(rates);
   
   if(bars < InpExpansionLookback + 1)
   {
      reason = "Insufficient data for expansion filter";
      return false;
   }
   
   // Calculate average body size of last N candles (excluding current)
   double sumBody = 0;
   for(int i = bars - InpExpansionLookback - 1; i < bars - 1; i++)
   {
      sumBody += MathAbs(rates[i].close - rates[i].open);
   }
   double avgBody = sumBody / InpExpansionLookback;
   
   // Current candle body
   double currentBody = MathAbs(rates[bars - 1].close - rates[bars - 1].open);
   
   if(avgBody == 0)
   {
      reason = "Zero average body size";
      return false;
   }
   
   if(currentBody > InpExpansionMultiplier * avgBody)
   {
      reason = "Expansion candle (body=" + DoubleToString(currentBody, 5) + 
               " > " + DoubleToString(InpExpansionMultiplier, 1) + "xavg=" + DoubleToString(avgBody, 5) + ")";
      return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Distance from Slow EMA Filter                                     |
//+------------------------------------------------------------------+
bool CheckDistanceFromEMAFilter(const MqlRates &rates[], double slowEMA, double atr, string &reason)
{
   int bars = ArraySize(rates);
   double currentClose = rates[bars - 1].close;
   
   double distance = MathAbs(currentClose - slowEMA);
   double threshold = InpDistanceFromEMAMultiplier * atr;
   
   if(distance > threshold)
   {
      reason = "Too far from EMA (dist=" + DoubleToString(distance, 5) + 
               " > " + DoubleToString(InpDistanceFromEMAMultiplier, 1) + "xATR=" + DoubleToString(threshold, 5) + ")";
      return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| ATR Spike Ceiling Filter                                          |
//+------------------------------------------------------------------+
bool CheckATRSpikeFilter(const double &atrValues[], string &reason)
{
   int bars = ArraySize(atrValues);
   
   if(bars < InpATRSpikeLookback + 1)
   {
      reason = "Insufficient data for ATR spike filter";
      return false;
   }
   
   // Average ATR of last N bars (excluding current)
   double sumATR = 0;
   for(int i = bars - InpATRSpikeLookback - 1; i < bars - 1; i++)
   {
      sumATR += atrValues[i];
   }
   double avgATR = sumATR / InpATRSpikeLookback;
   
   double currentATR = atrValues[bars - 1];
   
   if(avgATR == 0)
   {
      reason = "Zero average ATR";
      return false;
   }
   
   if(currentATR > InpATRSpikeMultiplier * avgATR)
   {
      reason = "ATR spike (curr=" + DoubleToString(currentATR, 5) + 
               " > " + DoubleToString(InpATRSpikeMultiplier, 1) + "xavg=" + DoubleToString(avgATR, 5) + ")";
      return false;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Break Structure Confirmation Filter                               |
//+------------------------------------------------------------------+
bool CheckBreakStructureFilter(const MqlRates &rates[], ENUM_SIGNAL signal, string &reason)
{
   int bars = ArraySize(rates);
   
   if(bars < InpBreakStructureLookback + 1)
   {
      reason = "Insufficient data for structure filter";
      return false;
   }
   
   double currentClose = rates[bars - 1].close;
   
   if(signal == SIGNAL_BUY)
   {
      // Find highest high of last N candles
      double highestHigh = rates[bars - InpBreakStructureLookback - 1].high;
      for(int i = bars - InpBreakStructureLookback; i < bars - 1; i++)
      {
         if(rates[i].high > highestHigh)
            highestHigh = rates[i].high;
      }
      
      if(currentClose <= highestHigh)
      {
         reason = "BUY: No structure break (close=" + DoubleToString(currentClose, 5) + 
                  " <= high=" + DoubleToString(highestHigh, 5) + ")";
         return false;
      }
      
      reason = "BUY structure break confirmed";
      return true;
   }
   else if(signal == SIGNAL_SELL)
   {
      // Find lowest low of last N candles
      double lowestLow = rates[bars - InpBreakStructureLookback - 1].low;
      for(int i = bars - InpBreakStructureLookback; i < bars - 1; i++)
      {
         if(rates[i].low < lowestLow)
            lowestLow = rates[i].low;
      }
      
      if(currentClose >= lowestLow)
      {
         reason = "SELL: No structure break (close=" + DoubleToString(currentClose, 5) + 
                  " >= low=" + DoubleToString(lowestLow, 5) + ")";
         return false;
      }
      
      reason = "SELL structure break confirmed";
      return true;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Calculate EMA                                                     |
//+------------------------------------------------------------------+
void CalculateEMA(const MqlRates &rates[], int period, double &ema[])
{
   int bars = ArraySize(rates);
   if(bars == 0) return;
   
   double multiplier = 2.0 / (period + 1);
   
   // First value is SMA
   double sum = 0;
   for(int i = 0; i < period && i < bars; i++)
   {
      sum += rates[i].close;
   }
   ema[period - 1] = sum / period;
   
   // Calculate EMA
   for(int i = period; i < bars; i++)
   {
      ema[i] = (rates[i].close - ema[i - 1]) * multiplier + ema[i - 1];
   }
   
   // Fill initial values
   for(int i = 0; i < period - 1; i++)
   {
      ema[i] = ema[period - 1];
   }
}

//+------------------------------------------------------------------+
//| Calculate RSI                                                     |
//+------------------------------------------------------------------+
void CalculateRSI(const MqlRates &rates[], int period, double &rsi[])
{
   int bars = ArraySize(rates);
   if(bars < period + 1) return;
   
   double gains[], losses[];
   ArrayResize(gains, bars);
   ArrayResize(losses, bars);
   
   // Calculate price changes
   for(int i = 1; i < bars; i++)
   {
      double change = rates[i].close - rates[i - 1].close;
      gains[i] = change > 0 ? change : 0;
      losses[i] = change < 0 ? -change : 0;
   }
   
   // Calculate initial averages
   double avgGain = 0;
   double avgLoss = 0;
   for(int i = 1; i <= period; i++)
   {
      avgGain += gains[i];
      avgLoss += losses[i];
   }
   avgGain /= period;
   avgLoss /= period;
   
   // Calculate RSI
   double alpha = 1.0 / period;
   for(int i = period; i < bars; i++)
   {
      avgGain = alpha * gains[i] + (1 - alpha) * avgGain;
      avgLoss = alpha * losses[i] + (1 - alpha) * avgLoss;
      
      if(avgLoss == 0)
         rsi[i] = 100;
      else
      {
         double rs = avgGain / avgLoss;
         rsi[i] = 100 - (100 / (1 + rs));
      }
   }
   
   // Fill initial values
   for(int i = 0; i < period; i++)
   {
      rsi[i] = 50;
   }
}

//+------------------------------------------------------------------+
//| Calculate ATR                                                     |
//+------------------------------------------------------------------+
void CalculateATR(const MqlRates &rates[], int period, double &atr[])
{
   int bars = ArraySize(rates);
   if(bars < period + 1) return;
   
   double tr[];
   ArrayResize(tr, bars);
   
   // Calculate True Range
   for(int i = 1; i < bars; i++)
   {
      double tr1 = rates[i].high - rates[i].low;
      double tr2 = MathAbs(rates[i].high - rates[i - 1].close);
      double tr3 = MathAbs(rates[i].low - rates[i - 1].close);
      tr[i] = MathMax(tr1, MathMax(tr2, tr3));
   }
   
   // Calculate initial ATR (SMA)
   double sum = 0;
   for(int i = 1; i <= period; i++)
   {
      sum += tr[i];
   }
   atr[period] = sum / period;
   
   // Calculate ATR (EMA)
   double alpha = 1.0 / period;
   for(int i = period + 1; i < bars; i++)
   {
      atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1];
   }
   
   // Fill initial values
   for(int i = 0; i <= period; i++)
   {
      atr[i] = atr[period];
   }
}

//+------------------------------------------------------------------+
//| Get spread in pips                                                |
//+------------------------------------------------------------------+
double GetSpreadPips(const string symbol, const SymbolConfig &config)
{
   long spreadPoints = SymbolInfoInteger(symbol, SYMBOL_SPREAD);
   return spreadPoints * config.point / config.pipSize;
}

//+------------------------------------------------------------------+
//| Count open positions for symbol                                   |
//+------------------------------------------------------------------+
int CountOpenPositions(const string symbol)
{
   int count = 0;
   int total = PositionsTotal();
   
   for(int i = 0; i < total; i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      if(PositionGetString(POSITION_SYMBOL) == symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
      {
         count++;
      }
   }
   
   return count;
}

//+------------------------------------------------------------------+
//| Check if should trade                                             |
//+------------------------------------------------------------------+
bool ShouldTrade(double spread, double maxSpread, int openPositions, int maxPositions)
{
   if(spread > maxSpread)
   {
      return false;
   }
   if(openPositions >= maxPositions)
   {
      return false;
   }
   return true;
}

//+------------------------------------------------------------------+
//| Build trade decision                                              |
//+------------------------------------------------------------------+
bool BuildDecision(const string symbol, const SymbolConfig &config, 
                   const StrategyState &state, TradeDecision &decision)
{
   decision.symbol = symbol;
   decision.action = state.signal;
   decision.lots = config.lot;
   
   double slPips = config.slPips;
   double tpPips = config.tpPips;
   
   // Get current prices
   MqlTick tick;
   if(!SymbolInfoTick(symbol, tick))
   {
      Print("[", symbol, "] Error getting tick data");
      return false;
   }
   
   decision.entryPrice = (state.signal == SIGNAL_BUY) ? tick.ask : tick.bid;
   
   // Calculate SL/TP based on mode
   if(config.slMode == SL_ATR && state.atr > 0)
   {
      // Calculate SL from ATR
      double slPipsRaw = (state.atr * config.atrSLMultiplier) / config.pipSize;
      
      // Apply max SL cap (convert points to pips)
      double maxSLPips = (config.maxSLCapPoints * config.point) / config.pipSize;
      slPips = MathMin(slPipsRaw, maxSLPips);
      
      // Calculate TP with RR ratio
      tpPips = slPips * config.rrRatio;
   }
   
   double slOffset = slPips * config.pipSize;
   double tpOffset = tpPips * config.pipSize;
   
   if(state.signal == SIGNAL_BUY)
   {
      decision.sl = tick.bid - slOffset;
      decision.tp = tick.bid + tpOffset;
   }
   else
   {
      decision.sl = tick.ask + slOffset;
      decision.tp = tick.ask - tpOffset;
   }
   
   return true;
}

//+------------------------------------------------------------------+
//| Place market order                                                |
//+------------------------------------------------------------------+
void PlaceOrder(const string symbol, const TradeDecision &decision, const SymbolConfig &config)
{
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   request.action = TRADE_ACTION_DEAL;
   request.symbol = symbol;
   request.volume = decision.lots;
   request.type = (decision.action == SIGNAL_BUY) ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   request.price = decision.entryPrice;
   request.sl = decision.sl;
   request.tp = decision.tp;
   request.magic = InpMagicNumber;
   request.comment = "ema-scalp";
   request.type_filling = ORDER_FILLING_IOC;
   
   if(!OrderSend(request, result))
   {
      Print("[", symbol, "] OrderSend failed: ", GetLastError());
      return;
   }
   
   if(result.retcode != TRADE_RETCODE_DONE)
   {
      Print("[", symbol, "] Order failed with retcode: ", result.retcode);
      return;
   }
   
   Print("[", symbol, "] order_filled action=", (decision.action == SIGNAL_BUY ? "BUY" : "SELL"),
         " entry=", DoubleToString(decision.entryPrice, 5),
         " ticket=", result.order);
}

//+------------------------------------------------------------------+
//| Manage open positions (breakeven and profit take)                 |
//+------------------------------------------------------------------+
void ManageOpenPositions()
{
   int total = PositionsTotal();
   
   for(int i = total - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      // Check if this is our position
      if(PositionGetInteger(POSITION_MAGIC) != InpMagicNumber)
         continue;
      
      string symbol = PositionGetString(POSITION_SYMBOL);
      long posType = PositionGetInteger(POSITION_TYPE);
      double entryPrice = PositionGetDouble(POSITION_PRICE_OPEN);
      double currentSL = PositionGetDouble(POSITION_SL);
      double currentTP = PositionGetDouble(POSITION_TP);
      double currentPrice = PositionGetDouble(POSITION_PRICE_CURRENT);
      double profit = PositionGetDouble(POSITION_PROFIT);
      
      // ========== PROFIT CAP (HARD STOP) ==========
      if(InpUseProfitCap && profit >= InpProfitCapUSD)
      {
         Print("[", symbol, "] profit_cap action=close profit=", DoubleToString(profit, 2),
               " cap=", DoubleToString(InpProfitCapUSD, 2));
         ClosePosition(ticket, symbol, posType);
         continue;
      }
      
      // Breakeven logic
      if(InpUseBreakeven)
      {
         ApplyBreakeven(ticket, symbol, posType, entryPrice, currentSL, currentPrice, currentTP);
      }
      
      // Profit take filter
      if(InpUseProfitTake)
      {
         ApplyProfitTake(ticket, symbol, posType, entryPrice, currentSL, currentTP, 
                         currentPrice, profit);
      }
   }
}

//+------------------------------------------------------------------+
//| Apply breakeven to position                                       |
//+------------------------------------------------------------------+
void ApplyBreakeven(ulong ticket, const string symbol, long posType, 
                    double entryPrice, double currentSL, double currentPrice, double currentTP)
{
   if(entryPrice <= 0 || currentSL <= 0 || currentPrice <= 0)
      return;
   
   // Calculate initial risk (distance from entry to SL)
   double initialRisk, currentProfitDistance;
   
   if(posType == POSITION_TYPE_BUY)
   {
      initialRisk = entryPrice - currentSL;
      currentProfitDistance = currentPrice - entryPrice;
   }
   else
   {
      initialRisk = currentSL - entryPrice;
      currentProfitDistance = entryPrice - currentPrice;
   }
   
   if(initialRisk <= 0)
      return;
   
   // Check if profit has reached activation threshold
   double profitRatio = currentProfitDistance / initialRisk;
   
   if(profitRatio >= InpBreakevenActivation)
   {
      // Check if SL is not already at break-even
      double slAtBE = MathAbs(currentSL - entryPrice) < (entryPrice * 0.00001);
      
      if(!slAtBE)
      {
         // Modify SL to entry price
         MqlTradeRequest request = {};
         MqlTradeResult result = {};
         
         request.action = TRADE_ACTION_SLTP;
         request.position = ticket;
         request.symbol = symbol;
         request.sl = entryPrice;
         request.tp = currentTP;
         request.magic = InpMagicNumber;
         
         if(!OrderSend(request, result))
         {
            Print("[", symbol, "] Breakeven modify failed: ", GetLastError());
         }
         else if(result.retcode == TRADE_RETCODE_DONE)
         {
            Print("[", symbol, "] breakeven action=move_sl ticket=", ticket,
                  " profit_ratio=", DoubleToString(profitRatio, 2),
                  " entry=", DoubleToString(entryPrice, 5),
                  " old_sl=", DoubleToString(currentSL, 5),
                  " new_sl=", DoubleToString(entryPrice, 5));
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Apply profit take filter                                          |
//+------------------------------------------------------------------+
void ApplyProfitTake(ulong ticket, const string symbol, long posType, 
                     double entryPrice, double currentSL, double currentTP,
                     double currentPrice, double profit)
{
   // Check if profit is below trigger
   if(profit < InpProfitTriggerUSD)
      return;
   
   // Check for missing SL/TP
   if(currentSL <= 0 || currentTP <= 0)
   {
      Print("[", symbol, "] profit_filter skip=missing_sl_tp profit=", DoubleToString(profit, 2));
      return;
   }
   
   // Get price data for risk evaluation
   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(symbol, InpTimeframe, 0, InpMinBars + 10, rates);
   
   if(copied < InpMinBars)
   {
      return;
   }
   
   // Evaluate exit risk
   double riskScore;
   string reasons;
   EvaluateExitRisk(rates, posType, currentSL, currentTP, riskScore, reasons);
   
   Print("[", symbol, "] profit_filter profit=", DoubleToString(profit, 2),
         " risk=", DoubleToString(riskScore, 2),
         " reasons=", reasons);
   
   if(riskScore >= InpRiskThreshold)
   {
      Print("[", symbol, "] profit_filter action=close risk=", DoubleToString(riskScore, 2),
            " threshold=", DoubleToString(InpRiskThreshold, 2));
      
      ClosePosition(ticket, symbol, posType);
   }
}

//+------------------------------------------------------------------+
//| Evaluate exit risk for profit take filter                         |
//+------------------------------------------------------------------+
void EvaluateExitRisk(const MqlRates &rates[], long posType, 
                      double slPrice, double tpPrice, 
                      double &riskScore, string &reasons)
{
   int bars = ArraySize(rates);
   riskScore = 0;
   reasons = "";
   
   // Calculate indicators
   double fastEMA[], slowEMA[], rsiValues[], atrValues[];
   ArrayResize(fastEMA, bars);
   ArrayResize(slowEMA, bars);
   ArrayResize(rsiValues, bars);
   ArrayResize(atrValues, bars);
   
   CalculateEMA(rates, InpEMAFast, fastEMA);
   CalculateEMA(rates, InpEMASlow, slowEMA);
   CalculateRSI(rates, InpRSIPeriod, rsiValues);
   CalculateATR(rates, InpATRPeriod, atrValues);
   
   double currFast = fastEMA[bars - 1];
   double currSlow = slowEMA[bars - 1];
   double currRSI = rsiValues[bars - 1];
   
   double lastOpen = rates[bars - 1].open;
   double lastClose = rates[bars - 1].close;
   double price = lastClose;
   
   // Check conditions
   if(posType == POSITION_TYPE_BUY && currFast < currSlow)
   {
      riskScore += 0.35;
      reasons += "ema_cross_down,";
   }
   if(posType == POSITION_TYPE_SELL && currFast > currSlow)
   {
      riskScore += 0.35;
      reasons += "ema_cross_up,";
   }
   
   if(posType == POSITION_TYPE_BUY && currRSI < 50)
   {
      riskScore += 0.2;
      reasons += "rsi_weak,";
   }
   if(posType == POSITION_TYPE_SELL && currRSI > 50)
   {
      riskScore += 0.2;
      reasons += "rsi_weak,";
   }
   
   if(posType == POSITION_TYPE_BUY && lastClose < lastOpen)
   {
      riskScore += 0.15;
      reasons += "red_candle,";
   }
   if(posType == POSITION_TYPE_SELL && lastClose > lastOpen)
   {
      riskScore += 0.15;
      reasons += "green_candle,";
   }
   
   double distSL, distTP;
   if(posType == POSITION_TYPE_BUY)
   {
      distSL = price - slPrice;
      distTP = tpPrice - price;
   }
   else
   {
      distSL = slPrice - price;
      distTP = price - tpPrice;
   }
   
   if(distSL > 0 && distTP > 0 && distSL < distTP)
   {
      riskScore += 0.2;
      reasons += "closer_to_sl,";
   }
   
   riskScore = MathMin(riskScore, 1.0);
   
   if(reasons == "")
      reasons = "none";
   else
      reasons = StringSubstr(reasons, 0, StringLen(reasons) - 1); // Remove trailing comma
}

//+------------------------------------------------------------------+
//| Close position                                                    |
//+------------------------------------------------------------------+
void ClosePosition(ulong ticket, const string symbol, long posType)
{
   MqlTick tick;
   if(!SymbolInfoTick(symbol, tick))
   {
      Print("[", symbol, "] Error getting tick for close");
      return;
   }
   
   // Get position volume
   PositionSelectByTicket(ticket);
   double volume = PositionGetDouble(POSITION_VOLUME);
   
   MqlTradeRequest request = {};
   MqlTradeResult result = {};
   
   request.action = TRADE_ACTION_DEAL;
   request.position = ticket;
   request.symbol = symbol;
   request.volume = volume;
   request.type = (posType == POSITION_TYPE_BUY) ? ORDER_TYPE_SELL : ORDER_TYPE_BUY;
   request.price = (posType == POSITION_TYPE_BUY) ? tick.bid : tick.ask;
   request.magic = InpMagicNumber;
   request.comment = "profit-filter";
   request.type_filling = ORDER_FILLING_IOC;
   
   if(!OrderSend(request, result))
   {
      Print("[", symbol, "] Close failed: ", GetLastError());
   }
   else if(result.retcode == TRADE_RETCODE_DONE)
   {
      Print("[", symbol, "] Position closed by profit filter");
   }
}

//+------------------------------------------------------------------+
//| Check if current time is within trading session                   |
//+------------------------------------------------------------------+
bool IsWithinTradingSession(datetime currentTime)
{
   // Convert datetime to hour and minute
   MqlDateTime dt;
   TimeToStruct(currentTime, dt);
   
   int currentMinutes = dt.hour * 60 + dt.min;
   int startMinutes = InpSessionStartHour * 60 + InpSessionStartMin;
   int endMinutes = InpSessionEndHour * 60 + InpSessionEndMin;
   
   // Handle cases where session spans midnight
   if(endMinutes < startMinutes)
   {
      // Session wraps around midnight (e.g., 22:00 - 02:00)
      return (currentMinutes >= startMinutes || currentMinutes <= endMinutes);
   }
   else
   {
      // Normal session (e.g., 08:00 - 21:00)
      return (currentMinutes >= startMinutes && currentMinutes <= endMinutes);
   }
}
//+------------------------------------------------------------------+
