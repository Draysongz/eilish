//+------------------------------------------------------------------+
//|                                       VideoStrategies_EA.mq5     |
//|                        Copyright 2025, MetaTrader 5 Version      |
//|                                       Based on Video Strategies  |
//+------------------------------------------------------------------+
#property copyright "Copyright 2025"
#property link      ""
#property version   "1.00"

#include <Trade\Trade.mqh>

//+------------------------------------------------------------------+
//| Input Parameters                                                  |
//+------------------------------------------------------------------+
input group "=== Strategy Selection ==="
input ENUM_STRATEGY InpStrategy = STRAT_FVG;        // Trading Strategy
input int           InpMagicNumber = 20250302;      // Magic Number

input group "=== Risk Management ==="
input double        InpLotSize = 0.01;              // Lot Size
input double        InpSLMultiplier = 1.5;          // ATR SL Multiplier
input double        InpTPMultiplier = 3.0;          // ATR TP Multiplier (1:2 RR)
input bool          InpUseProfitCap = true;         // Use Profit Cap
input double        InpProfitCap = 5.0;             // Profit Cap ($)
input double        InpLossCap = -4.0;              // Loss Cap ($)
input bool          InpUseBreakEven = true;         // Use Break Even
input double        InpBEActivation = 0.8;          // BE Activation (80% of risk)

input group "=== Session Settings ==="
input int           InpSessionStart = 0;            // Trading Session Start (hour)
input int           InpSessionEnd = 23;             // Trading Session End (hour)
input int           InpLondonStart = 8;             // London Session Start
input int           InpNYStart = 13;                // NY Session Start

input group "=== Strategy Parameters ==="
input int           InpATRPeriod = 14;              // ATR Period
input int           InpLookback = 20;               // Lookback Period (for S/R, zones)
input int           InpMinBars = 30;                // Minimum Bars Required

//+------------------------------------------------------------------+
//| Strategy Enumeration                                              |
//+------------------------------------------------------------------+
enum ENUM_STRATEGY
{
   STRAT_LIQUIDITY_SWEEP = 0,    // Liquidity Sweep
   STRAT_SL_HUNT = 1,            // Stop-Loss Hunt
   STRAT_PIN_BAR = 2,            // Pin Bar Reversal
   STRAT_EMA9_PULLBACK = 3,      // 9 EMA Pullback
   STRAT_SUPPLY_DEMAND = 4,      // Supply/Demand Zones
   STRAT_SESSION_SWEEP = 5,      // Session Liquidity Sweep
   STRAT_BREAK_RETEST = 6,       // Break and Retest
   STRAT_FVG = 7                 // Fair Value Gap
};

//+------------------------------------------------------------------+
//| Global Variables                                                  |
//+------------------------------------------------------------------+
CTrade m_trade;
datetime m_lastBarTime = 0;
int m_atrHandle;
int m_ema9Handle;
double m_atrBuffer[];
double m_ema9Buffer[];
double m_closeBuffer[];
double m_highBuffer[];
double m_lowBuffer[];
double m_openBuffer[];
datetime m_timeBuffer[];

//+------------------------------------------------------------------+
//| Expert Initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   m_trade.SetExpertMagicNumber(InpMagicNumber);
   m_trade.SetDeviationInPoints(10);
   m_trade.SetTypeFilling(ORDER_FILLING_FOK);
   
   // Initialize indicators
   m_atrHandle = iATR(_Symbol, PERIOD_CURRENT, InpATRPeriod);
   m_ema9Handle = iMA(_Symbol, PERIOD_CURRENT, 9, 0, MODE_EMA, PRICE_CLOSE);
   
   if(m_atrHandle == INVALID_HANDLE || m_ema9Handle == INVALID_HANDLE)
   {
      Print("Failed to create indicator handles");
      return INIT_FAILED;
   }
   
   ArraySetAsSeries(m_atrBuffer, true);
   ArraySetAsSeries(m_ema9Buffer, true);
   ArraySetAsSeries(m_closeBuffer, true);
   ArraySetAsSeries(m_highBuffer, true);
   ArraySetAsSeries(m_lowBuffer, true);
   ArraySetAsSeries(m_openBuffer, true);
   ArraySetAsSeries(m_timeBuffer, true);
   
   Print("=== Video Strategies EA Initialized ===");
   Print("Strategy: ", StrategyName(InpStrategy));
   Print("Symbol: ", _Symbol);
   Print("Timeframe: ", EnumToString(PERIOD_CURRENT));
   Print("Profit Cap: $", InpProfitCap);
   Print("Loss Cap: $", InpLossCap);
   
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert Deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   IndicatorRelease(m_atrHandle);
   IndicatorRelease(m_ema9Handle);
   Print("=== Video Strategies EA Deinitialized ===");
}

//+------------------------------------------------------------------+
//| Expert Tick Function                                             |
//+------------------------------------------------------------------+
void OnTick()
{
   datetime currentBarTime = iTime(_Symbol, PERIOD_CURRENT, 0);
   if(currentBarTime == m_lastBarTime)
   {
      // Check profit/loss caps on every tick
      CheckProfitLossCaps();
      return;
   }
   m_lastBarTime = currentBarTime;
   
   // Check if within trading session
   if(!IsWithinSession())
      return;
   
   // Check if already have position
   if(HasOpenPosition())
   {
      CheckBreakEven();
      return;
   }
   
   // Copy indicator data
   if(CopyBuffer(m_atrHandle, 0, 0, InpMinBars, m_atrBuffer) < InpMinBars) return;
   if(CopyBuffer(m_ema9Handle, 0, 0, InpMinBars, m_ema9Buffer) < InpMinBars) return;
   if(CopyClose(_Symbol, PERIOD_CURRENT, 0, InpMinBars, m_closeBuffer) < InpMinBars) return;
   if(CopyHigh(_Symbol, PERIOD_CURRENT, 0, InpMinBars, m_highBuffer) < InpMinBars) return;
   if(CopyLow(_Symbol, PERIOD_CURRENT, 0, InpMinBars, m_lowBuffer) < InpMinBars) return;
   if(CopyOpen(_Symbol, PERIOD_CURRENT, 0, InpMinBars, m_openBuffer) < InpMinBars) return;
   if(CopyTime(_Symbol, PERIOD_CURRENT, 0, InpMinBars, m_timeBuffer) < InpMinBars) return;
   
   // Generate signal based on selected strategy
   ENUM_ORDER_TYPE signal = ORDER_TYPE_BUY;
   double sl = 0, tp = 0;
   string reason = "";
   
   bool hasSignal = false;
   
   switch(InpStrategy)
   {
      case STRAT_LIQUIDITY_SWEEP:
         hasSignal = CheckLiquiditySweep(signal, sl, tp, reason);
         break;
      case STRAT_SL_HUNT:
         hasSignal = CheckSLHunt(signal, sl, tp, reason);
         break;
      case STRAT_PIN_BAR:
         hasSignal = CheckPinBar(signal, sl, tp, reason);
         break;
      case STRAT_EMA9_PULLBACK:
         hasSignal = CheckEMA9Pullback(signal, sl, tp, reason);
         break;
      case STRAT_SUPPLY_DEMAND:
         hasSignal = CheckSupplyDemand(signal, sl, tp, reason);
         break;
      case STRAT_SESSION_SWEEP:
         hasSignal = CheckSessionSweep(signal, sl, tp, reason);
         break;
      case STRAT_BREAK_RETEST:
         hasSignal = CheckBreakRetest(signal, sl, tp, reason);
         break;
      case STRAT_FVG:
         hasSignal = CheckFVG(signal, sl, tp, reason);
         break;
   }
   
   if(hasSignal)
   {
      string signalStr = (signal == ORDER_TYPE_BUY) ? "BUY" : "SELL";
      Print("🎯 SIGNAL: ", signalStr, " | Strategy: ", StrategyName(InpStrategy), " | Reason: ", reason);
      
      // Execute trade
      double price = (signal == ORDER_TYPE_BUY) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) 
                                                : SymbolInfoDouble(_Symbol, SYMBOL_BID);
      
      // Check if SL loss would exceed loss cap
      if(InpUseProfitCap)
      {
         double slLoss = CalculatePotentialLoss(signal, price, sl, InpLotSize);
         if(slLoss < InpLossCap)
         {
            // Adjust SL to match loss cap exactly
            double priceDiff = MathAbs(InpLossCap) / (InpLotSize * SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE));
            if(signal == ORDER_TYPE_BUY)
               sl = price - priceDiff;
            else
               sl = price + priceDiff;
            
            Print("[LOSS CAP PROTECTION] SL adjusted from $", DoubleToString(slLoss, 2), 
                  " to $", DoubleToString(InpLossCap, 2));
            Print("                      New SL: ", DoubleToString(sl, _Digits));
         }
      }
      
      if(m_trade.PositionOpen(_Symbol, signal, InpLotSize, price, sl, tp, reason))
      {
         Print("✅ Trade opened successfully");
      }
      else
      {
         Print("❌ Failed to open trade: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Strategy 1: Liquidity Sweep                                       |
//+------------------------------------------------------------------+
bool CheckLiquiditySweep(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   // Get recent highs/lows (lookback candles)
   double recentHigh = 0;
   double recentLow = DBL_MAX;
   
   for(int i = 2; i < InpLookback + 2; i++)
   {
      if(m_highBuffer[i] > recentHigh) recentHigh = m_highBuffer[i];
      if(m_lowBuffer[i] < recentLow) recentLow = m_lowBuffer[i];
   }
   
   // Current candle
   double currHigh = m_highBuffer[1];
   double currLow = m_lowBuffer[1];
   double currClose = m_closeBuffer[1];
   double currOpen = m_openBuffer[1];
   double candleRange = currHigh - currLow;
   double body = MathAbs(currClose - currOpen);
   double upperWick = currHigh - MathMax(currClose, currOpen);
   double lowerWick = MathMin(currClose, currOpen) - currLow;
   double atr = m_atrBuffer[1];
   
   // Bullish sweep: swept below recent low with long lower wick, bullish close
   if(currLow < recentLow * 0.999 && lowerWick > candleRange * 0.6 && currClose > currOpen)
   {
      signal = ORDER_TYPE_BUY;
      sl = currLow - atr * 0.5;
      tp = currClose + atr * 3.0;
      reason = "Liquidity Sweep BUY | Low:" + DoubleToString(recentLow, _Digits);
      return true;
   }
   
   // Bearish sweep: swept above recent high with long upper wick, bearish close
   if(currHigh > recentHigh * 1.001 && upperWick > candleRange * 0.6 && currClose < currOpen)
   {
      signal = ORDER_TYPE_SELL;
      sl = currHigh + atr * 0.5;
      tp = currClose - atr * 3.0;
      reason = "Liquidity Sweep SELL | High:" + DoubleToString(recentHigh, _Digits);
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 2: Stop-Loss Hunt                                        |
//+------------------------------------------------------------------+
bool CheckSLHunt(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   // Find key levels
   double supportLevel = DBL_MAX;
   double resistanceLevel = 0;
   
   for(int i = 2; i < InpLookback + 2; i++)
   {
      if(m_lowBuffer[i] < supportLevel) supportLevel = m_lowBuffer[i];
      if(m_highBuffer[i] > resistanceLevel) resistanceLevel = m_highBuffer[i];
   }
   
   // Current candle
   double currHigh = m_highBuffer[1];
   double currLow = m_lowBuffer[1];
   double currClose = m_closeBuffer[1];
   double currOpen = m_openBuffer[1];
   double atr = m_atrBuffer[1];
   
   double touchThreshold = 0.002;
   
   // Bullish SL hunt: below support but reversed up
   bool belowSupport = currLow < supportLevel * (1 - touchThreshold);
   bool bullishReversal = (belowSupport && currClose > currOpen && 
                          currClose > supportLevel &&
                          (supportLevel - currLow) > (currHigh - currClose) * 0.5);
   
   if(bullishReversal)
   {
      signal = ORDER_TYPE_BUY;
      sl = currLow - atr * 0.3;
      tp = currClose + atr * 3.0;
      reason = "SL Hunt BUY | Support:" + DoubleToString(supportLevel, _Digits);
      return true;
   }
   
   // Bearish SL hunt: above resistance but reversed down
   bool aboveResistance = currHigh > resistanceLevel * (1 + touchThreshold);
   bool bearishReversal = (aboveResistance && currClose < currOpen && 
                          currClose < resistanceLevel &&
                          (currHigh - resistanceLevel) > (currClose - currLow) * 0.5);
   
   if(bearishReversal)
   {
      signal = ORDER_TYPE_SELL;
      sl = currHigh + atr * 0.3;
      tp = currClose - atr * 3.0;
      reason = "SL Hunt SELL | Resistance:" + DoubleToString(resistanceLevel, _Digits);
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 3: Pin Bar Reversal                                      |
//+------------------------------------------------------------------+
bool CheckPinBar(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   double currHigh = m_highBuffer[1];
   double currLow = m_lowBuffer[1];
   double currClose = m_closeBuffer[1];
   double currOpen = m_openBuffer[1];
   double atr = m_atrBuffer[1];
   
   double body = MathAbs(currClose - currOpen);
   double upperWick = currHigh - MathMax(currClose, currOpen);
   double lowerWick = MathMin(currClose, currOpen) - currLow;
   
   double wickRatio = 2.0;
   
   // Bullish Pin Bar (Hammer)
   bool bullishPin = (lowerWick > body * wickRatio && 
                     upperWick < body * 0.5 && 
                     currClose > currOpen);
   
   if(bullishPin)
   {
      signal = ORDER_TYPE_BUY;
      sl = currLow - atr * 0.5;
      tp = currClose + atr * 3.0;
      reason = "Pin Bar BUY | Wick:" + DoubleToString(lowerWick, _Digits);
      return true;
   }
   
   // Bearish Pin Bar (Shooting Star)
   bool bearishPin = (upperWick > body * wickRatio && 
                     lowerWick < body * 0.5 && 
                     currClose < currOpen);
   
   if(bearishPin)
   {
      signal = ORDER_TYPE_SELL;
      sl = currHigh + atr * 0.5;
      tp = currClose - atr * 3.0;
      reason = "Pin Bar SELL | Wick:" + DoubleToString(upperWick, _Digits);
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 4: 9 EMA Pullback                                        |
//+------------------------------------------------------------------+
bool CheckEMA9Pullback(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   double currClose = m_closeBuffer[1];
   double prevClose = m_closeBuffer[2];
   double currEMA9 = m_ema9Buffer[1];
   double prevEMA9 = m_ema9Buffer[2];
   double atr = m_atrBuffer[1];
   
   // Determine trend
   double emaSlope = currEMA9 - m_ema9Buffer[5];
   bool uptrend = emaSlope > 0;
   bool downtrend = emaSlope < 0;
   
   double pullbackThreshold = 0.001;
   double priceVsEMA = MathAbs(currClose - currEMA9) / currClose;
   
   // Bullish setup
   bool bullishSetup = (uptrend && currClose > prevClose && 
                       prevClose <= prevEMA9 && currClose > currEMA9);
   
   if(bullishSetup)
   {
      signal = ORDER_TYPE_BUY;
      sl = MathMin(currClose - atr, currEMA9 - atr * 0.5);
      tp = currClose + atr * 3.0;
      reason = "9EMA Pullback BUY | Trend:UP";
      return true;
   }
   
   // Bearish setup
   bool bearishSetup = (downtrend && currClose < prevClose && 
                       prevClose >= prevEMA9 && currClose < currEMA9);
   
   if(bearishSetup)
   {
      signal = ORDER_TYPE_SELL;
      sl = MathMax(currClose + atr, currEMA9 + atr * 0.5);
      tp = currClose - atr * 3.0;
      reason = "9EMA Pullback SELL | Trend:DOWN";
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 5: Supply/Demand Zones                                   |
//+------------------------------------------------------------------+
bool CheckSupplyDemand(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   double atr = m_atrBuffer[1];
   double currClose = m_closeBuffer[1];
   double currLow = m_lowBuffer[1];
   double currHigh = m_highBuffer[1];
   double currOpen = m_openBuffer[1];
   
   // Find recent impulses
   double minImpulseSize = 0.005;
   double demandZoneLow = 0, demandZoneHigh = 0;
   double supplyZoneLow = 0, supplyZoneHigh = 0;
   bool freshDemand = false, freshSupply = false;
   
   // Look for demand zones (strong bullish impulse)
   for(int i = InpMinBars - 1; i >= 5; i--)
   {
      double body = m_closeBuffer[i] - m_openBuffer[i];
      double range = m_highBuffer[i] - m_lowBuffer[i];
      
      if(body > 0 && body / m_openBuffer[i] > minImpulseSize)
      {
         demandZoneLow = m_lowBuffer[i];
         demandZoneHigh = m_openBuffer[i];
         
         // Check if zone is fresh (not tested since formation)
         freshDemand = true;
         for(int j = i - 1; j > 1; j--)
         {
            if(m_lowBuffer[j] >= demandZoneLow && m_lowBuffer[j] <= demandZoneHigh)
            {
               freshDemand = false;
               break;
            }
         }
         if(freshDemand) break;
      }
   }
   
   // Look for supply zones (strong bearish impulse)
   for(int i = InpMinBars - 1; i >= 5; i--)
   {
      double body = m_openBuffer[i] - m_closeBuffer[i];
      
      if(body > 0 && body / m_openBuffer[i] > minImpulseSize)
      {
         supplyZoneLow = m_closeBuffer[i];
         supplyZoneHigh = m_highBuffer[i];
         
         freshSupply = true;
         for(int j = i - 1; j > 1; j--)
         {
            if(m_highBuffer[j] <= supplyZoneHigh && m_highBuffer[j] >= supplyZoneLow)
            {
               freshSupply = false;
               break;
            }
         }
         if(freshSupply) break;
      }
   }
   
   // Check demand zone entry
   if(freshDemand)
   {
      bool inDemandZone = (currLow >= demandZoneLow && currLow <= demandZoneHigh);
      bool bullishRejection = (currClose > currOpen && currClose > demandZoneHigh);
      
      if(inDemandZone && bullishRejection)
      {
         signal = ORDER_TYPE_BUY;
         sl = currLow - atr * 0.5;
         tp = currClose + atr * 3.0;
         reason = "Demand Zone BUY | Zone:" + DoubleToString(demandZoneLow, _Digits) + 
                  "-" + DoubleToString(demandZoneHigh, _Digits);
         return true;
      }
   }
   
   // Check supply zone entry
   if(freshSupply)
   {
      bool inSupplyZone = (currHigh <= supplyZoneHigh && currHigh >= supplyZoneLow);
      bool bearishRejection = (currClose < currOpen && currClose < supplyZoneLow);
      
      if(inSupplyZone && bearishRejection)
      {
         signal = ORDER_TYPE_SELL;
         sl = currHigh + atr * 0.5;
         tp = currClose - atr * 3.0;
         reason = "Supply Zone SELL | Zone:" + DoubleToString(supplyZoneLow, _Digits) + 
                  "-" + DoubleToString(supplyZoneHigh, _Digits);
         return true;
      }
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 6: Session Liquidity Sweep                               |
//+------------------------------------------------------------------+
bool CheckSessionSweep(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   datetime currTime = m_timeBuffer[1];
   MqlDateTime dt;
   TimeToStruct(currTime, dt);
   int hour = dt.hour;
   
   // Only trade during session transitions
   bool isLondonOpen = (hour >= InpLondonStart && hour < InpLondonStart + 1);
   bool isNYOpen = (hour >= InpNYStart && hour < InpNYStart + 1);
   
   if(!isLondonOpen && !isNYOpen)
      return false;
   
   // Get Asian session high/low (before London)
   double asianHigh = 0;
   double asianLow = DBL_MAX;
   
   for(int i = 2; i < 20; i++)
   {
      MqlDateTime checkDt;
      TimeToStruct(m_timeBuffer[i], checkDt);
      if(checkDt.hour >= InpLondonStart)
         break;
         
      if(m_highBuffer[i] > asianHigh) asianHigh = m_highBuffer[i];
      if(m_lowBuffer[i] < asianLow) asianLow = m_lowBuffer[i];
   }
   
   double currHigh = m_highBuffer[1];
   double currLow = m_lowBuffer[1];
   double currClose = m_closeBuffer[1];
   double currOpen = m_openBuffer[1];
   double atr = m_atrBuffer[1];
   
   bool sweptHigh = currHigh > asianHigh;
   bool sweptLow = currLow < asianLow;
   bool bearishRejection = sweptHigh && currClose < currOpen;
   bool bullishReversal = sweptLow && currClose > currOpen;
   
   string sessionName = isLondonOpen ? "London" : "NY";
   
   if(bullishReversal)
   {
      signal = ORDER_TYPE_BUY;
      sl = currLow - atr * 0.5;
      tp = currClose + atr * 3.0;
      reason = "Session Sweep BUY | " + sessionName + " | Low:" + DoubleToString(asianLow, _Digits);
      return true;
   }
   
   if(bearishRejection)
   {
      signal = ORDER_TYPE_SELL;
      sl = currHigh + atr * 0.5;
      tp = currClose - atr * 3.0;
      reason = "Session Sweep SELL | " + sessionName + " | High:" + DoubleToString(asianHigh, _Digits);
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 7: Break and Retest                                      |
//+------------------------------------------------------------------+
bool CheckBreakRetest(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   double atr = m_atrBuffer[1];
   double currClose = m_closeBuffer[1];
   double currLow = m_lowBuffer[1];
   double currHigh = m_highBuffer[1];
   double currOpen = m_openBuffer[1];
   
   // Find recent levels
   double recentHigh = 0;
   double recentLow = DBL_MAX;
   
   for(int i = 5; i < InpLookback + 5; i++)
   {
      if(m_highBuffer[i] > recentHigh) recentHigh = m_highBuffer[i];
      if(m_lowBuffer[i] < recentLow) recentLow = m_lowBuffer[i];
   }
   
   // Check for breakout in recent candles
   bool brokeHigh = false, brokeLow = false;
   for(int i = 4; i >= 2; i--)
   {
      if(m_closeBuffer[i] > recentHigh) brokeHigh = true;
      if(m_closeBuffer[i] < recentLow) brokeLow = true;
   }
   
   double retestThreshold = 0.002;
   
   // Bullish break and retest
   bool retestingSupport = (MathAbs(currLow - recentHigh) / recentHigh < retestThreshold);
   bool bullishRetest = brokeHigh && retestingSupport && currClose > currOpen && currClose > recentHigh;
   
   if(bullishRetest)
   {
      signal = ORDER_TYPE_BUY;
      sl = currLow - atr * 0.5;
      tp = currClose + atr * 3.0;
      reason = "Break-Retest BUY | Support:" + DoubleToString(recentHigh, _Digits);
      return true;
   }
   
   // Bearish break and retest
   bool retestingResistance = (MathAbs(currHigh - recentLow) / recentLow < retestThreshold);
   bool bearishRetest = brokeLow && retestingResistance && currClose < currOpen && currClose < recentLow;
   
   if(bearishRetest)
   {
      signal = ORDER_TYPE_SELL;
      sl = currHigh + atr * 0.5;
      tp = currClose - atr * 3.0;
      reason = "Break-Retest SELL | Resistance:" + DoubleToString(recentLow, _Digits);
      return true;
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Strategy 8: Fair Value Gap                                        |
//+------------------------------------------------------------------+
bool CheckFVG(ENUM_ORDER_TYPE &signal, double &sl, double &tp, string &reason)
{
   double atr = m_atrBuffer[1];
   double currClose = m_closeBuffer[1];
   double currLow = m_lowBuffer[1];
   double currHigh = m_highBuffer[1];
   double currOpen = m_openBuffer[1];
   
   // Look for recent FVGs
   for(int i = 5; i < 20 && i < InpMinBars - 3; i++)
   {
      double c1_high = m_highBuffer[i+2];
      double c1_low = m_lowBuffer[i+2];
      double c3_high = m_highBuffer[i];
      double c3_low = m_lowBuffer[i];
      
      // Bullish FVG: c3 low > c1 high
      if(c3_low > c1_high)
      {
         double gapTop = c3_low;
         double gapBottom = c1_high;
         
         bool inGap = (currLow <= gapTop && currHigh >= gapBottom);
         bool bullishRejection = currClose > currOpen && currClose > gapBottom;
         
         if(inGap && bullishRejection)
         {
            signal = ORDER_TYPE_BUY;
            sl = currLow - atr * 0.5;
            tp = currClose + atr * 3.0;
            reason = "FVG BUY | Gap:" + DoubleToString(gapBottom, _Digits) + "-" + DoubleToString(gapTop, _Digits);
            return true;
         }
      }
      
      // Bearish FVG: c3 high < c1 low
      if(c3_high < c1_low)
      {
         double gapTop = c1_low;
         double gapBottom = c3_high;
         
         bool inGap = (currHigh >= gapBottom && currLow <= gapTop);
         bool bearishRejection = currClose < currOpen && currClose < gapTop;
         
         if(inGap && bearishRejection)
         {
            signal = ORDER_TYPE_SELL;
            sl = currHigh + atr * 0.5;
            tp = currClose - atr * 3.0;
            reason = "FVG SELL | Gap:" + DoubleToString(gapBottom, _Digits) + "-" + DoubleToString(gapTop, _Digits);
            return true;
         }
      }
   }
   
   return false;
}

//+------------------------------------------------------------------+
//| Check Profit/Loss Caps                                            |
//+------------------------------------------------------------------+
void CheckProfitLossCaps()
{
   if(!InpUseProfitCap) return;
   
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagicNumber) continue;
      
      double profit = PositionGetDouble(POSITION_PROFIT);
      
      if(profit >= InpProfitCap)
      {
         Print("💰 PROFIT CAP: Closing position ", ticket, " with profit $", profit);
         m_trade.PositionClose(ticket);
      }
      else if(profit <= InpLossCap)
      {
         Print("🛑 LOSS CAP: Closing position ", ticket, " with loss $", profit);
         m_trade.PositionClose(ticket);
      }
   }
}

//+------------------------------------------------------------------+
//| Check Break Even                                                  |
//+------------------------------------------------------------------+
void CheckBreakEven()
{
   if(!InpUseBreakEven) return;
   
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagicNumber) continue;
      
      double openPrice = PositionGetDouble(POSITION_PRICE_OPEN);
      double sl = PositionGetDouble(POSITION_SL);
      double currentProfit = PositionGetDouble(POSITION_PROFIT);
      
      if(sl == 0) continue;
      
      ENUM_POSITION_TYPE posType = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
      double risk = (posType == POSITION_TYPE_BUY) ? (openPrice - sl) : (sl - openPrice);
      
      if(risk <= 0) continue;
      
      double profitRatio = currentProfit / (risk * SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE) * InpLotSize);
      
      if(profitRatio >= InpBEActivation)
      {
         // Check if SL already at BE
         double slDistance = MathAbs(sl - openPrice);
         if(slDistance > openPrice * 0.00001)
         {
            m_trade.PositionModify(ticket, openPrice, PositionGetDouble(POSITION_TP));
            Print("[BREAKEVEN] Ticket=", ticket, " SL moved to ", openPrice);
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Helper Functions                                                  |
//+------------------------------------------------------------------+
bool IsWithinSession()
{
   MqlDateTime dt;
   TimeToStruct(TimeCurrent(), dt);
   int currentMinutes = dt.hour * 60 + dt.min;
   int startMinutes = InpSessionStart * 60;
   int endMinutes = InpSessionEnd * 60;
   
   if(endMinutes < startMinutes)
      return (currentMinutes >= startMinutes || currentMinutes <= endMinutes);
   else
      return (currentMinutes >= startMinutes && currentMinutes <= endMinutes);
}

bool HasOpenPosition()
{
   for(int i = 0; i < PositionsTotal(); i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket <= 0) continue;
      if(PositionGetString(POSITION_SYMBOL) == _Symbol && 
         PositionGetInteger(POSITION_MAGIC) == InpMagicNumber)
         return true;
   }
   return false;
}

string StrategyName(ENUM_STRATEGY strat)
{
   switch(strat)
   {
      case STRAT_LIQUIDITY_SWEEP: return "Liquidity Sweep";
      case STRAT_SL_HUNT: return "Stop-Loss Hunt";
      case STRAT_PIN_BAR: return "Pin Bar";
      case STRAT_EMA9_PULLBACK: return "9 EMA Pullback";
      case STRAT_SUPPLY_DEMAND: return "Supply/Demand";
      case STRAT_SESSION_SWEEP: return "Session Sweep";
      case STRAT_BREAK_RETEST: return "Break & Retest";
      case STRAT_FVG: return "Fair Value Gap";
      default: return "Unknown";
   }
}

//+------------------------------------------------------------------+
//| Calculate Potential Loss from Entry to SL                         |
//+------------------------------------------------------------------+
double CalculatePotentialLoss(ENUM_ORDER_TYPE signal, double entry, double sl, double lot)
{
   double contractSize = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE);
   double priceDiff = 0;
   
   if(signal == ORDER_TYPE_BUY)
      priceDiff = sl - entry;  // Negative for buy
   else
      priceDiff = entry - sl;  // Negative for sell
   
   return priceDiff * lot * contractSize;
}
//+------------------------------------------------------------------+
