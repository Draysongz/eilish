"""
Trading Strategies from Video Analysis
Based on the scalping strategies demonstrated in the video
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple, Optional
from datetime import datetime, time

import pandas as pd
import numpy as np

Signal = Literal["buy", "sell", "hold"]


@dataclass(frozen=True)
class StrategyState:
    signal: Signal
    entry_price: float = 0.0
    sl_price: float = 0.0
    tp_price: float = 0.0
    reason: str = ""
    atr: float = 0.0


def calculate_atr(data: pd.DataFrame, period: int = 14) -> float:
    """Calculate ATR"""
    high = data["high"]
    low = data["low"]
    close = data["close"]
    
    prev_close = close.shift(1)
    
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period).mean()
    
    return float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else 0.0


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI"""
    delta = series.diff()
    gains = delta.where(delta > 0, 0.0)
    losses = -delta.where(delta < 0, 0.0)
    
    avg_gain = gains.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=1/period, min_periods=period).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# =============================================================================
# STRATEGY 1: LIQUIDITY SWEEP
# =============================================================================

def liquidity_sweep_signal(
    data: pd.DataFrame,
    lookback: int = 10,
    min_bars: int = 20,
    wick_threshold: float = 0.6  # Wick must be 60% of candle range
) -> StrategyState:
    """
    Liquidity Sweep Strategy:
    - Price sweeps above/below previous highs/lows (liquidity)
    - Then reverses with a rejection wick
    - Enter on the reversal candle
    """
    if len(data) < min_bars + lookback:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Get recent highs/lows (excluding current candle)
    recent_data = data.iloc[-lookback-1:-1]
    recent_high = recent_data["high"].max()
    recent_low = recent_data["low"].min()
    
    # Current candle
    curr = data.iloc[-1]
    prev = data.iloc[-2]
    current_close = curr["close"]
    atr = calculate_atr(data, 14)
    
    # Calculate candle components
    candle_range = curr["high"] - curr["low"]
    body = abs(curr["close"] - curr["open"])
    upper_wick = curr["high"] - max(curr["close"], curr["open"])
    lower_wick = min(curr["close"], curr["open"]) - curr["low"]
    
    # Bullish sweep: Price swept below recent low, then reversed up (long lower wick)
    bullish_sweep = (
        curr["low"] < recent_low * 0.999 and  # Swept below recent low
        lower_wick > candle_range * wick_threshold and  # Long lower wick (rejection)
        curr["close"] > curr["open"]  # Bullish close
    )
    
    # Bearish sweep: Price swept above recent high, then reversed down (long upper wick)
    bearish_sweep = (
        curr["high"] > recent_high * 1.001 and  # Swept above recent high
        upper_wick > candle_range * wick_threshold and  # Long upper wick (rejection)
        curr["close"] < curr["open"]  # Bearish close
    )
    
    if bullish_sweep:
        sl = curr["low"] - (atr * 0.5)  # Below the sweep low
        tp = current_close + (atr * 3.0)  # 1:2.5 RR
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"LIQUIDITY SWEEP BUY | Swept low: {recent_low:.5f} | Rejection wick",
            atr=atr
        )
    
    if bearish_sweep:
        sl = curr["high"] + (atr * 0.5)  # Above the sweep high
        tp = current_close - (atr * 3.0)  # 1:2.5 RR
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"LIQUIDITY SWEEP SELL | Swept high: {recent_high:.5f} | Rejection wick",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No liquidity sweep pattern")


# =============================================================================
# STRATEGY 2: STOP-LOSS HUNT (Support/Resistance)
# =============================================================================

def stoploss_hunt_signal(
    data: pd.DataFrame,
    lookback: int = 20,
    min_bars: int = 30,
    touch_threshold: float = 0.002  # How close price needs to get to level
) -> StrategyState:
    """
    Stop-Loss Hunt Strategy:
    - Identify key support/resistance levels from recent highs/lows
    - Price pushes through level briefly (hunting SLs)
    - Shows rejection wick and reverses
    - Enter on reversal
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Find key levels from recent price action
    recent_data = data.iloc[-lookback:-1]
    
    # Support: Multiple touches of same low area
    recent_lows = recent_data["low"].nsmallest(3)
    support_level = recent_lows.mean() if len(recent_lows) > 0 else recent_data["low"].min()
    
    # Resistance: Multiple touches of same high area
    recent_highs = recent_data["high"].nlargest(3)
    resistance_level = recent_highs.mean() if len(recent_highs) > 0 else recent_data["high"].max()
    
    # Current candle
    curr = data.iloc[-1]
    prev = data.iloc[-2]
    current_close = curr["close"]
    atr = calculate_atr(data, 14)
    
    # Check for bullish SL hunt at support
    # Price went below support but reversed up with bullish candle
    below_support = curr["low"] < support_level * (1 - touch_threshold)
    bullish_reversal = (
        below_support and
        curr["close"] > curr["open"] and  # Bullish candle
        curr["close"] > support_level and  # Closed back above support
        (support_level - curr["low"]) > (curr["high"] - curr["close"]) * 0.5  # Lower wick exists
    )
    
    # Check for bearish SL hunt at resistance
    # Price went above resistance but reversed down with bearish candle
    above_resistance = curr["high"] > resistance_level * (1 + touch_threshold)
    bearish_reversal = (
        above_resistance and
        curr["close"] < curr["open"] and  # Bearish candle
        curr["close"] < resistance_level and  # Closed back below resistance
        (curr["high"] - resistance_level) > (curr["close"] - curr["low"]) * 0.5  # Upper wick exists
    )
    
    if bullish_reversal:
        sl = curr["low"] - (atr * 0.3)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SL HUNT BUY | Support: {support_level:.5f} | Bullish reversal",
            atr=atr
        )
    
    if bearish_reversal:
        sl = curr["high"] + (atr * 0.3)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SL HUNT SELL | Resistance: {resistance_level:.5f} | Bearish reversal",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No SL hunt pattern")


# =============================================================================
# STRATEGY 3: PIN BAR REVERSAL
# =============================================================================

def pin_bar_signal(
    data: pd.DataFrame,
    min_bars: int = 10,
    wick_ratio: float = 2.0,  # Wick must be 2x the body
    min_body_size: float = 0.0  # Minimum body size as % of price
) -> StrategyState:
    """
    Pin Bar Strategy:
    - Single candle with long wick, small body
    - Bullish: Long lower wick (hammer) - rejection of lower prices
    - Bearish: Long upper wick (shooting star) - rejection of higher prices
    - Best after a strong move in opposite direction
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Get last 2 candles for context
    curr = data.iloc[-1]
    prev = data.iloc[-2]
    current_close = curr["close"]
    atr = calculate_atr(data, 14)
    
    body = abs(curr["close"] - curr["open"])
    upper_wick = curr["high"] - max(curr["close"], curr["open"])
    lower_wick = min(curr["close"], curr["open"]) - curr["low"]
    
    # Minimum body size check (filter out dojis)
    if body < curr["close"] * min_body_size:
        return StrategyState(signal="hold", reason="Body too small")
    
    # Bullish Pin Bar (Hammer)
    # Long lower wick, small upper wick, bullish close preferred
    bullish_pin = (
        lower_wick > body * wick_ratio and  # Lower wick is much bigger than body
        upper_wick < body * 0.5 and  # Small upper wick
        curr["close"] > curr["open"]  # Bullish close
    )
    
    # Bearish Pin Bar (Shooting Star)
    # Long upper wick, small lower wick, bearish close preferred
    bearish_pin = (
        upper_wick > body * wick_ratio and  # Upper wick is much bigger than body
        lower_wick < body * 0.5 and  # Small lower wick
        curr["close"] < curr["open"]  # Bearish close
    )
    
    # Context: Check if there was a preceding move
    prev_move = (prev["close"] - data.iloc[-5]["close"]) / data.iloc[-5]["close"]
    
    if bullish_pin:
        sl = curr["low"] - (atr * 0.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"PIN BAR BUY | Lower wick: {lower_wick:.5f} | Body: {body:.5f}",
            atr=atr
        )
    
    if bearish_pin:
        sl = curr["high"] + (atr * 0.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"PIN BAR SELL | Upper wick: {upper_wick:.5f} | Body: {body:.5f}",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No pin bar pattern")


# =============================================================================
# STRATEGY 4: 9 EMA PULLBACK
# =============================================================================

def ema9_pullback_signal(
    data: pd.DataFrame,
    ema_period: int = 9,
    min_bars: int = 30,
    pullback_threshold: float = 0.001  # How close price needs to be to EMA
) -> StrategyState:
    """
    9 EMA Pullback Strategy:
    - Use 9 EMA as dynamic support/resistance
    - In uptrend: Wait for pullback to 9 EMA, enter on rejection
    - In downtrend: Wait for pullback to 9 EMA, enter on rejection
    - Exit when price closes on other side of EMA
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data["close"]
    
    # Calculate 9 EMA
    ema9 = close.ewm(span=ema_period, adjust=False).mean()
    
    # Get current values
    curr_close = close.iloc[-1]
    curr_ema9 = ema9.iloc[-1]
    prev_close = close.iloc[-2]
    prev_ema9 = ema9.iloc[-2]
    
    # Determine trend based on EMA slope
    ema_slope = curr_ema9 - ema9.iloc[-5]
    uptrend = ema_slope > 0
    downtrend = ema_slope < 0
    
    atr = calculate_atr(data, 14)
    
    # Check if price is near EMA (pullback)
    price_vs_ema = abs(curr_close - curr_ema9) / curr_close
    near_ema = price_vs_ema < pullback_threshold
    
    # Bullish setup: Uptrend + price near/below EMA + bullish candle
    bullish_setup = (
        uptrend and
        curr_close > prev_close and  # Bullish candle
        prev_close <= prev_ema9 and  # Previous was below/at EMA
        curr_close > curr_ema9  # Closed above EMA
    )
    
    # Bearish setup: Downtrend + price near/above EMA + bearish candle
    bearish_setup = (
        downtrend and
        curr_close < prev_close and  # Bearish candle
        prev_close >= prev_ema9 and  # Previous was above/at EMA
        curr_close < curr_ema9  # Closed below EMA
    )
    
    if bullish_setup:
        sl = min(curr_close - atr, curr_ema9 - atr * 0.5)
        tp = curr_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=curr_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"9EMA PULLBACK BUY | EMA9: {curr_ema9:.5f} | Uptrend",
            atr=atr
        )
    
    if bearish_setup:
        sl = max(curr_close + atr, curr_ema9 + atr * 0.5)
        tp = curr_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=curr_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"9EMA PULLBACK SELL | EMA9: {curr_ema9:.5f} | Downtrend",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason=f"No 9EMA setup | Trend: {'UP' if uptrend else 'DOWN'}")


# =============================================================================
# STRATEGY 5: SUPPLY/DEMAND ZONES
# =============================================================================

def supply_demand_signal(
    data: pd.DataFrame,
    lookback: int = 50,
    min_bars: int = 30,
    zone_size_atr: float = 1.0,  # Zone size as multiple of ATR
    min_impulse_size: float = 0.005  # Minimum 0.5% move to qualify as impulse
) -> StrategyState:
    """
    Supply/Demand Zone Strategy:
    - Identify fresh supply/demand zones from strong impulsive moves
    - Demand zone: Strong bullish move (big green candles) - buy zone
    - Supply zone: Strong bearish move (big red candles) - sell zone
    - Wait for price to return to zone and show rejection
    """
    if len(data) < min_bars + lookback:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    atr = calculate_atr(data, 14)
    curr = data.iloc[-1]
    current_close = curr["close"]
    
    # Find potential supply/demand zones from recent history
    historical = data.iloc[-lookback:-1]
    
    # Look for strong bullish impulse (creates demand zone)
    # Identify large green candles with little wick
    bull_impulses = []
    for i in range(len(historical) - 1):
        candle = historical.iloc[i]
        body = candle["close"] - candle["open"]
        range_candle = candle["high"] - candle["low"]
        
        if body > 0 and body / candle["open"] > min_impulse_size:
            # Strong bullish candle
            demand_zone = (candle["open"], candle["low"])
            bull_impulses.append((i, demand_zone, body))
    
    # Look for strong bearish impulse (creates supply zone)
    bear_impulses = []
    for i in range(len(historical) - 1):
        candle = historical.iloc[i]
        body = candle["open"] - candle["close"]
        range_candle = candle["high"] - candle["low"]
        
        if body > 0 and body / candle["open"] > min_impulse_size:
            # Strong bearish candle
            supply_zone = (candle["high"], candle["close"])
            bear_impulses.append((i, supply_zone, body))
    
    # Get the most recent fresh zones (not yet tested)
    fresh_demand = None
    fresh_supply = None
    
    if bull_impulses:
        # Find freshest zone (most recent) that price hasn't returned to
        for idx, zone, size in reversed(bull_impulses[-5:]):
            zone_high, zone_low = zone
            # Check if price has returned to this zone since it formed
            subsequent_data = historical.iloc[idx+1:]
            if len(subsequent_data) > 0:
                prices_in_zone = ((subsequent_data["low"] >= zone_low) & 
                                 (subsequent_data["low"] <= zone_high)).any()
                if not prices_in_zone:
                    fresh_demand = zone
                    break
    
    if bear_impulses:
        for idx, zone, size in reversed(bear_impulses[-5:]):
            zone_high, zone_low = zone
            subsequent_data = historical.iloc[idx+1:]
            if len(subsequent_data) > 0:
                prices_in_zone = ((subsequent_data["high"] <= zone_high) & 
                                 (subsequent_data["high"] >= zone_low)).any()
                if not prices_in_zone:
                    fresh_supply = zone
                    break
    
    # Check if current price is in a zone and showing rejection
    if fresh_demand:
        zone_high, zone_low = fresh_demand
        in_demand_zone = curr["low"] >= zone_low and curr["low"] <= zone_high
        bullish_rejection = curr["close"] > curr["open"] and curr["close"] > zone_high
        
        if in_demand_zone and bullish_rejection:
            sl = curr["low"] - (atr * 0.5)
            tp = current_close + (atr * 3.0)
            return StrategyState(
                signal="buy",
                entry_price=current_close,
                sl_price=sl,
                tp_price=tp,
                reason=f"DEMAND ZONE BUY | Zone: {zone_low:.5f}-{zone_high:.5f}",
                atr=atr
            )
    
    if fresh_supply:
        zone_high, zone_low = fresh_supply
        in_supply_zone = curr["high"] <= zone_high and curr["high"] >= zone_low
        bearish_rejection = curr["close"] < curr["open"] and curr["close"] < zone_low
        
        if in_supply_zone and bearish_rejection:
            sl = curr["high"] + (atr * 0.5)
            tp = current_close - (atr * 3.0)
            return StrategyState(
                signal="sell",
                entry_price=current_close,
                sl_price=sl,
                tp_price=tp,
                reason=f"SUPPLY ZONE SELL | Zone: {zone_low:.5f}-{zone_high:.5f}",
                atr=atr
            )
    
    return StrategyState(signal="hold", reason="No supply/demand setup")


# =============================================================================
# STRATEGY 6: SESSION LIQUIDITY SWEEP
# =============================================================================

def session_liquidity_sweep(
    data: pd.DataFrame,
    min_bars: int = 20,
    london_start: int = 8,  # London session start (broker time)
    ny_start: int = 13,     # NY session start (broker time)
    sweep_lookback: int = 5  # Lookback for Asian session highs/lows
) -> StrategyState:
    """
    Session-Based Liquidity Sweep:
    - Identify London/NY session transitions
    - Look for sweeps of Asian session highs/lows
    - Enter on rejection at key levels during session transition
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    if "time" not in data.columns:
        return StrategyState(signal="hold", reason="No time data")
    
    # Get current time
    curr_time = data["time"].iloc[-1]
    if isinstance(curr_time, str):
        curr_time = pd.to_datetime(curr_time)
    
    hour = curr_time.hour
    
    # Only trade during session transitions (first hour of London or NY)
    is_london_open = london_start <= hour < london_start + 1
    is_ny_open = ny_start <= hour < ny_start + 1
    
    if not (is_london_open or is_ny_open):
        return StrategyState(signal="hold", reason=f"Outside session transition (hour: {hour})")
    
    # Get Asian session data (before London open)
    asian_data = data[data["time"].apply(lambda x: pd.to_datetime(x).hour if isinstance(x, str) else x.hour) < london_start]
    
    if len(asian_data) < sweep_lookback:
        return StrategyState(signal="hold", reason="Insufficient Asian session data")
    
    # Get Asian session high/low
    asian_high = asian_data["high"].iloc[-sweep_lookback:].max()
    asian_low = asian_data["low"].iloc[-sweep_lookback:].min()
    
    curr = data.iloc[-1]
    current_close = curr["close"]
    atr = calculate_atr(data, 14)
    
    # Check for sweep of Asian high/low
    swept_high = curr["high"] > asian_high
    swept_low = curr["low"] < asian_low
    
    # Rejection candles
    bearish_rejection = curr["close"] < curr["open"] and swept_high
    bullish_reversal = curr["close"] > curr["open"] and swept_low
    
    session_name = "LONDON" if is_london_open else "NY"
    
    if bullish_reversal:
        sl = curr["low"] - (atr * 0.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SESSION SWEEP BUY | {session_name} | Swept Asian low: {asian_low:.5f}",
            atr=atr
        )
    
    if bearish_rejection:
        sl = curr["high"] + (atr * 0.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SESSION SWEEP SELL | {session_name} | Swept Asian high: {asian_high:.5f}",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason=f"No session sweep | {session_name} opening")


# =============================================================================
# STRATEGY 7: BREAK AND RETEST
# =============================================================================

def break_and_retest_signal(
    data: pd.DataFrame,
    lookback: int = 20,
    min_bars: int = 30,
    retest_threshold: float = 0.002  # How close retest needs to be
) -> StrategyState:
    """
    Break and Retest Strategy:
    - Price breaks above/below a key level
    - Returns to retest that level as support/resistance
    - Shows rejection at the retest level
    - Enter in direction of original breakout
    """
    if len(data) < min_bars + lookback:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    atr = calculate_atr(data, 14)
    
    # Find key levels from recent price action
    recent_data = data.iloc[-lookback-5:-5]  # Older data to find the level
    recent_high = recent_data["high"].max()
    recent_low = recent_data["low"].min()
    
    # Get breakout data (middle section)
    breakout_data = data.iloc[-5:-2]
    
    # Get current (retest) candle
    curr = data.iloc[-1]
    prev = data.iloc[-2]
    current_close = curr["close"]
    
    # Check for bullish break and retest
    # 1. Price broke above recent high
    broke_high = breakout_data["close"].max() > recent_high
    # 2. Now retesting that level as support
    retesting_support = abs(curr["low"] - recent_high) / recent_high < retest_threshold
    # 3. Showing bullish rejection
    bullish_retest = (
        broke_high and
        retesting_support and
        curr["close"] > curr["open"] and
        curr["close"] > recent_high
    )
    
    # Check for bearish break and retest
    # 1. Price broke below recent low
    broke_low = breakout_data["close"].min() < recent_low
    # 2. Now retesting that level as resistance
    retesting_resistance = abs(curr["high"] - recent_low) / recent_low < retest_threshold
    # 3. Showing bearish rejection
    bearish_retest = (
        broke_low and
        retesting_resistance and
        curr["close"] < curr["open"] and
        curr["close"] < recent_low
    )
    
    if bullish_retest:
        sl = curr["low"] - (atr * 0.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"BREAK-RETEST BUY | Support: {recent_high:.5f}",
            atr=atr
        )
    
    if bearish_retest:
        sl = curr["high"] + (atr * 0.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"BREAK-RETEST SELL | Resistance: {recent_low:.5f}",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No break/retest pattern")


# =============================================================================
# STRATEGY 8: FAIR VALUE GAP (FVG)
# =============================================================================

def fair_value_gap_signal(
    data: pd.DataFrame,
    min_bars: int = 20,
    gap_fill_threshold: float = 0.5  # Must fill at least 50% of gap
) -> StrategyState:
    """
    Fair Value Gap Strategy:
    - 3-candle pattern where middle candle creates a gap
    - Bullish FVG: Candle 3's low > Candle 1's high (gap up)
    - Bearish FVG: Candle 3's high < Candle 1's low (gap down)
    - Price often returns to fill the gap
    - Enter when price returns to gap area
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Need at least 3 candles to identify FVG
    if len(data) < 3:
        return StrategyState(signal="hold", reason="Need 3+ candles")
    
    atr = calculate_atr(data, 14)
    
    # Get last 3 candles for FVG detection
    c1 = data.iloc[-3]  # First candle
    c2 = data.iloc[-2]  # Middle (impulse) candle
    c3 = data.iloc[-1]  # Third candle
    
    # Bullish FVG: Strong bullish move, gap between c1 high and c3 low
    # Look for the FVG in recent history
    bullish_fvgs = []
    bearish_fvgs = []
    
    for i in range(len(data) - 3):
        candle1 = data.iloc[i]
        candle2 = data.iloc[i + 1]
        candle3 = data.iloc[i + 2]
        
        # Bullish FVG: c3 low > c1 high (gap up)
        if candle3["low"] > candle1["high"]:
            gap_top = candle3["low"]
            gap_bottom = candle1["high"]
            bullish_fvgs.append((i, gap_bottom, gap_top))
        
        # Bearish FVG: c3 high < c1 low (gap down)
        if candle3["high"] < candle1["low"]:
            gap_top = candle1["low"]
            gap_bottom = candle3["high"]
            bearish_fvgs.append((i, gap_bottom, gap_top))
    
    curr = data.iloc[-1]
    current_close = curr["close"]
    
    # Check if current price is filling a bullish FVG
    for idx, gap_bottom, gap_top in bullish_fvgs[-3:]:  # Check last 3 FVGs
        # Price entering the gap area
        in_gap = curr["low"] <= gap_top and curr["high"] >= gap_bottom
        # Bullish candle showing rejection at gap
        bullish_rejection = curr["close"] > curr["open"] and curr["close"] > gap_bottom
        
        # Only trade fresh FVGs (not too old)
        candles_since_fvg = len(data) - idx - 3
        if candles_since_fvg < 20 and in_gap and bullish_rejection:
            sl = curr["low"] - (atr * 0.5)
            tp = current_close + (atr * 3.0)
            return StrategyState(
                signal="buy",
                entry_price=current_close,
                sl_price=sl,
                tp_price=tp,
                reason=f"FVG BUY | Gap: {gap_bottom:.5f}-{gap_top:.5f}",
                atr=atr
            )
    
    # Check if current price is filling a bearish FVG
    for idx, gap_bottom, gap_top in bearish_fvgs[-3:]:
        # Price entering the gap area
        in_gap = curr["high"] >= gap_bottom and curr["low"] <= gap_top
        # Bearish candle showing rejection at gap
        bearish_rejection = curr["close"] < curr["open"] and curr["close"] < gap_top
        
        candles_since_fvg = len(data) - idx - 3
        if candles_since_fvg < 20 and in_gap and bearish_rejection:
            sl = curr["high"] + (atr * 0.5)
            tp = current_close - (atr * 3.0)
            return StrategyState(
                signal="sell",
                entry_price=current_close,
                sl_price=sl,
                tp_price=tp,
                reason=f"FVG SELL | Gap: {gap_bottom:.5f}-{gap_top:.5f}",
                atr=atr
            )
    
    return StrategyState(signal="hold", reason="No FVG setup")


# =============================================================================
# MASTER STRATEGY SELECTOR
# =============================================================================

STRATEGIES = {
    "liquidity_sweep": liquidity_sweep_signal,
    "sl_hunt": stoploss_hunt_signal,
    "pin_bar": pin_bar_signal,
    "ema9_pullback": ema9_pullback_signal,
    "supply_demand": supply_demand_signal,
    "session_sweep": session_liquidity_sweep,
    "break_retest": break_and_retest_signal,
    "fvg": fair_value_gap_signal,
}


def run_strategy(strategy_name: str, data: pd.DataFrame, **kwargs) -> StrategyState:
    """
    Run a specific strategy by name
    
    Args:
        strategy_name: One of the strategy names in STRATEGIES dict
        data: OHLCV DataFrame
        **kwargs: Additional parameters for the strategy
    
    Returns:
        StrategyState with signal and order details
    """
    if strategy_name not in STRATEGIES:
        return StrategyState(
            signal="hold",
            reason=f"Unknown strategy: {strategy_name}. Available: {list(STRATEGIES.keys())}"
        )
    
    strategy_func = STRATEGIES[strategy_name]
    return strategy_func(data, **kwargs)


if __name__ == "__main__":
    print("VIDEO STRATEGIES - Available Strategies:")
    print("=" * 60)
    for name, func in STRATEGIES.items():
        print(f"  - {name}: {func.__doc__.split(chr(10))[0] if func.__doc__ else 'No description'}")
    print("=" * 60)
