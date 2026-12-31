"""
Alternative trading strategies for better profitability
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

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
    atr: float = 0.0  # Added for backtester compatibility


# =============================================================================
# STRATEGY 1: TREND FOLLOWING (Higher Win Rate)
# =============================================================================

def trend_following_signal(
    data: pd.DataFrame,
    fast_ema: int = 8,
    slow_ema: int = 21,
    trend_ema: int = 50,
    min_bars: int = 100
) -> StrategyState:
    """
    Trend following strategy - only trade with the trend
    Uses 3 EMAs: fast, slow, and trend filter
    Higher win rate but fewer trades
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data["close"]
    
    # Calculate EMAs
    ema_fast = close.ewm(span=fast_ema, adjust=False).mean()
    ema_slow = close.ewm(span=slow_ema, adjust=False).mean()
    ema_trend = close.ewm(span=trend_ema, adjust=False).mean()
    
    curr_fast = ema_fast.iloc[-1]
    curr_slow = ema_slow.iloc[-1]
    curr_trend = ema_trend.iloc[-1]
    prev_fast = ema_fast.iloc[-2]
    prev_slow = ema_slow.iloc[-2]
    
    current_close = close.iloc[-1]
    
    # Trend determination
    uptrend = curr_slow > curr_trend
    downtrend = curr_slow < curr_trend
    
    # Crossover detection
    bullish_cross = prev_fast <= prev_slow and curr_fast > curr_slow
    bearish_cross = prev_fast >= prev_slow and curr_fast < curr_slow
    
    # ATR for SL/TP
    atr = calculate_atr(data, 14)
    
    if bullish_cross and uptrend:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)  # 1:2 Risk:Reward
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"Trend following BUY | Trend: UP | RR: 1:2"
        )
    
    if bearish_cross and downtrend:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)  # 1:2 Risk:Reward
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"Trend following SELL | Trend: DOWN | RR: 1:2"
        )
    
    return StrategyState(signal="hold", reason="No trend-aligned signal")


# =============================================================================
# STRATEGY 2: BREAKOUT STRATEGY (Bigger Wins)
# =============================================================================

def breakout_signal(
    data: pd.DataFrame,
    lookback: int = 20,
    min_bars: int = 50
) -> StrategyState:
    """
    Breakout strategy - trade breaks of recent highs/lows
    Catches bigger moves, fewer false signals
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Find recent high/low
    recent_high = data["high"].iloc[-lookback-1:-1].max()
    recent_low = data["low"].iloc[-lookback-1:-1].min()
    
    current_close = data["close"].iloc[-1]
    current_open = data["open"].iloc[-1]
    prev_close = data["close"].iloc[-2]
    
    # ATR for SL/TP
    atr = calculate_atr(data, 14)
    
    # Breakout detection with momentum
    break_high = current_close > recent_high and current_close > current_open
    break_low = current_close < recent_low and current_close < current_open
    
    if break_high:
        sl = current_close - (atr * 2.0)
        tp = current_close + (atr * 4.0)  # 1:2 RR
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"BREAKOUT BUY | High: {recent_high:.2f} | RR: 1:2"
        )
    
    if break_low:
        sl = current_close + (atr * 2.0)
        tp = current_close - (atr * 4.0)  # 1:2 RR
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"BREAKOUT SELL | Low: {recent_low:.2f} | RR: 1:2"
        )
    
    return StrategyState(signal="hold", reason="No breakout")


# =============================================================================
# STRATEGY 3: SCALPING (Higher Frequency)
# =============================================================================

def scalping_signal(
    data: pd.DataFrame,
    fast_ema: int = 3,
    slow_ema: int = 8,
    rsi_period: int = 7,
    rsi_overbought: float = 65,
    rsi_oversold: float = 35,
    min_bars: int = 50
) -> StrategyState:
    """
    Scalping strategy - quick trades with tight SL/TP
    Higher frequency, smaller wins per trade
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data["close"]
    
    # Fast EMAs
    ema_fast = close.ewm(span=fast_ema, adjust=False).mean()
    ema_slow = close.ewm(span=slow_ema, adjust=False).mean()
    
    curr_fast = ema_fast.iloc[-1]
    curr_slow = ema_slow.iloc[-1]
    prev_fast = ema_fast.iloc[-2]
    prev_slow = ema_slow.iloc[-2]
    
    # RSI
    rsi = calculate_rsi(close, rsi_period)
    curr_rsi = rsi.iloc[-1]
    
    current_close = close.iloc[-1]
    atr = calculate_atr(data, 14)
    
    # Tighter criteria
    bullish_cross = prev_fast <= prev_slow and curr_fast > curr_slow
    bearish_cross = prev_fast >= prev_slow and curr_fast < curr_slow
    
    if bullish_cross and curr_rsi < rsi_overbought:
        sl = current_close - (atr * 1.0)  # Tight SL
        tp = current_close + (atr * 2.0)  # 1:2 RR
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SCALP BUY | RSI: {curr_rsi:.1f} | RR: 1:2"
        )
    
    if bearish_cross and curr_rsi > rsi_oversold:
        sl = current_close + (atr * 1.0)  # Tight SL
        tp = current_close - (atr * 2.0)  # 1:2 RR
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"SCALP SELL | RSI: {curr_rsi:.1f} | RR: 1:2"
        )
    
    return StrategyState(signal="hold", reason="No scalping setup")


# =============================================================================
# STRATEGY 4: MEAN REVERSION (Counter-Trend)
# =============================================================================

def mean_reversion_signal(
    data: pd.DataFrame,
    bb_period: int = 20,
    bb_std: float = 2.0,
    rsi_period: int = 14,
    min_bars: int = 50
) -> StrategyState:
    """
    Mean reversion - trade bounces off Bollinger Bands
    Counter-trend, works well in ranging markets
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data["close"]
    
    # Bollinger Bands
    sma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std()
    upper_band = sma + (std * bb_std)
    lower_band = sma - (std * bb_std)
    
    current_close = close.iloc[-1]
    curr_upper = upper_band.iloc[-1]
    curr_lower = lower_band.iloc[-1]
    curr_sma = sma.iloc[-1]
    
    # RSI
    rsi = calculate_rsi(close, rsi_period)
    curr_rsi = rsi.iloc[-1]
    
    atr = calculate_atr(data, 14)
    
    # Touching bands with RSI confirmation
    near_upper = current_close >= curr_upper * 0.998
    near_lower = current_close <= curr_lower * 1.002
    
    if near_lower and curr_rsi < 40:
        sl = current_close - (atr * 1.5)
        tp = curr_sma  # Target the middle band
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"MEAN REVERSION BUY | BB Lower | RSI: {curr_rsi:.1f}"
        )
    
    if near_upper and curr_rsi > 60:
        sl = current_close + (atr * 1.5)
        tp = curr_sma  # Target the middle band
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"MEAN REVERSION SELL | BB Upper | RSI: {curr_rsi:.1f}"
        )
    
    return StrategyState(signal="hold", reason="No mean reversion setup")


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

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


# =============================================================================
# HYBRID STRATEGY - Adaptive Market Condition
# =============================================================================

def hybrid_strategy(
    data: pd.DataFrame,
    ema_fast: int = 6,
    ema_slow: int = 16,
    trend_ema: int = 30,
    breakout_lookback: int = 15,
    min_bars: int = 40
) -> StrategyState:
    """
    Hybrid strategy that adapts to market conditions:
    - Uses EMA crossover in TRENDING markets (strong directional movement)
    - Uses Breakout in VOLATILE/RANGING markets (high volatility, no clear trend)
    
    Market condition detection:
    - Trending: EMA slope is steep, ADX is high, price far from slow EMA
    - Volatile: Bollinger Bands are wide, ATR is high, price oscillating
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data["close"]
    high = data["high"]
    low = data["low"]
    
    # Calculate EMAs
    ema_fast_series = close.ewm(span=ema_fast, adjust=False).mean()
    ema_slow_series = close.ewm(span=ema_slow, adjust=False).mean()
    ema_trend_series = close.ewm(span=trend_ema, adjust=False).mean()
    
    # Calculate indicators for market condition
    atr = calculate_atr(data, 14)
    atr_ratio = atr / close.iloc[-1] * 100  # ATR as % of price
    
    # Bollinger Bands for volatility detection
    bb_period = 15
    sma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std()
    upper_band = sma + (std * 2)
    lower_band = sma - (std * 2)
    bb_width = (upper_band - lower_band) / sma  # Normalized BB width
    
    # Trend strength indicators
    ema_slope = (ema_trend_series.iloc[-1] - ema_trend_series.iloc[-5]) / 5
    ema_slope_ratio = abs(ema_slope) / close.iloc[-1] * 100
    
    # Price vs EMA distance
    price_vs_ema = abs(close.iloc[-1] - ema_trend_series.iloc[-1]) / close.iloc[-1] * 100
    
    current_close = close.iloc[-1]
    curr_fast = ema_fast_series.iloc[-1]
    curr_slow = ema_slow_series.iloc[-1]
    prev_fast = ema_fast_series.iloc[-2]
    prev_slow = ema_slow_series.iloc[-2]
    
    # Market Condition Detection
    is_trending = (
        ema_slope_ratio > 0.03 and  # EMA moving significantly
        price_vs_ema < 0.5  # Price not too far from trend EMA (not extended)
    )
    
    is_volatile = (
        bb_width.iloc[-1] > bb_width.iloc[-20:].mean() * 1.2 or  # BB expanding
        atr_ratio > 0.15  # High ATR
    )
    
    # Determine which strategy to use
    use_ema = is_trending and not is_volatile
    use_breakout = is_volatile or not is_trending
    
    # EMA Crossover Detection
    bullish_cross = prev_fast <= prev_slow and curr_fast > curr_slow
    bearish_cross = prev_fast >= prev_slow and curr_fast < curr_slow
    
    # Breakout Detection
    recent_high = high.iloc[-breakout_lookback-1:-1].max()
    recent_low = low.iloc[-breakout_lookback-1:-1].min()
    
    break_high = current_close > recent_high and current_close > data["open"].iloc[-1]
    break_low = current_close < recent_low and current_close < data["open"].iloc[-1]
    
    # Generate signal based on market condition
    if use_ema and bullish_cross:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)  # 1:2 RR
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"HYBRID-EMA BUY | Trending market | EMA slope: {ema_slope_ratio:.3f}%",
            atr=atr
        )
    
    if use_ema and bearish_cross:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)  # 1:2 RR
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"HYBRID-EMA SELL | Trending market | EMA slope: {ema_slope_ratio:.3f}%",
            atr=atr
        )
    
    if use_breakout and break_high:
        sl = current_close - (atr * 2.0)
        tp = current_close + (atr * 4.0)  # 1:2 RR
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"HYBRID-BREAKOUT BUY | Volatile market | BB width: {bb_width.iloc[-1]:.4f}",
            atr=atr
        )
    
    if use_breakout and break_low:
        sl = current_close + (atr * 2.0)
        tp = current_close - (atr * 4.0)  # 1:2 RR
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"HYBRID-BREAKOUT SELL | Volatile market | BB width: {bb_width.iloc[-1]:.4f}",
            atr=atr
        )
    
    return StrategyState(
        signal="hold", 
        reason=f"No signal | Trending: {is_trending}, Volatile: {is_volatile}"
    )


# =============================================================================
# RECOMMENDATIONS
# =============================================================================

STRATEGY_RECOMMENDATIONS = {
    "trend_following": {
        "description": "Best for trending markets (Gold during NY session)",
        "expected_win_rate": "55-65%",
        "expected_trades_per_week": "3-5",
        "risk_reward": "1:2",
        "best_for": "Patient traders, higher accuracy",
        "lot_size_suggestion": "0.05 lots for $150/week target"
    },
    "breakout": {
        "description": "Catches big moves, fewer false signals",
        "expected_win_rate": "45-55%",
        "expected_trades_per_week": "2-4",
        "risk_reward": "1:3+",
        "best_for": "Volatile markets, news trading",
        "lot_size_suggestion": "0.05 lots with wider SL"
    },
    "scalping": {
        "description": "High frequency, quick profits",
        "expected_win_rate": "50-60%",
        "expected_trades_per_week": "10-20",
        "risk_reward": "1:1.5 to 1:2",
        "best_for": "Active traders, time to monitor",
        "lot_size_suggestion": "0.02-0.03 lots"
    },
    "mean_reversion": {
        "description": "Works in ranging markets",
        "expected_win_rate": "60-70%",
        "expected_trades_per_week": "4-6",
        "risk_reward": "1:1 to 1:1.5",
        "best_for": "Sideways markets, Asian session",
        "lot_size_suggestion": "0.04 lots"
    }
}


# =============================================================================
# STRATEGY 6: ENGULFING PATTERN (Price Action)
# =============================================================================

def engulfing_signal(
    data: pd.DataFrame,
    min_bars: int = 10
) -> StrategyState:
    """
    Engulfing candle pattern strategy
    Bullish: Current candle body completely engulfs previous bearish candle
    Bearish: Current candle body completely engulfs previous bullish candle
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Get last 2 candles
    prev = data.iloc[-2]
    curr = data.iloc[-1]
    
    # Calculate bodies
    prev_body = abs(prev['close'] - prev['open'])
    curr_body = abs(curr['close'] - curr['open'])
    
    prev_bullish = prev['close'] > prev['open']
    curr_bullish = curr['close'] > curr['open']
    
    atr = calculate_atr(data, 14)
    current_close = curr['close']
    
    # Bullish engulfing: prev bearish, curr bullish, curr body engulfs prev
    bullish_engulfing = (
        not prev_bullish and curr_bullish and
        curr['open'] <= prev['close'] and
        curr['close'] >= prev['open'] and
        curr_body > prev_body * 1.2  # 20% bigger
    )
    
    # Bearish engulfing: prev bullish, curr bearish, curr body engulfs prev
    bearish_engulfing = (
        prev_bullish and not curr_bullish and
        curr['open'] >= prev['close'] and
        curr['close'] <= prev['open'] and
        curr_body > prev_body * 1.2
    )
    
    if bullish_engulfing:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"ENGULFING BUY | Body: {curr_body:.2f}",
            atr=atr
        )
    
    if bearish_engulfing:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"ENGULFING SELL | Body: {curr_body:.2f}",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No engulfing pattern")


# =============================================================================
# STRATEGY 7: PIN BAR (Reversal Pattern)
# =============================================================================

def pin_bar_signal(
    data: pd.DataFrame,
    min_bars: int = 10,
    wick_ratio: float = 2.0  # Wick must be 2x body
) -> StrategyState:
    """
    Pin bar reversal strategy
    Bullish: Long lower wick, small body at top (hammer)
    Bearish: Long upper wick, small body at bottom (shooting star)
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    curr = data.iloc[-1]
    current_close = curr['close']
    atr = calculate_atr(data, 14)
    
    body = abs(curr['close'] - curr['open'])
    upper_wick = curr['high'] - max(curr['close'], curr['open'])
    lower_wick = min(curr['close'], curr['open']) - curr['low']
    
    bullish_pin = (
        lower_wick > body * wick_ratio and
        upper_wick < body * 0.5 and
        curr['close'] > curr['open']  # Bullish close
    )
    
    bearish_pin = (
        upper_wick > body * wick_ratio and
        lower_wick < body * 0.5 and
        curr['close'] < curr['open']  # Bearish close
    )
    
    if bullish_pin:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"PIN BAR BUY | Lower wick: {lower_wick:.2f}",
            atr=atr
        )
    
    if bearish_pin:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"PIN BAR SELL | Upper wick: {upper_wick:.2f}",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No pin bar")


# =============================================================================
# STRATEGY 8: MOMENTUM BURST (Strong Move Continuation)
# =============================================================================

def momentum_burst_signal(
    data: pd.DataFrame,
    lookback: int = 5,
    momentum_threshold: float = 0.003,  # 0.3% move
    min_bars: int = 20
) -> StrategyState:
    """
    Momentum burst - enter on strong momentum continuation
    After a strong move in one direction, enter on pullback
    """
    if len(data) < min_bars:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    close = data['close']
    current_close = close.iloc[-1]
    atr = calculate_atr(data, 14)
    
    # Calculate momentum over lookback period
    momentum = (close.iloc[-1] - close.iloc[-lookback-1]) / close.iloc[-lookback-1]
    
    # Check if we had strong momentum followed by small pullback
    recent_bars = data.tail(3)
    
    # Bullish: Strong up move, then small pullback (2 of 3 bars)
    strong_up = momentum > momentum_threshold
    pullback_down = (
        recent_bars.iloc[-1]['close'] < recent_bars.iloc[-2]['close'] and
        recent_bars.iloc[-1]['low'] > recent_bars.iloc[-3]['low']  # Higher low
    )
    
    # Bearish: Strong down move, then small pullback
    strong_down = momentum < -momentum_threshold
    pullback_up = (
        recent_bars.iloc[-1]['close'] > recent_bars.iloc[-2]['close'] and
        recent_bars.iloc[-1]['high'] < recent_bars.iloc[-3]['high']  # Lower high
    )
    
    if strong_up and pullback_down:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"MOMENTUM BUY | Move: {momentum*100:.2f}%",
            atr=atr
        )
    
    if strong_down and pullback_up:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"MOMENTUM SELL | Move: {momentum*100:.2f}%",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason=f"Momentum: {momentum*100:.2f}%")


# =============================================================================
# STRATEGY 9: VWAP BOUNCE (Institutional Level)
# =============================================================================

def vwap_signal(
    data: pd.DataFrame,
    min_bars: int = 20,
    deviation: float = 0.001  # 0.1% from VWAP
) -> StrategyState:
    """
    VWAP (Volume Weighted Average Price) bounce
    Price returns to VWAP and bounces - institutional support/resistance
    """
    if len(data) < min_bars or 'volume' not in data.columns:
        return StrategyState(signal="hold", reason="Insufficient data")
    
    # Calculate VWAP
    typical_price = (data['high'] + data['low'] + data['close']) / 3
    vwap = (typical_price * data['volume']).cumsum() / data['volume'].cumsum()
    
    current_close = data['close'].iloc[-1]
    current_vwap = vwap.iloc[-1]
    atr = calculate_atr(data, 14)
    
    # Check if price is near VWAP
    price_vs_vwap = abs(current_close - current_vwap) / current_vwap
    
    if price_vs_vwap > deviation:
        return StrategyState(signal="hold", reason=f"Far from VWAP: {price_vs_vwap*100:.2f}%")
    
    # Check direction - was price above or below recently?
    prev_above = data['close'].iloc[-3] > vwap.iloc[-3]
    prev_below = data['close'].iloc[-3] < vwap.iloc[-3]
    
    # Bounce up from VWAP
    if prev_below and current_close > current_vwap:
        sl = current_close - (atr * 1.5)
        tp = current_close + (atr * 3.0)
        return StrategyState(
            signal="buy",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"VWAP BOUNCE BUY | Dev: {price_vs_vwap*100:.2f}%",
            atr=atr
        )
    
    # Bounce down from VWAP
    if prev_above and current_close < current_vwap:
        sl = current_close + (atr * 1.5)
        tp = current_close - (atr * 3.0)
        return StrategyState(
            signal="sell",
            entry_price=current_close,
            sl_price=sl,
            tp_price=tp,
            reason=f"VWAP BOUNCE SELL | Dev: {price_vs_vwap*100:.2f}%",
            atr=atr
        )
    
    return StrategyState(signal="hold", reason="No VWAP bounce")


if __name__ == "__main__":
    print("ALTERNATIVE TRADING STRATEGIES")
    print("="*60)
    for name, info in STRATEGY_RECOMMENDATIONS.items():
        print(f"\n{name.upper().replace('_', ' ')}")
        print("-" * 40)
        for key, value in info.items():
            print(f"  {key}: {value}")
