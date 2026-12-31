"""
MT5-like Strategy Tester for Python
Replicates MT5 backtesting engine behavior exactly
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import List, Optional, Dict, Tuple

import pandas as pd
import numpy as np

from src.config import AppConfig, TradeSymbolConfig, load_config
from src.strategy import generate_signal, compute_ema, compute_rsi, compute_atr
from src.strategy_alternatives import breakout_signal, hybrid_strategy
from src.video_strategies import (
    liquidity_sweep_signal,
    stoploss_hunt_signal,
    pin_bar_signal,
    ema9_pullback_signal,
    supply_demand_signal,
    session_liquidity_sweep,
    break_and_retest_signal,
    fair_value_gap_signal,
    StrategyState as VideoStrategyState
)


class OrderType(Enum):
    BUY = 0
    SELL = 1


class PositionType(Enum):
    BUY = 0
    SELL = 1


class DealEntry(Enum):
    IN = 0   # Position open
    OUT = 1  # Position close
    INOUT = 2  # Reversal
    OUT_BY = 3  # Close by opposite position


@dataclass
class Position:
    """Simulates MT5 Position"""
    ticket: int
    symbol: str
    type: PositionType
    volume: float
    price_open: float
    sl: float
    tp: float
    price_current: float = 0.0
    profit: float = 0.0
    time: datetime = field(default_factory=datetime.now)
    magic: int = 0
    comment: str = ""
    
    @property
    def position_type(self) -> str:
        return "BUY" if self.type == PositionType.BUY else "SELL"


@dataclass
class Deal:
    """Simulates MT5 Deal (trade record)"""
    ticket: int
    order: int
    time: datetime
    deal_type: str  # BUY or SELL
    entry: DealEntry
    position_id: int
    volume: float
    price: float
    profit: float = 0.0
    commission: float = 0.0
    swap: float = 0.0
    magic: int = 0
    comment: str = ""


@dataclass
class Order:
    """Simulates MT5 Order"""
    ticket: int
    symbol: str
    order_type: OrderType
    volume: float
    price: float
    sl: float
    tp: float
    time_setup: datetime
    magic: int = 0
    comment: str = ""


@dataclass
class Tick:
    """Simulates MT5 Tick"""
    time: datetime
    bid: float
    ask: float
    last: float = 0.0
    volume: int = 0
    
    @property
    def spread(self) -> float:
        return self.ask - self.bid
    
    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


@dataclass
class BacktestResult:
    """MT5 Strategy Tester style results"""
    total_trades: int
    profitable_trades: int
    losing_trades: int
    win_rate: float
    gross_profit: float
    gross_loss: float
    net_profit: float
    profit_factor: float
    expected_payoff: float
    max_drawdown: float
    max_drawdown_percent: float
    balance: List[Tuple[datetime, float]] = field(default_factory=list)
    equity: List[Tuple[datetime, float]] = field(default_factory=list)
    deals: List[Deal] = field(default_factory=list)
    positions: List[Position] = field(default_factory=list)


class SymbolInfo:
    """Simulates MT5 SymbolInfo"""
    def __init__(self, name: str, point: float = 0.00001, digits: int = 5,
                 contract_size: float = 100000, tick_size: float = 0.00001):
        self.name = name
        self.point = point
        self.digits = digits
        self.trade_contract_size = contract_size
        self.tick_size = tick_size
        
        # Calculate pip size
        if digits in (3, 5):
            self.pip_size = point * 10
        else:
            self.pip_size = point
    
    def get_pip_value(self, lot: float) -> float:
        """Calculate pip value in account currency"""
        return self.trade_contract_size * self.pip_size * lot
    
    def calculate_profit(self, lot: float, price_diff: float) -> float:
        """
        Calculate profit directly from price difference
        For XAUUSD: profit = price_diff * lot * contract_size
        Example: $1.00 move * 0.01 lot * 100 oz = $1.00 profit
        """
        return price_diff * lot * self.trade_contract_size


class MT5Simulator:
    """
    Simulates MT5 trading environment
    Handles order execution, position management, and deal recording
    """
    def __init__(self, symbol: str, symbol_info: SymbolInfo, 
                 magic: int = 20250212, commission_per_lot: float = 0.0):
        self.symbol = symbol
        self.symbol_info = symbol_info
        self.magic = magic
        self.commission_per_lot = commission_per_lot
        
        # Position state
        self.positions: Dict[int, Position] = {}
        self.deals: List[Deal] = []
        self.orders: List[Order] = []
        
        # Ticket counters
        self._position_counter = 100000
        self._deal_counter = 1000000
        self._order_counter = 10000
        
        # Balance tracking
        self.balance = 10000.0  # Starting balance
        self.equity = 10000.0
        self.margin_used = 0.0
        self.balance_history: List[Tuple[datetime, float]] = []
        self.equity_history: List[Tuple[datetime, float]] = []
        
    def _next_position_ticket(self) -> int:
        self._position_counter += 1
        return self._position_counter
    
    def _next_deal_ticket(self) -> int:
        self._deal_counter += 1
        return self._deal_counter
    
    def _next_order_ticket(self) -> int:
        self._order_counter += 1
        return self._order_counter
    
    def get_open_positions(self, magic: Optional[int] = None) -> List[Position]:
        """Get open positions, optionally filtered by magic number"""
        positions = list(self.positions.values())
        if magic is not None:
            positions = [p for p in positions if p.magic == magic]
        return positions
    
    def get_position_by_ticket(self, ticket: int) -> Optional[Position]:
        """Get position by ticket"""
        return self.positions.get(ticket)
    
    def get_deals_history(self) -> List[Deal]:
        """Get all deals (closed trades)"""
        return self.deals.copy()
    
    def calculate_profit(self, position: Position, current_price: Optional[float] = None) -> float:
        """Calculate position profit in account currency - matches MT5 exactly"""
        if current_price is None:
            current_price = position.price_current
            
        if position.type == PositionType.BUY:
            price_diff = current_price - position.price_open
        else:
            price_diff = position.price_open - current_price
            
        # Calculate profit directly: price_diff * volume * contract_size
        # For XAUUSD: $1.00 move * 0.01 lot * 100 oz = $1.00 profit
        profit = self.symbol_info.calculate_profit(position.volume, price_diff)
        
        return profit
    
    def place_market_order(self, action: str, lot: float, sl_price: float, 
                          tp_price: float, tick: Tick) -> Optional[int]:
        """
        Place a market order (simulates OrderSend)
        Returns position ticket or None if failed
        """
        # Check margin (simplified - assumes 1:100 leverage)
        margin_required = lot * 1000  # Simplified margin calc
        if margin_required > self.equity * 100:  # 1:100 leverage
            print(f"[ERROR] Insufficient margin for {lot} lots")
            return None
        
        # Determine order type and entry price
        if action.lower() == "buy":
            order_type = OrderType.BUY
            position_type = PositionType.BUY
            entry_price = tick.ask
        elif action.lower() == "sell":
            order_type = OrderType.SELL
            position_type = PositionType.SELL
            entry_price = tick.bid
        else:
            print(f"[ERROR] Invalid action: {action}")
            return None
        
        # Create order record
        order_ticket = self._next_order_ticket()
        order = Order(
            ticket=order_ticket,
            symbol=self.symbol,
            order_type=order_type,
            volume=lot,
            price=entry_price,
            sl=sl_price,
            tp=tp_price,
            time_setup=tick.time,
            magic=self.magic,
            comment="ema-scalp"
        )
        self.orders.append(order)
        
        # Create position
        position_ticket = self._next_position_ticket()
        position = Position(
            ticket=position_ticket,
            symbol=self.symbol,
            type=position_type,
            volume=lot,
            price_open=entry_price,
            sl=sl_price,
            tp=tp_price,
            price_current=entry_price,
            profit=0.0,
            time=tick.time,
            magic=self.magic,
            comment="ema-scalp"
        )
        self.positions[position_ticket] = position
        
        # Record entry deal
        deal_ticket = self._next_deal_ticket()
        deal = Deal(
            ticket=deal_ticket,
            order=order_ticket,
            time=tick.time,
            deal_type=action.upper(),
            entry=DealEntry.IN,
            position_id=position_ticket,
            volume=lot,
            price=entry_price,
            commission=-self.commission_per_lot * lot,
            magic=self.magic
        )
        self.deals.append(deal)
        
        # Update margin
        self.margin_used += margin_required
        
        print(f"[{tick.time}] [ORDER] {action.upper()} {lot} lots @ {entry_price:.5f} "
              f"SL={sl_price:.5f} TP={tp_price:.5f} Ticket={position_ticket}")
        
        return position_ticket
    
    def close_position(self, ticket: int, tick: Tick, reason: str = "manual") -> bool:
        """Close a position at market price"""
        position = self.positions.get(ticket)
        if position is None:
            print(f"[ERROR] Position {ticket} not found")
            return False
        
        # Determine exit price
        if position.type == PositionType.BUY:
            exit_price = tick.bid
            deal_type = "SELL"
        else:
            exit_price = tick.ask
            deal_type = "BUY"
        
        # Calculate profit
        profit = self.calculate_profit(position, exit_price)
        
        # Update balance
        self.balance += profit
        self.balance -= self.commission_per_lot * position.volume
        
        # Record exit deal
        deal_ticket = self._next_deal_ticket()
        deal = Deal(
            ticket=deal_ticket,
            order=0,  # No order for close
            time=tick.time,
            deal_type=deal_type,
            entry=DealEntry.OUT,
            position_id=ticket,
            volume=position.volume,
            price=exit_price,
            profit=profit,
            commission=-self.commission_per_lot * position.volume,
            magic=self.magic,
            comment=reason
        )
        self.deals.append(deal)
        
        print(f"[{tick.time}] [CLOSE] {position.position_type} {position.volume} lots "
              f"@ {exit_price:.5f} Profit={profit:.2f} Reason={reason}")
        
        # Remove position
        del self.positions[ticket]
        
        return True
    
    def modify_position(self, ticket: int, sl_price: float, tp_price: float) -> bool:
        """Modify position SL/TP"""
        position = self.positions.get(ticket)
        if position is None:
            return False
        
        position.sl = sl_price
        position.tp = tp_price
        
        return True
    
    def update_positions(self, tick: Tick) -> List[Tuple[int, str, float]]:
        """
        Update positions with current price, check SL/TP
        Returns list of (ticket, reason, profit) for closed positions
        """
        closed = []
        
        for ticket, position in list(self.positions.items()):
            # Update current price
            if position.type == PositionType.BUY:
                position.price_current = tick.bid
            else:
                position.price_current = tick.ask
            
            # Recalculate profit
            position.profit = self.calculate_profit(position)
            
            # Check SL
            if position.sl > 0:
                if position.type == PositionType.BUY and tick.bid <= position.sl:
                    self.close_position(ticket, tick, "SL")
                    closed.append((ticket, "SL", position.profit))
                    continue
                elif position.type == PositionType.SELL and tick.ask >= position.sl:
                    self.close_position(ticket, tick, "SL")
                    closed.append((ticket, "SL", position.profit))
                    continue
            
            # Check TP
            if position.tp > 0:
                if position.type == PositionType.BUY and tick.bid >= position.tp:
                    self.close_position(ticket, tick, "TP")
                    closed.append((ticket, "TP", position.profit))
                    continue
                elif position.type == PositionType.SELL and tick.ask <= position.tp:
                    self.close_position(ticket, tick, "TP")
                    closed.append((ticket, "TP", position.profit))
                    continue
        
        # Update equity
        self.equity = self.balance + sum(p.profit for p in self.positions.values())
        
        return closed
    
    def update_history(self, time: datetime):
        """Record balance/equity history"""
        self.balance_history.append((time, self.balance))
        self.equity_history.append((time, self.equity))


class Backtester:
    """
    Main backtesting engine - mimics MT5 Strategy Tester
    """
    def __init__(self, config: AppConfig, symbol: str, 
                 initial_balance: float = 1000.0):
        self.config = config
        self.symbol = symbol
        self.initial_balance = initial_balance
        
        # Get symbol config
        self.symbol_config = self._get_symbol_config()
        
        # Initialize symbol info
        self.symbol_info = self._create_symbol_info()
        
        # Create simulator
        self.simulator = MT5Simulator(
            symbol=symbol,
            symbol_info=self.symbol_info,
            magic=config.trade.magic
        )
        self.simulator.balance = initial_balance
        self.simulator.equity = initial_balance
        
        # Strategy state
        self.last_signal = None
        self.last_trade_signal = None
        
    def _get_symbol_config(self) -> TradeSymbolConfig:
        """Get symbol-specific configuration"""
        override = self.config.trade.per_symbol.get(self.symbol)
        if override is None:
            # Default config
            return TradeSymbolConfig(
                lot=0.01,
                max_spread_pips=50.0,
                sl_pips=150.0,
                tp_pips=150.0,
                sl_mode="atr",
                atr_sl_multiplier=1.5,
                rr_ratio=1.8,
                max_sl_cap_points=400.0
            )
        return override
    
    def _create_symbol_info(self) -> SymbolInfo:
        """Create symbol info based on symbol type"""
        # Check for gold/silver first (before forex check catches XAUUSD)
        if "XAU" in self.symbol or "GOLD" in self.symbol:
            # Gold: typically 2 digits, 0.01 point
            return SymbolInfo(
                name=self.symbol,
                point=0.01,
                digits=2,
                contract_size=100,
                tick_size=0.01
            )
        else:
            # Default
            return SymbolInfo(
                name=self.symbol,
                point=0.00001,
                digits=5,
                contract_size=100000,
                tick_size=0.00001
            )
    
    def _pip_to_price(self, pips: float) -> float:
        """Convert pips to price difference"""
        return pips * self.symbol_info.pip_size
    
    def _get_spread_pips(self, tick: Tick) -> float:
        """Calculate spread in pips"""
        return tick.spread / self.symbol_info.pip_size
    
    def _should_trade(self, spread_pips: float, open_positions: int, tick_time: datetime = None) -> bool:
        """Check if trading conditions are met"""
        if spread_pips > self.symbol_config.max_spread_pips:
            if tick_time:
                print(f"[{tick_time}] ❌ Spread too high: {spread_pips:.1f} > {self.symbol_config.max_spread_pips:.1f} pips")
            return False
        if open_positions >= self.config.trade.max_positions:
            return False
        return True
    
    def is_within_trading_session(self, current_time: datetime, 
                                   session_start_hour: int = 10, session_start_min: int = 0,
                                   session_end_hour: int = 20, session_end_min: int = 0) -> bool:
        """
        Check if current time is within trading session
        Default: 10:00-20:00 (optimized for Headway GMT+3, Nigeria GMT+1)
        """
        # Convert to minutes for easier comparison
        current_minutes = current_time.hour * 60 + current_time.minute
        start_minutes = session_start_hour * 60 + session_start_min
        end_minutes = session_end_hour * 60 + session_end_min
        
        # Handle cases where session spans midnight
        if end_minutes < start_minutes:
            # Session wraps around midnight (e.g., 22:00 - 02:00)
            return (current_minutes >= start_minutes or current_minutes <= end_minutes)
        else:
            # Normal session (e.g., 10:00 - 20:00)
            return (current_minutes >= start_minutes and current_minutes <= end_minutes)
    
    def _build_decision(self, tick: Tick, action: str, atr: float, 
                         use_loss_cap: bool = False, loss_cap: float = -4.0,
                         lot_size: float = None) -> Tuple[float, float]:
        """Calculate SL and TP prices with optional loss cap protection"""
        sl_pips = self.symbol_config.sl_pips
        tp_pips = self.symbol_config.tp_pips
        
        # ATR-based calculation
        if self.symbol_config.sl_mode == "atr" and atr > 0:
            sl_pips_raw = (atr * self.symbol_config.atr_sl_multiplier) / self.symbol_info.pip_size
            
            # Apply max SL cap
            max_sl_pips = (self.symbol_config.max_sl_cap_points * self.symbol_info.point) / self.symbol_info.pip_size
            sl_pips = min(sl_pips_raw, max_sl_pips)
            
            # Calculate TP with RR ratio
            tp_pips = sl_pips * self.symbol_config.rr_ratio
        
        sl_offset = self._pip_to_price(sl_pips)
        tp_offset = self._pip_to_price(tp_pips)
        
        if action == "buy":
            sl = tick.bid - sl_offset
            tp = tick.bid + tp_offset
        else:
            sl = tick.ask + sl_offset
            tp = tick.ask - tp_offset
        
        # Check if SL loss would exceed loss cap
        if use_loss_cap and lot_size:
            entry_price = tick.ask if action == "buy" else tick.bid
            sl_loss = self._calculate_loss(action, entry_price, sl, lot_size)
            
            # If SL loss is greater than loss cap (more negative), use loss cap instead
            if sl_loss < loss_cap:
                # Calculate SL price that would result in exactly loss_cap
                # loss_cap = price_diff * lot * contract_size
                # price_diff = loss_cap / (lot * contract_size)
                price_diff = abs(loss_cap) / (lot_size * self.symbol_info.trade_contract_size)
                
                if action == "buy":
                    sl = entry_price - price_diff
                else:
                    sl = entry_price + price_diff
                
                print(f"[LOSS CAP PROTECTION] SL adjusted from ${sl_loss:.2f} to ${loss_cap:.2f}")
                print(f"                      New SL: {sl:.5f} (was: {tick.bid - sl_offset if action == 'buy' else tick.ask + sl_offset:.5f})")
        
        return sl, tp
    
    def _calculate_loss(self, action: str, entry: float, sl: float, lot: float) -> float:
        """Calculate potential loss from entry to SL"""
        if action == "buy":
            price_diff = sl - entry  # Negative for buy
        else:
            price_diff = entry - sl  # Negative for sell
        
        return price_diff * lot * self.symbol_info.trade_contract_size
    
    def _apply_breakeven(self, tick: Tick):
        """Apply breakeven logic to open positions"""
        if not self.config.breakeven.enabled:
            return
        
        for position in self.simulator.get_open_positions(self.config.trade.magic):
            if position.price_open <= 0 or position.sl <= 0:
                    continue
            
            # Calculate initial risk
            if position.type == PositionType.BUY:
                initial_risk = position.price_open - position.sl
                current_profit_distance = tick.bid - position.price_open
            else:
                initial_risk = position.sl - position.price_open
                current_profit_distance = position.price_open - tick.ask
            
            if initial_risk <= 0:
                    continue
            
            profit_ratio = current_profit_distance / initial_risk
            
            if profit_ratio >= self.config.breakeven.activation_ratio:
                # Check if SL not already at BE
                sl_at_be = abs(position.sl - position.price_open) < (position.price_open * 0.00001)
                
                if not sl_at_be:
                    self.simulator.modify_position(position.ticket, position.price_open, position.tp)
                    print(f"[{tick.time}] [BREAKEVEN] Ticket={position.ticket} "
                          f"ProfitRatio={profit_ratio:.2f} SL moved to {position.price_open:.5f}")
    
    def _apply_profit_cap(self, tick: Tick, profit_cap: float = 5.0, loss_cap: float = -4.0):
        """Apply profit cap and loss cap - close positions when profit/loss thresholds reached"""
        for position in list(self.simulator.get_open_positions(self.config.trade.magic)):
            # Recalculate current profit based on current price
            current_profit = self.simulator.calculate_profit(position, 
                tick.bid if position.type == PositionType.BUY else tick.ask)
            
            if current_profit >= profit_cap:
                print(f"[{tick.time}] 💰 PROFIT CAP: Closing position {position.ticket} "
                      f"with profit ${current_profit:.2f} (cap: ${profit_cap:.2f})")
                self.simulator.close_position(position.ticket, tick, "PROFIT_CAP")
            elif current_profit <= loss_cap:
                print(f"[{tick.time}] 🛑 LOSS CAP: Closing position {position.ticket} "
                      f"with loss ${current_profit:.2f} (cap: ${loss_cap:.2f})")
                self.simulator.close_position(position.ticket, tick, "LOSS_CAP")
    
    def run(self, data: pd.DataFrame, spread_pips: float = 5.0,
            session_start_hour: int = 10, session_start_min: int = 0,
            session_end_hour: int = 20, session_end_min: int = 0,
            strategy: str = "ema", use_profit_cap: bool = True,
            profit_cap: float = 5.0, loss_cap: float = -4.0) -> BacktestResult:
        """
        Run backtest on historical data
        
        Args:
            data: DataFrame with columns: time, open, high, low, close
            spread_pips: Fixed spread in pips (simulated)
            session_start_hour: Trading session start hour (default 10 for Headway GMT+3)
            session_start_min: Trading session start minute
            session_end_hour: Trading session end hour (default 20 for Headway GMT+3)
            session_end_min: Trading session end minute
            strategy: Strategy to use - "ema" (default), "breakout", "hybrid",
                     "liquidity_sweep", "sl_hunt", "pin_bar", "ema9_pullback",
                     "supply_demand", "session_sweep", "break_retest", "fvg"
            use_profit_cap: Enable profit cap (default True)
            profit_cap: Profit cap in $ (default 5.0)
            loss_cap: Loss cap in $ (default -4.0)
        
        Returns:
            BacktestResult with all statistics
        """
        print(f"\n{'='*60}")
        print(f"BACKTEST START: {self.symbol}")
        print(f"Initial Balance: ${self.initial_balance:.2f}")
        print(f"Trading Session: {session_start_hour:02d}:{session_start_min:02d} - {session_end_hour:02d}:{session_end_min:02d}")
        print(f"Data Points: {len(data)}")
        print(f"Date Range: {data['time'].iloc[0]} to {data['time'].iloc[-1]}")
        print(f"{'='*60}\n")
        
        # Ensure required columns
        required = ['time', 'open', 'high', 'low', 'close']
        for col in required:
            if col not in data.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Convert to list of ticks (using close as both bid/ask + spread)
        spread_price = self._pip_to_price(spread_pips)
        
        try:
            for idx in range(len(data)):
                row = data.iloc[idx]
                time = row['time'] if isinstance(row['time'], datetime) else pd.to_datetime(row['time'])
                
                # Create tick (using close as mid price)
                mid_price = row['close']
                tick = Tick(
                    time=time,
                    bid=mid_price - spread_price/2,
                    ask=mid_price + spread_price/2
                )
                
                # Update positions (check SL/TP)
                closed = self.simulator.update_positions(tick)
                
                # Apply breakeven
                self._apply_breakeven(tick)
                
                # Apply profit cap and loss cap - only if enabled
                if use_profit_cap:
                    self._apply_profit_cap(tick, profit_cap=profit_cap, loss_cap=loss_cap)
                
                # Record history
                self.simulator.update_history(time)
                
                # Determine min bars based on strategy
                if strategy.lower() == "hybrid":
                    min_bars_needed = 40
                else:
                    min_bars_needed = self.config.strategy.min_bars
                
                # Skip if not enough data for strategy
                if idx < min_bars_needed:
                    continue
                
                # Get window of data for signal generation
                window = data.iloc[max(0, idx-min_bars_needed):idx+1].copy()
                
                # Generate signal based on selected strategy
                from src.strategy_alternatives import StrategyState as AltStrategyState
                
                if strategy.lower() == "breakout":
                    from src.strategy_alternatives import breakout_signal
                    alt_state = breakout_signal(window, lookback=20, min_bars=50)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "hybrid":
                    from src.strategy_alternatives import hybrid_strategy
                    alt_state = hybrid_strategy(window, min_bars=40)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "engulfing":
                    from src.strategy_alternatives import engulfing_signal
                    alt_state = engulfing_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "pin_bar":
                    from src.strategy_alternatives import pin_bar_signal
                    alt_state = pin_bar_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "momentum":
                    from src.strategy_alternatives import momentum_burst_signal
                    alt_state = momentum_burst_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "vwap":
                    from src.strategy_alternatives import vwap_signal
                    alt_state = vwap_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "liquidity_sweep":
                    alt_state = liquidity_sweep_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "sl_hunt":
                    alt_state = stoploss_hunt_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "pin_bar":
                    alt_state = pin_bar_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "ema9_pullback":
                    alt_state = ema9_pullback_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "supply_demand":
                    alt_state = supply_demand_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "session_sweep":
                    alt_state = session_liquidity_sweep(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "break_retest":
                    alt_state = break_and_retest_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                elif strategy.lower() == "fvg":
                    alt_state = fair_value_gap_signal(window)
                    state = AltStrategyState(
                        signal=alt_state.signal,
                        entry_price=alt_state.entry_price,
                        sl_price=alt_state.sl_price,
                        tp_price=alt_state.tp_price,
                        reason=alt_state.reason,
                        atr=alt_state.atr
                    )
                else:
                    # Default EMA strategy
                    state = generate_signal(
                        window,
                        self.config.strategy.ema_fast,
                        self.config.strategy.ema_slow,
                        self.config.strategy.min_bars,
                        self.config.strategy.allow_short,
                        self.config.strategy.entry_delay_bars,
                        self.config.strategy.use_rsi,
                        self.config.strategy.rsi_period,
                        self.config.strategy.rsi_overbought,
                        self.config.strategy.rsi_oversold,
                        self.config.strategy.use_atr,
                        self.config.strategy.atr_period,
                        self.config.strategy.atr_min_thresholds.get(
                            self.symbol,
                            self.config.strategy.atr_min_threshold
                        ),
                    )
                
                # Get open positions count
                open_positions = len(self.simulator.get_open_positions(self.config.trade.magic))
                
                # Check spread
                current_spread = self._get_spread_pips(tick)
                
                if not self._should_trade(current_spread, open_positions, time):
                    continue
                
                # Check for signal
                if state.signal == "hold":
                    if idx % 100 == 0:  # Print every 100 bars for debugging
                        if strategy.lower() in ["breakout", "hybrid", "liquidity_sweep", 
                                                "sl_hunt", "pin_bar", "ema9_pullback",
                                                "supply_demand", "session_sweep", 
                                                "break_retest", "fvg"]:
                            print(f"[{time}] Signal: HOLD | Strategy: {strategy.upper()} | Reason: {state.reason}")
                        else:
                            print(f"[{time}] Signal: HOLD | EMA Fast: {state.ema_fast:.2f} | EMA Slow: {state.ema_slow:.2f} | Reason: {state.reason}")
                    continue
                
                if strategy.lower() in ["breakout", "hybrid", "liquidity_sweep", 
                                          "sl_hunt", "pin_bar", "ema9_pullback",
                                          "supply_demand", "session_sweep", 
                                          "break_retest", "fvg"]:
                    print(f"\n[{time}] 🎯 {strategy.upper().replace('_', ' ')} SIGNAL: {state.signal.upper()}")
                    print(f"         Reason: {state.reason}")
                else:
                    print(f"\n[{time}] 🎯 EMA SIGNAL: {state.signal.upper()} | EMA Fast: {state.ema_fast:.2f} | EMA Slow: {state.ema_slow:.2f} | RSI: {state.rsi:.1f} | ATR: {state.atr:.5f}")
                    print(f"         Reason: {state.reason}")
                
                # Check trading session
                if not self.is_within_trading_session(time, session_start_hour, session_start_min, 
                                                       session_end_hour, session_end_min):
                    print(f"         ⏰ OUTSIDE SESSION ({session_start_hour:02d}:{session_start_min:02d}-{session_end_hour:02d}:{session_end_min:02d}) - Signal ignored")
                    continue
                
                # Build decision - use strategy SL/TP if provided (breakout/hybrid), otherwise calculate
                if strategy.lower() in ["breakout", "hybrid"] and state.sl_price > 0 and state.tp_price > 0:
                    sl, tp = state.sl_price, state.tp_price
                else:
                    sl, tp = self._build_decision(
                        tick, state.signal, state.atr, 
                        use_loss_cap=use_profit_cap,
                        loss_cap=loss_cap,
                        lot_size=self.symbol_config.lot
                    )
                
                # Place order
                ticket = self.simulator.place_market_order(
                    action=state.signal,
                    lot=self.symbol_config.lot,
                    sl_price=sl,
                    tp_price=tp,
                    tick=tick
                )
        
        except KeyboardInterrupt:
            print(f"\n\n{'='*60}")
            print("⚠️  BACKTEST INTERRUPTED BY USER")
            print(f"{'='*60}")
            print(f"Processed {idx} bars out of {len(data)}")
            print("Closing open positions and generating report...")
            
            # Close positions at current price
            current_row = data.iloc[idx]
            current_time = current_row['time'] if isinstance(current_row['time'], datetime) else pd.to_datetime(current_row['time'])
            current_mid = current_row['close']
            current_tick = Tick(
                time=current_time,
                bid=current_mid - spread_price/2,
                ask=current_mid + spread_price/2
            )
            
            for position in list(self.simulator.get_open_positions(self.config.trade.magic)):
                self.simulator.close_position(position.ticket, current_tick, "USER_INTERRUPT")
        
        except Exception as e:
            print(f"\n\n{'='*60}")
            print(f"❌ ERROR DURING BACKTEST: {e}")
            print(f"{'='*60}")
            print(f"Processed {idx if 'idx' in locals() else 'N/A'} bars out of {len(data)}")
            import traceback
            traceback.print_exc()
            raise
        
        finally:
            # Always show metrics, even if interrupted
            print(f"\n{'='*60}")
            print("BACKTEST SUMMARY")
            print(f"{'='*60}")
            print(f"Total data bars processed: {idx if 'idx' in locals() else len(data)}")
            print(f"Final balance: ${self.simulator.balance:.2f}")
            print(f"Open positions at end: {len(self.simulator.get_open_positions(self.config.trade.magic))}")
            print(f"Total deals: {len(self.simulator.get_deals_history())}")
            
            # Calculate and return results
            return self._calculate_results()
    
    def _calculate_results(self) -> BacktestResult:
        """Calculate backtest statistics like MT5"""
        deals = self.simulator.get_deals_history()
        
        # Filter to exit deals (where profit is recorded)
        exit_deals = [d for d in deals if d.entry == DealEntry.OUT]
        
        if not exit_deals:
            print("\n[WARNING] No trades executed during backtest")
            print("Possible reasons:")
            print("  - Not enough data (need at least min_bars from config)")
            print("  - No trading signals generated")
            print("  - Spread too high (check max_spread_pips in config)")
            print("  - Session filters blocking all trades")
            result = BacktestResult(
                total_trades=0,
                profitable_trades=0,
                losing_trades=0,
                win_rate=0.0,
                gross_profit=0.0,
                gross_loss=0.0,
                net_profit=0.0,
                profit_factor=0.0,
                expected_payoff=0.0,
                max_drawdown=0.0,
                max_drawdown_percent=0.0,
                balance=self.simulator.balance_history,
                equity=self.simulator.equity_history,
                deals=deals,
                positions=[]
            )
            self._print_report(result)
            return result
        
        # Calculate statistics
        profits = [d.profit for d in exit_deals]
        gross_profit = sum(p for p in profits if p > 0)
        gross_loss = sum(p for p in profits if p < 0)
        net_profit = sum(profits)
        
        winning_trades = len([p for p in profits if p > 0])
        losing_trades = len([p for p in profits if p < 0])
        total_trades = len(exit_deals)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
        
        profit_factor = abs(gross_profit / gross_loss) if gross_loss != 0 else float('inf')
        expected_payoff = net_profit / total_trades if total_trades > 0 else 0.0
        
        # Calculate max drawdown
        max_drawdown = 0.0
        max_drawdown_percent = 0.0
        peak = self.initial_balance
        
        for time, balance in self.simulator.balance_history:
            if balance > peak:
                peak = balance
            drawdown = peak - balance
            drawdown_pct = (drawdown / peak) * 100 if peak > 0 else 0
            
            if drawdown > max_drawdown:
                max_drawdown = drawdown
            if drawdown_pct > max_drawdown_percent:
                max_drawdown_percent = drawdown_pct
        
        result = BacktestResult(
            total_trades=total_trades,
            profitable_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            net_profit=net_profit,
            profit_factor=profit_factor,
            expected_payoff=expected_payoff,
            max_drawdown=max_drawdown,
            max_drawdown_percent=max_drawdown_percent,
            balance=self.simulator.balance_history,
            equity=self.simulator.equity_history,
            deals=deals,
            positions=self.simulator.get_open_positions()
        )
        
        self._print_report(result)
        
        return result
    
    def _print_report(self, result: BacktestResult):
        """Print MT5-style backtest report"""
        print(f"\n{'='*60}")
        print("BACKTEST RESULTS")
        print(f"{'='*60}")
        print(f"Total Trades:           {result.total_trades}")
        print(f"Winning Trades:         {result.profitable_trades}")
        print(f"Losing Trades:          {result.losing_trades}")
        print(f"Win Rate:               {result.win_rate*100:.2f}%")
        print(f"Gross Profit:           ${result.gross_profit:,.2f}")
        print(f"Gross Loss:             ${result.gross_loss:,.2f}")
        print(f"Net Profit:             ${result.net_profit:,.2f}")
        print(f"Profit Factor:          {result.profit_factor:.2f}")
        print(f"Expected Payoff:        ${result.expected_payoff:.2f}")
        print(f"Max Drawdown:           ${result.max_drawdown:,.2f}")
        print(f"Max Drawdown %:         {result.max_drawdown_percent:.2f}%")
        print(f"Final Balance:          ${self.simulator.balance:,.2f}")
        print(f"{'='*60}\n")


def run_backtest(
    symbol: str = "XAUUSD",
    data_path: Optional[str] = None,
    config_path: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    spread_pips: float = 5.0,
    initial_balance: float = 10000.0,
    session_start_hour: int = 10,
    session_start_min: int = 0,
    session_end_hour: int = 20,
    session_end_min: int = 0,
    strategy: str = "ema",
    use_profit_cap: bool = True,
    profit_cap: float = 5.0,
    loss_cap: float = -4.0
) -> BacktestResult:
    """
    Run a backtest with the given parameters
    
    Example:
        result = run_backtest(
            symbol="XAUUSD",
            data_path="data/XAUUSD_M5.csv",
            start_date="2024-01-01",
            end_date="2024-12-31",
            spread_pips=5.0
        )
    """
    # Load config
    if config_path:
        config = load_config(Path(config_path))
    else:
        config = load_config()
    
    # Load data
    if data_path is None:
        raise ValueError("Must provide data_path")
    
    data = pd.read_csv(data_path)
    
    # Ensure time column exists
    if 'time' not in data.columns:
        # Try to parse from other columns
        if 'datetime' in data.columns:
            data['time'] = pd.to_datetime(data['datetime'])
        elif 'Date' in data.columns and 'Time' in data.columns:
            data['time'] = pd.to_datetime(data['Date'] + ' ' + data['Time'])
        else:
            raise ValueError("Data must have 'time' column")
    else:
        data['time'] = pd.to_datetime(data['time'], utc=True)
    
    # Filter by date range
    if start_date:
        start_dt = pd.to_datetime(start_date, utc=True)
        data = data[data['time'] >= start_dt]
    if end_date:
        end_dt = pd.to_datetime(end_date, utc=True)
        data = data[data['time'] <= end_dt]
    
    if len(data) == 0:
        raise ValueError("No data after filtering")
    
    # Create backtester and run
    backtester = Backtester(config, symbol, initial_balance)
    result = backtester.run(data, spread_pips, 
                            session_start_hour, session_start_min,
                            session_end_hour, session_end_min,
                            strategy, use_profit_cap, profit_cap, loss_cap)
    
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MT5-style Backtester")
    parser.add_argument("--symbol", default="XAUUSD", help="Symbol to backtest")
    parser.add_argument("--data", required=True, help="Path to CSV data file")
    parser.add_argument("--config", help="Path to config.yaml")
    parser.add_argument("--start", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", help="End date (YYYY-MM-DD)")
    parser.add_argument("--spread", type=float, default=5.0, help="Spread in pips")
    parser.add_argument("--balance", type=float, default=10000.0, help="Initial balance")
    parser.add_argument("--session-start", type=int, default=10, help="Session start hour (0-23)")
    parser.add_argument("--session-end", type=int, default=20, help="Session end hour (0-23)")
    
    args = parser.parse_args()
    
    result = run_backtest(
        symbol=args.symbol,
        data_path=args.data,
        config_path=args.config,
        start_date=args.start,
        end_date=args.end,
        spread_pips=args.spread,
        initial_balance=args.balance,
        session_start_hour=args.session_start,
        session_end_hour=args.session_end
    )
    
    # Explicitly print final summary when run from command line
    print("\n" + "="*60)
    print("BACKTEST COMPLETE - FINAL SUMMARY")
    print("="*60)
    print(f"Total Trades:      {result.total_trades}")
    print(f"Win Rate:          {result.win_rate*100:.1f}%")
    print(f"Net Profit:        ${result.net_profit:,.2f}")
    print(f"Profit Factor:     {result.profit_factor:.2f}")
    print(f"Max Drawdown:      ${result.max_drawdown:,.2f} ({result.max_drawdown_percent:.2f}%)")
    print(f"Final Balance:     ${result.balance[-1][1] if result.balance else args.balance:,.2f}")
    print("="*60)
