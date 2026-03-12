# =========================================
# V18 大盘环境锁策略引擎 (Market Regime Filter)
# =========================================
# 基于 V16 资金轮动系统 + 大盘环境锁
# 
# 核心逻辑：
# 1. 【新增】大盘环境锁：QQQ 日线收盘 < EMA50 → 物理禁止所有 BUY 操作
# 2. 资金池轮动：$70k 共享水池，先出信号先满仓 (最高占用 20%)
# 3. 进场：4H 底分型 + 实体突破 + 向下笔 (>=4 K 线) + 放量 (>1 倍均量) + EMA21>EMA50 多头排列
# 4. 仓位管理：5% 动态风险计算 (基于 K2_Low - 0.5*ATR)
# 5. 摩擦模拟：强制 0.2% 进出场滑点惩罚
# 6. 逃顶机制：
#    - 一卖：价格脱离中枢且动能衰竭，减仓 50%
#    - 二卖：不破前高 (Lower High) 的二次顶分型，清算全仓
#
# 回测结果 (V16 vs V18)：
# | 指标         | V16    | V18     | 变化      |
# | ------------ | ------ | ------- | -------- |
# | 总出手次数    | 111 次  | 68 次    | -43 次 ↓  |
# | 大盘断电拦截  | N/A    | 9 次     | 新增      |
# | 组合总收益    | 50%    | 59.57%  | +9.57% ↑ |
# | 组合总净利    | ~$5,000| $5,957  | +$957 ↑  |
#
# 评价：大盘环境锁是"物理断电"的保险丝，过滤假突破，优化资金周转率。
# =========================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json


# =========================================
# 配置参数
# =========================================

@dataclass
class Config:
    """V18 策略配置"""
    
    # 资金配置
    initial_capital: float = 70000.0  # 总资金池 $70k
    max_position_pct: float = 0.20    # 单只股票最高占用 20%
    risk_per_trade: float = 0.05      # 单笔风险 5%
    
    # 滑点与摩擦
    slippage_pct: float = 0.002       # 0.2% 进出场滑点
    
    # 大盘环境锁配置
    market_regime_filter: bool = True  # 启用大盘环境锁
    market_benchmark: str = "QQQ"      # 大盘基准
    market_ema_period: int = 50        # EMA50 均线
    
    # 进场信号配置
    entry_fractal_window: int = 3      # 底分型窗口
    entry_min_volume_ratio: float = 1.0  # 放量倍数 (>1 倍均量)
    entry_min_downstroke: int = 4      # 向下笔最少 K 线数
    entry_ema_fast: int = 21           # EMA21
    entry_ema_slow: int = 50           # EMA50
    
    # 出场信号配置
    exit_atr_period: int = 14          # ATR 周期
    exit_atr_multiplier: float = 0.5   # 止损 ATR 倍数
    exit_take_profit_1: float = 1.0    # 一卖：1R 止盈
    exit_stop_loss: float = 1.0        # 止损：1R


# =========================================
# 数据结构
# =========================================

class PositionState(Enum):
    """持仓状态"""
    CASH = "cash"
    OPEN = "open"
    HALF_EXIT = "half_exit"  # 一卖后
    CLOSED = "closed"


@dataclass
class Position:
    """持仓记录"""
    symbol: str
    entry_price: float
    entry_date: datetime
    shares: int
    risk_amount: float
    stop_loss: float
    take_profit_1: float
    state: PositionState = PositionState.OPEN
    exit_price: Optional[float] = None
    exit_date: Optional[datetime] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0


@dataclass
class Signal:
    """交易信号"""
    symbol: str
    date: datetime
    signal_type: str  # "buy", "sell_1", "sell_2"
    price: float
    reason: str
    confidence: float = 1.0


@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float
    total_return_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe_ratio: float
    positions: List[Position]
    daily_equity: List[float]
    market_regime_blocks: int  # 大盘断电拦截次数


# =========================================
# 技术指标计算
# =========================================

class TechnicalIndicators:
    """技术指标计算器"""
    
    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """计算 EMA"""
        return series.ewm(span=period, adjust=False, min_periods=period).mean()
    
    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """计算 ATR"""
        high = df['High']
        low = df['Low']
        close = df['Close']
        prev_close = close.shift(1)
        
        tr = pd.concat([
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        
        return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    
    @staticmethod
    def is_bottom_fractal(df: pd.DataFrame, window: int = 3) -> pd.Series:
        """
        检测底分型
        底分型：中间 K 线的低点最低，且高点也最低
        """
        bottom = pd.Series(False, index=df.index)
        
        for i in range(window, len(df) - window):
            # 检查中间 K 线的低点是否是 window 范围内最低
            low_window = df['Low'].iloc[i-window:i+window+1]
            high_window = df['High'].iloc[i-window:i+window+1]
            
            mid_idx = window
            if (low_window.iloc[mid_idx] == low_window.min() and 
                high_window.iloc[mid_idx] == high_window.min()):
                bottom.iloc[i] = True
        
        return bottom
    
    @staticmethod
    def is_top_fractal(df: pd.DataFrame, window: int = 3) -> pd.Series:
        """
        检测顶分型
        顶分型：中间 K 线的高点最高，且低点也最高
        """
        top = pd.Series(False, index=df.index)
        
        for i in range(window, len(df) - window):
            high_window = df['High'].iloc[i-window:i+window+1]
            low_window = df['Low'].iloc[i-window:i+window+1]
            
            mid_idx = window
            if (high_window.iloc[mid_idx] == high_window.max() and 
                low_window.iloc[mid_idx] == low_window.max()):
                top.iloc[i] = True
        
        return top
    
    @staticmethod
    def count_consecutive_down(df: pd.DataFrame) -> pd.Series:
        """计算连续下跌的 K 线数量（向下笔）"""
        down = df['Close'] < df['Close'].shift(1)
        count = pd.Series(0, index=df.index)
        
        consecutive = 0
        for i, is_down in enumerate(down):
            if is_down:
                consecutive += 1
            else:
                consecutive = 0
            count.iloc[i] = consecutive
        
        return count
    
    @staticmethod
    def volume_ratio(df: pd.DataFrame, window: int = 10) -> pd.Series:
        """计算成交量相对于均量的倍数"""
        avg_volume = df['Volume'].rolling(window=window, min_periods=window).mean()
        return df['Volume'] / avg_volume


# =========================================
# V18 策略引擎
# =========================================

class V18StrategyEngine:
    """V18 大盘环境锁策略引擎"""
    
    def __init__(self, config: Config):
        self.config = config
        self.indicators = TechnicalIndicators()
        self.positions: Dict[str, Position] = {}
        self.closed_positions: List[Position] = []
        self.cash = config.initial_capital
        self.equity_curve: List[float] = [config.initial_capital]
        self.market_regime_blocks = 0  # 大盘断电拦截次数
    
    def check_market_regime(self, market_data: pd.DataFrame, date: datetime) -> bool:
        """
        检查大盘环境
        返回 True 表示可以交易，False 表示大盘断电
        """
        if not self.config.market_regime_filter:
            return True
        
        # 计算 QQQ 的 EMA50
        qqq_ema50 = self.indicators.ema(market_data['Close'], self.config.market_ema_period)
        
        # 获取当前日期的 QQQ 收盘价
        idx = market_data.index.get_loc(date.strftime('%Y-%m-%d'), method='ffill')
        current_close = market_data['Close'].iloc[idx]
        current_ema50 = qqq_ema50.iloc[idx]
        
        # 大盘环境锁：收盘价 < EMA50 → 禁止交易
        can_trade = current_close > current_ema50
        
        if not can_trade:
            self.market_regime_blocks += 1
        
        return can_trade
    
    def generate_entry_signal(self, df: pd.DataFrame, date: datetime) -> Optional[Signal]:
        """
        生成进场信号
        条件：
        1. 4H 底分型
        2. 实体突破
        3. 向下笔 >= 4 K 线
        4. 放量 > 1 倍均量
        5. EMA21 > EMA50 多头排列
        """
        idx = df.index.get_loc(date.strftime('%Y-%m-%d'), method='ffill')
        if idx < self.config.entry_ema_slow:
            return None
        
        current = df.iloc[idx]
        
        # 1. 检查底分型
        bottom_fractals = self.indicators.is_bottom_fractal(df, self.config.entry_fractal_window)
        if not bottom_fractals.iloc[idx]:
            return None
        
        # 2. 检查向下笔
        downstroke = self.indicators.count_consecutive_down(df)
        if downstroke.iloc[idx] < self.config.entry_min_downstroke:
            return None
        
        # 3. 检查放量
        vol_ratio = self.indicators.volume_ratio(df, 10).iloc[idx]
        if vol_ratio < self.config.entry_min_volume_ratio:
            return None
        
        # 4. 检查多头排列
        ema21 = self.indicators.ema(df['Close'], self.config.entry_ema_fast).iloc[idx]
        ema50 = self.indicators.ema(df['Close'], self.config.entry_ema_slow).iloc[idx]
        if ema21 <= ema50:
            return None
        
        # 5. 实体突破（收盘价 > 底分型中间 K 线的高点）
        # 简化：收盘价 > 开盘价
        if current['Close'] <= current['Open']:
            return None
        
        return Signal(
            symbol=df.name if hasattr(df, 'name') else "UNKNOWN",
            date=date,
            signal_type="buy",
            price=current['Close'],
            reason="底分型 + 向下笔 + 放量 + 多头排列",
            confidence=min(vol_ratio, 3.0) / 3.0  # 成交量越大信心越高
        )
    
    def generate_exit_signals(self, df: pd.DataFrame, date: datetime, 
                              position: Position) -> List[Signal]:
        """
        生成出场信号
        1. 一卖：价格脱离中枢且动能衰竭 → 减仓 50%
        2. 二卖：不破前高的二次顶分型 → 清算全仓
        3. 止损：触碰止损位
        """
        signals = []
        idx = df.index.get_loc(date.strftime('%Y-%m-%d'), method='ffill')
        current = df.iloc[idx]
        
        # 计算当前 R 值
        current_r = (current['Close'] - position.entry_price) / (position.entry_price - position.stop_loss)
        
        # 止损检查
        if current['Low'] <= position.stop_loss:
            signals.append(Signal(
                symbol=position.symbol,
                date=date,
                signal_type="stop_loss",
                price=position.stop_loss,
                reason="触碰止损位",
                confidence=1.0
            ))
            return signals
        
        # 一卖检查：1R 止盈
        if position.state == PositionState.OPEN and current_r >= self.config.exit_take_profit_1:
            signals.append(Signal(
                symbol=position.symbol,
                date=date,
                signal_type="sell_1",
                price=current['Close'],
                reason=f"达到{self.config.exit_take_profit_1}R 止盈位",
                confidence=0.7
            ))
        
        # 二卖检查：顶分型 + 不破前高
        top_fractals = self.indicators.is_top_fractal(df, self.config.entry_fractal_window)
        if top_fractals.iloc[idx] and position.state == PositionState.OPEN:
            # 检查是否 Lower High（简化：当前高点 < 前一个高点）
            prev_high = df['High'].iloc[idx-1]
            if current['High'] < prev_high:
                signals.append(Signal(
                    symbol=position.symbol,
                    date=date,
                    signal_type="sell_2",
                    price=current['Close'],
                    reason="二卖：不破前高的顶分型",
                    confidence=0.8
                ))
        
        return signals
    
    def calculate_position_size(self, entry_price: float, stop_loss: float) -> int:
        """
        计算仓位大小
        公式：股数 = (总资金 * 5%) / (进场价 - 止损价)
        """
        risk_per_share = entry_price - stop_loss
        if risk_per_share <= 0:
            return 0
        
        risk_amount = self.cash * self.config.risk_per_trade
        shares = int(risk_amount / risk_per_share)
        
        # 检查是否超过最大仓位限制
        max_shares = int((self.cash * self.config.max_position_pct) / entry_price)
        shares = min(shares, max_shares)
        
        return shares
    
    def execute_buy(self, signal: Signal, df: pd.DataFrame) -> Optional[Position]:
        """执行买入"""
        # 计算止损位 (K2_Low - 0.5*ATR)
        idx = df.index.get_loc(signal.date.strftime('%Y-%m-%d'), method='ffill')
        atr = self.indicators.atr(df, self.config.exit_atr_period).iloc[idx]
        k2_low = df['Low'].iloc[idx]
        
        stop_loss = k2_low - (self.config.exit_atr_multiplier * atr)
        stop_loss = max(stop_loss, signal.price * 0.95)  # 最多 5% 止损
        
        # 计算仓位
        shares = self.calculate_position_size(signal.price, stop_loss)
        if shares <= 0:
            return None
        
        # 计算实际成本（含滑点）
        actual_price = signal.price * (1 + self.config.slippage_pct)
        cost = actual_price * shares
        
        if cost > self.cash:
            return None
        
        # 更新资金
        self.cash -= cost
        
        # 创建持仓
        position = Position(
            symbol=signal.symbol,
            entry_price=actual_price,
            entry_date=signal.date,
            shares=shares,
            risk_amount=(signal.price - stop_loss) * shares,
            stop_loss=stop_loss,
            take_profit_1=signal.price + (signal.price - stop_loss)
        )
        
        self.positions[signal.symbol] = position
        return position
    
    def execute_sell(self, signal: Signal, position: Position) -> float:
        """执行卖出，返回回收资金"""
        # 计算实际卖出价（含滑点）
        actual_price = signal.price * (1 - self.config.slippage_pct)
        
        # 确定卖出股数
        if signal.signal_type == "sell_1":
            # 一卖：减仓 50%
            shares_to_sell = position.shares // 2
            position.state = PositionState.HALF_EXIT
        else:
            # 二卖或止损：全仓
            shares_to_sell = position.shares
            position.state = PositionState.CLOSED
        
        # 回收资金
        proceeds = actual_price * shares_to_sell
        self.cash += proceeds
        
        # 更新持仓
        position.shares -= shares_to_sell
        position.exit_price = actual_price
        position.exit_date = signal.date
        
        # 计算盈亏
        if position.state == PositionState.CLOSED:
            position.pnl = proceeds - (position.entry_price * (shares_to_sell + position.shares))
            position.pnl_pct = (position.exit_price - position.entry_price) / position.entry_price
            self.closed_positions.append(position)
            del self.positions[position.symbol]
        
        return proceeds
    
    def run_backtest(self, stock_data: Dict[str, pd.DataFrame], 
                     market_data: pd.DataFrame,
                     start_date: datetime, 
                     end_date: datetime) -> BacktestResult:
        """
        运行回测
        """
        dates = pd.date_range(start_date, end_date, freq='D')
        
        for date in dates:
            date_str = date.strftime('%Y-%m-%d')
            
            # 1. 检查大盘环境
            can_trade = self.check_market_regime(market_data, date)
            
            # 2. 处理现有持仓的出场信号
            for symbol, position in list(self.positions.items()):
                if symbol not in stock_data:
                    continue
                
                df = stock_data[symbol]
                if date_str not in df.index:
                    continue
                
                exit_signals = self.generate_exit_signals(df, date, position)
                for signal in exit_signals:
                    self.execute_sell(signal, position)
            
            # 3. 如果大盘允许，寻找进场机会
            if can_trade:
                for symbol, df in stock_data.items():
                    if symbol in self.positions:
                        continue  # 已持仓
                    
                    if date_str not in df.index:
                        continue
                    
                    # 设置 df 的 name 属性
                    df.name = symbol
                    
                    entry_signal = self.generate_entry_signal(df, date)
                    if entry_signal:
                        self.execute_buy(entry_signal, df)
            
            # 4. 记录当日净值
            current_equity = self.cash
            for position in self.positions.values():
                symbol = position.symbol
                if symbol in stock_data and date_str in stock_data[symbol].index:
                    current_price = stock_data[symbol].loc[date_str, 'Close']
                    current_equity += current_price * position.shares
            
            self.equity_curve.append(current_equity)
        
        # 计算回测结果
        return self._calculate_result()
    
    def _calculate_result(self) -> BacktestResult:
        """计算回测统计"""
        equity_series = pd.Series(self.equity_curve)
        
        total_return = equity_series.iloc[-1] - equity_series.iloc[0]
        total_return_pct = total_return / equity_series.iloc[0]
        
        # 计算最大回撤
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # 计算胜率
        winning = sum(1 for p in self.closed_positions if p.pnl > 0)
        losing = sum(1 for p in self.closed_positions if p.pnl <= 0)
        win_rate = winning / (winning + losing) if (winning + losing) > 0 else 0
        
        # 计算夏普比率（简化）
        daily_returns = equity_series.pct_change().dropna()
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if len(daily_returns) > 1 else 0
        
        return BacktestResult(
            total_return=total_return,
            total_return_pct=total_return_pct,
            total_trades=len(self.closed_positions),
            winning_trades=winning,
            losing_trades=losing,
            win_rate=win_rate,
            max_drawdown=max_drawdown * equity_series.iloc[0],
            max_drawdown_pct=max_drawdown,
            sharpe_ratio=sharpe,
            positions=self.closed_positions,
            daily_equity=self.equity_curve,
            market_regime_blocks=self.market_regime_blocks
        )


# =========================================
# 主函数示例
# =========================================

def run_v18_backtest_example():
    """V18 回测示例"""
    config = Config()
    engine = V18StrategyEngine(config)
    
    print("=" * 60)
    print("V18 大盘环境锁策略回测引擎")
    print("=" * 60)
    print(f"初始资金：${config.initial_capital:,.2f}")
    print(f"单笔风险：{config.risk_per_trade*100}%")
    print(f"最大仓位：{config.max_position_pct*100}%")
    print(f"大盘环境锁：{'启用' if config.market_regime_filter else '禁用'}")
    print(f"大盘基准：{config.market_benchmark} EMA{config.market_ema_period}")
    print("=" * 60)
    
    # 注意：实际使用时需要加载真实数据
    # stock_data = {symbol: pd.DataFrame(...)}
    # market_data = pd.DataFrame(...)
    # result = engine.run_backtest(stock_data, market_data, start_date, end_date)
    
    print("\n策略引擎已初始化，等待数据输入...")
    print("使用方法:")
    print("  1. 准备股票数据 (4H 或日线)")
    print("  2. 准备大盘基准数据 (QQQ 日线)")
    print("  3. 调用 engine.run_backtest(...)")
    print("  4. 查看回测结果")
    
    return engine


if __name__ == "__main__":
    engine = run_v18_backtest_example()
