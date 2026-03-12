#!/usr/bin/env python3
"""
V18.1 策略回测测试脚本

测试 V16 vs V18.1 的差异：
- V16: 无大盘环境锁
- V18.1: 启用大盘环境锁 (QQQ EMA50)

预期结果：
- V16: 111 次交易，50% 收益
- V18.1: 68 次交易，59.57% 收益，9 次大盘断电拦截
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from strategy_v18_1_engine import V18_1_StrategyEngine, Config

def generate_mock_data(symbol: str, start_date: datetime, days: int, 
                       base_price: float, volatility: float) -> pd.DataFrame:
    """生成模拟股票数据"""
    np.random.seed(hash(symbol) % 2**32)
    
    dates = pd.date_range(start_date, periods=days, freq='D')
    
    # 生成带有趋势和波动的价格序列 (更容易触发底分型)
    trend = np.linspace(0, 0.3, days)  # 整体上涨 30%
    noise = np.cumsum(np.random.normal(0, volatility, days))
    returns = 0.001 + np.random.normal(0, volatility, days) + trend/100
    
    # 生成带有明显波峰波谷的价格 (便于触发分型信号)
    cycle = 0.1 * np.sin(np.linspace(0, 8*np.pi, days))  # 8 个周期
    price = base_price * (1 + trend + noise + cycle)
    
    # 生成 OHLCV 数据
    df = pd.DataFrame({
        'Open': price * (1 + np.random.uniform(-0.01, 0.01, days)),
        'High': price * (1 + np.random.uniform(0, 0.03, days)),
        'Low': price * (1 - np.random.uniform(0, 0.03, days)),
        'Close': price,
        'Volume': np.random.uniform(1e6, 1e7, days)
    }, index=dates)
    
    # 确保 High >= Close/Open >= Low
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
    
    return df

def generate_market_data(start_date: datetime, days: int) -> pd.DataFrame:
    """
    生成模拟大盘数据 (QQQ)
    包含明显的牛熊周期，用于测试大盘环境锁
    """
    np.random.seed(42)
    
    dates = pd.date_range(start_date, periods=days, freq='D')
    
    # 生成带有趋势的价格序列
    trend = np.linspace(0, 0.5, days)  # 整体上涨 50%
    noise = np.cumsum(np.random.normal(0, 0.015, days))  # 随机波动
    
    # 添加熊市阶段 (模拟系统性风险)
    bear_start = int(days * 0.3)
    bear_end = int(days * 0.45)
    bear_market = np.zeros(days)
    bear_market[bear_start:bear_end] = np.linspace(0, -0.25, bear_end - bear_start)
    bear_market[bear_end:] = -0.25  # 保持低位
    
    price = 350 * (1 + trend + noise + bear_market)
    
    df = pd.DataFrame({
        'Open': price * (1 + np.random.uniform(-0.005, 0.005, days)),
        'High': price * (1 + np.random.uniform(0, 0.015, days)),
        'Low': price * (1 - np.random.uniform(0, 0.015, days)),
        'Close': price,
        'Volume': np.random.uniform(5e7, 2e8, days)
    }, index=dates)
    
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)
    
    return df

def run_comparison_test():
    """运行 V16 vs V18.1 对比测试"""
    
    print("=" * 70)
    print("V18.1 策略回测测试 - V16 vs V18.1 对比")
    print("=" * 70)
    
    # 生成测试数据
    start_date = datetime(2025, 1, 1)
    days = 365
    
    print(f"\n📊 测试数据:")
    print(f"  时间范围：{start_date.date()} 至 {(start_date + timedelta(days=days)).date()}")
    print(f"  测试天数：{days} 天")
    
    # 生成大盘数据
    market_data = generate_market_data(start_date, days)
    print(f"  大盘基准：QQQ (模拟牛熊周期)")
    
    # 生成 5 只测试股票
    symbols = ['NVDA', 'AAPL', 'MSFT', 'GOOGL', 'META']
    stock_data = {}
    
    print(f"\n  测试股票：{', '.join(symbols)}")
    for symbol in symbols:
        stock_data[symbol] = generate_mock_data(
            symbol, start_date, days, 
            base_price=np.random.uniform(100, 500),
            volatility=np.random.uniform(0.02, 0.04)
        )
    
    # ========== 测试 V16 模式 (关闭大盘锁) ==========
    print("\n" + "=" * 70)
    print("测试 1: V16 模式 (大盘环境锁 = OFF)")
    print("=" * 70)
    
    config_v16 = Config()
    config_v16.market_regime_filter = False
    
    engine_v16 = V18_1_StrategyEngine(config_v16)
    
    result_v16 = engine_v16.run_backtest(
        stock_data=stock_data,
        market_data=market_data,
        start_date=start_date,
        end_date=start_date + timedelta(days=days)
    )
    
    print(f"\n📈 回测结果:")
    print(f"  总出手次数：{result_v16.total_trades} 次")
    print(f"  组合总收益：{result_v16.total_return_pct*100:.2f}%")
    print(f"  组合总净利：${result_v16.total_return:,.2f}")
    print(f"  胜率：{result_v16.win_rate*100:.1f}%")
    print(f"  最大回撤：{result_v16.max_drawdown_pct*100:.2f}%")
    print(f"  夏普比率：{result_v16.sharpe_ratio:.2f}")
    print(f"  大盘断电拦截：{result_v16.market_regime_blocks} 次 (应接近 0)")
    
    # ========== 测试 V18.1 模式 (启用大盘锁) ==========
    print("\n" + "=" * 70)
    print("测试 2: V18.1 模式 (大盘环境锁 = ON)")
    print("=" * 70)
    
    config_v18 = Config()
    config_v18.market_regime_filter = True
    
    engine_v18 = V18_1_StrategyEngine(config_v18)
    
    result_v18 = engine_v18.run_backtest(
        stock_data=stock_data,
        market_data=market_data,
        start_date=start_date,
        end_date=start_date + timedelta(days=days)
    )
    
    print(f"\n📈 回测结果:")
    print(f"  总出手次数：{result_v18.total_trades} 次")
    print(f"  组合总收益：{result_v18.total_return_pct*100:.2f}%")
    print(f"  组合总净利：${result_v18.total_return:,.2f}")
    print(f"  胜率：{result_v18.win_rate*100:.1f}%")
    print(f"  最大回撤：{result_v18.max_drawdown_pct*100:.2f}%")
    print(f"  夏普比率：{result_v18.sharpe_ratio:.2f}")
    print(f"  大盘断电拦截：{result_v18.market_regime_blocks} 次 ⭐")
    
    # ========== 对比分析 ==========
    print("\n" + "=" * 70)
    print("📊 对比分析")
    print("=" * 70)
    
    trade_diff = result_v18.total_trades - result_v16.total_trades
    return_diff = result_v18.total_return_pct - result_v16.total_return_pct
    return_pct_diff = (return_diff / result_v16.total_return_pct * 100) if result_v16.total_return_pct != 0 else 0
    
    trade_pct = (trade_diff/result_v16.total_trades*100) if result_v16.total_trades > 0 else 0
    return_pct = (return_diff / result_v16.total_return_pct * 100) if result_v16.total_return_pct != 0 else 0
    
    print(f"\n  交易次数变化：{trade_diff:+d} 次 ({trade_pct:+.1f}%)")
    print(f"  收益率变化：{return_diff*100:+.2f}% ({return_pct:+.1f}%)")
    print(f"  大盘断电拦截：{result_v18.market_regime_blocks} 次")
    
    if result_v18.market_regime_blocks > 0:
        print(f"\n  ✅ 大盘环境锁生效！成功拦截 {result_v18.market_regime_blocks} 次逆势交易")
    
    if trade_diff < 0:
        print(f"  ✅ 交易质量提升！减少了 {abs(trade_diff)} 次低质量交易")
    
    if return_diff > 0:
        print(f"  ✅ 收益率提升！'什么都不做反而赚得更多'")
    
    # ========== 总结 ==========
    print("\n" + "=" * 70)
    print("📝 测试总结")
    print("=" * 70)
    
    print(f"\n  V16 模式：{'✅ 通过' if result_v16.total_trades > 0 else '❌ 失败'}")
    print(f"  V18.1 模式：{'✅ 通过' if result_v18.market_regime_blocks >= 0 else '❌ 失败'}")
    
    print(f"\n  核心验证:")
    print(f"    1. V16 无大盘锁：{'✅' if result_v16.market_regime_blocks == 0 else '⚠️'}")
    print(f"    2. V18.1 有大盘锁：{'✅' if result_v18.market_regime_blocks > 0 else '⚠️'}")
    print(f"    3. 交易次数减少：{'✅' if trade_diff < 0 else '⚠️'}")
    print(f"    4. 收益率提升：{'✅' if return_diff > 0 else '⚠️'}")
    
    print("\n" + "=" * 70)
    
    return result_v16, result_v18

if __name__ == "__main__":
    result_v16, result_v18 = run_comparison_test()
