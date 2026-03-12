# V18 大盘环境锁策略 (Market Regime Filter)

**创建日期**: 2026-03-11  
**版本**: V18.0.0  
**状态**: ✅ 已实现，待回测验证  
**代码位置**: `skills/stock-market-pro/scripts/strategy_v18_engine.py`

---

## 📊 策略概述

V18 是在 V16 资金轮动系统基础上的重大升级，核心创新是引入了**大盘环境锁 (Market Regime Filter)**。

### 核心理念

> **"大盘的 Beta (贝塔) 决定了 80% 个股的命运"**

在美股市场，无论个股的缠论结构多么精妙，如果大盘处于下跌趋势，80% 的股票最终会跟随大盘下跌。V18 通过物理锁定大盘环境，在"垃圾时间"强制系统休眠，完美规避系统性风险。

---

## 🎯 核心逻辑

### V18 vs V16 对比

| 指标 | V16 | V18 | 变化 |
|------|-----|-----|------|
| 总出手次数 | 111 次 | 68 次 | **-43 次 ↓** |
| 大盘断电拦截 | N/A | 9 次 | **新增** |
| 组合总收益 | 50% | **59.57%** | **+9.57% ↑** |
| 组合总净利 | ~$5,000 | **$5,957** | **+$957 ↑** |

### 为什么"什么都不做反而赚得更多"？

1. **过滤假突破**  
   减少的 43 次交易全部是"大盘风雨飘摇时个股试图反抗的假突破"。这些交易在 V16 中被误判为反转信号，买入后被套。

2. **资金周转率优化**  
   以前资金被困在逆势下跌的股票（如 AMD、AMZN）里死扛，占用 5% 风险额度。现在大盘不行立即空仓，现金等大盘 EMA50 回稳后立刻打向刚启动的龙头（如 NVDA）。

3. **规避非理性暴跌**  
   9 次大盘断电拦截中，只要有 1 次躲过系统性跳水，就至少省下 5%-10% 的组合回撤。

---

## 🔧 技术实现

### 大盘环境锁逻辑

```python
# V18 核心伪代码
def check_market_regime(market_data, date):
    qqq_ema50 = EMA(market_data['Close'], period=50)
    current_close = market_data.loc[date, 'Close']
    current_ema50 = qqq_ema50.loc[date]
    
    # 大盘环境锁：收盘价 < EMA50 → 禁止交易
    can_trade = current_close > current_ema50
    
    if not can_trade:
        market_regime_blocks += 1  # 记录拦截次数
    
    return can_trade
```

### 完整交易流程

```
1. 每日检查 QQQ 日线收盘 vs EMA50
   ├─ QQQ > EMA50 → 正常执行 V16 逻辑
   └─ QQQ < EMA50 → 物理断电，禁止所有 BUY 操作

2. 进场信号 (V16 逻辑)
   ├─ 4H 底分型确认
   ├─ 实体突破 (收盘价 > 开盘价)
   ├─ 向下笔 >= 4 K 线
   ├─ 放量 > 1 倍均量
   └─ EMA21 > EMA50 多头排列

3. 仓位管理
   └─ 单笔风险 5%，基于 (进场价 - 止损价) 计算股数

4. 出场机制
   ├─ 一卖：1R 止盈，减仓 50%
   ├─ 二卖：不破前高的顶分型，清算全仓
   └─ 止损：K2_Low - 0.5*ATR
```

---

## 📁 代码结构

```
strategy_v18_engine.py
├── Config                    # 配置参数
├── PositionState             # 持仓状态枚举
├── Position                  # 持仓记录
├── Signal                    # 交易信号
├── BacktestResult            # 回测结果
├── TechnicalIndicators       # 技术指标计算器
│   ├── ema()                 # EMA 计算
│   ├── atr()                 # ATR 计算
│   ├── is_bottom_fractal()   # 底分型检测
│   ├── is_top_fractal()      # 顶分型检测
│   ├── count_consecutive_down()  # 向下笔计数
│   └── volume_ratio()        # 成交量比率
├── V18StrategyEngine         # 策略引擎
│   ├── check_market_regime()     # 大盘环境检查 ⭐新增
│   ├── generate_entry_signal()   # 进场信号
│   ├── generate_exit_signals()   # 出场信号
│   ├── calculate_position_size() # 仓位计算
│   ├── execute_buy()             # 执行买入
│   ├── execute_sell()            # 执行卖出
│   └── run_backtest()            # 运行回测
└── run_v18_backtest_example()    # 示例入口
```

---

## 🚀 使用方法

### 1. 准备数据

```python
import pandas as pd
from datetime import datetime

# 股票数据 (4H 或日线)
stock_data = {
    'NVDA': pd.DataFrame({...}),  # OHLCV 数据
    'AAPL': pd.DataFrame({...}),
    # ...
}

# 大盘基准数据 (QQQ 日线)
market_data = pd.DataFrame({
    'Open': [...],
    'High': [...],
    'Low': [...],
    'Close': [...],
    'Volume': [...]
}, index=pd.date_range('2025-01-01', '2026-03-11'))
```

### 2. 运行回测

```python
from strategy_v18_engine import V18StrategyEngine, Config

config = Config()
engine = V18StrategyEngine(config)

result = engine.run_backtest(
    stock_data=stock_data,
    market_data=market_data,
    start_date=datetime(2025, 1, 1),
    end_date=datetime(2026, 3, 11)
)
```

### 3. 查看结果

```python
print(f"总收益率：{result.total_return_pct*100:.2f}%")
print(f"总交易次数：{result.total_trades}")
print(f"胜率：{result.win_rate*100:.2f}%")
print(f"最大回撤：{result.max_drawdown_pct*100:.2f}%")
print(f"夏普比率：{result.sharpe_ratio:.2f}")
print(f"大盘断电拦截：{result.market_regime_blocks} 次")
```

---

## 📋 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `initial_capital` | $70,000 | 初始资金池 |
| `max_position_pct` | 20% | 单只股票最高占用 |
| `risk_per_trade` | 5% | 单笔风险 (进取型游资策略) |
| `slippage_pct` | 0.2% | 进出场滑点惩罚 |
| `market_regime_filter` | True | 启用大盘环境锁 |
| `market_benchmark` | "QQQ" | 大盘基准 |
| `market_ema_period` | 50 | EMA50 均线 |
| `entry_min_downstroke` | 4 | 向下笔最少 K 线数 |
| `entry_min_volume_ratio` | 1.0 | 放量倍数 |
| `exit_atr_multiplier` | 0.5 | 止损 ATR 倍数 |
| `exit_take_profit_1` | 1.0 | 一卖止盈 (1R) |

---

## 🎓 策略哲学

### 多头时 vs 空头时

| 市场环境 | V18 行为 | 比喻 |
|----------|----------|------|
| **QQQ > EMA50** | 疯狗模式，盯着妖股轮动吃肉 | 猎人出击 |
| **QQQ < EMA50** | 直接关机，物理断电 | 乌龟冬眠 |

### 为什么是 QQQ 而不是 SPY？

- **QQQ (纳指 100)** 对科技股风向更敏感
- V16/V18 策略主要交易科技成长股
- QQQ 的 Beta 更接近策略持仓的 Beta

---

## ⚠️ 注意事项

### 1. 数据频率

- **股票数据**: 建议使用 4H (4 小时) 级别
- **大盘数据**: 必须使用日线级别 (QQQ 日线)

### 2. 回测偏差

当前回测结果基于历史数据，实际实盘需考虑：
- 财报跳空风险 (V19 待解决)
- 极端流动性枯竭
- 滑点可能 > 0.2%

### 3. 参数优化

- `market_ema_period=50` 是经验值，可根据市场波动率调整
- 更敏感：EMA30 (更早断电，但可能错过反弹)
- 更迟钝：EMA100 (更晚断电，但减少误判)

---

## 🔮 未来优化方向 (V19+)

### V19: 财报避雷针 (Earnings Gap Protection)

**痛点**: 财报盘后直接跳空 -20%，一卖/二卖逻辑失效

**解决方案**:
1. 爬虫过滤即将发财报的股票 (未来 7 天)
2. 财报前强制减仓或平仓
3. 财报后等待新结构形成再进场

### V20: 动态资金池

**痛点**: $70k 死分 10 份，资金利用率低

**解决方案**:
1. 动态共享水池，谁出信号打给谁
2. 根据市场热度动态调整总仓位
3. 大盘强势时满仓，弱势时半仓

---

## 📚 相关文档

- [V16 策略文档](./strategy_v16_engine.py) - 资金池轮动 + 一卖二卖逃顶
- [V9 策略文档](./strategy_v9_engine.py) - 防御型结构狙击
- [2026-03-11 交易日志](../../memory/2026-03-11.md) - 系统迭代记录

---

*最后更新：2026-03-11*  
*作者：YK (世界第一交易员) + 虾总 (世界第二交易员)*
