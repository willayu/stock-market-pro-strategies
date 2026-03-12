# Stock Market Pro — 量化策略引擎

缠论 + 技术指标量化回测策略引擎，从 V9 演进到 V18.2。

## 策略版本演进

| 版本 | 核心特性 | 文件 |
|------|----------|------|
| V9   | 基础底分型进场 | `strategy_v9_engine.py` |
| V16  | 缠论底分型 + EMA 趋势过滤 + ATR 动态止损 | `strategy_v16_engine.py` |
| V18  | V16 + 大盘环境锁 (QQQ EMA50) + 向量化信号 | `strategy_v18_engine.py` |
| V18.1| V18 + 性能优化 + 分批出场 | `strategy_v18_1_engine.py` |
| V18.2| V18.1 + 财报避雷针 + Partial Exit PnL 修复 + 整数索引提速 | `strategy_v18_2_engine.py` |

## V18.2 亮点

- **大盘环境锁**: QQQ 收盘价 > EMA50 才允许开仓
- **底分型进场**: 向量化缠论底分型检测 + EMA21/EMA50 金叉确认
- **顶分型出场**: 二卖逻辑 (Top Fractal)
- **分批止盈**: TP1 半仓出场 → 顶分型清仓
- **财报避雷针**: 财报发布日前后 N 天禁止开仓
- **ATR 动态止损**: 基于 ATR 的自适应止损位

## 测试脚本

| 文件 | 说明 |
|------|------|
| `test_v18_1_backtest.py` | V18.1 历史数据回测 |
| `test_v18_2_hist.py` | V18.2 历史数据回测 (NVDA/TSLA/AAPL) |
| `test_v18_2_merton_bridge.py` | V18.2 接入 Merton 跳跃扩散模型压力测试 |

## 文档

- `docs/STRATEGY_V16_README.md` — V16 策略详细说明
- `docs/STRATEGY_V18_README.md` — V18 策略详细说明 (含大盘环境锁)
- `docs/STRATEGY_VERSIONS.md` — V9 → V18.1 完整版本演进
- `docs/strategy-v18-summary.md` — V18 回测总结报告

## 依赖

```
pandas
numpy
```
