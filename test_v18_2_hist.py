import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from strategy_v18_2_engine import V18_2_StrategyEngine, Config

def run_historical_test():
    tickers = ['NVDA', 'TSLA', 'AAPL'] # 缩减到3个标的方便看明细
    market_ticker = 'QQQ'
    
    start_date = (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    data = yf.download(tickers + [market_ticker], start=start_date, end=end_date, group_by='ticker', progress=False)
    
    stock_data = {}
    for ticker in tickers:
        df = data[ticker].dropna()
        if not df.empty:
            df.name = ticker
            stock_data[ticker] = df
            
    market_data = data[market_ticker].dropna()
    market_data.name = market_ticker
    
    engine = V18_2_StrategyEngine(Config(initial_capital=70000.0, market_regime_filter=True, earnings_filter_enabled=False))
    
    engine.run_backtest(
        stock_data=stock_data,
        market_data=market_data,
        earnings_calendar={},
        start_date=datetime.strptime(start_date, '%Y-%m-%d'),
        end_date=datetime.strptime(end_date, '%Y-%m-%d')
    )
    
    # 打印交割单
    print("="*60)
    print("V18.2 详细交易记录 (近期20笔)")
    print(f"{'标的':<6} | {'买入日期':<12} | {'卖出日期':<12} | {'买入价':<8} | {'卖出价':<8} | {'盈亏金额':<10} | {'收益率'}")
    print("-" * 75)
    
    # 按卖出日期排序，取最近20笔
    sorted_positions = sorted(engine.closed_positions, key=lambda x: x.exit_date if x.exit_date else x.entry_date)
    for p in sorted_positions[-20:]:
        in_date = p.entry_date.strftime('%Y-%m-%d')
        out_date = p.exit_date.strftime('%Y-%m-%d') if p.exit_date else "N/A"
        print(f"{p.symbol:<6} | {in_date:<12} | {out_date:<12} | ${p.entry_price:<7.2f} | ${p.exit_price:<7.2f} | ${p.pnl:<9.2f} | {p.pnl_pct*100:>6.2f}%")
        
if __name__ == "__main__":
    run_historical_test()