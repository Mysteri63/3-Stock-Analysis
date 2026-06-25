import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tabulate import tabulate 
#Tickers & other inputs
TICKERS = ['AIR.NZ', 'ERD.NZ', 'FPH.NZ']
START = '2021-01-01'
END = '2026-06-24'
rf_RATE = 0.045
#----------------
#Pulling Data
data = yf.download(TICKERS, start= START, end= END)['Close']
#Making it uniform
returns = data.pct_change().dropna()
#Interpretable Data
ann_returns = returns.mean() * 252
ann_vol = returns.std() * (252 ** 0.5)
sharpe = (ann_returns - rf_RATE) / ann_vol
#Table formatting 
metrics = pd.DataFrame({
    'Ann. Return' : ann_returns.map('{:.2%}'.format),
    'Ann. Volatility' : ann_vol.map('{:.2%}'.format),
    'Sharpe Ratio' : sharpe.map('{:.2f}'.format)
})
print('\n=== Portfolio Metrics ===')
print(tabulate(metrics, headers='keys', tablefmt='rounded_outline'))
#Chart format
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Portfolio Analysis', fontsize=14, fontweight='bold')
#Chart 1
((1 + returns).cumprod() - 1).plot(ax=axes[0])
axes[0].set_title('Cumulative Returns')
axes[0].set_ylabel('Return')
axes[0].set_xlabel('Date')
axes[0].axhline(0, color='black', linewidth=0.8, linestyle='--')
#Sharpe Chart
colors = ['green' if x > 0 else 'red' for x in sharpe]
sharpe.plot(kind='bar', ax=axes[1], color=colors, edgecolor='black', width=0.5)
axes[1].set_title('Sharpe Ratio')
axes[1].set_ylabel('Sharpe')
axes[1].set_xlabel('')
axes[1].axhline(0, color='black', linewidth=0.8)
axes[1].tick_params(axis='x', rotation=0)
#Correl Heatmap
sns.heatmap(
    returns.corr(),
    ax=axes[2],
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    vmin=-1, vmax= 1, 
    square=True, 
    linewidths=0.5
)
axes[2].set_title('Return Correlation')
#Output
plt.tight_layout()
plt.savefig('portfolio_analysis2.png', dpi=150, bbox_inches='tight')
plt.show()
#END!