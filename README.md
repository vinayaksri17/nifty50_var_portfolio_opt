# Nifty 50 Portfolio Optimization, VaR & Expected Shortfall Engine

A quantitative risk and portfolio construction framework for Nifty 50 equities combining **Portfolio Optimization** (Max Sharpe, Minimum Variance, Risk Parity, Min-CVaR) with **Value at Risk (VaR)**, **Expected Shortfall (ES / CVaR)**, **Marginal & Component VaR** attribution, and **Kupiec POF** backtesting.

## Features
- **Optimizers:** Max Sharpe (Tangency), Global Minimum Variance (GMV), Equal Risk Contribution (Risk Parity), and Minimum CVaR (Rockafellar-Uryasev).
- **Risk Models:** Historical, Parametric (Gaussian & Cornish-Fisher), and Monte Carlo VaR & Expected Shortfall at 95% and 99% confidence levels.
- **Risk Attribution:** Marginal VaR, Component VaR, and % Risk Contribution per asset.
- **Validation:** Rolling out-of-sample rebalancing backtest (net of transaction costs) + Kupiec Proportion of Failures (POF) VaR exceedance test.

## Setup & Usage
```bash
pip install -r requirements.txt
python run_risk_opt.py
```
