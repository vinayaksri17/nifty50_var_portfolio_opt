# Nifty 50 Portfolio Optimization, VaR & Expected Shortfall Engine

Can a portfolio of large Indian shares be built to a risk target, and is the risk forecast right?

The engine builds four portfolios from 20 Nifty 50 shares (max Sharpe, minimum variance, risk parity and minimum CVaR), forecasts their Value at Risk, and checks the forecasts against what happened.

## Results, January 2021 to December 2025 (1,234 trading days, after costs)

| Portfolio | Volatility | Sharpe (no risk-free rate) | Max drawdown | Days beyond 99% VaR | Kupiec p-value |
|---|---|---|---|---|---|
| Equal weight (benchmark) | 14.0% | 1.41 | -14.4% | 13 | 0.85 |
| Minimum variance | 12.7% | 1.57 | -14.0% | 18 | 0.13 |
| Risk parity | 13.6% | 1.46 | -14.4% | 14 | 0.64 |
| Max Sharpe | 15.4% | 1.45 | -16.0% | 19 | 0.08 |
| Minimum CVaR | 13.3% | 1.42 | -19.3% | 25 | 0.001 |

- A well-calibrated 99% VaR should be breached on about 12 days. The forecasts pass the Kupiec test for three of the four optimised portfolios.
- **Minimum CVaR fails.** It fits the worst days of the past year, so its forecasts understate future losses.
- Minimum variance cut volatility by 9% against equal weighting.

## Method

- Weights are re-estimated every 21 trading days on the previous 252 days, with a 20% cap per share and a 10 basis point cost on turnover.
- VaR and expected shortfall are calculated in three ways: historical, Cornish-Fisher and Monte Carlo.
- Marginal and component VaR show how much risk each share adds.

## Limits

The 20 shares are large companies today, so the returns are flattered by hindsight. Compare the portfolios with the equal-weight benchmark, not with zero.

## Setup & Usage

```bash
pip install -r requirements.txt
python run_risk_opt.py
```
