import numpy as np
import pandas as pd
import yfinance as yf
from config import (
    UNIVERSE, START_DATE, END_DATE, CONFIDENCE_LEVEL,
    LOOKBACK_DAYS, REBALANCE_DAYS, TRANSACTION_COST_BPS,
)
from optimizer import (
    optimize_min_variance,
    optimize_max_sharpe,
    optimize_risk_parity,
    optimize_min_cvar,
)
from risk_metrics import (
    historical_var_es,
    parametric_var_es,
    monte_carlo_var_es,
    marginal_and_component_var,
    kupiec_pof_test,
)


def fetch_returns() -> pd.DataFrame:
    raw = yf.download(UNIVERSE, start=START_DATE, end=END_DATE, auto_adjust=True, progress=False)["Close"]
    missing = raw.columns[raw.isna().all()].tolist()
    if missing:  # one delisted ticker would otherwise empty the whole table
        print("No data, dropped:", ", ".join(missing))
        raw = raw.drop(columns=missing)
    return raw.pct_change(fill_method=None).dropna(how="any")


def run_walkforward_backtest(returns_df: pd.DataFrame, opt_fn) -> tuple[pd.Series, pd.Series]:
    dates = returns_df.index
    n_assets = returns_df.shape[1]
    prev_w = np.zeros(n_assets)
    port_rets, var_forecasts, out_dates = [], [], []

    for i in range(LOOKBACK_DAYS, len(dates), REBALANCE_DAYS):
        window = returns_df.iloc[i - LOOKBACK_DAYS : i]
        w = opt_fn(window)

        turnover = float(np.sum(np.abs(w - prev_w)))
        rebal_cost = turnover * (TRANSACTION_COST_BPS / 10000.0)
        prev_w = w

        # Forecast 1-day VaR from trailing window
        hist_var, _ = historical_var_es(window.values @ w, alpha=CONFIDENCE_LEVEL)

        hold = returns_df.iloc[i : min(i + REBALANCE_DAYS, len(dates))]
        for step_idx, (dt, row) in enumerate(hold.iterrows()):
            r = float(row.values @ w) - (rebal_cost if step_idx == 0 else 0.0)
            port_rets.append(r)
            var_forecasts.append(hist_var)
            out_dates.append(dt)

    return pd.Series(port_rets, index=out_dates), pd.Series(var_forecasts, index=out_dates)


def summarize(name: str, rets: pd.Series, var_s: pd.Series):
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    cagr = float(cum.iloc[-1] ** (252 / len(rets)) - 1)
    sharpe = float(rets.mean() / (rets.std() + 1e-12) * np.sqrt(252))
    kupiec = kupiec_pof_test(rets.values, var_s.values, alpha=CONFIDENCE_LEVEL)
    print(
        f"{name:<15} | CAGR: {cagr:6.2%} | Vol: {rets.std() * np.sqrt(252):6.2%} | Sharpe: {sharpe:5.2f} | "
        f"MaxDD: {dd.min():7.2%} | VaR Exceedances: {kupiec['exceedances']}/{kupiec['observations']} "
        f"(p={kupiec['p_value']:.3f})"
    )


def main():
    print("Downloading Nifty 50 subset returns...")
    returns_df = fetch_returns()
    print(f"Loaded {len(returns_df)} trading days across {returns_df.shape[1]} stocks.\n")

    strategies = {
        "Equal Weight": lambda window: np.ones(window.shape[1]) / window.shape[1],
        "Min Variance": optimize_min_variance,
        "Max Sharpe": optimize_max_sharpe,
        "Risk Parity": optimize_risk_parity,
        "Min CVaR": optimize_min_cvar,
    }

    print("=== WALK-FORWARD PORTFOLIO BACKTEST (NET OF COSTS) ===")
    for name, fn in strategies.items():
        rets, var_s = run_walkforward_backtest(returns_df, fn)
        summarize(name, rets, var_s)

    # Latest Risk Parity snapshot: VaR/ES comparison & Marginal/Component VaR
    latest_window = returns_df.tail(LOOKBACK_DAYS)
    w_rp = optimize_risk_parity(latest_window)
    port_r = latest_window.values @ w_rp

    h_var, h_es = historical_var_es(port_r, CONFIDENCE_LEVEL)
    p_var, p_es = parametric_var_es(port_r, CONFIDENCE_LEVEL, cornish_fisher=True)
    mc_var, mc_es = monte_carlo_var_es(latest_window, w_rp, CONFIDENCE_LEVEL)

    print(f"\n=== LATEST {int(CONFIDENCE_LEVEL*100)}% 1-DAY RISK SNAPSHOT (RISK PARITY) ===")
    print(f"Historical:      VaR = {h_var:.2%}, ES = {h_es:.2%}")
    print(f"Cornish-Fisher:  VaR = {p_var:.2%}, ES = {p_es:.2%}")
    print(f"Monte Carlo:     VaR = {mc_var:.2%}, ES = {mc_es:.2%}")

    print("\n=== TOP 5 RISK CONTRIBUTORS (MARGINAL & COMPONENT VaR) ===")
    attr = marginal_and_component_var(latest_window, w_rp, CONFIDENCE_LEVEL)
    print(attr.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
