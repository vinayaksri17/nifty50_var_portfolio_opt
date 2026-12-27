import numpy as np
import pandas as pd
from scipy.stats import norm, chi2


def historical_var_es(returns: np.ndarray, alpha: float = 0.99) -> tuple[float, float]:
    """Historical VaR and Expected Shortfall (reported as positive loss fractions)."""
    q = np.percentile(returns, (1 - alpha) * 100)
    tail = returns[returns <= q]
    var = -float(q)
    es = -float(tail.mean()) if len(tail) else var
    return var, es


def parametric_var_es(returns: np.ndarray, alpha: float = 0.99, cornish_fisher: bool = False) -> tuple[float, float]:
    """Gaussian or Cornish-Fisher Parametric VaR and Gaussian ES."""
    mu = float(np.mean(returns))
    sigma = float(np.std(returns, ddof=1))
    z = norm.ppf(1 - alpha)

    if cornish_fisher:
        s = float(pd.Series(returns).skew())
        k = float(pd.Series(returns).kurt())  # excess kurtosis
        z_cf = (
            z
            + (z**2 - 1) * s / 6.0
            + (z**3 - 3 * z) * k / 24.0
            - (2 * z**3 - 5 * z) * (s**2) / 36.0
        )
        var = -(mu + z_cf * sigma)
    else:
        var = -(mu + z * sigma)

    es = -(mu - sigma * norm.pdf(norm.ppf(alpha)) / (1 - alpha))
    return float(var), float(es)


def monte_carlo_var_es(
    returns_df: pd.DataFrame,
    weights: np.ndarray,
    alpha: float = 0.99,
    n_sims: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Multivariate Normal Monte Carlo portfolio VaR and ES."""
    rng = np.random.default_rng(seed)
    mu = returns_df.mean().values
    cov = returns_df.cov().values
    sim_asset_rets = rng.multivariate_normal(mu, cov, size=n_sims)
    sim_port_rets = sim_asset_rets @ weights
    return historical_var_es(sim_port_rets, alpha=alpha)


def marginal_and_component_var(
    returns_df: pd.DataFrame, weights: np.ndarray, alpha: float = 0.99
) -> pd.DataFrame:
    """Parametric Marginal VaR, Component VaR, and % Risk Contribution per asset."""
    cov = returns_df.cov().values
    port_vol = float(np.sqrt(weights @ cov @ weights))
    z = norm.ppf(alpha)
    port_var = z * port_vol

    # Marginal VaR = z * (Sigma * w) / sigma_p
    mvar = z * (cov @ weights) / (port_vol + 1e-12)
    cvar = weights * mvar
    pct_contrib = cvar / (port_var + 1e-12)

    return pd.DataFrame({
        "ticker": returns_df.columns,
        "weight": weights,
        "marginal_var": mvar,
        "component_var": cvar,
        "pct_var_contrib": pct_contrib,
    }).sort_values("pct_var_contrib", ascending=False).reset_index(drop=True)


def kupiec_pof_test(realized_returns: np.ndarray, var_series: np.ndarray, alpha: float = 0.99) -> dict:
    """Kupiec Proportion of Failures (POF) likelihood-ratio test for VaR calibration."""
    exceedances = realized_returns < -var_series
    n = len(exceedances)
    x = int(exceedances.sum())
    p = 1 - alpha
    p_hat = x / max(n, 1)

    if x == 0 or x == n:
        lr = np.nan
        p_val = np.nan
    else:
        ll_null = (n - x) * np.log(1 - p) + x * np.log(p)
        ll_alt = (n - x) * np.log(1 - p_hat) + x * np.log(p_hat)
        lr = -2.0 * (ll_null - ll_alt)
        p_val = float(1 - chi2.cdf(lr, df=1))

    return {
        "observations": n,
        "exceedances": x,
        "expected_rate": p,
        "observed_rate": p_hat,
        "lr_stat": float(lr) if not np.isnan(lr) else np.nan,
        "p_value": p_val,
    }
