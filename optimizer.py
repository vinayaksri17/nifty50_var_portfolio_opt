import numpy as np
import pandas as pd
from scipy.optimize import minimize
from config import RISK_FREE_RATE, MAX_WEIGHT


def _base_constraints(n: int):
    bounds = tuple((0.0, MAX_WEIGHT) for _ in range(n))
    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    w0 = np.ones(n) / n
    return w0, bounds, cons


def optimize_min_variance(returns_df: pd.DataFrame) -> np.ndarray:
    cov = returns_df.cov().values * 252
    n = returns_df.shape[1]
    w0, bounds, cons = _base_constraints(n)
    res = minimize(lambda w: float(w @ cov @ w), w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x


def optimize_max_sharpe(returns_df: pd.DataFrame, rf: float = RISK_FREE_RATE) -> np.ndarray:
    mu = returns_df.mean().values * 252
    cov = returns_df.cov().values * 252
    n = returns_df.shape[1]
    w0, bounds, cons = _base_constraints(n)

    def neg_sharpe(w):
        ret = float(w @ mu)
        vol = float(np.sqrt(w @ cov @ w)) + 1e-12
        return -(ret - rf) / vol

    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x


def optimize_risk_parity(returns_df: pd.DataFrame) -> np.ndarray:
    """Equal Risk Contribution (ERC) portfolio."""
    cov = returns_df.cov().values * 252
    n = returns_df.shape[1]
    w0, bounds, cons = _base_constraints(n)

    def erc_obj(w):
        port_var = float(w @ cov @ w) + 1e-12
        rc = w * (cov @ w) / port_var
        target = 1.0 / n
        return float(np.sum((rc - target) ** 2))

    res = minimize(erc_obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x


def optimize_min_cvar(returns_df: pd.DataFrame, alpha: float = 0.95) -> np.ndarray:
    """Minimize empirical portfolio CVaR (Expected Shortfall)."""
    R = returns_df.values
    n = R.shape[1]
    w0, bounds, cons = _base_constraints(n)

    def port_cvar(w):
        port_rets = R @ w
        q = np.percentile(port_rets, (1 - alpha) * 100)
        tail = port_rets[port_rets <= q]
        return -float(tail.mean()) if len(tail) else -float(q)

    res = minimize(port_cvar, w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x
