"""Sensitivities of European option prices.

Three routes to the same quantities, which is what makes them testable against
each other: closed-form Black-Scholes derivatives, central finite differences
on any pricer, and a pathwise estimator for Monte Carlo.

Vega and rho are quoted per percentage point of volatility and rate, theta per
calendar day, as on a trading desk. The raw partial derivatives are per unit of
sigma or r and per year.
"""

import numpy as np
from scipy.stats import norm


def _sign(option_type):
    if option_type.lower() == "call":
        return 1
    if option_type.lower() == "put":
        return -1
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def bs_greeks(S0, K, T, r, sigma, option_type="call"):
    """Black-Scholes Greeks in closed form.

    Returns delta, gamma, vega, theta and rho in a dict.
    """
    s = _sign(option_type)
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be strictly positive")

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + sigma**2 / 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc = np.exp(-r * T)

    # gamma and vega are the same for a call and a put: the two prices differ by
    # S0 - K*exp(-rT), which is linear in S0 and free of sigma.
    gamma = norm.pdf(d1) / (S0 * sigma * sqrt_T)
    vega = S0 * norm.pdf(d1) * sqrt_T

    delta = s * norm.cdf(s * d1)
    rho = s * K * T * disc * norm.cdf(s * d2)
    theta = (-S0 * norm.pdf(d1) * sigma / (2 * sqrt_T)
             - s * r * K * disc * norm.cdf(s * d2))

    return {"delta": delta, "gamma": gamma,
            "vega": vega / 100, "theta": theta / 365, "rho": rho / 100}


def fd_greeks(pricer, S0, K, T, r, sigma, option_type="call", eps=1e-4, **kwargs):
    """Greeks of an arbitrary pricer by central finite differences.

    `pricer` only has to accept (S0, K, T, r, sigma) positionally and
    option_type by keyword; anything else it needs goes through kwargs, for
    instance the number of steps of a tree.

    The spot bump is relative, h = eps * S0, so the same eps works whether the
    spot is 2 or 2000. Volatility, rate and maturity are bumped by eps in
    absolute terms: they are already of order one, and a relative bump on a
    zero rate would be zero.
    """
    if T <= 0:
        raise ValueError("T must be strictly positive")

    def price(S=S0, t=T, v=sigma, rate=r):
        # option_type is passed by keyword on purpose. Pricers do not all put it
        # in the same position, and a tree takes its step count before it.
        return pricer(S, K, t, rate, v, option_type=option_type, **kwargs)

    hS, hv, hr = eps * S0, eps, eps
    hT = min(eps, T / 2)

    base = price()
    up, down = price(S=S0 + hS), price(S=S0 - hS)

    return {
        "delta": (up - down) / (2 * hS),
        "gamma": (up - 2 * base + down) / hS**2,
        "vega": (price(v=sigma + hv) - price(v=sigma - hv)) / (2 * hv) / 100,
        # theta is a backward difference: bumping T upwards would price a
        # different contract. That costs one order of accuracy, O(h) not O(h^2).
        "theta": (price(t=T - hT) - base) / hT / 365,
        "rho": (price(rate=r + hr) - price(rate=r - hr)) / (2 * hr) / 100,
    }


def mc_delta_pathwise(S0, K, T, r, sigma, n_paths, option_type="call", seed=None):
    """Monte Carlo delta by differentiating inside the expectation.

    At a fixed Gaussian draw the terminal price is proportional to S0, hence
    dS_T/dS0 = S_T/S0, and the estimator averages exp(-rT) f'(S_T) S_T/S0.

    Swapping the derivative and the expectation needs two things. The payoff
    must be differentiable at S_T almost surely, which holds since only S_T = K
    is excluded. It must also be Lipschitz, so that the difference quotients
    are dominated by exp(-rT) S_T/S0, which is integrable. Differentiability
    alone is not enough: a digital payoff has a zero derivative almost surely
    but a nonzero delta. The estimator is therefore not valid for discontinuous
    payoffs, nor for the gamma of a call or put.

    Returns the estimate and its standard error.
    """
    s = _sign(option_type)
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_paths)
    S_T = S0 * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * Z)

    in_the_money = s * (S_T - K) > 0
    pathwise = np.exp(-r * T) * s * in_the_money * S_T / S0
    return float(pathwise.mean()), float(pathwise.std(ddof=1) / np.sqrt(n_paths))


def mc_delta_fd(S0, K, T, r, sigma, n_paths, option_type="call", seed=None,
                eps=1e-2, common_random_numbers=True):
    """Monte Carlo delta by central finite differences on the spot.

    Reusing the same draws for both bumps is what makes this usable. The
    difference is then taken path by path and is itself of order h, so dividing
    by h leaves a bounded variance. Draw independently instead and the numerator
    is a difference of two O(1) noises, whose variance blows up like 1/h^2.

    Returns the estimate and its standard error.
    """
    s = _sign(option_type)
    h = eps * S0
    disc = np.exp(-r * T)

    rng = np.random.default_rng(seed)
    Z_up = rng.standard_normal(n_paths)
    Z_down = Z_up if common_random_numbers else rng.standard_normal(n_paths)

    def payoffs(S_start, Z):
        S_T = S_start * np.exp((r - sigma**2 / 2) * T + sigma * np.sqrt(T) * Z)
        return disc * np.maximum(s * (S_T - K), 0.0)

    diff = (payoffs(S0 + h, Z_up) - payoffs(S0 - h, Z_down)) / (2 * h)
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(n_paths))