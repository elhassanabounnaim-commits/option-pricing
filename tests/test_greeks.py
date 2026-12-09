"""Tests for the Greeks.

Each estimator is checked against an independent route to the same quantity:
the closed form against finite differences, the Monte Carlo delta against the
closed form, and call against put through the derivatives of put-call parity.
"""

import numpy as np
import pytest

from pricing.black_scholes import black_scholes
from pricing.greeks import bs_greeks, fd_greeks, mc_delta_fd, mc_delta_pathwise


# (S0, K, T, r, sigma): same parameter sets as test_pricers.py
PARAMS = [
    (100.0, 100.0, 1.0, 0.05, 0.20),
    (100.0, 80.0, 1.0, 0.05, 0.20),
    (100.0, 130.0, 1.0, 0.05, 0.20),
    (100.0, 100.0, 0.08, 0.05, 0.20),
    (100.0, 100.0, 2.0, 0.03, 0.60),
    (50.0, 55.0, 1.5, 0.0, 0.25),
]

ATM = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("S0,K,T,r,sigma", PARAMS)
def test_closed_form_matches_finite_differences(S0, K, T, r, sigma, option_type):
    exact = bs_greeks(S0, K, T, r, sigma, option_type)
    approx = fd_greeks(black_scholes, S0, K, T, r, sigma, option_type=option_type)
    for greek in ("delta", "gamma", "vega", "rho"):
        assert approx[greek] == pytest.approx(exact[greek], rel=1e-5, abs=1e-8)
    # backward difference in T, one order less accurate
    assert approx["theta"] == pytest.approx(exact["theta"], rel=1e-3)


@pytest.mark.parametrize("S0,K,T,r,sigma", PARAMS)
def test_greeks_satisfy_differentiated_parity(S0, K, T, r, sigma):
    """C - P = S0 - K exp(-rT), differentiated with respect to each input."""
    call = bs_greeks(S0, K, T, r, sigma, "call")
    put = bs_greeks(S0, K, T, r, sigma, "put")
    disc = np.exp(-r * T)
    assert call["delta"] - put["delta"] == pytest.approx(1.0, abs=1e-12)
    assert call["gamma"] == pytest.approx(put["gamma"], abs=1e-12)
    assert call["vega"] == pytest.approx(put["vega"], abs=1e-12)
    assert call["rho"] - put["rho"] == pytest.approx(K * T * disc / 100, abs=1e-12)
    assert call["theta"] - put["theta"] == pytest.approx(-r * K * disc / 365, abs=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_pathwise_delta_within_five_standard_errors(option_type):
    exact = bs_greeks(**ATM, option_type=option_type)["delta"]
    value, se = mc_delta_pathwise(**ATM, n_paths=200_000, option_type=option_type, seed=3)
    assert abs(value - exact) < 5 * se


@pytest.mark.parametrize("seed", [42, None])
def test_common_draws_keep_variance_bounded_as_bump_shrinks(seed):
    """Must hold without a seed too: both legs have to share their draws."""
    _, se_large = mc_delta_fd(**ATM, n_paths=100_000, seed=seed, eps=1e-2)
    _, se_small = mc_delta_fd(**ATM, n_paths=100_000, seed=seed, eps=1e-4)
    assert se_small < 2 * se_large


def test_independent_draws_inflate_variance():
    _, se_common = mc_delta_fd(**ATM, n_paths=100_000, seed=42, eps=1e-3)
    _, se_indep = mc_delta_fd(**ATM, n_paths=100_000, seed=42, eps=1e-3,
                              common_random_numbers=False)
    assert se_indep > 50 * se_common


def test_degenerate_inputs_raise():
    with pytest.raises(ValueError):
        bs_greeks(100, 100, 0.0, 0.05, 0.2)
    with pytest.raises(ValueError):
        bs_greeks(100, 100, 1.0, 0.05, 0.0)
    with pytest.raises(ValueError):
        fd_greeks(black_scholes, 100, 100, 0.0, 0.05, 0.2)


@pytest.mark.parametrize("func,extra", [
    (bs_greeks, {}),
    (mc_delta_pathwise, {"n_paths": 1000}),
    (mc_delta_fd, {"n_paths": 1000}),
])
def test_invalid_option_type_raises(func, extra):
    with pytest.raises(ValueError):
        func(100, 100, 1, 0.05, 0.2, option_type="straddle", **extra)