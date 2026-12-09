"""Validation of the Greeks: closed form against finite differences, and the
two Monte Carlo estimators against the exact delta.

Run from the repository root:

    python scripts/greeks_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricing.black_scholes import black_scholes
from pricing.binomial import binomial_european
from pricing.greeks import bs_greeks, fd_greeks, mc_delta_fd, mc_delta_pathwise

PARAMS = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
GREEKS = ["delta", "gamma", "vega", "theta", "rho"]
N_PATHS = 200_000
SEED = 42


def header(title):
    print()
    print(title)
    print("-" * len(title))


def closed_form_vs_finite_differences():
    header("1. Black-Scholes: closed form vs central finite differences")
    for option_type in ("call", "put"):
        exact = bs_greeks(**PARAMS, option_type=option_type)
        approx = fd_greeks(black_scholes, **PARAMS, option_type=option_type)
        print(f"\n{option_type}")
        print(f"{'greek':<8}{'closed form':>14}{'finite diff.':>14}{'rel. error':>13}")
        for g in GREEKS:
            rel = abs(approx[g] - exact[g]) / abs(exact[g])
            print(f"{g:<8}{exact[g]:>14.6f}{approx[g]:>14.6f}{rel:>13.1e}")


def binomial_vs_closed_form(n=2000):
    header(f"2. Binomial tree ({n} steps) by finite differences, call")
    exact = bs_greeks(**PARAMS)
    approx = fd_greeks(binomial_european, **PARAMS, option_type="call", n=n)
    print(f"{'greek':<8}{'tree':>14}{'BS exact':>14}{'rel. error':>13}")
    for g in ["delta", "vega", "theta", "rho", "gamma"]:
        rel = abs(approx[g] - exact[g]) / abs(exact[g])
        print(f"{g:<8}{approx[g]:>14.6f}{exact[g]:>14.6f}{rel:>13.1e}")


def gamma_bump_sensitivity():
    header("3. Gamma against the size of the bump")
    exact = bs_greeks(**PARAMS)["gamma"]
    print("The tree price is piecewise affine in S0, with kinks at the spots that")
    print("put a terminal node exactly on the strike. An even number of steps")
    print("places one of them at S0 = K, and the second difference straddles it.")
    print()
    print(f"{'eps':>8}{'h':>8}{'BS':>12}{'tree n=2000':>14}{'tree n=2001':>14}")
    for eps in (1e-5, 1e-4, 1e-3, 1e-2, 5e-2):
        bs = fd_greeks(black_scholes, **PARAMS, option_type="call", eps=eps)["gamma"]
        even = fd_greeks(binomial_european, **PARAMS, option_type="call",
                         eps=eps, n=2000)["gamma"]
        odd = fd_greeks(binomial_european, **PARAMS, option_type="call",
                        eps=eps, n=2001)["gamma"]
        print(f"{eps:>8.0e}{eps * PARAMS['S0']:>8.3f}{bs:>12.6f}{even:>14.6f}{odd:>14.6f}")
    print(f"\nexact: {exact:.6f}")


def monte_carlo_delta():
    header(f"4. Monte Carlo delta, {N_PATHS:,} paths, seed {SEED}")
    exact = bs_greeks(**PARAMS)["delta"]
    runs = [
        ("pathwise", mc_delta_pathwise(**PARAMS, n_paths=N_PATHS, seed=SEED)),
        ("finite diff., common draws",
         mc_delta_fd(**PARAMS, n_paths=N_PATHS, seed=SEED, common_random_numbers=True)),
        ("finite diff., independent",
         mc_delta_fd(**PARAMS, n_paths=N_PATHS, seed=SEED, common_random_numbers=False)),
    ]
    print(f"{'method':<28}{'estimate':>11}{'std error':>12}{'error':>11}")
    for name, (value, se) in runs:
        print(f"{name:<28}{value:>11.6f}{se:>12.6f}{abs(value - exact):>11.6f}")
    print(f"\nexact: {exact:.6f}")


def standard_error_against_bump():
    header("5. Standard error of the finite-difference delta against the bump")
    print(f"{'eps':>8}{'h':>8}{'common draws':>15}{'independent':>15}{'ratio':>8}")
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        _, se_common = mc_delta_fd(**PARAMS, n_paths=N_PATHS, seed=SEED,
                                   eps=eps, common_random_numbers=True)
        _, se_indep = mc_delta_fd(**PARAMS, n_paths=N_PATHS, seed=SEED,
                                  eps=eps, common_random_numbers=False)
        print(f"{eps:>8.0e}{eps * PARAMS['S0']:>8.3f}{se_common:>15.6f}"
              f"{se_indep:>15.4f}{se_indep / se_common:>8.0f}")


def pathwise_both_directions():
    header(f"6. Pathwise delta, distance to the exact value in standard errors")
    print(f"{'type':<6}{'exact':>11}{'pathwise':>11}{'std error':>12}{'gap/SE':>9}")
    for option_type in ("call", "put"):
        exact = bs_greeks(**PARAMS, option_type=option_type)["delta"]
        value, se = mc_delta_pathwise(**PARAMS, n_paths=N_PATHS,
                                      option_type=option_type, seed=SEED)
        print(f"{option_type:<6}{exact:>11.6f}{value:>11.6f}{se:>12.6f}"
              f"{abs(value - exact) / se:>9.2f}")


if __name__ == "__main__":
    print(f"S0={PARAMS['S0']}, K={PARAMS['K']}, T={PARAMS['T']}, "
          f"r={PARAMS['r']}, sigma={PARAMS['sigma']}")
    closed_form_vs_finite_differences()
    binomial_vs_closed_form()
    gamma_bump_sensitivity()
    monte_carlo_delta()
    standard_error_against_bump()
    pathwise_both_directions()
    print()