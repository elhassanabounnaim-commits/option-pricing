# Option Pricing Engine

Pricing of European options under risk-neutral valuation, implemented from scratch in Python.
Three independent methods are implemented and cross-validated against one another, so that a
disagreement between them signals a bug rather than going unnoticed.

## Pricing framework

Under the no-arbitrage assumption, the price of an option is the cost of the portfolio that
replicates its payoff. That cost can be rewritten as a discounted expectation under a specific
probability measure $\mathbb{Q}$, the risk-neutral measure, under which the discounted asset
price is a martingale:

```math
C_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\!\left[\,\text{payoff}(S_T)\,\right]
```

The three methods below are three ways of computing that same expectation. Notably, the real
probability of an upward move never appears: the price is determined by replication, which
must hold scenario by scenario, not on average.

## Implemented methods

| Method | Scope | Error | Role |
| --- | --- | --- | --- |
| Black-Scholes | European vanilla | Exact (closed form) | Reference value |
| Cox-Ross-Rubinstein binomial tree | European | `O(1/n)` in the number of steps | Discrete-time approach |
| Monte Carlo | Any simulable payoff | `O(1/sqrt(N))`, with confidence interval | General method |

### Black-Scholes

Evaluates the expectation analytically under a lognormal terminal distribution:

```math
C_0 = S_0\,N(d_1) - K e^{-rT} N(d_2), \qquad
d_1 = \frac{\ln(S_0/K) + \left(r + \frac{\sigma^2}{2}\right)T}{\sigma\sqrt{T}}, \qquad
d_2 = d_1 - \sigma\sqrt{T}
```

where $N$ is the standard normal CDF. Here $N(d_2)$ is the risk-neutral probability of
exercise, while $N(d_1)$ is the delta of the call, that is the number of shares held in the
replicating portfolio. Read that way, the formula is the replicating portfolio written in
continuous time: a long position $S_0 N(d_1)$ in the asset, financed by borrowing
$K e^{-rT} N(d_2)$.

Exact and constant-time, but restricted to European vanilla payoffs under geometric Brownian
motion.

### Binomial tree

Computes the expectation by backward induction. Starting from the payoffs at maturity, the
value at each node is the discounted risk-neutral expectation of the two nodes that follow:

```math
C_{\text{node}} = e^{-r\Delta t}\left[\,q\,C_u + (1-q)\,C_d\,\right], \qquad
q = \frac{e^{r\Delta t} - d}{u - d}
```

Steps are calibrated to the volatility following Cox-Ross-Rubinstein:

```math
u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u}, \qquad \Delta t = \frac{T}{n}
```

Taking $d = 1/u$ keeps the tree recombining, which reduces the number of terminal nodes from
$2^n$ to $n+1$ and makes trees with hundreds of steps tractable. The implementation raises an
error if $q \notin\, ]0,1[$, which is the no-arbitrage condition $d < e^{r\Delta t} < u$.

### Monte Carlo

Estimates the expectation by sampling. The terminal price is simulated exactly from the
closed-form solution of the SDE, with a single Gaussian draw per path:

```math
S_T^{(i)} = S_0 \exp\!\left[\left(r - \frac{\sigma^2}{2}\right)T + \sigma\sqrt{T}\,Z_i\right],
\qquad Z_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0,1)
```

No Euler scheme is needed, so there is no discretisation bias and the only error is
statistical. The central limit theorem then gives the precision directly:

```math
\hat{C}_N = \frac{1}{N}\sum_{i=1}^{N} X_i, \qquad
\mathrm{SE} = \frac{\hat{\sigma}_X}{\sqrt{N}}, \qquad
\mathrm{CI}_{95\%} = \hat{C}_N \pm 1.96\,\mathrm{SE}
```

where $X_i$ is the discounted payoff of path $i$. The estimator returns its own standard error
alongside the price: a Monte Carlo result without an error bar gives no indication of how many
digits are significant.

## Variance reduction

Monte Carlo error is $\hat{\sigma}_X/\sqrt{N}$, so dividing it by 10 requires 100 times more
paths. Rather than increasing $N$, both techniques below build a different unbiased estimator
of the same expectation with a smaller variance.

**Antithetic variates** evaluate the payoff at both $Z$ and $-Z$, which are equally valid
Gaussian draws, and average each pair:

```math
X_i^{\text{anti}} = \frac{X(Z_i) + X(-Z_i)}{2}, \qquad
\mathrm{Var}\big(X^{\text{anti}}\big) = \frac{\mathrm{Var}(X)}{2}\,(1 + \rho)
```

The method gains when $\rho$, the correlation between the two payoffs, is negative. That holds
whenever the payoff is monotone in $Z$, as it is for a call or a put, and fails on a
non-monotone payoff such as a straddle.

**A control variate** uses a quantity $Y$ whose expectation is known exactly and that is
correlated with the payoff. Here $Y = S_T$, whose risk-neutral expectation is $S_0 e^{rT}$:

```math
X^{\text{cv}} = X - c\,\big(Y - \mathbb{E}[Y]\big), \qquad
c^\star = \frac{\mathrm{Cov}(X,Y)}{\mathrm{Var}(Y)}, \qquad
\mathrm{Var}\big(X^{\text{cv}}\big) = \mathrm{Var}(X)\,\big(1 - \rho_{X,Y}^2\big)
```

The estimator is unbiased for any $c$. The optimal $c^\star$ is the slope of a linear
regression of $X$ on $Y$, and the residual variance is the familiar $1 - R^2$.

## Greeks

The Greeks are the partial derivatives of the price with respect to its inputs: delta
$\partial V/\partial S$, gamma $\partial^2 V/\partial S^2$, vega $\partial V/\partial\sigma$,
theta $\partial V/\partial t$ and rho $\partial V/\partial r$. They are what a desk needs to
hedge. Holding $\Delta$ shares against the option cancels the first-order exposure to the spot,
and the Black-Scholes PDE then ties what is left together:

```math
\Theta + \tfrac12\sigma^2 S^2\,\Gamma = r\,(V - \Delta S)
```

A long gamma position, which gains on large moves, pays for it through a negative theta.

Following desk conventions, vega and rho are quoted per percentage point of volatility and
rate (0.20 to 0.21), and theta per calendar day.

Three estimators are implemented, so that each one can be checked against another:

- **Closed form.** Differentiating the Black-Scholes formula, every term coming from
  $\partial d_1$ and $\partial d_2$ cancels thanks to $S\,\varphi(d_1) = K e^{-rT}\varphi(d_2)$,
  which gives $\Delta_C = N(d_1)$, $\Gamma = \varphi(d_1)/(S\sigma\sqrt{T})$ and
  $\mathcal{V} = S\,\varphi(d_1)\sqrt{T}$.
- **Central finite differences** on any pricer, with error $O(h^2)$. Theta is the exception:
  maturity can only be shortened, so its difference is backward and $O(h)$.
- **Pathwise Monte Carlo delta.** At a fixed draw $S_T$ is proportional to $S_0$, so the
  derivative can be taken inside the expectation:

```math
\Delta = e^{-rT}\,\mathbb{E}\!\left[\mathbf{1}_{\{S_T > K\}}\,\frac{S_T}{S_0}\right]
```

The swap is justified by dominated convergence, which requires the payoff to be Lipschitz,
not merely differentiable almost surely. A digital option is the counterexample: its
derivative is zero almost everywhere, yet its delta is not.

## Results

All figures use $S_0 = K = 100$, $T = 1$, $r = 5\%$, $\sigma = 20\%$, and are reproducible with
the seeds stated in the code.

### Cross-validation

| Method | Call | Put |
| --- | --- | --- |
| Black-Scholes (exact) | 10.4506 | 5.5735 |
| Binomial tree, 100 steps | 10.4306 | 5.5536 |
| Monte Carlo, 100k paths, seed 42 | 10.4205 | — |

The Monte Carlo 95% confidence interval is `[10.3289, 10.5122]`, which contains the exact
value.

Put-call parity holds for every method:

```math
C - P = S_0 - K e^{-rT}
```

Black-Scholes and the binomial tree satisfy it to machine precision (`1e-12`). Monte Carlo
satisfies it up to statistical error: with the same seed the gap is `0.069`, about one
standard error of the difference.

This identity is model-free, following from no-arbitrage alone, which makes it a strong
correctness test: any pricer that violates it has a bug, with no further discussion needed.

### Binomial convergence

Fitting the absolute error against the number of steps on a log-log scale gives slopes of
`-0.998` and `-1.001`, confirming the theoretical `O(1/n)` rate.

The error oscillates with the parity of $n$. Terminal nodes are $S_0 u^{2k-n}$, whose exponent
has the parity of $n$: an even number of steps places a node exactly on the strike, that is on
the kink of the payoff, while an odd number places the strike between two nodes. The error
therefore splits into two interleaved subsequences that bracket the exact value, which is why
they are fitted and plotted separately.

### Variance reduction

Measured at an equal number of payoff evaluations:

| Estimator | Standard error | Variance reduction |
| --- | --- | --- |
| Plain Monte Carlo | 0.04677 | 1.00 |
| Antithetic variates | 0.03308 | 2.00 |
| Control variate | 0.01788 | 6.85 |
| Both combined | 0.02489 | 3.53 |

The control variate factor matches the theoretical $1/(1-\rho^2)$ with a measured correlation
of `0.9241` between the discounted payoff and the terminal spot.

Combining both techniques performs *worse* than the control variate alone. Regressing on the
terminal spot removes the component of the payoff that is linear, and therefore monotone, in
the Gaussian draw, which is exactly what antithetic variates exploit. The correlation between
antithetic pairs moves from `-0.499` on raw payoffs to `+0.948` on control-variate residuals,
so the pairing increases the variance instead of reducing it. Variance reduction techniques do
not compose naively: each one changes the structure the next one relies on.

### Greeks

Reproducible with `python scripts/greeks_report.py`.

| Greek | Call | Put |
| --- | --- | --- |
| Delta | 0.636831 | -0.363169 |
| Gamma | 0.018762 | 0.018762 |
| Vega (per vol point) | 0.375240 | 0.375240 |
| Theta (per day) | -0.017573 | -0.004542 |
| Rho (per rate point) | 0.532325 | -0.418905 |

Finite differences on the closed-form price recover these values to a relative error of
`1e-8`, and `1e-5` for theta, consistent with the orders of the two schemes. Differentiating
put-call parity gives $\Delta_C - \Delta_P = 1$, equal gammas and vegas, and fixed gaps in rho
and theta, all satisfied exactly.

**Gamma on the binomial tree.** Finite differences on a 2000-step tree give delta, vega, theta
and rho within `2e-4` in relative terms, but a gamma of `1.678` instead of `0.0188`. This is not a bug. At fixed
$n$ the tree price is piecewise affine in $S_0$, with a kink wherever a terminal node falls on
the strike. With an even number of steps one kink sits at $S_0 = K$, and a second difference
straddling a slope jump $J$ returns $J/h$. The measured jump, $J = 0.016779$, reproduces the
value exactly for $h = 0.01$, and the estimate scales as $1/h$. With an odd number of steps no
kink lies in the bump interval and the estimate is exactly zero. Averaged over the spacing
between kinks, $J$ gives back the Black-Scholes gamma. A reliable tree gamma needs a bump
covering several kinks, or reading it directly from the nodes.

**Monte Carlo delta**, 200,000 paths, exact value `0.636831`:

| Estimator | Estimate | Standard error |
| --- | --- | --- |
| Pathwise | 0.635805 | 0.00129 |
| Finite differences, common draws | 0.635849 | 0.00128 |
| Finite differences, independent draws | 0.645752 | 0.02339 |

With independent draws the numerator is the difference of two independent noises, and the
standard error grows like $1/h$: multiplied by 10 for each tenfold decrease of the bump,
reaching 1800 times the common-draw value at $h = 0.01$. With common draws the difference is
taken path by path and is bounded by $e^{-rT} S_T/S_0$, so the error stays flat and converges
to that of the pathwise estimator.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```python
from pricing.black_scholes import black_scholes
from pricing.binomial import binomial_european
from pricing.monte_carlo import monte_carlo_european

black_scholes(100, 100, 1, 0.05, 0.2, "call")
# 10.450583572185565

binomial_european(100, 100, 1, 0.05, 0.2, n=100, option_type="call")
# 10.430611662249113

monte_carlo_european(100, 100, 1, 0.05, 0.2, n_paths=100_000, seed=42)
# MC(price=10.420541..., std_error=0.046769..., ci=(10.328872..., 10.512210...))

from pricing.greeks import bs_greeks, fd_greeks, mc_delta_pathwise

bs_greeks(100, 100, 1, 0.05, 0.2, "call")
# {'delta': 0.63683..., 'gamma': 0.01876..., 'vega': 0.37524..., 'theta': -0.01757..., 'rho': 0.53232...}

fd_greeks(black_scholes, 100, 100, 1, 0.05, 0.2, option_type="call")
# same keys; works on any pricer taking (S0, K, T, r, sigma)

mc_delta_pathwise(100, 100, 1, 0.05, 0.2, n_paths=200_000, seed=42)
# (0.63580..., 0.00129...)  estimate and standard error
```

## Tests

```bash
pytest
```

The suite covers 57 cases. The core check is put-call parity, applied to all three pricers
across six parameter sets spanning at-the-money, deep in and out of the money, short maturity,
high volatility and zero rate. The identity is model-free, so it catches errors that a
comparison between our own implementations would miss: a sign error on the put produces a gap
forty times the test tolerance.

The suite also verifies that the binomial tree converges to Black-Scholes as the number of
steps grows, that the Monte Carlo confidence interval contains the exact price, that a fixed
seed gives a bit-identical result, and that invalid inputs raise rather than silently return a
plausible wrong number.

Monte Carlo needs a calibrated tolerance, since its output is random. It is set at five
standard errors, which makes a spurious failure negligible while keeping a wide detection
margin. These tests catch structural errors rather than a one percent drift on a price; the
comparison against the closed-form value covers that.

The Greeks follow the same logic. Closed-form values are checked against finite differences
on all six parameter sets, and the derivatives of put-call parity are checked exactly. The
pathwise delta must lie within five standard errors of the exact value. One test checks that
the common-draw finite-difference estimator keeps a bounded variance as the bump shrinks, with
and without a seed: an earlier version reused draws through identically seeded generators,
which silently fell back to independent draws when no seed was given.

## Project structure

```
option-pricing/
├── pricing/            pricing library, one module per method
├── notebooks/          convergence studies and figures
├── scripts/            standalone analyses
├── tests/              unit tests
├── README.md
└── requirements.txt
```

## Model assumptions and limitations

All three methods implement Black-Scholes dynamics: geometric Brownian motion with constant
volatility, no dividends, frictionless continuous trading. Market data contradicts those
assumptions in at least four ways. Log-returns have far heavier tails than the Gaussian, with
empirical kurtosis well above 3. Their distribution is left-skewed, since equities fall faster
than they rise. Prices jump, which no continuous Brownian path reproduces. And volatility is
neither constant nor deterministic, calm and turbulent periods clustering together.

The model remains the market standard, not as a description of reality but as a common
language: traders quote in implied volatility, and Black-Scholes is the function that maps a
volatility quote to a price.

One implementation caveat: the control variate coefficient $c^\star$ is estimated on the same
sample used for the price, which introduces an `O(1/N)` bias. It is negligible at the sample
sizes used here, and would be removed with a separate pilot run if needed.

The pathwise estimator only applies to Lipschitz payoffs. It is biased for digital or barrier
payoffs and cannot give the gamma of a vanilla option, whose delta is itself a digital payoff.
Those cases call for the likelihood ratio method, which differentiates the density of $S_T$
instead of the payoff. It is not implemented here.

## Roadmap

- Implied volatility by numerical inversion of Black-Scholes, and the volatility smile
- Local volatility: Dupire's formula, calibrated on prices generated from a known
  $\sigma(t, S)$ surface
- American options: binomial tree with early exercise, and Longstaff-Schwartz least-squares
  Monte Carlo

## References

- Hull, *Options, Futures and Other Derivatives*
- Glasserman, *Monte Carlo Methods in Financial Engineering*