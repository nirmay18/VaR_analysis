# VaR Analysis: Evaluating Value-at-Risk Models on the NIFTY 50

Rolling out-of-sample backtest of one-day Value-at-Risk (VaR) models on 11 years of NIFTY 50 data (2015–2025), plus a 10-day Monte Carlo VaR.

This repository is the code behind the paper *Evaluation of Value-at-Risk Models using Historical Data* (ECON F312: Money, Banking and Financial Markets, Group 15, Department of Economics and Finance, BITS Pilani, 2026).

> **Headline result.** A VaR model must get two things right to survive backtesting: volatility that updates every day, **and** a realistic tail (fat and left-skewed). Only **GARCH Skewed-t** and **Filtered Historical Simulation (FHS)** pass both the Kupiec and Christoffersen tests at 95% and 99%. Even these understate how bad breach days are, so VaR should be reported alongside **Expected Shortfall**.

---

## Contents

- [Data](#data)
- [Models](#models)
- [Backtesting design](#backtesting-design)
- [Results](#results)
- [Key findings](#key-findings)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Sample output](#sample-output)
- [Limitations and next steps](#limitations-and-next-steps)
- [References](#references)
- [Authors](#authors)

---

## Data

`data.csv` holds NIFTY 50 daily adjusted closes from **2 Jan 2015 to 31 Dec 2025**: 2,708 prices, which give 2,707 daily log returns,

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

| Statistic | Value | What it shows |
|---|---|---|
| Daily mean return | +0.0419% (≈ 10.57% annualised) | Long-run upward drift |
| Daily volatility | 1.0296% (≈ 16.34% annualised) | Typical daily move |
| Skewness | −1.36 | Crashes are sharper than rallies |
| Excess kurtosis | ≈ 20.5 | Extreme days far more frequent than a normal distribution allows |
| Jarque–Bera | ≈ 48,232 (p < 0.0001) | Normality rejected |
| Worst day | −13.90% (23 Mar 2020, COVID-19 crash) | A 13.5σ event under normality |
| Best day | +8.40% (7 Apr 2020) | |

These fat, left-skewed tails drive every result below.

---

## Models

Confidence level $c \in \{95\%, 99\%\}$; VaR is quoted as a positive loss.

| # | Model | Volatility | Tail shape | Code |
|---|---|---|---|---|
| 1 | Historical Simulation (HS) | 250-day window, equal weights | Empirical | `1_historical_var.py` |
| 2 | Normal Parametric | 250-day rolling μ, σ | Normal | `2_normal_parametric_var.py` |
| 3 | GARCH(1,1)-Normal | GARCH, updated daily | Normal | `3_garch_normal_var.py` |
| 4 | GARCH(1,1)-Student-t | GARCH, updated daily | Student-t (ν estimated) | `4_garch_t_var.py` |
| 5 | GARCH(1,1)-Skewed-t | GARCH, updated daily | Hansen skewed-t (ν, λ) | paper only |
| 6 | Filtered Historical Simulation (FHS) | GARCH, updated daily | Empirical standardised residuals | paper only |
| 6b | FHS + EVT | GARCH, updated daily | Generalised Pareto fit to the residual tail (99% only) | paper only |
| MC | Monte Carlo, 10-day horizon | Simulated GARCH-t paths | Student-t | `5_mc_garch_var.py` |

**Formulas**

- **Historical Simulation:** $\mathrm{VaR}_t = -Q_{1-c}\left(r_{t-250},\dots,r_{t-1}\right)$
- **Normal Parametric:** $\mathrm{VaR}_t = -(\mu_t + z_{1-c}\,\sigma_t)$, with $z_{0.05} = -1.645$ and $z_{0.01} = -2.326$
- **GARCH(1,1):** $\sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2$, and $\mathrm{VaR}_t = -(\mu + q_{1-c}\,\sigma_t)$
  - Normal innovations: $q$ is the normal quantile.
  - Student-t innovations: $q = t_\nu^{-1}(1-c)\sqrt{(\nu-2)/\nu}$, a unit-variance t quantile.
  - Skewed-t innovations: Hansen's (1994) quantile, where ν sets tail fatness and λ the asymmetry (λ < 0 gives a heavier left tail).
- **FHS:** standardise the residuals, $z_t = (r_t - \mu)/\sigma_t$, then $\mathrm{VaR}_t = -(\mu + Q_{1-c}(z)\,\sigma_t)$. This uses GARCH volatility with the data's own tail, with no distribution assumed.
- **EVT:** fits a Generalised Pareto Distribution to the standardised residuals beyond a high threshold, and reads the 99% quantile from the fitted curve. This stabilises the FHS tail estimate.

---

## Backtesting design

| Item | Setting |
|---|---|
| GARCH estimation | `arch` package, constant mean, 750-day rolling window, refit every 20 trading days |
| Between refits | The variance recursion is rolled forward with realised returns, so each forecast uses data up to $t-1$ only (walk-forward, no look-ahead) |
| Common out-of-sample window | 23 Jan 2018 – 31 Dec 2025, **1,957 days** (after the 750-day warm-up) |
| Expected breaches | 97.9 at 95%; 19.6 at 99% |
| Breach | $r_t < -\mathrm{VaR}_t$ |
| Kupiec POF test | Is the *number* of breaches consistent with $1-c$? LR ~ χ²(1); pass if p > 0.05 |
| Christoffersen independence test | Are breaches *independent*, or do they cluster? LR ~ χ²(1); pass if p > 0.05 |
| Monte Carlo | At each refit date: 5,000 simulated 10-day GARCH-t paths (seed 42). VaR is a quantile of the simulated cumulative 10-day return, checked against the realised 10-day return. This gives 98 non-overlapping windows. |

> **Note:** scripts 1–2 print breach counts from day 251 onward (2,458 days). To reproduce the table below, restrict them to the common window; see [Quick start](#quick-start).

---

## Results

**One-day VaR on the common 1,957-day window**

| Model | 95%: breaches (rate) | Kupiec p | 99%: breaches (rate) | Kupiec p | Christoffersen |
|---|---|---|---|---|---|
| *Expected* | *97.9 (5.00%)* | | *19.6 (1.00%)* | | |
| Historical Simulation | 101 (5.16%) | 0.745 ✓ | 26 (1.33%) | 0.164 ✓ | ✗ (p = 0.047 at 99%, 0.006 at 95%) |
| Normal Parametric | 97 (4.96%) | 0.930 ✓ | 38 (1.94%) | 0.0002 ✗ | not reported |
| GARCH-Normal | 127 (6.49%) | 0.004 ✗ | 38 (1.94%) | 0.0002 ✗ | not reported |
| GARCH-Student-t | 130 (6.64%) | 0.002 ✗ | 31 (1.58%) | 0.017 ✗ | not reported |
| **GARCH Skewed-t** ¹ | 112 (5.72%) | 0.151 ✓ | 26 (1.33%) | 0.164 ✓ | ✓ |
| **FHS** ¹ | 97 (4.96%) | 0.930 ✓ | 24 (1.23%) | 0.331 ✓ | ✓ |

¹ Reported in the paper; the code is not yet in this repository.

**Tail severity at 99%: VaR versus realised losses on breach days**

| Model | Mean 99% VaR | Mean loss on breach days |
|---|---|---|
| Historical Simulation | 2.77% | 3.74% |
| Normal Parametric | 2.29% | 3.44% |
| GARCH-Normal | 2.11% | 3.20% |
| GARCH-Student-t | 2.27% | 3.52% |
| GARCH Skewed-t ¹ | 2.48% | 3.63% |
| FHS ¹ | 2.54% | 3.70% |
| FHS + EVT ¹ | 2.54% | 3.67% |

**Monte Carlo, 10-day horizon (98 windows):** 7 breaches at 95% (7.14%) and 2 breaches at 99% (2.04%). Mean 99% 10-day VaR is ≈ 6.4%. Both levels pass Kupiec, but with only about 1 breach expected at 99%, the test has little power to tell models apart.

---

## Key findings

1. **Each model fixes the flaw of the one before it.**
   - **Historical Simulation** gets the breach count right but fails independence. Its equal-weighted 250-day window reacts slowly, so breaches bunch up in crises such as March 2020.
   - **Normal Parametric** adds thin Gaussian tails to the same slow window: 38 breaches against 19.6 expected at 99%.
   - **GARCH-Normal** fixes the timing, since volatility now clusters and updates daily. But with Gaussian tails it still has 38 breaches. **Dynamic volatility is necessary but not sufficient.**
   - **GARCH-Student-t** fattens the tails, reaching 31 breaches. It is still symmetric, so it ignores the crash skew (−1.36) and fails at both levels.
   - **GARCH Skewed-t** gives more weight to the left tail and passes both tests.
2. **The two winners share one engine and differ in the tail.** Both use GARCH volatility, which keeps breaches scattered.
   - **Skewed-t** *chooses* the right shape. It is a complete parametric model, so it can drive simulation and stress tests. The cost is two extra parameters, and if the shape is wrong, VaR is wrong.
   - **FHS** *lets the data supply* the tail. There is no distribution to get wrong, and it has the closest coverage (4.96% at 95%, 1.23% at 99%). The cost is reliance on the GARCH filter and a thin 99% tail. EVT smooths that tail and confirms the same 2.54% VaR.
3. **VaR is blind to severity.** On breach days, losses average about 45% beyond VaR for both winners, and the worst day was −13.9%. VaR also isn't subadditive (Artzner et al., 1999). Report **Expected Shortfall** alongside VaR.
4. **Monte Carlo is the right tool for multi-day risk.** It simulates the full horizon instead of scaling a one-day number. With 98 windows, though, its backtest is illustrative rather than conclusive.

---

## Repository structure

```
.
├── data.csv                      # NIFTY 50 daily adjusted close (date: DD-MM-YYYY, adj_close)
├── 1_historical_var.py           # Historical Simulation, 250-day window
├── 2_normal_parametric_var.py    # Normal (variance-covariance) VaR, 250-day window
├── 3_garch_normal_var.py         # GARCH(1,1)-Normal, walk-forward
├── 4_garch_t_var.py              # GARCH(1,1)-Student-t, walk-forward
├── 5_mc_garch_var.py             # Monte Carlo 10-day VaR on simulated GARCH-t paths
└── outputs/                      # VaR series (.csv) and plots (.png) written by the scripts
```

Each script is self-contained. It loads `data.csv`, computes log returns, estimates rolling VaR at 95% and 99%, and prints the latest VaR and the breach count against the expected count. It then writes `outputs/<model>_var_series.csv` and a plot.

---

## Quick start

```bash
git clone https://github.com/nirmay18/VaR_analysis.git
cd VaR_analysis
pip install numpy "pandas>=2.0" scipy matplotlib arch

python 1_historical_var.py
python 2_normal_parametric_var.py
python 3_garch_normal_var.py      # rolling GARCH refits; takes a moment
python 4_garch_t_var.py
python 5_mc_garch_var.py          # 5,000 simulated paths per refit
```

**Configuration.** Edit the constants at the top of each script:

| Constant | Default | Meaning |
|---|---|---|
| `WINDOW` | 250 (HS, Normal) / 750 (GARCH, MC) | Estimation window in trading days |
| `REFIT_FREQ` | 20 | Days between GARCH refits |
| `CONFIDENCE_LEVELS` | `[0.95, 0.99]` | VaR confidence levels |
| `PORTFOLIO_VALUE` | 1.0 | Set above 1 to express VaR in currency |
| `HORIZON`, `N_SIMS`, `DIST`, `RNG_SEED` | 10, 5000, `"t"`, 42 | Monte Carlo settings |

**Reproducing the common-window numbers for scripts 1–2.** Run scripts 1 and 3 first, then:

```python
import numpy as np, pandas as pd

px = pd.read_csv("data.csv")
r = np.log(px.adj_close / px.adj_close.shift(1)).dropna().to_numpy()
mask = pd.read_csv("outputs/garch_normal_var_series.csv")["VaR_99"].notna().to_numpy()  # 1,957 days from 23 Jan 2018

hs = pd.read_csv("outputs/historical_var_series.csv")
for col in ("VaR_95", "VaR_99"):
    print(col, (r[mask] < -hs[col].to_numpy()[mask]).sum())   # 101 and 26
```

---

## Sample output

| Historical Simulation | GARCH(1,1)-Student-t |
|---|---|
| ![Historical Simulation VaR](outputs/historical_var_plot.png) | ![GARCH-t VaR](outputs/garch_t_var_plot.png) |

| Monte Carlo VaR over time | Simulated 10-day return distribution |
|---|---|
| ![Monte Carlo VaR](outputs/mc_garch_var_plot.png) | ![Terminal distribution](outputs/mc_garch_terminal_distribution.png) |

---

## Limitations and next steps

- [ ] Add GARCH Skewed-t, FHS and FHS-EVT scripts (results above come from the paper).
- [ ] Add Kupiec and Christoffersen tests (plus conditional coverage) to the code. The scripts currently report breach counts only.
- [ ] Report Christoffersen results for Normal Parametric, GARCH-Normal and GARCH-Student-t.
- [ ] Backtest Expected Shortfall forecasts directly (e.g. Acerbi–Székely), not only realised breach-day losses.
- [ ] Try asymmetric volatility models (GJR-GARCH, EGARCH) to separate leverage effects from innovation skew.
- [ ] Lengthen the Monte Carlo evaluation; 98 ten-day windows give low test power.

---

## References

- Artzner, P., Delbaen, F., Eber, J.-M. & Heath, D. (1999). Coherent measures of risk. *Mathematical Finance*, 9(3), 203–228.
- Barone-Adesi, G., Giannopoulos, K. & Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583–602.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841–862.
- Hansen, B. E. (1994). Autoregressive conditional density estimation. *International Economic Review*, 35(3), 705–730.
- J.P. Morgan / Reuters (1996). *RiskMetrics — Technical Document* (4th ed.).
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73–84.
- McNeil, A. J. & Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach. *Journal of Empirical Finance*, 7(3–4), 271–300.

---
