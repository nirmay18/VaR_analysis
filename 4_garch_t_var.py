"""
GARCH(1,1)-Student-t VaR
==========================
Same conditional-variance dynamics as the Normal-GARCH model, but
standardized innovations follow a Student-t distribution (fat tails),
with degrees of freedom (nu) estimated by the GARCH fit itself.

h_t = omega + alpha * eps_{t-1}^2 + beta * h_{t-1}
q_std = t.ppf(1-cl, nu) / sqrt(nu / (nu-2))     # unit-variance standardized t quantile
VaR_t(cl) = -(mu + q_std * sqrt(h_t))

Requires: pip install arch
Input : data.csv with columns ['date', 'adj_close']
Output: outputs/garch_t_var_series.csv, outputs/garch_t_var_plot.png
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from arch import arch_model
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_FILE         = "data.csv"
DATE_COL          = "date"
PRICE_COL         = "adj_close"
WINDOW            = 750
REFIT_FREQ        = 20
CONFIDENCE_LEVELS = [0.95, 0.99]
PORTFOLIO_VALUE   = 1.0
SCALE             = 100.0
OUT_DIR           = "outputs"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names: strip whitespace/BOM, lowercase, so 'Date', ' date',
    # 'Adj Close' etc. all resolve to DATE_COL / PRICE_COL as configured above
    df.columns = [str(c).strip().lstrip("\ufeff").lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in (DATE_COL, PRICE_COL) if c not in df.columns]
    if missing:
        raise KeyError(
            f"Column(s) {missing} not found in {path}. "
            f"Available columns: {list(df.columns)}. "
            f"Update DATE_COL / PRICE_COL at the top of this script to match."
        )
    # dayfirst=True handles DD-MM-YYYY; format='mixed' tolerates inconsistent
    # date formats within the same column (e.g. some rows DD-MM-YYYY, others ISO)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], dayfirst=True, format="mixed")
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df[PRICE_COL] = pd.to_numeric(df[PRICE_COL], errors="coerce")
    df = df.dropna(subset=[PRICE_COL])
    df["log_return"] = np.log(df[PRICE_COL] / df[PRICE_COL].shift(1))
    df = df.dropna(subset=["log_return"]).reset_index(drop=True)
    return df


def rolling_garch_t_variance(rets_scaled: np.ndarray, window: int, refit_freq: int):
    """
    Walk-forward one-step-ahead conditional variance using GARCH(1,1)-Student-t.
    Returns arrays (h_forecast, mu_forecast, nu_forecast).
    """
    n = len(rets_scaled)
    h_forecast = np.full(n, np.nan)
    mu_forecast = np.full(n, np.nan)
    nu_forecast = np.full(n, np.nan)

    t_idx = window
    while t_idx < n:
        train = rets_scaled[t_idx - window:t_idx]
        am = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
        res = am.fit(disp="off")
        omega = res.params["omega"]
        alpha = res.params["alpha[1]"]
        beta = res.params["beta[1]"]
        mu = res.params["mu"]
        nu = res.params["nu"]

        h_prev = res.conditional_volatility[-1] ** 2
        eps_prev = train[-1] - mu

        block_end = min(t_idx + refit_freq, n)
        for day in range(t_idx, block_end):
            h_next = omega + alpha * eps_prev ** 2 + beta * h_prev
            h_forecast[day] = h_next
            mu_forecast[day] = mu
            nu_forecast[day] = nu
            eps_prev = rets_scaled[day] - mu
            h_prev = h_next
        t_idx = block_end

    return h_forecast, mu_forecast, nu_forecast


def backtest_breaches(returns: pd.Series, var_series: pd.Series) -> dict:
    aligned = pd.concat([returns, var_series], axis=1).dropna()
    aligned.columns = ["ret", "var"]
    breaches = (aligned["ret"] < -aligned["var"]).sum()
    n_obs = len(aligned)
    return {"n_obs": n_obs, "breaches": int(breaches),
            "breach_rate": breaches / n_obs if n_obs else np.nan}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data(DATA_FILE)
    returns = df["log_return"]
    rets_scaled = returns.values * SCALE

    print(f"GARCH(1,1)-Student-t VaR | window={WINDOW}, refit_freq={REFIT_FREQ} | obs={len(df)}")
    print("Fitting rolling GARCH-t models (this may take a moment)...\n")

    h_fc, mu_fc, nu_fc = rolling_garch_t_variance(rets_scaled, WINDOW, REFIT_FREQ)
    sigma_fc = np.sqrt(h_fc) / SCALE
    mu_fc_unscaled = mu_fc / SCALE

    result = pd.DataFrame({DATE_COL: df[DATE_COL], "cond_vol": sigma_fc, "nu": nu_fc})

    for cl in CONFIDENCE_LEVELS:
        # standardized (unit-variance) Student-t quantile, varies by fitted nu
        q_std = np.array([
            student_t.ppf(1 - cl, dof) / np.sqrt(dof / (dof - 2)) if not np.isnan(dof) else np.nan
            for dof in nu_fc
        ])
        var_arr = -(mu_fc_unscaled + q_std * sigma_fc) * PORTFOLIO_VALUE
        colname = f"VaR_{int(cl*100)}"
        result[colname] = var_arr

        var_series = pd.Series(var_arr, index=returns.index)
        stats = backtest_breaches(returns, var_series)
        expected_rate = 1 - cl
        valid = var_series.dropna()
        latest = valid.iloc[-1] if len(valid) else np.nan
        print(f"[CL {int(cl*100)}%] latest VaR = {latest:.6f} | "
              f"breaches = {stats['breaches']}/{stats['n_obs']} "
              f"(observed {stats['breach_rate']:.4%}, expected {expected_rate:.4%})")

    valid_nu = result["nu"].dropna()
    if len(valid_nu):
        print(f"\nFitted degrees of freedom (nu): mean={valid_nu.mean():.2f}, "
              f"min={valid_nu.min():.2f}, max={valid_nu.max():.2f}")

    out_csv = os.path.join(OUT_DIR, "garch_t_var_series.csv")
    result.to_csv(out_csv, index=False)
    print(f"\nSaved rolling VaR series -> {out_csv}")

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(df[DATE_COL], returns, color="lightgray", lw=0.6, label="Log return")
    for cl in CONFIDENCE_LEVELS:
        ax1.plot(result[DATE_COL], -result[f"VaR_{int(cl*100)}"],
                  lw=1.2, label=f"-VaR {int(cl*100)}%")
    ax1.set_title(f"GARCH(1,1)-Student-t VaR (window={WINDOW}, refit every {REFIT_FREQ}d)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Log return")
    ax1.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "garch_t_var_plot.png")
    fig.savefig(out_png, dpi=140)
    print(f"Saved plot -> {out_png}")


if __name__ == "__main__":
    main()
