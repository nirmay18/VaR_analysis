"""
Normal (Variance-Covariance) Parametric VaR
=============================================
Assumes log-returns ~ N(mu, sigma^2), estimated over a rolling window.

VaR_t(cl) = -(mu_t + z_(1-cl) * sigma_t)     z from standard normal quantile

Input : data.csv with columns ['date', 'adj_close']
Output: outputs/normal_parametric_var_series.csv, outputs/normal_parametric_var_plot.png
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_FILE         = "data.csv"
DATE_COL          = "date"
PRICE_COL         = "adj_close"
WINDOW            = 250
CONFIDENCE_LEVELS = [0.95, 0.99]
PORTFOLIO_VALUE   = 1.0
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


def rolling_normal_var(returns: pd.Series, window: int, cl: float) -> pd.Series:
    mu = returns.rolling(window=window).mean()
    sigma = returns.rolling(window=window).std()
    z = norm.ppf(1 - cl)
    var = -(mu + z * sigma)
    return var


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

    result = pd.DataFrame({DATE_COL: df[DATE_COL]})
    print(f"Normal Parametric (Var-Covar) VaR | window={WINDOW} | obs={len(df)}\n")

    for cl in CONFIDENCE_LEVELS:
        var_series = rolling_normal_var(returns, WINDOW, cl) * PORTFOLIO_VALUE
        colname = f"VaR_{int(cl*100)}"
        result[colname] = var_series

        stats = backtest_breaches(returns, rolling_normal_var(returns, WINDOW, cl))
        expected_rate = 1 - cl
        latest = var_series.dropna().iloc[-1] if var_series.dropna().shape[0] else np.nan
        print(f"[CL {int(cl*100)}%] latest VaR = {latest:.6f} | "
              f"breaches = {stats['breaches']}/{stats['n_obs']} "
              f"(observed {stats['breach_rate']:.4%}, expected {expected_rate:.4%})")

    print("\nFull-sample static parametric VaR:")
    mu_full, sigma_full = returns.mean(), returns.std()
    for cl in CONFIDENCE_LEVELS:
        z = norm.ppf(1 - cl)
        static_var = -(mu_full + z * sigma_full) * PORTFOLIO_VALUE
        print(f"  CL {int(cl*100)}%: {static_var:.6f}")

    out_csv = os.path.join(OUT_DIR, "normal_parametric_var_series.csv")
    result.to_csv(out_csv, index=False)
    print(f"\nSaved rolling VaR series -> {out_csv}")

    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(df[DATE_COL], returns, color="lightgray", lw=0.6, label="Log return")
    for cl in CONFIDENCE_LEVELS:
        ax1.plot(result[DATE_COL], -result[f"VaR_{int(cl*100)}"],
                  lw=1.2, label=f"-VaR {int(cl*100)}%")
    ax1.set_title(f"Normal Parametric VaR (window={WINDOW})")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Log return")
    ax1.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "normal_parametric_var_plot.png")
    fig.savefig(out_png, dpi=140)
    print(f"Saved plot -> {out_png}")


if __name__ == "__main__":
    main()
