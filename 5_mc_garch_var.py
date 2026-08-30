"""
Monte Carlo VaR on GARCH-simulated Paths
==========================================
GARCH(1,1)-Student-t is refit periodically on a rolling window. At each
refit point, N_SIMS full HORIZON-day return paths are simulated directly
from the fitted conditional-variance process (via arch's built-in
'simulation' forecasting method), preserving volatility clustering across
the horizon. The empirical quantile of the simulated *cumulative* HORIZON-day
log-return distribution gives the Monte Carlo VaR -- no closed-form normal
or t quantile is used, unlike the analytic GARCH-Normal / GARCH-t scripts.

Requires: pip install arch
Input : data.csv with columns ['date', 'adj_close']
Output: outputs/mc_garch_var_series.csv, outputs/mc_garch_var_plot.png,
        outputs/mc_garch_terminal_distribution.png (last refit point only)
"""

import os
import warnings
import numpy as np
import pandas as pd
from arch import arch_model
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
DATA_FILE         = "data.csv"
DATE_COL          = "date"
PRICE_COL         = "adj_close"
WINDOW            = 750          # rolling estimation window for GARCH fit
REFIT_FREQ        = 20           # re-estimate + re-simulate every N days
HORIZON           = 10           # VaR horizon in trading days
N_SIMS            = 5000         # Monte Carlo paths per refit point
DIST              = "t"          # 't' or 'normal' innovation distribution
CONFIDENCE_LEVELS = [0.95, 0.99]
PORTFOLIO_VALUE   = 1.0
SCALE             = 100.0
OUT_DIR           = "outputs"
RNG_SEED          = 42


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


def realized_horizon_return(returns: np.ndarray, start: int, horizon: int):
    """Actual cumulative log-return over [start, start+horizon), or NaN if truncated."""
    end = start + horizon
    if end > len(returns):
        return np.nan
    return returns[start:end].sum()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng_state = np.random.RandomState(RNG_SEED)

    df = load_data(DATA_FILE)
    returns = df["log_return"].values
    n = len(returns)
    rets_scaled = returns * SCALE

    print(f"Monte Carlo VaR on GARCH({DIST})-simulated paths")
    print(f"window={WINDOW}, refit/sim every {REFIT_FREQ}d, horizon={HORIZON}d, "
          f"sims={N_SIMS} | obs={n}\n")

    refit_dates, refit_var = [], {cl: [] for cl in CONFIDENCE_LEVELS}
    realized_returns = []
    last_terminal_dist = None
    last_terminal_date = None

    t = WINDOW
    while t + HORIZON <= n:
        train = rets_scaled[t - WINDOW:t]
        am = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1, dist=DIST)
        res = am.fit(disp="off")

        fc = res.forecast(horizon=HORIZON, method="simulation",
                           simulations=N_SIMS, reindex=False,
                           random_state=rng_state)
        # simulated daily returns (already includes mu + GARCH vol path), shape (1, N_SIMS, HORIZON)
        sim_daily = fc.simulations.values[0] / SCALE          # unscale -> log-return units
        sim_cum_return = sim_daily.sum(axis=1)                # cumulative HORIZON-day log-return per path

        date = df[DATE_COL].iloc[t]
        refit_dates.append(date)
        for cl in CONFIDENCE_LEVELS:
            var_h = -np.quantile(sim_cum_return, 1 - cl) * PORTFOLIO_VALUE
            refit_var[cl].append(var_h)

        realized_returns.append(realized_horizon_return(returns, t, HORIZON))

        last_terminal_dist = sim_cum_return
        last_terminal_date = date

        t += REFIT_FREQ

    result = pd.DataFrame({DATE_COL: refit_dates, "realized_horizon_return": realized_returns})
    for cl in CONFIDENCE_LEVELS:
        result[f"VaR_{int(cl*100)}_{HORIZON}d"] = refit_var[cl]

    print("Backtest (realized cumulative HORIZON-day return vs. MC VaR at refit date):")
    for cl in CONFIDENCE_LEVELS:
        col = f"VaR_{int(cl*100)}_{HORIZON}d"
        aligned = result.dropna(subset=["realized_horizon_return", col])
        breaches = (aligned["realized_horizon_return"] < -aligned[col]).sum()
        n_obs = len(aligned)
        rate = breaches / n_obs if n_obs else np.nan
        latest = result[col].dropna().iloc[-1] if result[col].notna().any() else np.nan
        print(f"[CL {int(cl*100)}%] latest {HORIZON}d VaR = {latest:.6f} | "
              f"breaches = {breaches}/{n_obs} (observed {rate:.4%}, expected {1-cl:.4%})")

    out_csv = os.path.join(OUT_DIR, "mc_garch_var_series.csv")
    result.to_csv(out_csv, index=False)
    print(f"\nSaved refit-point VaR series -> {out_csv}")

    # Plot 1: VaR through time vs. realized horizon return
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(result[DATE_COL], result["realized_horizon_return"],
              color="lightgray", lw=0.8, label=f"Realized {HORIZON}d return")
    for cl in CONFIDENCE_LEVELS:
        ax1.plot(result[DATE_COL], -result[f"VaR_{int(cl*100)}_{HORIZON}d"],
                  lw=1.2, label=f"-VaR {int(cl*100)}% ({HORIZON}d)")
    ax1.set_title(f"Monte Carlo GARCH-{DIST} VaR, {HORIZON}-day horizon "
                  f"(refit every {REFIT_FREQ}d, {N_SIMS} sims)")
    ax1.set_xlabel("Refit date")
    ax1.set_ylabel(f"{HORIZON}-day cumulative log return")
    ax1.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "mc_garch_var_plot.png")
    fig.savefig(out_png, dpi=140)
    print(f"Saved plot -> {out_png}")

    # Plot 2: terminal simulated distribution at the last refit point
    if last_terminal_dist is not None:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.hist(last_terminal_dist, bins=60, color="steelblue", alpha=0.75)
        for cl in CONFIDENCE_LEVELS:
            q = np.quantile(last_terminal_dist, 1 - cl)
            ax2.axvline(q, color="crimson", ls="--", lw=1.2,
                        label=f"VaR {int(cl*100)}% cutoff")
        ax2.set_title(f"Simulated {HORIZON}-day cumulative return distribution\n"
                      f"(as of {pd.Timestamp(last_terminal_date).date()}, N={N_SIMS})")
        ax2.set_xlabel(f"{HORIZON}-day cumulative log return")
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        out_png2 = os.path.join(OUT_DIR, "mc_garch_terminal_distribution.png")
        fig2.savefig(out_png2, dpi=140)
        print(f"Saved terminal distribution plot -> {out_png2}")


if __name__ == "__main__":
    main()
