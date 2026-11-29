"""The two plots the ECG2Age README asks for, plus one comparison with Lima's network. Reads results/results.json
and results/predictions_<primary scaling>.csv; writes PNGs to results/.

  fig_calibration.png    predicted vs true age: binned means with 95% CIs and the identity line
  fig_error_vs_age.png   mean (predicted minus true) by age, raw and with the linear age-bias correction
  fig_compare_lima.png   mean raw error by age for ECG2Age and Lima's network on the same patients
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES_DIR, first_ecg

# Reference palette (dataviz skill, references/palette.md): categorical slots 1 and 2, light surface, text inks.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11, "axes.titleweight": "regular",
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def ci_err(rows, key):
    m = np.array([r[key]["mean"] for r in rows]); lo = np.array([r[key]["ci"][0] for r in rows]); hi = np.array([r[key]["ci"][1] for r in rows])
    return m, np.vstack([m - lo, hi - m])


def grid(ax):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def calibration(res, prim, n):
    b = res["ecg2age"]["binned"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.scatter(prim.age, prim.pred, s=2, color=BLUE, alpha=0.06, linewidths=0, rasterized=True)
    x = np.array([r["mean_true_age"] for r in b["by_true_age"]]); m, e = ci_err(b["by_true_age"], "pred")
    ax.plot([10, 100], [10, 100], color=INK2, linewidth=1, linestyle=(0, (4, 3)), label="identity (predicted = true)")
    ax.errorbar(x, m, yerr=e, color=BLUE, linewidth=2, marker="o", markersize=6, capsize=3, label="mean predicted age, 95% CI")
    ax.set_xlim(15, 92); ax.set_ylim(10, 116)
    ax.set_xlabel("True age (years), binned in 5-year bands"); ax.set_ylabel("Predicted age (years)")
    ax.set_title("Mean predicted age at each true age"); ax.legend(loc="upper left"); grid(ax)
    ax = axes[1]
    xp = np.array([r["mean_pred"] for r in b["by_pred_age"]]); m2, e2 = ci_err(b["by_pred_age"], "true_age")
    ax.plot([10, 100], [10, 100], color=INK2, linewidth=1, linestyle=(0, (4, 3)), label="identity (true = predicted)")
    ax.errorbar(xp, m2, yerr=e2, color=BLUE, linewidth=2, marker="o", markersize=6, capsize=3, label="mean true age, 95% CI")
    ax.set_xlim(10, 100); ax.set_ylim(10, 100)
    ax.set_xlabel("Predicted age (years), binned in 5-year bands"); ax.set_ylabel("True age (years)")
    ax.set_title("Mean true age at each predicted age")
    ax.legend(loc="upper left"); grid(ax)
    shown = [r["lo"] for r in b["by_pred_age"]]
    dropped = [f"{lo} to {lo + 4}" for lo in range(15, 100, 5) if lo not in shown]
    note = f"Not plotted: {b['n_pred_outside_bins']} ECGs predicted at 100 years or more"
    if dropped:
        note += f",\nand the {', '.join(dropped)} band (fewer than {b['min_bin_n_for_pred_bins']} ECGs)"
    ax.text(0.98, 0.03, note + ".", transform=ax.transAxes, ha="right", va="bottom", color=INK2, fontsize=8)
    fig.suptitle(f"ECG2Age on PTB-XL: first ECG of {n:,} patients aged 18 to 89", color=INK, fontsize=12)
    fig.savefig(os.path.join(RES_DIR, "fig_calibration.png"), dpi=200); plt.close(fig)


def error_vs_age(res, n):
    b = res["ecg2age"]["binned"]["by_true_age"]
    x = np.array([r["mean_true_age"] for r in b])
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.axhline(0, color=INK2, linewidth=1)
    m, e = ci_err(b, "error_raw")
    ax.errorbar(x - 0.4, m, yerr=e, color=BLUE, linewidth=2, marker="o", markersize=6, capsize=3, label="raw")
    mc, ec = ci_err(b, "error_corrected")
    ax.errorbar(x + 0.4, mc, yerr=ec, color=ORANGE, linewidth=2, marker="s", markersize=6, capsize=3,
                label="corrected (line fitted on the other half of patients)")
    ax.text(x[0] - 0.4, m[0] + e[1][0] + 0.4, "raw", color=INK, ha="center", va="bottom")
    ax.text(x[0] + 0.4, mc[0] - ec[0][0] - 0.4, "corrected", color=INK, ha="center", va="top")
    ax.set_ylim(min(mc - ec[0]) - 1.0, max(m + e[1]) + 2.0)
    ax.set_xlabel("True age (years), binned in 5-year bands"); ax.set_ylabel("Mean error, predicted minus true (years)")
    ax.set_title(f"ECG2Age on PTB-XL: error by age, first ECG of {n:,} patients, 95% CIs")
    lo_y, hi_y = ax.get_ylim()
    ax.legend(loc="center left", bbox_to_anchor=(0.01, (4.5 - lo_y) / (hi_y - lo_y))); grid(ax)
    fig.savefig(os.path.join(RES_DIR, "fig_error_vs_age.png"), dpi=200); plt.close(fig)


def compare(res, n):
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    ax.axhline(0, color=INK2, linewidth=1)
    for key, colour, marker, label, dx in (("ecg2age", BLUE, "o", "ECG2Age (Broad Institute)", -0.4),
                                           ("lima", ORANGE, "s", "Lima et al. 2021 (Brazil-trained)", 0.4)):
        b = res[key]["binned"]["by_true_age"]; x = np.array([r["mean_true_age"] for r in b]); m, e = ci_err(b, "error_raw")
        ax.errorbar(x + dx, m, yerr=e, color=colour, linewidth=2, marker=marker, markersize=6, capsize=3, label=label)
        i = 6                                                   # the 50 to 54 band: direct label above one line, below the other
        if key == "ecg2age":
            ax.text(x[i] + dx, m[i] + e[1][i] + 0.4, "ECG2Age", color=INK, ha="center", va="bottom")
        else:
            ax.text(x[i] + dx, m[i] - e[0][i] - 0.4, "Lima", color=INK, ha="center", va="top")
    ax.set_xlabel("True age (years), binned in 5-year bands"); ax.set_ylabel("Mean raw error, predicted minus true (years)")
    ax.set_title(f"Two networks on the same {n:,} PTB-XL patients (first ECG), 95% CIs")
    ax.legend(loc="lower left"); grid(ax)
    fig.savefig(os.path.join(RES_DIR, "fig_compare_lima.png"), dpi=200); plt.close(fig)


def main():
    res = json.load(open(os.path.join(RES_DIR, "results.json")))
    scaling = res["provenance"]["input_scaling"]
    d = pd.read_csv(os.path.join(RES_DIR, f"predictions_{scaling}.csv")).rename(columns={"pred_age": "pred"})
    prim = first_ecg(d); n = len(prim)
    assert n == res["cohort"]["first_ecg"]["n_ecgs"]
    calibration(res, prim, n); error_vs_age(res, n); compare(res, n)
    print("wrote fig_calibration.png, fig_error_vs_age.png, fig_compare_lima.png")


if __name__ == "__main__":
    main()
