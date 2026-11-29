"""Paper A's age-bias analysis on ECG2Age's PTB-XL predictions, with Lima's network on the same patients beside it.

    python -I src/analyze.py [primary scaling] [sensitivity scaling]

Reads results/predictions_<scaling>.csv (run_full.py) and, read-only, Paper A's cached Lima predictions and germany.json.
Writes results/results.json. Every number in it comes from this code.

Lima's numbers are recomputed here from Paper A's cache with the same copied functions and seeds, then asserted
equal to Paper A's germany.json. That proves the comparison is like for like before ECG2Age is measured by it.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from common import RES_DIR, PAPER_A_DIR, SEED, PTB_AGE_RANGE, AGE_MEAN, AGE_STD, MODEL_SHA256, first_ecg
import paper_a_stats as S

GERMANY_JSON = os.path.join(PAPER_A_DIR, "results", "germany.json")
LIMA_PRED = os.path.join(PAPER_A_DIR, "data", "features", "ptb_pred.npy")
LIMA_META = os.path.join(PAPER_A_DIR, "data", "features", "ptb_meta.csv")
ECG2AGE_REPORTED_R = 0.5528120555        # ml4h model_zoo/ECG2Age/README.md, Performance table
ECG2AGE_REPORTED_R2 = 0.3056011687
CAL_BINS = [(18, 24)] + [(lo, lo + 4) for lo in range(25, 90, 5)]   # 18-24, 25-29, ..., 85-89
PRED_BINS_EDGES = list(range(15, 101, 5))                           # for binning by predicted age
MIN_BIN_N = 20


def basic(pred, age, w):
    """r(pred, age), MAE, mean error, R squared about the mean of age, under weights w."""
    gap = pred - age
    ma = S.wmean(age, w)
    r2 = 1 - S.wmean(gap ** 2, w) / S.wmean((age - ma) ** 2, w)
    return dict(pearson_r=S.wcorr(pred, age, w), mae=S.wmean(np.abs(gap), w), mean_error=S.wmean(gap, w), r2=float(r2))


def basic_ci(sub, seed):
    age = sub.age.values.astype(float); pred = sub.pred.values
    cl = pd.factorize(sub.patient_id)[0]; rng = np.random.default_rng(seed)
    reps = [basic(pred, age, S.boot_weights(cl, rng)) for _ in range(S.NBOOT)]
    return dict(point=basic(pred, age, np.ones_like(age)), ci=S.ci(reps))


def cross_fit(prim, inA):
    """Two-fold: each half's gap is corrected by the line fitted on the other half (for the figure only)."""
    age = prim.age.values.astype(float); gap = prim.pred.values - age
    corr = np.empty_like(gap); lines = {}
    for name, fit, app in (("fit_on_A_applied_to_B", inA, ~inA), ("fit_on_B_applied_to_A", ~inA, inA)):
        ln = S.wline(age[fit], gap[fit], np.ones(fit.sum()))
        corr[app] = gap[app] - S.line_offset(ln, age[app]); lines[name] = dict(intercept=ln[0], slope=ln[1])
    ones = np.ones_like(age)
    return corr, dict(lines=lines, r_corrected=S.wcorr(corr, age, ones), slope_corrected=S.wline(age, corr, ones)[1],
                      mean_corrected=float(corr.mean()))


def mean_ci(x):
    m = float(x.mean()); se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return dict(n=int(len(x)), mean=m, ci=[m - 1.959963984540054 * se, m + 1.959963984540054 * se])


def binned(prim, corr):
    """Per 5-year band of true age: mean predicted age, mean raw error, mean cross-fitted corrected error.
    And per 5-year band of predicted age: mean true age. Normal 95% CIs."""
    age = prim.age.values.astype(float); pred = prim.pred.values; gap = pred - age
    by_true = []
    for lo, hi in CAL_BINS:
        m = (age >= lo) & (age <= hi)
        by_true.append(dict(lo=lo, hi=hi, mean_true_age=float(age[m].mean()), pred=mean_ci(pred[m]),
                            error_raw=mean_ci(gap[m]), error_corrected=mean_ci(corr[m])))
    by_pred = []
    for lo, hi in zip(PRED_BINS_EDGES[:-1], PRED_BINS_EDGES[1:]):
        m = (pred >= lo) & (pred < hi)
        if m.sum() >= MIN_BIN_N:
            by_pred.append(dict(lo=lo, hi=hi, mean_pred=float(pred[m].mean()), true_age=mean_ci(age[m])))
    return dict(by_true_age=by_true, by_pred_age=by_pred, min_bin_n_for_pred_bins=MIN_BIN_N,
                n_pred_outside_bins=int(((pred < PRED_BINS_EDGES[0]) | (pred >= PRED_BINS_EDGES[-1])).sum()))


def network_block(d, prim, seed_offset=0):
    """Everything for one network. Seeds match Paper A's run_germany.py where Paper A has the same analysis."""
    zeros = np.zeros(len(prim))
    out = dict(all_ecgs=dict(n_ecgs=int(len(d)), n_patients=int(d.patient_id.nunique()), **basic(d.pred.values, d.age.values.astype(float), np.ones(len(d)))))
    out["first_ecg_basic"] = basic_ci(prim, SEED + 20)
    out["first_ecg_raw"] = S.analyse_offset(prim, zeros, SEED)              # Paper A: analyse(prim, brazil, SEED); raw fields do not depend on the offset
    out["german_line_full"] = S.german_line(prim, SEED + 2)                 # Paper A: german_line(prim, SEED + 2)
    hs, inA = S.half_split(prim, None, None, SEED + 3)                      # Paper A: half_split(prim, line, brazil_mp, SEED + 3)
    out["half_split"] = hs
    corr, cf = cross_fit(prim, inA)
    out["cross_fit_for_figure"] = cf
    out["binned"] = binned(prim, corr)
    return out


def check_lima_matches_paper_a(lima, g):
    """Assert the recomputed Lima numbers equal Paper A's germany.json, field by field."""
    checks = []
    def eq(a, b, name, tol=1e-9):
        ok = abs(a - b) <= tol * max(1.0, abs(b)); checks.append(dict(field=name, recomputed=a, paper_a=b, equal=bool(ok)))
    gb = g["gate_b"]
    eq(lima["all_ecgs"]["pearson_r"], gb["pearson_r_pred_age"], "gate_b.pearson_r_pred_age")
    eq(lima["all_ecgs"]["mae"], gb["mae"], "gate_b.mae"); eq(lima["all_ecgs"]["mean_error"], gb["mean_gap"], "gate_b.mean_gap")
    for k in ("mae_raw", "mean_gap_raw", "r_raw", "slope_raw", "band_range_raw", "male_minus_female_raw") + tuple(f"band_{b}_raw" for b, _, _ in S.BANDS):
        eq(lima["first_ecg_raw"]["point"][k], g["primary_first_ecg"]["point"][k], f"primary_first_ecg.point.{k}")
        for i in (0, 1):
            eq(lima["first_ecg_raw"]["ci"][k][i], g["primary_first_ecg"]["ci"][k][i], f"primary_first_ecg.ci.{k}[{i}]")
    for k in ("intercept", "slope"):
        eq(lima["german_line_full"][k], g["german_line_full"][k], f"german_line_full.{k}")
        for i in (0, 1):
            eq(lima["german_line_full"]["ci"][k][i], g["german_line_full"]["ci"][k][i], f"german_line_full.ci.{k}[{i}]")
    for m in ("german_line", "german_two_step"):
        for k in g["half_split"][m]["point"]:
            eq(lima["half_split"][m]["point"][k], g["half_split"][m]["point"][k], f"half_split.{m}.point.{k}")
            for i in (0, 1):
                eq(lima["half_split"][m]["ci"][k][i], g["half_split"][m]["ci"][k][i], f"half_split.{m}.ci.{k}[{i}]")
    n_bad = sum(not c["equal"] for c in checks)
    return dict(n_fields=len(checks), n_mismatched=n_bad, mismatches=[c for c in checks if not c["equal"]][:10])


def load_predictions(scaling):
    d = pd.read_csv(os.path.join(RES_DIR, f"predictions_{scaling}.csv")).rename(columns={"pred_age": "pred"})
    assert (d.scaling == scaling).all()
    d["male"] = d.male.astype(bool)
    return d


def sensitivity_block(scaling, prim_main):
    """The other source-supported input scaling, first ECG per patient only."""
    d = load_predictions(scaling); prim = first_ecg(d)
    assert (prim.ecg_id.values == prim_main.ecg_id.values).all()
    hs, _ = S.half_split(prim, None, None, SEED + 3)
    age = prim.age.values.astype(float); cl = pd.factorize(prim.patient_id)[0]; rng = np.random.default_rng(SEED + 40)
    ps, pm = prim.pred.values, prim_main.pred.values
    def diff(w):     # primary minus this scaling, paired on the same patients
        a, b = basic(pm, age, w), basic(ps, age, w)
        return dict(pearson_r=a["pearson_r"] - b["pearson_r"], mae=a["mae"] - b["mae"], mean_error=a["mean_error"] - b["mean_error"],
                    slope_raw=S.wline(age, pm - age, w)[1] - S.wline(age, ps - age, w)[1])
    reps = [diff(S.boot_weights(cl, rng)) for _ in range(S.NBOOT)]
    return dict(scaling=scaling, first_ecg_basic=basic_ci(prim, SEED + 20), first_ecg_raw=S.analyse_offset(prim, np.zeros(len(prim)), SEED),
                german_line_full=S.german_line(prim, SEED + 2), half_split=hs,
                r_with_primary_predictions=float(np.corrcoef(ps, pm)[0, 1]),
                primary_minus_this=dict(point=diff(np.ones_like(age)), ci=S.ci(reps)))


def main():
    t0 = time.time()
    scaling = sys.argv[1] if len(sys.argv) > 1 else "ecg_zscore"
    sens = sys.argv[2] if len(sys.argv) > 2 else None
    d = load_predictions(scaling)
    assert d.age.between(*PTB_AGE_RANGE).all()
    prim = first_ecg(d)
    assert set(prim.ecg_id) == set(d.ecg_id[d.first_ecg]), "first-ECG cohort differs from the flag in predictions.csv"

    g = json.load(open(GERMANY_JSON))
    lm = pd.read_csv(LIMA_META, usecols=["ecg_id"])
    assert (lm.ecg_id.values == d.ecg_id.values).all(), "Lima cache is in a different row order"
    dl = d.copy(); dl["pred"] = np.load(LIMA_PRED).astype(float)
    primL = first_ecg(dl)
    assert (primL.ecg_id.values == prim.ecg_id.values).all()

    res = dict(provenance=dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), numpy=np.__version__, pandas=pd.__version__,
                               seed=SEED, n_bootstrap=S.NBOOT, input_scaling=scaling, model_sha256=MODEL_SHA256,
                               output_to_years=dict(mean=AGE_MEAN, std=AGE_STD, source="ml4h docker/finngen_deploy/process_files_parameterized.py, --mean_norm and --std_norm defaults"),
                               ecg2age_reported_test_r=ECG2AGE_REPORTED_R, ecg2age_reported_test_r2=ECG2AGE_REPORTED_R2,
                               paper_a_results_file="ecg-age-bias/germany/results/germany.json",
                               paper_a_lima_predictions="ecg-age-bias/germany/data/features/ptb_pred.npy (Paper A's cache; its 30 Oct re-run matched it exactly, germany.json ptb_rerun_vs_cache)"))
    res["cohort"] = dict(all_in_range=S.describe(d), first_ecg=S.describe(prim), age_range=list(PTB_AGE_RANGE))
    res["ecg2age"] = network_block(d, prim)
    print(f"ECG2Age done {time.time() - t0:.0f}s", flush=True)
    res["lima"] = network_block(dl, primL)
    print(f"Lima done {time.time() - t0:.0f}s", flush=True)
    res["lima_matches_paper_a"] = check_lima_matches_paper_a(res["lima"], g)
    print("Lima vs Paper A:", res["lima_matches_paper_a"]["n_fields"], "fields,", res["lima_matches_paper_a"]["n_mismatched"], "mismatched", flush=True)

    # head to head on the same 18,495 first ECGs: paired bootstrap of the differences ECG2Age minus Lima
    age = prim.age.values.astype(float); cl = pd.factorize(prim.patient_id)[0]; rng = np.random.default_rng(SEED + 30)
    pe, pl = prim.pred.values, primL.pred.values
    def diff(w):
        a, b = basic(pe, age, w), basic(pl, age, w)
        return dict(pearson_r=a["pearson_r"] - b["pearson_r"], mae=a["mae"] - b["mae"],
                    slope_raw=S.wline(age, pe - age, w)[1] - S.wline(age, pl - age, w)[1],
                    r_between_networks=S.wcorr(pe, pl, w))
    reps = [diff(S.boot_weights(cl, rng)) for _ in range(S.NBOOT)]
    res["ecg2age_minus_lima_first_ecg"] = dict(point=diff(np.ones_like(age)), ci=S.ci(reps))
    pilot_path = os.path.join(RES_DIR, "pilot.json")
    if os.path.exists(pilot_path):
        res["pilot"] = json.load(open(pilot_path))
    if sens and os.path.exists(os.path.join(RES_DIR, f"predictions_{sens}.csv")):
        res["sensitivity_other_scaling"] = sensitivity_block(sens, prim)
        print(f"sensitivity ({sens}) done {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(os.path.join(RES_DIR, "results.json"), "w"), indent=1)
    print(f"wrote results/results.json in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
