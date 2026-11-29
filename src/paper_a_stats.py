"""Paper A's statistics, copied from ecg-age-bias/germany/run_germany.py (30 Oct 2026 run) so that ECG2Age and
Lima's network are measured by the same code. Copied, not imported, because importing run_germany.py pulls in
torch and Lima's network code from a different environment. Logic unchanged; only the imports differ.

Source functions: age_index, age_level_means, wmean, wcorr, wline, line_offset, summarise, boot_weights, ci,
describe, analyse_offset, german_line, local_fit, half_split.
"""
import numpy as np
import pandas as pd

BANDS = [("lt40", 0, 39), ("40-49", 40, 49), ("50-59", 50, 59), ("60-69", 60, 69), ("70-79", 70, 79), ("ge80", 80, 200)]
AGE_POOL = 85
NBOOT = 2000


def age_index(age):
    return np.minimum(age.astype(int), AGE_POOL)


def age_level_means(age, corr, w):
    i = age_index(age)
    s = np.bincount(i, w * corr, minlength=AGE_POOL + 1); n = np.bincount(i, w, minlength=AGE_POOL + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n


def wmean(x, w):
    return float((w * x).sum() / w.sum())


def wcorr(x, y, w):
    mx, my = wmean(x, w), wmean(y, w)
    return float((w * (x - mx) * (y - my)).sum() / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum()))


def wline(age, gap, w):
    ma, mg = wmean(age, w), wmean(gap, w)
    b = (w * (age - ma) * (gap - mg)).sum() / (w * (age - ma) ** 2).sum()
    return float(mg - b * ma), float(b)


def line_offset(line, age):
    return line[0] + line[1] * age


def summarise(pred, age, male, offset, w=None):
    w = np.ones_like(age) if w is None else w
    gap = pred - age
    corr = gap - offset
    s = dict(mae_raw=wmean(np.abs(gap), w), mean_gap_raw=wmean(gap, w), mean_gap_corrected=wmean(corr, w),
             r_raw=wcorr(gap, age, w), r_corrected=wcorr(corr, age, w),
             slope_raw=wline(age, gap, w)[1], slope_corrected=wline(age, corr, w)[1],
             pct_over_plus8=100 * wmean((corr > 8).astype(float), w), pct_under_minus8=100 * wmean((corr < -8).astype(float), w))
    dummies = []
    for k, lo, hi in BANDS:
        m = ((age >= lo) & (age <= hi)).astype(float)
        s[f"band_{k}_raw"] = wmean(gap, w * m); s[f"band_{k}_corrected"] = wmean(corr, w * m)
        dummies.append(m)
    bands = [s[f"band_{k}_corrected"] for k, _, _ in BANDS]
    s["band_range_corrected"] = max(bands) - min(bands)
    s["male_corrected"] = wmean(corr, w * male); s["female_corrected"] = wmean(corr, w * ~male)
    s["male_minus_female"] = s["male_corrected"] - s["female_corrected"]
    raw_bands = [s[f"band_{k}_raw"] for k, _, _ in BANDS]
    s["band_range_raw"] = max(raw_bands) - min(raw_bands)
    s["male_minus_female_raw"] = wmean(gap, w * male) - wmean(gap, w * ~male)
    s["pct_over_plus8_raw"] = 100 * wmean((gap > 8).astype(float), w); s["pct_under_minus8_raw"] = 100 * wmean((gap < -8).astype(float), w)
    X = np.column_stack([male.astype(float)] + dummies)
    XtW = X.T * w
    s["male_minus_female_band_adjusted"] = float(np.linalg.solve(XtW @ X, XtW @ corr)[0])
    return s


def boot_weights(cluster, rng):
    n = cluster.max() + 1
    return np.bincount(rng.integers(0, n, n), minlength=n)[cluster].astype(float)


def ci(reps):
    return {k: [float(np.percentile([r[k] for r in reps], 2.5)), float(np.percentile([r[k] for r in reps], 97.5))] for k in reps[0]}


def describe(sub):
    age = sub.age.values
    return dict(n_ecgs=int(len(sub)), n_patients=int(sub.patient_id.nunique()), mean_age=float(age.mean()),
                sd_age=float(age.std(ddof=1)), min_age=float(age.min()), max_age=float(age.max()),
                pct_male=float(100 * sub.male.mean()),
                band_n={k: int(((age >= lo) & (age <= hi)).sum()) for k, lo, hi in BANDS})


def analyse_offset(sub, off, seed):
    age = sub.age.values.astype(float); args = (sub.pred.values, age, sub.male.values)
    cl = pd.factorize(sub.patient_id)[0]; rng = np.random.default_rng(seed)
    reps = [summarise(*args, off, boot_weights(cl, rng)) for _ in range(NBOOT)]
    return dict(cohort=describe(sub), point=summarise(*args, off), ci=ci(reps))


def german_line(sub, seed):
    age = sub.age.values.astype(float); gap = sub.pred.values - age
    a, b = wline(age, gap, np.ones_like(age))
    cl = pd.factorize(sub.patient_id)[0]; rng = np.random.default_rng(seed)
    reps = [dict(zip(("intercept", "slope"), wline(age, gap, boot_weights(cl, rng)))) for _ in range(NBOOT)]
    return dict(intercept=a, slope=b, ci=ci(reps))


def local_fit(ageA, gapA, w):
    ln = wline(ageA, gapA, w)
    return ln, age_level_means(ageA, gapA - line_offset(ln, ageA), w)


def half_split(prim, brazil, brazil_mp, seed):
    """Paper A's half split. brazil / brazil_mp may be None: ECG2Age has no external training-cohort line, so only
    the locally fitted (German) line and the German two-step are computed in that case."""
    pats = np.sort(prim.patient_id.unique()); perm = np.random.default_rng(seed).permutation(pats)
    inA = prim.patient_id.isin(set(perm[: len(perm) // 2])).values
    A, B = prim[inA], prim[~inA]
    ageA = A.age.values.astype(float); gapA = A.pred.values - ageA
    ageB = B.age.values.astype(float); argsB = (B.pred.values, ageB, B.male.values); iB = age_index(ageB)
    de, de_mp = local_fit(ageA, gapA, np.ones_like(ageA))
    assert not np.isnan(de_mp[np.unique(iB)]).any(), "an integer age in the test half has no patient in the fit half"
    off = lambda ln, mp: line_offset(ln, ageB) + (0 if mp is None else mp[iB])
    clA, clB = pd.factorize(A.patient_id)[0], pd.factorize(B.patient_id)[0]
    keys = ("german_line", "german_two_step") if brazil is None else ("brazil_line", "german_line", "brazil_two_step", "german_two_step")
    rng = np.random.default_rng(seed + 1); reps = {k: [] for k in keys}
    for _ in range(NBOOT):
        ln, mp = local_fit(ageA, gapA, boot_weights(clA, rng)); wB = boot_weights(clB, rng)
        mp = np.where(np.isnan(mp), de_mp, mp)
        if brazil is not None:
            reps["brazil_line"].append(summarise(*argsB, off(brazil, None), wB))
        reps["german_line"].append(summarise(*argsB, off(ln, None), wB))
        if brazil is not None:
            reps["brazil_two_step"].append(summarise(*argsB, off(brazil, brazil_mp), wB))
        reps["german_two_step"].append(summarise(*argsB, off(ln, mp), wB))
    pts = dict(german_line=off(de, None), german_two_step=off(de, de_mp))
    if brazil is not None:
        pts.update(brazil_line=off(brazil, None), brazil_two_step=off(brazil, brazil_mp))
    out = dict(n_patients_fit=int(len(A)), n_patients_test=int(len(B)), german_line_on_fit_half=dict(intercept=de[0], slope=de[1]),
               test_cohort=describe(B))
    for k in reps:
        out[k] = dict(point=summarise(*argsB, pts[k]), ci=ci(reps[k]))
    return out, inA
