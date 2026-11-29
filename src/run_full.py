"""Full run: ECG2Age on every PTB-XL ECG in Paper A's age range (18 to 89), at the chosen input scaling.

Resumable: raw outputs are cached per chunk in cache/<scaling>_<cohort>/chunk_NNNN.npz (ecg_id + raw output). A crash or
a kill loses at most one chunk; rerunning skips every chunk already on disk. When all chunks exist it writes
results/predictions_<scaling>.csv (ecg_id, patient_id, age, sex, male, first_ecg flag, raw output, age in years).

    python -I src/run_full.py [scaling] [all|first]
        scaling defaults to ecg_zscore (ml4h ZeroMeanStd1); cohort defaults to all (every ECG aged 18 to 89),
        first = only the first ECG per patient (used for the scaling sensitivity run)
"""
import os, sys, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import SCALINGS, CACHE_DIR, RES_DIR, all_in_range, first_ecg, load_record, load_model, predict, to_years, set_threads

CHUNK = 500
BATCH = 32


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def main():
    scaling = sys.argv[1] if len(sys.argv) > 1 else "ecg_zscore"
    cohort = sys.argv[2] if len(sys.argv) > 2 else "all"
    assert cohort in ("all", "first"), cohort
    fn = SCALINGS[scaling]
    set_threads(4, 1)
    full = all_in_range()
    first = set(first_ecg(full).ecg_id)
    d = full if cohort == "all" else full[full.ecg_id.isin(first)].reset_index(drop=True)
    out_dir = os.path.join(CACHE_DIR, f"{scaling}_{cohort}"); os.makedirs(out_dir, exist_ok=True)
    n_chunks = (len(d) + CHUNK - 1) // CHUNK
    todo = [k for k in range(n_chunks) if not os.path.exists(os.path.join(out_dir, f"chunk_{k:04d}.npz"))]
    print(f"[{stamp()}] {len(d)} ECGs, {n_chunks} chunks of {CHUNK}, {len(todo)} to do, scaling {scaling}", flush=True)
    model = load_model() if todo else None
    t0 = time.time()
    for j, k in enumerate(todo):
        rows = d.iloc[k * CHUNK:(k + 1) * CHUNK]
        X = np.stack([fn(load_record(f)) for f in rows.filename_hr]).astype(np.float32)
        p = predict(model, X, BATCH)
        assert np.isfinite(p).all(), f"non-finite prediction in chunk {k}"
        tmp = os.path.join(out_dir, f"chunk_{k:04d}.tmp.npz")
        np.savez(tmp, ecg_id=rows.ecg_id.values, raw=p)
        os.replace(tmp, os.path.join(out_dir, f"chunk_{k:04d}.npz"))        # atomic: a chunk on disk is complete
        el = time.time() - t0; left = el / (j + 1) * (len(todo) - j - 1)
        print(f"[{stamp()}] chunk {k + 1}/{n_chunks} done, {el / 60:.1f} min so far, about {left / 60:.1f} min left", flush=True)
    ids, P = [], []
    for k in range(n_chunks):
        z = np.load(os.path.join(out_dir, f"chunk_{k:04d}.npz"))
        ids.append(z["ecg_id"]); P.append(z["raw"])
    ids = np.concatenate(ids); P = np.concatenate(P)
    assert (ids == d.ecg_id.values).all(), "cached chunks are not in cohort order"
    out = d[["ecg_id", "patient_id", "age", "sex", "male", "recording_date"]].copy()
    out["first_ecg"] = out.ecg_id.isin(first)
    out["pred_raw"] = P
    out["pred_age"] = to_years(P)
    out["scaling"] = scaling
    os.makedirs(RES_DIR, exist_ok=True)
    name = f"predictions_{scaling}.csv"
    out.to_csv(os.path.join(RES_DIR, name), index=False)
    print(f"[{stamp()}] wrote results/{name}: {len(out)} ECGs, {int(out.first_ecg.sum())} first ECGs", flush=True)


if __name__ == "__main__":
    main()
