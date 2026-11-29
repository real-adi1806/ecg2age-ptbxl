"""Pilot: 500 random ECGs from Paper A's first-ECG cohort (fixed seed), every candidate input scaling, plus a
lead-order negative control. Reports r and MAE against true age for each, the spread of the raw outputs (to tell
years from a standardised value), and the time per batch. Writes results/pilot.json."""
import json, os, sys, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import (SCALINGS, ML4H_REST_ORDER, SEED, RES_DIR, CACHE_DIR, AGE_MEAN, AGE_STD, all_in_range, first_ecg,
                    load_record, load_model, predict, to_years, scale_ecg_zscore, set_threads)

N = 500
BATCH = 32


def stats(z, age):
    p = to_years(z)
    return dict(raw_output_mean=float(z.mean()), raw_output_sd=float(z.std(ddof=1)),
                pearson_r=float(np.corrcoef(p, age)[0, 1]), mae=float(np.abs(p - age).mean()),
                mean_pred=float(p.mean()), sd_pred=float(p.std(ddof=1)), min_pred=float(p.min()), max_pred=float(p.max()),
                mean_error=float((p - age).mean()))


def main():
    set_threads(4, 1)
    prim = first_ecg(all_in_range())
    smp = prim.sample(N, random_state=SEED).reset_index(drop=True)
    age = smp.age.values.astype(float)
    t = time.time()
    raw = np.stack([load_record(f) for f in smp.filename_hr])
    t_load = time.time() - t
    model = load_model()
    out = dict(n=N, seed=SEED, cohort="Paper A first-ECG cohort, ages 18 to 89", n_cohort=int(len(prim)),
               sample_mean_age=float(age.mean()), sample_sd_age=float(age.std(ddof=1)),
               seconds_to_read_records=round(t_load, 2), years_from_raw=dict(mean=AGE_MEAN, std=AGE_STD), scalings={})
    saved = dict(ecg_id=smp.ecg_id.values, age=age)
    model.predict(scale_ecg_zscore(raw[0])[None], verbose=0)        # warm-up, not timed
    for name, fn in SCALINGS.items():
        X = np.stack([fn(x) for x in raw]).astype(np.float32)
        t = time.time(); p = predict(model, X, BATCH); dt = time.time() - t
        out["scalings"][name] = dict(stats(p, age), seconds=round(dt, 2), seconds_per_ecg=round(dt / N, 4)); saved[name] = p
        print(name, json.dumps(out["scalings"][name]), flush=True)
    # negative control: the source scaling, leads fed in ml4h's other order (ECG_REST_LEADS)
    Xs = np.stack([scale_ecg_zscore(x[:, [0, 1, 2, 6, 7, 8, 9, 10, 11, 5, 4, 3]]) for x in raw]).astype(np.float32)
    p = predict(model, Xs, BATCH)
    out["control_wrong_lead_order"] = dict(stats(p, age), order=ML4H_REST_ORDER, scaling="ecg_zscore"); saved["control_wrong_lead_order"] = p
    print("control_wrong_lead_order", json.dumps(out["control_wrong_lead_order"]), flush=True)
    # control: the source scaling with the time axis reversed (should hurt if the network reads morphology)
    Xr = np.stack([scale_ecg_zscore(x[::-1]) for x in raw]).astype(np.float32)
    p = predict(model, Xr, BATCH)
    out["control_time_reversed"] = dict(stats(p, age), scaling="ecg_zscore"); saved["control_time_reversed"] = p
    print("control_time_reversed", json.dumps(out["control_time_reversed"]), flush=True)
    os.makedirs(RES_DIR, exist_ok=True); os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(os.path.join(CACHE_DIR, "pilot_outputs.npz"), **saved)
    json.dump(out, open(os.path.join(RES_DIR, "pilot.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
