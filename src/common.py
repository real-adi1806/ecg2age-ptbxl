"""Shared pieces: paths, the Paper A PTB-XL cohort, the record loader, the input scalings, the model loader.

Cohort, copied from Paper A (ecg-age-bias/germany), not re-invented:
  common.py      PTB_AGE_RANGE = (18, 89), applied to ptbxl_database.csv
  run_germany.py first ECG per patient: sort by (patient_id, recording_date, ecg_id), keep the first row per patient
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PTB_DIR = os.environ.get("PTBXL_DIR", os.path.expanduser("~/datasets/ptb-xl"))
MODEL_PATH = os.path.join(HERE, "models", "ECG2Age.keras")
MODEL_SHA256 = "f840659e9c7c694ecbc7b6217cc66ec0d1450d5644e5d90f3a030fd0e48b2e8c"   # Git LFS pointer in ml4h
MODEL_BYTES = 398462559
CACHE_DIR = os.path.join(HERE, "cache")
RES_DIR = os.path.join(HERE, "results")
PAPER_A_DIR = os.environ.get("PAPER_A_DIR", os.path.join(os.path.dirname(HERE), "ecg-age-gap-bias", "germany"))   # a clone of github.com/real-adi1806/ecg-age-gap-bias

PTB_AGE_RANGE = (18, 89)          # Paper A, germany/common.py line 13
PTB_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# ml4h ecg_5000_std (ml4h/tensormap/ukb/ecg.py 458-461) uses ECG_REST_AMP_LEADS_UKB (ml4h/defines.py 132-135):
# I 0, II 1, III 2, aVR 3, aVL 4, aVF 5, V1..V6 6..11. That is PTB-XL's own order, so no reordering is needed.
ML4H_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# ml4h ECG_REST_LEADS (defines.py 112-115), a different order used by other ml4h tensormaps; used only as a
# negative control to show that lead order matters to this network.
ML4H_REST_ORDER = ["I", "II", "III", "V1", "V2", "V3", "V4", "V5", "V6", "AVF", "AVL", "AVR"]
EPS = 1e-7                        # ml4h/defines.py line 25

SEED = 20261028                   # Paper A's seed (run_germany.py)


def set_threads(intra=4, inter=1):
    """Keep TensorFlow from taking every core: the machine is in use."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(intra)
    tf.config.threading.set_inter_op_parallelism_threads(inter)


def load_model():
    import keras
    size = os.path.getsize(MODEL_PATH)
    assert size == MODEL_BYTES, f"model file is {size} bytes, expected {MODEL_BYTES}"
    return keras.models.load_model(MODEL_PATH, compile=False)


def all_in_range():
    """Every PTB-XL ECG with age in Paper A's range (Paper A's gate B set)."""
    full = pd.read_csv(os.path.join(PTB_DIR, "ptbxl_database.csv"))
    d = full[(full.age >= PTB_AGE_RANGE[0]) & (full.age <= PTB_AGE_RANGE[1])].reset_index(drop=True)
    d["male"] = d.sex.values == 0     # Paper A checked this coding: 0 = male (run_germany.py sex_coding_check)
    return d


def first_ecg(d):
    """Paper A's primary cohort: the first ECG per patient."""
    return d.sort_values(["patient_id", "recording_date", "ecg_id"]).drop_duplicates("patient_id").reset_index(drop=True)


def load_record(filename_hr, order=PTB_LEADS):
    """One PTB-XL 500 Hz record in millivolts, shape (5000, 12), leads in the requested order. No resampling."""
    import wfdb
    s, meta = wfdb.rdsamp(os.path.join(PTB_DIR, filename_hr))
    assert meta["fs"] == 500 and s.shape == (5000, 12), (filename_hr, meta["fs"], s.shape)
    assert list(meta["sig_name"]) == PTB_LEADS, meta["sig_name"]
    assert list(meta["units"]) == ["mV"] * 12, meta["units"]
    s = np.nan_to_num(s).astype(np.float32)
    if order != PTB_LEADS:
        s = s[:, [PTB_LEADS.index(k) for k in order]]
    return s


# ---------------------------------------------------------------- input scalings
def scale_ecg_zscore(x):
    """ml4h ZeroMeanStd1 (ml4h/normalizer.py 35-39): one mean and one std over the whole (5000, 12) tensor."""
    x = x - x.mean()
    return x / (x.std() + EPS)


def scale_lead_zscore(x):
    """Per-lead z-score (the README's example wording)."""
    x = x - x.mean(axis=0, keepdims=True)
    return x / (x.std(axis=0, keepdims=True) + EPS)


def scale_lead_minmax(x):
    """Per-lead min-max to [0, 1] (the README's other example)."""
    lo, hi = x.min(axis=0, keepdims=True), x.max(axis=0, keepdims=True)
    return (x - lo) / (hi - lo + EPS)


def scale_lead_minmax_pm1(x):
    """Per-lead min-max to [-1, 1]."""
    return 2 * scale_lead_minmax(x) - 1


def scale_none_mv(x):
    """No scaling: millivolts as stored."""
    return x


SCALINGS = {
    "ecg_zscore": scale_ecg_zscore,          # what the ml4h source says
    "lead_zscore": scale_lead_zscore,
    "lead_minmax_01": scale_lead_minmax,
    "lead_minmax_pm1": scale_lead_minmax_pm1,
    "none_mV": scale_none_mv,
}


# The network's output is a standardised age, not years (pilot: raw outputs had mean 0.64, sd 0.90 on adults).
# De-normalisation constants: the defaults of --mean_norm and --std_norm in ml4h's FinnGen deployment script for
# this model (docker/finngen_deploy/process_files_parameterized.py lines 461-466, help text "Mean used to
# normalise the training target (for de-normalising predictions)"; the same defaults in
# docker/finngen_deploy_transformer/process_files_parameterized.py lines 727-732). That script loads
# "ecg2age_v2025_09_11.keras", taps layer "activation_18" and names the output key 'output_age_continuous', all of
# which match this file (saved 2025-09-11). Not stated in the ECG2Age README.
AGE_MEAN = 54.4974
AGE_STD = 20.7367


def to_years(z):
    """ml4h denorm (deploy script line 241 / 490): x * std + mean."""
    return np.asarray(z, dtype=np.float64) * AGE_STD + AGE_MEAN


def predict(model, X, batch=32):
    """X float32 (N, 5000, 12) -> raw network outputs (N,), standardised age. Use to_years() for years."""
    out = model.predict(X, batch_size=batch, verbose=0)
    if isinstance(out, dict):          # Keras 3 returns {output name: array} for this model
        assert list(out) == ["output_age_continuous"], list(out)
        out = out["output_age_continuous"]
    return np.asarray(out, dtype=np.float64).reshape(-1)
