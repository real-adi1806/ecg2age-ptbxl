"""Write ISSUE-DRAFT.md (a draft GitHub issue for broadinstitute/ml4h) with every number read from results.json
and results/pilot.json, so the draft cannot drift from the analysis. DRAFT ONLY: nothing here posts anything."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, RES_DIR, AGE_MEAN, AGE_STD, MODEL_SHA256
from make_summary import BANNED


def main():
    r = json.load(open(os.path.join(RES_DIR, "results.json")))
    pilot = json.load(open(os.path.join(RES_DIR, "pilot.json")))
    e = r["ecg2age"]; p, c = e["first_ecg_basic"]["point"], e["first_ecg_basic"]["ci"]
    raw = e["first_ecg_raw"]["point"]; n = r["cohort"]["first_ecg"]["n_ecgs"]
    bt = e["binned"]["by_true_age"]
    under70 = [b["error_raw"]["mean"] for b in bt if b["hi"] < 70]
    pz = pilot["scalings"]["ecg_zscore"]
    sens = r.get("sensitivity_other_scaling")
    sens_line = ""
    sr = sens["first_ecg_basic"]["point"]["pearson_r"] if sens else pilot["scalings"]["lead_zscore"]["pearson_r"]
    if sens:
        sp = sens["first_ecg_basic"]["point"]
        sens_line = ("\n- With a per-lead z-score instead, as in the FinnGen script, the same ECGs give "
                     f"r = {sp['pearson_r']:.3f}, MAE {sp['mae']:.1f} years and a slope of "
                     f"{sens['first_ecg_raw']['point']['slope_raw']:+.3f}, so the slope depends on which scaling is right.")
    text = f"""# DRAFT ONLY. Not posted. For broadinstitute/ml4h issues.

**Title:** ECG2Age: calibration and error vs age plots on PTB-XL, plus two questions about input and output scaling

Hi, and thanks for putting ECG2Age in the model zoo. The README asks for "a calibration plot and error vs age plot",
so I ran the model on PTB-XL and made both (attached). Two things in the README did not match what I found in
the code, so I have questions at the end.

**Setup**

- Data: PTB-XL 1.0.3 (PhysioNet, German hospital ECGs, 500 Hz, 10 s, 12 leads), first ECG per patient, ages 18
  to 89: {n:,} ECGs.
- Model: `model_zoo/ECG2Age/ECG2Age.keras` from master (sha256 `{MODEL_SHA256[:16]}...`), loaded with
  `keras.models.load_model(..., compile=False)` in Keras 3.15.1 and TensorFlow 2.21 on CPU.
- Input: 5,000 samples x 12 leads in the order I, II, III, aVR, aVL, aVF, V1 to V6, no filtering or resampling,
  scaled by one mean and one SD over the whole 5000 x 12 array (`ZeroMeanStd1`). I chose that because the input
  layer is `input_ecg_5000_std_continuous`, and `ecg_5000_std` in `ml4h/tensormap/ukb/ecg.py` uses
  `ECG_REST_AMP_LEADS_UKB` and `ZeroMeanStd1()`.
- Output: converted to years as {AGE_MEAN} + {AGE_STD} x output, the `--mean_norm` and `--std_norm` defaults in
  `docker/finngen_deploy/process_files_parameterized.py`.

**Results** (95% CIs from {r['provenance']['n_bootstrap']:,} bootstrap resamples of patients)

- Pearson r = {p['pearson_r']:.3f} ({c['pearson_r'][0]:.3f} to {c['pearson_r'][1]:.3f}), MAE {p['mae']:.1f} years,
  mean error {p['mean_error']:+.1f} years ({c['mean_error'][0]:+.1f} to {c['mean_error'][1]:+.1f}).
- Mean error stays between {min(under70):+.1f} and {max(under70):+.1f} years for ages 18 to 69, then falls to
  {bt[-1]['error_raw']['mean']:+.1f} years at 85 to 89 (error vs age plot).
- The slope of (predicted minus true) on true age is {raw['slope_raw']:+.3f}. On the same patients, the CODE-trained
  network of Lima et al. (2021) gives {r['lima']['first_ecg_raw']['point']['slope_raw']:+.3f}.{sens_line}

PTB-XL is a different population from your test set, so these numbers do not test the r = 0.553 in the README.

**Questions**

1. The README says the output is "chronological age in years", but the raw output looks standardised: on 500
   PTB-XL adults (mean age {pilot['sample_mean_age']:.1f}) it had mean {pz['raw_output_mean']:.2f} and SD
   {pz['raw_output_sd']:.2f}. Are {AGE_MEAN} and {AGE_STD} the right values to convert this checkpoint back to years?
   If so, could the README say so?
2. Which input normalisation did training use? The README says "normalized per-lead (e.g., z-score or min-max)",
   the input layer name points to `ZeroMeanStd1` over the whole ECG, and the FinnGen script uses a per-lead z-score.
   On PTB-XL the whole-ECG version gives the higher r ({p['pearson_r']:.3f} against {sr:.3f} for per-lead,
   same {n:,} ECGs), which is why I used it, but that does not prove it is what training used.

If it helps, I can open a pull request that adds the two plots and a short note on scaling to the README.

Attachments: `results/fig_calibration.png`, `results/fig_error_vs_age.png`.
"""
    bad = [b for b in BANNED if b in text]
    assert not bad, f"banned dash forms in draft: {bad}"
    open(os.path.join(HERE, "ISSUE-DRAFT.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
