# ecg2age-ptbxl

**How does the Broad Institute's open ECG2Age network behave on German patients it has never seen?** This repository runs ECG2Age (from [ml4h](https://github.com/broadinstitute/ml4h), `model_zoo/ECG2Age`) unchanged on 18,495 adults in PTB-XL, puts Lima et al.'s network on the same patients, and measures both with the same age-bias code. It also makes the calibration plot and the error-by-age plot that the ECG2Age model card asks users for.

![Mean raw error by true age for ECG2Age and Lima et al.'s network on the same 18,495 PTB-XL patients](results/fig_compare_lima.png)

PTB-XL records no outcomes, so everything here concerns the predicted age itself, never survival.

**Not a medical device. Not for clinical use.**

## Results

First ECG per patient, ages 18 to 89. Intervals are 95%, from 2,000 bootstrap resamples of patients.

- **Ranking age:** ECG2Age tracks age slightly more closely than Lima's network (r 0.802 against 0.775), but it reads these patients as 8.63 years older on average (Lima: 2.78), so its mean absolute error is larger (11.32 against 9.11 years).
- **Regression to the mean:** ECG2Age's gap falls less with age (slope -0.128 against -0.214), but not in a straight line. The gap stays near +10 years from 18 to 69 and drops to +1.4 at 80 and over.
- **Input scaling matters:** with the per-lead z-score from ml4h's own deployment script, ECG2Age gives r 0.772 and a slope of -0.195, close to Lima's network on both.
- **Correction:** a straight line fitted on half the patients removes the linear trend in the other half (slope +0.006, -0.013 to 0.025) but leaves 5.61 years between the highest and lowest age band, against 4.09 for Lima's network.

| Network | r (predicted, true age) | MAE, years | Mean error, years | Slope of gap on age |
|---|---|---|---|---|
| ECG2Age | 0.802 (0.796 to 0.808) | 11.32 (11.20 to 11.43) | +8.63 (8.47 to 8.78) | -0.128 (-0.137 to -0.119) |
| Lima et al. | 0.775 (0.769 to 0.781) | 9.11 (9.01 to 9.21) | +2.78 (2.62 to 2.94) | -0.214 (-0.223 to -0.206) |

The full write-up, including the sensitivity run and the two-step correction, is [`results/SUMMARY.md`](results/SUMMARY.md). Every number is in [`results/results.json`](results/results.json), and per-ECG predictions for both input scalings are in `results/predictions_*.csv`.

**Two open questions.** The ECG2Age model card says the output is age in years and that inputs are normalised per lead, for example. The raw output is standardised, and the source code supports two input scalings. This analysis converts the output with `54.4974 + 20.7367 x output`, taken from ml4h's deployment script for this model, and uses the whole-ECG z-score named in the model's input layer. The mean error, the MAE and the band means depend on the conversion; r does not. Both questions are open with the authors as [broadinstitute/ml4h#638](https://github.com/broadinstitute/ml4h/issues/638). [`LOG.md`](LOG.md) records how each choice was traced in the source.

## How the numbers are checked

- The age-bias statistics are copied from [ecg-age-gap-bias](https://github.com/real-adi1806/ecg-age-gap-bias) ("Paper A" in the code). Run on the same patients, the copy reproduces that repository's Lima et al. results on 225 of 225 fields.
- A 500-ECG pilot (`src/pilot.py`) tried every candidate input scaling, plus lead-order and time-reversal controls, before the full run.

## Rerun from scratch

CPU only, about 0.08 seconds per ECG on an Apple M5. Python 3.12 with `pip install -r requirements.txt`.

1. **Data.** PTB-XL 1.0.3 from [PhysioNet](https://doi.org/10.13026/kfzx-aw45). Point `PTBXL_DIR` at it (default `~/datasets/ptb-xl`).
2. **The earlier analysis.** Clone [ecg-age-gap-bias](https://github.com/real-adi1806/ecg-age-gap-bias) next to this folder (or set `PAPER_A_DIR` to its `germany/` folder) and run its `germany/` pipeline once, which caches Lima et al.'s predictions.
3. **Weights.** ml4h is GPL v3 and `model_zoo/ECG2Age/` has no licence file of its own, so this repository does not include the weights. Download them:

```
mkdir -p models
curl -L -o models/ECG2Age.keras https://media.githubusercontent.com/media/broadinstitute/ml4h/master/model_zoo/ECG2Age/ECG2Age.keras
shasum -a 256 models/ECG2Age.keras   # f840659e9c7c694ecbc7b6217cc66ec0d1450d5644e5d90f3a030fd0e48b2e8c
```

4. **Run.**

```
python -I src/pilot.py                           # 500 ECGs, every input scaling, about 6 minutes
python -I src/run_full.py ecg_zscore all         # resumable: rerun after a crash and finished chunks are skipped
python -I src/run_full.py lead_zscore first      # the sensitivity run
python -I src/analyze.py ecg_zscore lead_zscore
python -I src/make_figures.py
python -I src/make_summary.py
```

TensorFlow is limited to 4 threads (`set_threads` in `src/common.py`) so the machine stays usable.

## Files

| File | What it does |
|---|---|
| `src/common.py` | Paths, the cohort, the record loader (500 Hz, millivolts, no resampling), input scalings, output conversion |
| `src/inspect_model.py` | Loads the model and prints its inputs, outputs and layers |
| `src/pilot.py` | The 500-ECG pilot; `results/pilot.json` |
| `src/run_full.py` | The full run, cached in chunks; `results/predictions_<scaling>.csv` |
| `src/paper_a_stats.py` | The earlier analysis's statistics, copied unchanged |
| `src/analyze.py` | The analysis for both networks; `results/results.json` |
| `src/make_figures.py` | `results/fig_calibration.png`, `fig_error_vs_age.png`, `fig_compare_lima.png` |
| `src/make_summary.py` | `results/SUMMARY.md` from `results/results.json` |
| `src/make_issue_draft.py` | The text of ml4h#638, from the results files |
| `LOG.md` | Timestamped log of the run and of how each modelling choice was traced in the ml4h source |

## Licences

- Code in this repository: MIT.
- PTB-XL 1.0.3: CC BY 4.0 ([10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45)). The prediction files carry PTB-XL's record IDs, ages and sex under that licence. Wagner P, Strodthoff N, Bousseljot RD, et al. PTB-XL, a large publicly available electrocardiography dataset. *Scientific Data* 2020;7:154.
- ECG2Age: [broadinstitute/ml4h](https://github.com/broadinstitute/ml4h), not redistributed here.
- Lima et al.'s network: Lima EM, Ribeiro AH, Paixão GMM, et al. Deep neural network-estimated electrocardiographic age as a mortality predictor. *Nature Communications* 2021;12:5117.

Adithya Krishnan · [a.r.krishnan@smd26.qmul.ac.uk](mailto:a.r.krishnan@smd26.qmul.ac.uk) · ORCID [0009-0009-5657-8227](https://orcid.org/0009-0009-5657-8227)
