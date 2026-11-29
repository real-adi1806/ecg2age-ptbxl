# LOG: ECG2Age on PTB-XL

Running log. Every timestamp below came from `date`.

## What this is
The Broad Institute's open ECG2Age network (ml4h model_zoo/ECG2Age) run on the German PTB-XL dataset, repeating
Paper A's age-bias analysis (ecg-age-bias/germany) with a second, US-trained network, plus the two plots the
ECG2Age README asks for (a calibration plot and an error vs age plot).

## Entries

### 2026-11-08 21:48:20 GMT  setup
- Folder created: models/, cache/, ref/ are gitignored (weights, prediction chunks, downloaded reference files).
- Paper A cohort, read from ecg-age-bias/germany/common.py and run_germany.py (not from its write-ups):
  PTB_AGE_RANGE = (18, 89) applied to ptbxl_database.csv (common.py line 13), then the PRIMARY cohort is the
  first ECG per patient, sorted by (patient_id, recording_date, ecg_id) and deduplicated on patient_id
  (run_germany.py, main(), "Primary: first ECG per patient"). Age bands: lt40, 40-49, 50-59, 60-69, 70-79, ge80.
  Bootstrap: 2,000 resamples of patients, seed 20261028. Half split: random half of patients for fitting, the
  other half for testing.
- Paper A's germany.json gate_b: 21,373 ECGs in range, 18,495 patients; primary_first_ecg n = 18,495. So the
  18,495 figure in the write-ups matches the code's first-ECG cohort.

### 2026-11-08 21:48:20 GMT  weights downloaded
- README fetched to ref/ECG2Age_README.md. ml4h master at fetch time: 1562f88932adfce2e47de7bf353cace74b69c103
  (2026-09-28). Last commit touching ECG2Age.keras: 7b90f5af31 "Replace ECG2Age model" (2026-05-14).
- models/ECG2Age.keras: 398,462,559 bytes, sha256 f840659e9c7c694ecbc7b6217cc66ec0d1450d5644e5d90f3a030fd0e48b2e8c.
  Both match the Git LFS pointer in the repo (size 398462559, oid sha256:f840659e...). Downloaded without login.

### 2026-11-08 21:50:44 GMT  model loads; input contract settled from the ml4h source
- Added to ecg-tf/.venv: wfdb 4.3.1 and matplotlib 3.11.2 (with their small dependencies). Nothing else.
  numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, TensorFlow 2.21.0, Keras 3.15.1 unchanged.
- keras.models.load_model(..., compile=False) loads it directly in Keras 3.15.1. No tf-keras, no custom layer,
  no ml4h package. Saved with Keras 3.11.3 on 2025-09-11 (metadata.json inside the .keras zip).
- Input: one tensor named input_ecg_5000_std_continuous, shape (None, 5000, 12).
  Output: one tensor, shape (None, 1), output name output_age_continuous (a single linear Dense unit, no activation).
  58 layers, 33,187,137 parameters, Conv1D (kernel 71, SiLU) with dense-style concatenations, two 1024-unit dense layers.
- The input layer name follows ml4h's naming rule input_<tensormap name>_<interpretation> (ml4h/TensorMap.py,
  input_name(), line 250), so the tensormap is named ecg_5000_std. In ml4h master that name is defined once:
  ml4h/tensormap/ukb/ecg.py lines 458-461 (ecg_rest_mgb), with
  channel_map=ECG_REST_AMP_LEADS_UKB and normalization=ZeroMeanStd1().
  - LEAD ORDER: ECG_REST_AMP_LEADS_UKB (ml4h/defines.py lines 132-135) is I 0, II 1, III 2, aVR 3, aVL 4, aVF 5,
    V1 to V6 6 to 11. That is exactly PTB-XL's stored order, so no reordering.
  - NORMALISATION: ZeroMeanStd1 (ml4h/normalizer.py lines 35-39) subtracts ONE mean and divides by ONE standard
    deviation (+1e-7) over the whole 5000 x 12 tensor. It is per ECG, not per lead. This makes the input units
    (mV or uV) irrelevant. The ECG2HF README in the same model zoo (line 5) says the same in words: "voltages
    normalized per-ECG to have a mean of 0 and standard deviation of 1". The ECG2Age README's "normalized per-lead
    (e.g., z-score or min-max)" reads as template text; it also says "Provide your normalization in
    data/processing.py", a file that is not in the repo.
  - The loader (_make_ecg_rest, ukb/ecg.py lines 129-163) applies no filtering and no resampling.
  - UNVERIFIED: that the published weights were trained through this exact tensormap. The name matches, but the
    training config is not public, and the model was presumably trained on MGB data through a loader not in the repo.
- OUTPUT UNITS: no TensorMap named 'age' exists in the public ml4h tensormap modules I searched (ukb ecg,
  demographics, continuous, embedding; mgb ecg, dynamic, xdl; general, text, echonext, tensor_map_maker). An ml4h
  continuous output with a normalization would be in standardised units. The README says the target is age in
  years. Settled empirically in the pilot below (mean and spread of raw outputs).

### 2026-11-08 21:55:56 GMT  pilot attempt 1: the output is NOT in years
- First pilot run crashed: Keras 3 returns a dict {output_age_continuous: array}. Fixed in src/common.py predict().
- Second pilot run (stopped after 3 of 7 conditions, log kept as pilot_attempt1.log): with the whole-ECG z-score,
  raw outputs on 500 adults had mean 0.64 and SD 0.90 (min -1.78, max 2.22), against true ages averaging about 59.
  So the output is a STANDARDISED age, not years, whatever the README says. r is unaffected by a linear map
  (whole-ECG z 0.825, per-lead z 0.787, per-lead min-max 0.703 on the raw outputs), but MAE and every bias
  number need the de-normalisation.
- Searched the whole ml4h source at the pinned commit (269 text files fetched to ref/ml4h_src/) for the age
  target's normalisation. Found it in the FinnGen deployment scripts for this model:
  docker/finngen_deploy/process_files_parameterized.py and docker/finngen_deploy_transformer/process_files_parameterized.py.
  They load "ecg2age_v2025_09_11.keras" (our file was saved 2025-09-11), tap layer "activation_18" (our model's
  last activation) and name the output key 'output_age_continuous' (ours). Their de-normalisation:
  denorm(x, mean, std) = x * std + mean with --mean_norm default 54.4974 and --std_norm default 20.7367, help text
  "Mean used to normalise the training target (for de-normalising predictions)"
  (finngen_deploy/process_files_parameterized.py lines 241, 410, 461-466). The help strings still say
  "[default: 0.0]" and "[default: 1.0]", which is stale text; the coded defaults are 54.4974 and 20.7367.
  Adopted: age in years = 54.4974 + 20.7367 x output. UNVERIFIED beyond that script: the README does not state it.
- The same deployment scripts preprocess with a PER-LEAD z-score (finngen_deploy/process_files_parameterized.py
  lines 153-154: ecg -= ecg.mean(axis=0); ecg /= ecg.std(axis=0) + 1e-6) and lead order I, II, III, aVR, aVL,
  aVF, V1 to V6 (line 138). So the source gives TWO answers for the input scaling:
  (1) the training tensormap named in the model's own input layer, ecg_5000_std: ZeroMeanStd1, whole-ECG z-score;
  (2) the ECG2Age-specific inference script: per-lead z-score.
  Both agree on lead order. The older docker/finngen_deploy/process_files.py (written for the ecg_5000_std HF
  model) uses the whole-ECG z-score (lines 81-82, 259-260, 399-400).

### 2026-11-08 22:01:14 GMT  pilot done; scaling chosen; full run launched
- Checked that the training tensormap was the same when the model was saved: ml4h/tensormap/ukb/ecg.py at commit
  07ffbd8b1071 (2025-05-01, the last change before the 2025-09-11 save) defines ecg_5000_std identically
  (lines 456-459), and normalizer.py and defines.py at that commit match master.
- Pilot (results/pilot.json, src/pilot.py): 500 ECGs drawn with seed 20261028 from the 18,495 first ECGs; mean age
  58.68, SD 17.08. Ages in years = 54.4974 + 20.7367 x output.

  | input scaling | r | MAE (years) | mean error (years) | raw output mean | raw output SD |
  |---|---|---|---|---|---|
  | whole-ECG z-score (ml4h ZeroMeanStd1, training tensormap) | 0.825 | 11.30 | +9.08 | 0.640 | 0.901 |
  | per-lead z-score (ml4h FinnGen deploy script) | 0.787 | 11.71 | +9.23 | 0.647 | 0.858 |
  | per-lead min-max to 0..1 | 0.703 | 10.24 | +1.81 | 0.289 | 0.701 |
  | per-lead min-max to -1..1 | 0.756 | 10.25 | +5.83 | 0.483 | 0.728 |
  | none (millivolts as stored) | 0.776 | 11.85 | +9.13 | 0.642 | 0.820 |
  | control: whole-ECG z, leads in ml4h's other order (ECG_REST_LEADS) | 0.430 | 16.90 | +10.84 | 0.724 | 0.790 |
  | control: whole-ECG z, time axis reversed | -0.009 | 30.21 | +29.94 | 1.645 | 0.375 |

  The controls behave as they should: the wrong lead order drops r from 0.825 to 0.430 and reversing time
  destroys it, so the network is reading the leads in the order we give it. Every scaling gives r far above the
  README's 0.553, so nothing here points to a lead-order or unit error.
- CHOICE: whole-ECG z-score (ecg_zscore) for the primary run. Reasons: (1) it is the normalisation of the
  tensormap named in the trained model's own input layer, so it is what the weights saw in training;
  (2) it also gives the highest r in the pilot. The per-lead z-score, which ml4h's FinnGen inference script for
  this model uses, is run in full on the 18,495 first ECGs as a sensitivity analysis. The min-max scalings are
  not supported by any ml4h code; they appear only as the README's example wording. Not a choice made to match
  0.553: no scaling comes near it, and the rule for an empirical choice did not apply because the source is not silent.
- Timing: 0.081 seconds per ECG with 4 TensorFlow threads (batch 32), reading 500 records took 0.65 s.
  Estimate: 21,373 ECGs about 29 minutes, then 18,495 for the sensitivity run about 25 minutes.
- Full run launched with nohup: src/run_full.py ecg_zscore all, then src/run_full.py lead_zscore first.
  Chunks of 500 cached in cache/<scaling>_<cohort>/; logs run_full_ecg_zscore.log and run_full_lead_zscore.log.

### 2026-11-08 22:01:52 GMT  the copied statistics reproduce Paper A exactly
- src/paper_a_stats.py is Paper A's run_germany.py statistics, copied (importing it would pull in torch).
  Check: Lima's network re-analysed from Paper A's cached predictions (germany/data/features/ptb_pred.npy, which
  Paper A's 30 Oct re-run matched exactly) with src/analyze.py's network_block and the same seeds. All 225 compared
  fields of germany.json (gate_b r, MAE and mean gap; primary_first_ecg raw point estimates and bootstrap CIs;
  german_line_full; half_split german_line and german_two_step, points and CIs) are equal to 1e-9. So ECG2Age is
  measured by the same code, cohort, split and bootstrap draws as Lima.

### 2026-11-08 22:33:02 GMT  primary full run finished; analysis and figures
- run_full_ecg_zscore.log: 21,373 ECGs in 43 chunks, 30.1 minutes, python exit 0. results/predictions_ecg_zscore.csv
  holds every ECG with ecg_id, patient_id, age, sex, raw output and age in years; 18,495 flagged as first ECGs.
- src/analyze.py ecg_zscore: results/results.json. The Lima recomputation again matched Paper A on 225 of 225 fields.
- Predictions on the 18,495 first ECGs ran from 15.2 to 114.1 years; 58 were 100 or more (raw outputs -1.893 to 2.875).
- Figures rendered and looked at: first versions had a clipped panel title, a footnote over the x label and a
  legend over the corrected line. All three fixed in src/make_figures.py; re-rendered and checked by eye.
- The headline numbers (all first ECG, 95% CIs from 2,000 patient resamples) are in results/SUMMARY.md, generated
  from results.json. Not retyped here, so this log cannot drift from them.
- Note on the correction: Paper A's primary correction is a line fitted in Brazil, on the network's training
  population. There is no equivalent for ECG2Age (its training cohort is not public), so the comparable analyses
  are Paper A's German-fitted ones: the line on all patients, and the half split (fit on 9,247 patients, test on
  9,248, same seed and so the same halves as Paper A), linear and two-step.

### 2026-11-08 22:59:28 GMT  sensitivity run finished; final analysis, summary and issue draft
- run_full_lead_zscore.log: 18,495 first ECGs at the per-lead z-score, 27.1 minutes, python exit 0.
- src/analyze.py ecg_zscore lead_zscore rewrote results/results.json with the sensitivity block, the pilot, the
  model sha256 and the output conversion. Lima check again 225 of 225 fields equal.
- FINDING THAT CHANGES THE STORY: the smaller regression to the mean of ECG2Age depends on the input scaling.
  Whole-ECG z-score: slope of the gap on age -0.128. Per-lead z-score: -0.195, with r 0.772, close to Lima's
  -0.214 and r 0.775. Paired, the whole-ECG run has r higher by 0.030 (95% CI 0.027 to 0.033) and MAE lower by
  0.50 years (95% CI 0.43 to 0.58). Both scalings leave a mean error near +9 years and a bend after age 70.
  SUMMARY.md and ISSUE-DRAFT.md both say this.
- results/SUMMARY.md (src/make_summary.py) and ISSUE-DRAFT.md (src/make_issue_draft.py) are generated from
  results.json and pilot.json, and both scripts refuse to write if they contain an em dash, an en dash or " -- ".
- Figures: results/fig_calibration.png, results/fig_error_vs_age.png, results/fig_compare_lima.png. The figure
  legend for ECG2Age no longer says "US-trained": the README does not say what it was trained on (UNVERIFIED).

## What this does and does not show
- It shows how ECG2Age, fed as ml4h's own code describes, predicts age on 18,495 German hospital patients, how its
  error varies with age, and how far a straight-line (Barthels) correction fitted on half the patients removes
  that variation in the other half. And it sets this next to Lima's network on the same patients, measured by the
  same code (proved by reproducing Paper A's numbers exactly).
- It does not show which network is better in general: one dataset, adults 18 to 89, a hospital population.
- It does not test ECG2Age's reported r of 0.553: that is a different test set.
- It says nothing about survival or disease: PTB-XL has no outcomes.
- The +8.6 year mean error and the MAE rest entirely on the output conversion (54.4974 + 20.7367 x output), which
  comes from a deployment script, not the README. r does not depend on it. The slope and the bias depend on the
  input scaling, which the source answers two ways.

## Since
- 17 Nov 2026: the issue text (made by `src/make_issue_draft.py`) was posted as [broadinstitute/ml4h#638](https://github.com/broadinstitute/ml4h/issues/638), asking the ml4h authors which input scaling and output conversion the published weights expect.
