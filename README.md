# Activity-limiting knee osteoarthritis: KNHANES development, NHANES external validation

Reproducibility package for:

> Kim JJ, Baek S, Youn B-Y. Development and external validation of a machine learning
> based case-finding model for activity-limiting knee osteoarthritis using KNHANES and
> NHANES.

An eight-item model, using no imaging and no laboratory tests, was developed in KNHANES
2019–2021 (n = 11,459; 184 cases), locked, and applied without refitting to NHANES
August 2021–August 2023 (n = 3,819; 186 cases). Internal AUROC 0.906, external 0.848
(95% CI 0.827–0.868). Screening the highest-risk 10% of adults found 19.4 cases per 1,000
against 15.8 using age and body mass index.

No participant-level survey data are redistributed here. Both surveys are public and must
be downloaded from the source agencies; see `data/README.md`.

## Data

Put the raw files in two directories of your choosing.

**KNHANES 2019–2021** from the Korea Disease Control and Prevention Agency,
<https://knhanes.kdca.go.kr> — the SPSS files `HN19_all.sav`, `HN20_all.sav`,
`HN21_all.sav`.

**NHANES August 2021–August 2023** from the National Center for Health Statistics,
<https://wwwn.cdc.gov/nchs/nhanes> — `DEMO_L`, `BMX_L`, `MCQ_L`, `PAQ_L`, `FNQ_L` and
`HUQ_L` in XPT format.

## Running it

`KN` is the KNHANES directory, `NH` the NHANES directory, `A` a working directory for
intermediates, `REPO` this checkout and `FIG` where figures are written. Run in order;
each step reads what earlier steps wrote.

```bash
python scripts/kn_probe.py        "$KN" "$A/kn_probe_report.txt" "$A/kn_pooled.parquet"
python scripts/kn_build2.py       "$KN" "$A/kn_pooled.parquet" "$A"
python scripts/kn_cv.py           "$A"
python scripts/kn_baselines.py    "$A"
python scripts/kn_dev_sub.py      "$A"
python scripts/build.py           "$NH" "$A"

python scripts/oa_utility.py      "$A"
python scripts/benchmark8.py      "$A"
python scripts/svm_retune.py      "$A"
python scripts/bench_stats.py     "$A"
python scripts/compare.py         "$A"
python scripts/within_arthritis.py "$A"
python scripts/base_primary.py    "$A" "$REPO"
python scripts/utility.py         "$A"
python scripts/strategies.py      "$A" "$REPO"
python scripts/sens.py            "$A" "$REPO"

python scripts/figs_v10.py        "$A" "$FIG"
```

`build.py` takes an optional third argument, a released predictions file to compare the
rebuild against. Without it the cohort is written and the script then stops at that
comparison step, which is expected. `benchmark8.py` and `svm_retune.py` are much the
slowest steps; everything else runs in a few minutes.

## Which result comes from where

| Manuscript item | Script | Output in `results/` |
|---|---|---|
| Table 1, cohort characteristics | `kn_build2.py`, `build.py` | `kn_build_report.txt` |
| Table 2, risk strata and workload | `oa_utility.py` | `res_oa_utility.json` |
| Table 3, screening strategies | `strategies.py` | `res_strategies.json` |
| Table 4, algorithm benchmark | `benchmark8.py`, `svm_retune.py`, `bench_stats.py` | `res_benchmark8.json`, `res_bench_stats.json` |
| Table 4, selected model | `kn_dev_sub.py`, `oa_utility.py` | `res_kn_dev.json`, `res_oa_utility.json` |
| Recalibration, +0.8339 log odds | `oa_utility.py` | `oa_utility_report.txt` |
| What the model detects | `compare.py` | `res_compare.json` |
| Ranking within the arthritis-diagnosed | `within_arthritis.py` | `res_within_arthritis.json` |
| Baselines | `base_primary.py` | `res_baselines_primary.json` |
| Sensitivity analyses | `sens.py` | `res_sens.json` |
| Figures 1–5 | `figs_v10.py` | `figures/` |

Survey-weighted estimation, the stratified primary-sampling-unit bootstrap and the
calibration measures are in `scripts/metrics.py`. The `results/` JSON files and run logs
are the outputs of the run that produced the submitted manuscript, so every reported
number can be traced without rerunning anything.

## A provided input

`results/posthoc/baseline_external_predictions.parquet` holds the external predictions of
the one- and two-item comparison scores (age only, age and sex, age and body mass index,
self-rated health only, self-rated health with physical activity) and the eight-predictor
model. It is read by `strategies.py`, `base_primary.py` and `sens.py`.

It was produced by the earlier stage of this project rather than by the scripts here, so
it is shipped as an input. It was checked against a rebuild of the NHANES cohort from the
raw XPT files: the eight-predictor column agrees to 4.1e-06 (maximum absolute difference,
correlation 1.0000000) and the physical-activity grouping implied by the two-item baseline
agrees with the rebuilt variable on every one of the 3,819 records.

## Verification

The chain above was run from a clean working directory against the raw survey files, and
its output was compared with the `results/` files shipped here: 268 values across
`res_compare.json`, `res_kn_dev.json`, `res_oa_utility.json`, `res_strategies.json`,
`res_within_arthritis.json`, `res_baselines_primary.json`, `res_sens.json` and
`res_utility.json` agreed exactly, and all five figures regenerated byte for byte. The
benchmark steps were not rerun in that check; their published outputs are in
`res_benchmark8.json` and `res_bench_stats.json`.

## Environment

Python 3.11 with the packages in `requirements.txt`. Seeds are fixed in the scripts
(20260720 onwards), so repeated runs reproduce the published values.

## Licence

MIT, see `LICENSE`. The survey data remain governed by the terms of the source agencies.
