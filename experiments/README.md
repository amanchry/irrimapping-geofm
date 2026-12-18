# Pixel-wise experiments

E01–E05 classify the labelled 10 m pixels of the surveyed parcels as irrigated or rainfed. Each folder holds one
self-contained, commented `run.py`: every line the experiment runs is in that file (data loading, folds, model,
training, metrics, saving), with the settings at the top, so it can be read from top to bottom without opening
another file. Each writes `results/<region>/<run>/`. The common parts (pixel samples, PASTIS rotation, class
weights, metrics) are written out in each file and are identical, so all experiments are scored
on the same pixels in the same way; a change to one of them must be made in every `run.py`.

| Folder | Model | Input |
|---|---|---|
| `E01_s2_pixel_baseline` | random forest, gradient boosting | one pixel's 12-month Sentinel-2 series |
| `E02_temporal_nn` | TempCNN | one pixel's 12-month Sentinel-2 series |
| `E03_utae` | U-TAE trained from scratch | 128 px tile, 12 months |
| `E04_frozen_geofm` | frozen Prithvi, Clay, TerraMind, AgriFM, Presto or TESSERA + L-TAE + UPerNet; `run.py` runs any of them, `run_<encoder>.py` holds the code of one encoder only (same results, same output folder) | 128 px tile, 12 months |
| `E05_prithvi_strategies` | Prithvi frozen / LoRA / fine-tuned / from scratch, 10–100% of the labels | 128 px tile, 12 months |

Foundation-model code is cloned to `external/`, weights are kept in `checkpoints/<model>/`.
`compare_experiments.py` puts all finished runs in one table, with the difference of each run to the reference runs
(E01 random forest, E03 U-TAE). All scores are computed once from all out-of-fold pixels together, without
confidence intervals or tests; the earlier scripts with block-bootstrap confidence intervals and paired tests are
kept in `archive/bootstrap_scoring_2026-12-18/`. The labelled pixels come from
`../data_training_prep/06_make_pixel_samples.py`. The archived parcel-wise experiments are in
`parcel_wise_classification/` (scripts in `../parcelwise_run/`).

Documentation (set-up, how to run, results): https://amanchry.github.io/irrimapping-geofm/experiments/
