# Change log

Chronological record of decisions, code changes and open points of the study
*Irrigated vs rainfed cropland mapping in Morocco with geospatial foundation models*.
Update this file with every change to the code or the method (newest entry on top in the
change log).

---

## Current status (2026-11-20)

| Step | Where | Status |
| --- | --- | --- |
| Cropland extent (mapping phase only) | `data_download/02a_dynamic_world.py` | Annual Dynamic World cropland (binary 10 m, one GeoTIFF per block and agricultural year, VRT mosaic; block-wise since 25 Nov 2026), the only cropland layer; the union of 4 products is archived (24 Nov 2026); not used by the experiments ([Cropland extent](phase1_data/cropland_extent.md), [D19](decisions.md#d19-two-class-experiments-cropland-extent-in-the-mapping-phase)) |
| Pixel samples (2 classes) | `data_training_prep/06_make_pixel_samples.py` | Morocco 2023/24 and 2024/25 done (473,675 pixels of 8,775 parcels, `04_pixel_samples/`); Utah to be rebuilt on the cluster ([page](phase1_data/pixel_samples.md)) |
| Experiments E01–E04 (pixel-wise, 2 classes) | `experiments/` | Morocco done: RF 0.894, TempCNN 0.912, U-TAE 0.900, frozen GeoFMs 0.903–0.927 (TerraMind best; image encoders significantly above U-TAE, none above RF) ([comparison](experiments/comparison.md)) |
| E05 · Prithvi frozen / LoRA / fully fine-tuned / from scratch (RQ2) | `experiments/E05_prithvi_strategies/` | Morocco done (16 runs): frozen, LoRA, fine-tuned tie at 0.90–0.92 at every share; from scratch 0.80–0.83 ([E05](experiments/E05_prithvi_strategies.md)) |
| Block download (Sentinel-1/2) | `data_download/02b_s2.py`, `02c_s1.py` | Open STAC catalogues since 24 Nov 2026 ([D21](decisions.md#d21-sentinel-2-and-sentinel-1-from-open-stac-catalogues-earth-engine-only-for-dynamic-world)); all data to be downloaded again for both regions; the earlier `s2_download/` route is retired |
| Labels, spatial folds | `data_training_prep/01`, `02` | Done: Morocco 8,781 parcels (7,585 irrigated, 1,196 rainfed); Utah 2024 6,013 fields (5,000 / 1,013) and 2021 for the temporal test; 5 folds of 20 km blocks |
| Tile store, model views | `data_training_prep/03`, `04` | Done: Morocco `views/`; Utah `views_2023-24/` (cluster) |
| Embeddings (Sentinel-2 only) | `parcelwise_run/06a–06d` | Done for both regions and all four models ([D14](decisions.md#d14-sentinel-2-only-for-every-input), [D15](decisions.md#d15-agrifm-normalised-with-the-statistics-of-the-regions-chips)) |
| E01–E05 · parcel-wise RQ1 experiments | `experiments/parcel_wise_classification/` | Done and archived ([Archive](archive/index.md)): Morocco a tie at about 0.91 macro-F1; Utah Clay + SVM 0.791 vs S2 + RF 0.764 |
| Documentation | `docs/` (all pages), `mkdocs.yml` | Website https://amanchry.github.io/irrimapping-geofm/ ; rules in `CLAUDE.md` |

Next steps
1. Utah: `06_make_pixel_samples.py` on the cluster, then E01–E05 as in Morocco.
2. Downloads for both regions on the cluster: Dynamic World cropland (`02a`), labels and tile plan (`data_training_prep/01–03`), Sentinel-2 and Sentinel-1 from STAC (`02b`, `02c`), then the training tiles (`04_cut_tiles.py`).

---

## Method decisions

| Date | Decision | Reason / reference |
| --- | --- | --- |
| 2026-11-19 | Six foundation models: Prithvi, Clay, TerraMind, AgriFM (image patches) + Presto, TESSERA (pixel time series), same decoder and training in E03 / E05 | The pixel-wise target needs a pretrained model that works at 10 m; [Foundation models](foundation_models/index.md) |
| 2026-11-19 | Experiments run on the existing Earth Engine tiles; wall-to-wall composites for the maps planned from STAC per 10.24 km block, after a parity check against the Earth Engine tiles | Earth Engine 48 MB request limit, about 40 h per year for Morocco's 132,616 tiles on one stream; [plan](experiments/plan.md#3-after-the-experiments) |
| 2026-11-19 | Pixel-wise experiments E01–E05 on the same out-of-fold pixels; headline = macro-F1 of irrigated and rainfed on parcel pixels; 3-class macro-F1 also reported; no comparison with the archived parcel-wise results | [Experiment plan](experiments/plan.md) |
| 2026-11-19 | Training pixels: inner pixels of the parcels, ≤ 100 per parcel; not-cropland pixels = 0 votes in the mask, ≤ 100 per tile, ≥ 2 px from any parcel | [Pixel samples](phase1_data/pixel_samples.md) |
| 2026-11-19 | Cropland mask = union of WorldCover 2021, Esri LULC (year of the season), GCEP30, GLAD 2019; WorldCover built-up / snow / water removed; third class "not cropland"; mask on the output only; parcels outside the mask flagged, not dropped | [D17](decisions.md#d17-cropland-mask-from-four-products-and-a-not-cropland-class) |
| 2026-11-18 | Classification per 10 m pixel instead of per parcel, for continuous maps; E01–E05 archived | [D16](decisions.md#d16-pixel-wise-classification-for-continuous-maps) |
| 2026-11-05 | Results that go into the thesis are produced as **experiments** (config per experiment, `experiments/`); two temporal-aggregation pipelines: concat + PCA 128 (E01, E02) and L-TAE (E04) | Reproducibility; PANGAEA (Marsocci et al. 2024) |
| 2026-11-04 | Validation = **PASTIS rotation** (3 folds train / next fold validation / 1 fold test); nested CV kept as sensitivity check (E01) | Garnot & Landrieu 2021; one design for classifiers and neural networks |
| 2026-10-29 | All inputs (parcel features and foundation-model chips) cut from ONE tile store; baseline = per-pixel median of parcel pixels without edge pixels; Sentinel-1 orbit of the baseline = orbit of the chips | Identical pixels, compositing and masks for every model; tile design as in PASTIS (Garnot & Landrieu 2021), Sen4AgriNet (Sykas et al. 2022) |
| 2026-10-15 | Foundation models compared: Clay, Prithvi-EO-2.0, TerraMind, AgriFM (AlphaEarth only a pipeline test, not in the thesis) | Thesis proposal |
| 2026-10-15 | Main comparison with **frozen** encoders + the same 4 classifiers; fine-tuning only as a secondary experiment | Fair across models; Butsko et al. 2025, Marsocci et al. 2024 |
| 2026-10-15 | Time window = **agricultural year 1 Sep - 31 Aug**; growing season only (Nov-May) and calendar year as ablations | Ministry reports season rainfall from 1 Sep; sowing ~Nov, harvest May-Jul (FAO GIEWS; USDA FAS 2017); summer is when only irrigated land stays green |
| 2026-10-15 | Each parcel gets imagery from **its own survey season** (`ag_season`: 2023/24 or 2024/25); both years pooled in one dataset, periods aligned (p01 = September) | Survey ran Dec 2023 - Jan 2025; dropping 2024/25 would lose 42% of rainfed parcels |
| 2026-10-15 | Year and region partly confounded (Gharb, Tadla only 2023/24; Souss, Statte only 2024/25) -> no clean cross-year test; possible within Doukkala / El Haouz | Survey design |
| 2026-10-15 | Validation = **nested spatial CV** on 20 km blocks (5 folds); random CV only to show its optimism | Roberts et al. 2017; Ploton et al. 2020; Kattenborn et al. 2022 |
| 2026-10-15 | Metrics: macro-F1 (main), per-class F1/precision/recall, balanced accuracy, PR-AUC, Brier, ECE; 95% CI by block bootstrap; inputs compared by paired differences + Holm | Foody 2009; Pontius & Millones 2011 (no kappa) |
| 2026-10-15 | Classifiers: logistic regression (linear probe), random forest, histogram gradient boosting, RBF SVM | Alain & Bengio 2016; Breiman 2001; Gao et al. 2018; Elwan et al. 2022 |
| 2026-10-15 | Cloud mask: **Cloud Score+** (cs_cdf >= 0.60) instead of QA60; scene filter raised to 60% cloud | Pasquarella et al. 2023 (GEE dataset page: 0.50-0.65) |
| 2026-10-15 | S1/S2 empty periods filled by **linear interpolation in time** per parcel (15-day file: 79% of parcels had a gap) | Avoids constant median fill |
| 2026-10-15 | Parcels shrunk by **10 m** (one pixel) for S1/S2 feature extraction | Removes mixed edge pixels |
| 2026-10-15 | One shared **chip store** (64 x 64 px, 10 m, 12 months, 12 S2 bands + VV/VH) for all foundation models | Same imagery for every model; one download |
| 2026-10-15 | Parcel embedding = patches covering the parcel, weighted by the share inside the parcel | Parcel-level labels |
| 2026-10-15 | Clay: monthly chips one by one, 10 bands, Clay normalisation, week/lat-lon codes | Clay v1.5 docs and code |
| 2026-10-15 | Prithvi: 6 bands (B2 B3 B4 B8A B11 B12), 4 frames per pass, date + location; 10 m input (pretrained on 30 m HLS) | Model card config.json |
| 2026-10-15 | TerraMind: S2L2A (12 bands) + S1GRD, standardised with v1 pretraining stats, modalities averaged | TerraTorch terramind_register.py |
| 2026-11-06 | AgriFM: patch size 4 × 4 × 4 px of the pretrained patch embedding (stride 32 px) instead of the fine-tuning config's 4 × 2 × 2; weights mapped by name and checked on loading | AgriFM.pth (S2 patch kernel 128 × 10 × 4 × 4 × 4); [D12](decisions.md#d12-agrifm-with-its-pretrained-4-px-patch-embedding) |
| 2026-10-15 | AgriFM: 12 months at once, 10 bands, normalisation from its cropland config; loaded without mmcv (mmengine registries) | AgriFM repo configs/cropland_mapping.py |

---

## Open points

- [x] ~~AgriFM normalisation~~: chip statistics of each region, config statistics as sensitivity run
  ([D15](decisions.md#d15-agrifm-normalised-with-the-statistics-of-the-regions-chips)). Still optional: pool the finer
  `features_list` maps (stride 8–16 px) instead of the 32-px output.
- [ ] Region confounding: repeat `09_breakdown_oof.py` on E02; coordinate ablation (Prithvi `USE_COORDS = False`,
  Clay with constant time/location).
- [x] ~~AgriFM weights: download `AgriFM.pth` to `checkpoints/agrifm/` and clone the repo to `external/AgriFM`.~~
- [ ] AgriFM results of E01 (and any other run before 2026-11-06) used an untrained encoder: re-run with the fixed
  `02d` embeddings ([D12](decisions.md#d12-agrifm-with-its-pretrained-4-px-patch-embedding)).
- [x] ~~Complete the Ouassanouan et al. (2026) reference~~ (done 2026-11-05).
- [ ] Prithvi on 10 m input (pretrained on 30 m HLS): state in thesis; optional 30 m ablation.
- [ ] Neighbouring fields inside a chip (mixed 160 m patches, transformer context): add parcel "purity" + accuracy by parcel size; optional masked-chip ablation (`MASK_OUTSIDE`).
- [ ] Per-year results (2023/24 vs 2024/25) from the out-of-fold predictions; year-transfer test within Doukkala / El Haouz.
- [x] ~~Tunisia: label source and transfer experiment~~ → replaced by Utah as a second study area ([D13](decisions.md#d13-utah-as-a-second-independent-study-area)).
- [ ] Utah: download WRLU 2024 tiles (`SEASONS = ["2023/24"]`), views, embeddings, RQ1 comparison; then 2021 and the temporal test (training script: train on one year, test on another).
- [ ] Agree the new wording of RQ3 / RQ4 (D13) with the supervisors.
- [ ] Prediction / wall-to-wall mapping step: STAC composites per block (`s2_download/`; cluster proxy access to the STAC hosts; reflectance offset from processing baseline 04.00), map of the best model, map accuracy sample (Olofsson et al. 2014).
- [ ] Check the Dynamic World cropland against all surveyed parcels (omission) and the reference maps (commission) before the maps ([Cropland extent §4](phase1_data/cropland_extent.md#4-check-against-the-labelled-parcels)); the union-mask open points are dropped with the archived mask.
- [ ] Optional: ET (WaPOR), LST, precipitation (CHIRPS) as extra baseline variables, as ablations only.
- [ ] **Phase 2 (after Morocco is complete): US transfer study** - see the change-log entry of 2026-11-04 (future phase). First step: one-day data check of the original state label sources.

---

## Change log (newest first)

### 2026-12-18 (plain scores; bootstrap set aside)

- Every `run.py` (E01–E05, and the per-encoder E04 scripts `run_<encoder>.py`) now writes `metrics.csv` with one
  value per metric (macro-F1, overall accuracy, F1 / precision / recall per class), computed from all out-of-fold
  pixels together; the block-bootstrap confidence intervals (`ci_low`, `ci_high`, `N_BOOT`, `BOOT_SEED`) are removed.
  Training, predictions and the point scores are unchanged (checked: re-scoring the Morocco predictions of E01, E02,
  E03 and all 16 E05 runs gives the same values).
- `compare_experiments.py` writes one table per region (`comparison.csv`) with the plain difference of every run to
  E01 random forest and E03 U-TAE; no paired tests or Holm correction. `E05_prithvi_strategies/report.py` writes
  `differences.csv` instead of `paired.csv`; `report_figures.py` draws the scores without error bars.
- The scripts with the bootstrap and paired tests are kept in `experiments/archive/bootstrap_scoring_2026-12-18/`,
  to be used again when the statistical comparison is planned. Pages that still quote confidence intervals or
  significance refer to the earlier scoring.

### 2026-12-17 (self-contained experiment scripts; `pixelwise_run/` removed)

- Every experiment E01–E05 is now one commented `run.py` without project imports, so it can be read from top to
  bottom. The shared modules (`pixel_common.py`, `nn_common.py`, `tile_common.py`, `encoders.py`) are retired; the common
  parts are written out in each file, so a change to one of them must be made in every `run.py`.
- `pixelwise_run/04_make_pixel_samples.py` moved to `data_training_prep/06_make_pixel_samples.py` (output folder
  unchanged: `04_pixel_samples/`); `pixelwise_run/05_compare_experiments.py` moved to
  `experiments/compare_experiments.py`, which now holds its scoring functions.
- Deferred `experiments/E05_lora/` retired: LoRA for Prithvi is a strategy of E05. The pixel L-TAE option of E02
  (on hold) was dropped.
- Checked: old and new code give identical predictions and metrics in quick tests (E01, E02 on 20,000 pixels; E03 in
  all 5 folds, E04 with all six encoders and E05 with all four strategies in one fold, on synthetic image tiles). The
  comparison tables and the E05 report are unchanged.

### 2026-11-25 (step-by-step figures of the foundation models)

- [Foundation models in this study](foundation_models/in_this_study.md#settings-used-in-this-study-details): one
  step-by-step figure and table per foundation model (Prithvi-EO-2.0, Clay, TerraMind, AgriFM, Presto, TESSERA),
  from the input tile through the encoder, the temporal and spatial head to the class per 10 m pixel, with the tensor
  shape and trained weights of each step (`tools/a11_geofm_pipeline_figures.py`; sizes checked by running the modules).
- Token figure: Presto and TESSERA are labelled as one encoder run per pixel, with their tokens (72 band-group ×
  month tokens plus location; one token per clear month, padded to 8 or 16).

### 2026-11-25 (Dynamic World cropland block by block)

- `02a_dynamic_world.py` downloads the cropland block by block instead of one region-wide file per year: one
  `ee.data.computePixels` request per planned 10.24 km block (all blocks, no mask), written as
  `dynamic_world/<season>/<bx>_<by>.tif`, and a VRT mosaic per year at the end. Finished blocks are kept, blocks with
  training tiles come first, failed requests are retried, and the run stops after 20 failed blocks in a row, so a run
  that stops (quota, network, job time limit) continues where it stopped. The region-wide files had failed half-way
  on the cluster when the Earth Engine project hit its monthly noncommercial quota.
- `download_common.py`: the cropland count per block reads the block files; a block without its Dynamic World file
  is skipped by `02b`/`02c` (with a warning) unless it holds training tiles. `process_blocks` stops after
  `stop_after` failed blocks in a row. `04_cut_tiles.py` cuts `_dw.tif` from the block.
- Checked on Morocco 2023/24: block 48_349 has 96% cropland (94–96% in the earlier check of the rule); a block on the
  border of the mapping area is 255 outside it; the mosaic window equals the block; 13 s per block.

### 2026-11-24 (Sentinel-1/2 from open STAC catalogues)

- Decision [D21](decisions.md#d21-sentinel-2-and-sentinel-1-from-open-stac-catalogues-earth-engine-only-for-dynamic-world):
  Sentinel-2 and Sentinel-1 are no longer composited in Google Earth Engine but read from open STAC catalogues;
  Earth Engine is used only for Dynamic World (`02a_dynamic_world.py`, `04c_ref_dynamic_world_annual.py`).
- `data_download/02b_s2.py`: Earth Search (Element 84, AWS), collection `sentinel-2-c1-l2a` (ESA Collection 1), no
  account; scenes with `eo:cloud_cover` < 60; 12 bands read onto the block grid (region's projection, 10 m, nearest
  neighbour); the Collection 1 offset (reflectance × 10,000 + 1000; scale 0.0001, offset −0.1) read from each
  scene's metadata and removed (values < 0 set to 0), so values are reflectance × 10,000 as before; cloud mask from
  the scene classification (SCL classes 0, 1, 2, 3, 8, 9, 10 removed) and pixels with B4 = 0; monthly median of the
  clear observations, `S2_NCLEAR` = clear observations. Cloud Score+ is no longer used.
- `data_download/02c_s1.py`: Microsoft Planetary Computer, collection `sentinel-1-rtc` (GRD radiometrically terrain
  corrected by Catalyst, linear gamma0, 10 m), signed anonymous URLs; IW scenes with VV and VH; per month and orbit
  direction the mean in linear power of the valid values (> 0), stored as 10 log10 dB × 100; `S1_N` = scenes with
  a valid VV value.
- New shared `data_download/stac_common.py`: search with retries, reading only the block window of the
  cloud-optimised GeoTIFFs with `stackstac`, retries and then scene-by-scene reading; with more than 2% unreadable
  scenes a block is not written and a rerun fetches it. `download_common.process_blocks` replaces the Earth Engine
  block loop.
- Unchanged: block grid, file layout `outputs/<region>/data_download/{s2,s1}/<season>/<bx>_<by>.tif`, band names
  and order, int16 scaling, NODATA −32768, block selection (≥ 164 Dynamic World cropland pixels or training tiles);
  `data_training_prep/04_cut_tiles.py` reads the blocks unchanged.
- Why: the Earth Engine project exceeded its noncommercial quota (restricted mode, 429 errors in the two cluster
  downloads).
- Checked on Morocco tile 2023-24_384_2795 (2023/24, 12 months) against the archived Earth Engine tile: Sentinel-2
  correlation 0.98–1.00 per band and month, median difference 0 in most months, about 10% fewer clear observations
  (SCL is stricter than Cloud Score+); a tile cut from a STAC block is identical to the same tile computed on its
  own. One Sentinel-2 block took 958 s from STAC on a laptop (164 s in Earth Engine; Sentinel-1 was 92 s in Earth
  Engine).
- Sentinel-1 caveats: RTC (gamma0) lies about 1.3 dB (VV) and 3 dB (VH) above Earth Engine's sigma0, and Planetary
  Computer lacks about 10% of the acquisitions (10 of about 95 for this tile; absent from both its GRD and RTC
  collections). Only models trained on these data read Sentinel-1 (the foundation models use Sentinel-2, D14).

### 2026-11-24 (cluster: code pulled, earlier outputs archived)

- The UT HPC repo was pulled to `f1c047e` (data download on 10.24 km blocks, `data_training_prep/`, region-wide
  Dynamic World cropland).
- All earlier outputs on the cluster (`outputs/morocco`, `outputs/utah`, 98 GB) were moved unchanged to
  `archive/outputs_2026-11-24_before_rerun/`; all data are downloaded again with the updated scripts. The untracked
  E03–E05 result folders were set aside for the pull and restored (copy in `archive/results_2026-11-24_before_pull/`).
- `geemap` 0.37.2 and `geedim` 1.9.1 installed into the cluster's `condaml` (needed by `02a` and `04c`).
- New job script `jobs/data_download.sbatch` with the runner `jobs/run_data_download.py` (region set without editing
  the tracked script; Earth Engine through the UT proxy). Submitted: Utah `01_plan_blocks` + `02a_dynamic_world`,
  Morocco `01_plan_blocks`, then Morocco `02a_dynamic_world` after it (the local Morocco run was stopped).

### 2026-11-24 (data download on 10.24 km blocks; training data in its own folder)

- Decision [D20](decisions.md#d20-download-once-on-1024-km-blocks-from-earth-engine-training-tiles-cut-from-them):
  every source is downloaded once per region and agricultural year from Earth Engine on one grid of 10.24 km blocks
  over the whole mapping area; Dynamic World first, as one binary cropland image of the region per year; Sentinel-2
  and Sentinel-1 only for blocks with cropland or training tiles; the training tiles are cut out of the blocks; the
  maps classify block by block and merge the block maps. Supersedes D18 (STAC).
- New folder `data_download/`: `01_plan_blocks.py` (every block of the mapping area, no labels needed, map
  of the blocks), `02a_dynamic_world.py` (binary cropland of the whole region per agricultural year with
  geemap: 1 where "crops" is the most frequent Dynamic World class in at least 2 of the 12 months), `02b_s2.py`, `02c_s1.py` (blocks with cropland or training
  tiles), `03_build_vrt.py`, reference maps `04a`–`04c` and `00_union_cropland_mask.py` (union of four products, kept
  for later, not used), all from `cropland_extent/`; shared `regions.py` (the only copy) and `download_common.py`.
  Morocco: 4,199 blocks over 414,906 km², Utah 2,213 over 219,809 km² (one grid per region, the same every year).
- New folder `data_training_prep/`: labels (01), folds (02), tile plan and label rasters (`03_plan_tiles.py`), training
  tiles cut from the blocks (`04_cut_tiles.py`), quick-looks (05). The duplicated scripts 01–03b and `regions.py` of
  `pixelwise_run/` and `parcelwise_run/` were removed.
- Checked: one Morocco block of every source downloaded (Sentinel-2 159 MB in 164 s, Sentinel-1 82 MB in 92 s,
  binary Dynamic World cropland of two blocks in 64 s); the training tiles cut from it are identical to the existing
  ones; of three Dynamic World test blocks, the coastal one without cropland is skipped for Sentinel-2 and
  Sentinel-1; the planning step
  reproduces `parcels.csv` and the label rasters exactly; all scripts import.
- Retired to `tmp_trash/retired/`: `s2_download/` (STAC; the Utah 2023/24 STAC blocks on the cluster are untouched),
  `cropland_extent/` (scripts moved), `pixelwise_run/06_build_cropland_tiles.py` and an interim `data_prep/`.
- Output folders named after the code folders: `outputs/<region>/data_download/` (blocks per source, `grid/`, and
  `reference/` for the cropland layers of 00 and 04a–04c, formerly `outputs/<region>/cropland_extent/`) and
  `outputs/<region>/data_training_prep/` (labels, folds, training tiles, pixel samples; formerly
  `outputs/<region>/dataset/`). The previous dataset of both regions was moved to `tmp_trash/old_outputs/` to be
  rebuilt with the new pipeline.
- **Union cropland mask archived:** the page moved to [Union cropland mask](archive/cropland_union_mask.md) and the
  script to `data_download/archive/00_union_cropland_mask.py`; the annual Dynamic World cropland of `02a` is the only
  cropland layer of the downloads and the maps (new page [Cropland extent](phase1_data/cropland_extent.md); D17 marked
  as superseded).

### 2026-11-24 (Foundation models section; explainer figures)

- The single Foundation models page became a section: an [overview](foundation_models/index.md) of the six models
  as published, one page per model (original pretraining, architecture, input, tokens, encoder, output, with
  diagrams and the source architecture figure where its licence allows: Prithvi, Clay, TESSERA CC BY 4.0; TerraMind,
  AgriFM Apache-2.0; Presto linked only), and [Foundation models in this study](foundation_models/in_this_study.md)
  for the adaptation (bands, tiles, months, heads, frozen and fine-tuned set-ups, weights). New figure
  `tools/a10_geofm_pretraining_figure.py`; the tile figure (`tools/a8_geofm_tokens_figure.py`) now names the bands of
  each model and the size of a token. All links to the old page were updated.
- Start-to-end explainer figures for every experiment (`tools/a9_experiment_explainers.py`): one each for E01–E03,
  one per encoder for E04 and one per training strategy for E05, shown on the experiment pages.

### 2026-11-22 (E03, E04, E05 results, Morocco)

- E03, E04 (six encoders) and E05 (16 runs) Morocco results copied from the cluster; comparison tables rebuilt
  (`experiments/comparison/morocco/`, nine runs per Holm family) and E05 tables (`summary.csv`, `paired.csv`).
- Results written on the [E03](experiments/E03_utae.md#results), [E04](experiments/E04_frozen_geofm.md#results),
  [E05](experiments/E05_prithvi_strategies.md#results) and [comparison](experiments/comparison.md) pages, with the
  Morocco answers to the RQ1 questions; final Holm p-values on the E01 and E02 pages; [Results](results.md),
  experiment list, RQ1 plan and research plan updated.
- `experiments/report_figures.py`: all six encoders in the E03/E04 figures, per-zone figure for E01–E04, darker
  colours for the encoders, legend in rows of five.

### 2026-11-21 (E01 and E02 results, Morocco)

- E01 and E02 Morocco results copied from the cluster (`experiments/E01_s2_pixel_baseline/results/morocco/`,
  `experiments/E02_temporal_nn/results/morocco/`); comparison tables rebuilt (`experiments/comparison/morocco/`).
- Results written on the [E01](experiments/E01_s2_pixel_baseline.md#results) and
  [E02](experiments/E02_temporal_nn.md#results) pages, the [comparison](experiments/comparison.md) page and
  [Results](results.md): random forest 0.894, gradient boosting 0.893, TempCNN 0.912 macro-F1; no difference
  significant. Rainfed parcels lie almost only in Doukkala, Souss and Statte, which limits the rainfed scores.
- `experiments/report_figures.py`: new figure `groups_<tag>.png` (rainfed recall and F1 per season and zone); a
  figure is drawn only when all its runs are finished.
- `pixelwise_run/tile_common.py`: a 600 s data-loader timeout, and an epoch or prediction pass is redone (up to 3
  times) after a crashed loader worker; the cluster's shared-memory crash had hung two tile-model jobs.

### 2026-11-20 (experiments redesigned: two classes, Morocco first)

- Decision [D19](decisions.md#d19-two-class-experiments-cropland-extent-in-the-mapping-phase): the experiments use
  two classes (irrigated, rainfed) on the surveyed parcel pixels; no cropland mask and no not-cropland class.
  Cropland extent and non-cropland handling move to the mapping phase.
- `pixelwise_run/`: `CLASSES = [1, 2]` and headline `macro_f1` in `pixel_common.py` (models output two scores,
  metrics, class weights, confusion follow it); `04_make_pixel_samples.py` samples parcel pixels only, into
  `04_pixel_samples/` (Morocco: 473,675 pixels of 8,775 parcels; the old 3-class samples stay in
  `04c_pixel_samples/`); `01_prepare_labels_*` no longer check the mask; the parcel mask helper `cropland_mask.py`
  removed; E05 label subsets without not-cropland pixels.
- Experiments: E02 runs TempCNN only (pixel L-TAE on hold); the seed also sets the initial weights in E02; E05 moved
  from Utah to Morocco; every script, `report.py`, `report_figures.py` and `05_compare_experiments.py` on 2 classes and
  Morocco first. Quick tests of E01–E05 passed on the Mac.
- All earlier pixel-wise results (3 classes) removed from the repository (`experiments/E0*/results/`, comparison
  tables, result figures); experiment pages rewritten as plans with collapsible explanations of every model.
- `cropland_extent/download_dynamic_world.py`: annual Dynamic World layer per agricultural year (most frequent class,
  mean crop probability, image count) on the project grid, for the later choice of a mask.

### 2026-11-20 (experiments renumbered: E03 U-TAE, E04 frozen GeoFMs)

- E03 and E04 swapped so the numbering follows the logic of the study: E01 simple classifiers, E02 temporal network
  on pixels (TempCNN), **E03 U-TAE** (temporal network on tiles, from scratch), **E04 frozen GeoFMs** + decoder,
  E05 fine-tuning. Folders `experiments/E03_utae/`, `experiments/E04_frozen_geofm/`, pages, figures
  (`confusion_e04.png`), comparison tables (`paired_vs_E03_utae_utae.csv`) and all current pages renamed. Older
  change-log entries and meeting notes keep the numbers of their time (there, E03 = frozen GeoFMs, E04 = U-TAE).

### 2026-11-20 (pixel L-TAE on hold; comparison page)

- The pixel-wise L-TAE of E02 is on hold (set-up under review): left out of `05_compare_experiments.py` (`EXCLUDE`),
  the figures (`experiments/report_figures.py`) and every page; E02 reports TempCNN only. The Holm family of the
  E01–E04 tests now has seven runs; the p-values were recomputed (conclusions unchanged).
- New page [Comparison of the experiments](experiments/comparison.md): all runs of E01–E04, paired tests against
  the random forest and U-TAE, findings. The E03 page now reports only its four encoders (new figure
  `confusion_e03.png`), with a collapsible explanation of UPerNet; E02 has one for TempCNN.

### 2026-11-20 (E05: LoRA added as a fourth strategy)

- E05 now compares four strategies: frozen, **LoRA**, full fine-tuning and from scratch (16 jobs; the 4 LoRA jobs
  run later). LoRA: rank 16, α 32, on the `qkv`, `fc1` and `fc2` layers of all 24 Prithvi blocks (5.51 M adapter
  weights + 2.48 M head), adapters at the head's learning rate 10⁻⁴, as Marti-Escofet et al. (2025) for Prithvi.
  Local quick test passed (about 1.3 × the frozen time per epoch).
- `GeoFMSegmenter(lora_targets=...)` chooses the adapted layers; `report.py` adds LoRA − frozen, fine-tuned − LoRA
  and LoRA − scratch to the paired tests (Holm over 24 comparisons per metric).

### 2026-11-20 (documentation)

- [RQ2 · Fine-tuning](phase2_models/fine_tuning.md): six ways to adapt a GeoFM (frozen, full, partial, PEFT, LP-FT,
  continued pretraining), figures (strategies, animation, LoRA), workflow, and six papers to read.
- [Foundation models](foundation_models/index.md): configuration rewritten for the pixel-wise set-up (tiles, head, frozen
  / LoRA / fine-tuned per experiment); the parcel-wise chip set-up kept as an archived subsection.
- [RQ1 · Experiment plan](phase2_models/experiment_plan.md) rewritten for the pixel-wise experiments E01–E04; the
  parcel-wise plan moved to the [archive](archive/parcel_wise_classification/experiment_plan.md).
- Phase 3 renamed "Temporal and spatial transferability".
- Whole documentation checked against the pixel-wise state; parcel-wise material kept and labelled as archived:
  the Phase 2 workflow, models pipeline and parcel-level evaluation protocol moved to the
  [archive](archive/index.md); new [Phase 2 overview](phase2_models/overview.md) and pixel-wise
  [evaluation protocol](phase2_models/evaluation.md); [Results](results.md), [research plan](research_plan.md) and
  [decisions](decisions.md) updated (D5, D6, D8, D11 marked as parcel-wise or superseded; new
  [D18](decisions.md#d18-wall-to-wall-composites-from-stac-for-the-maps), STAC composites for the maps); Phase 1
  pages (pixel samples of all sets, Utah status, STAC tiles), Phases 3–5, setup, data sources, introduction and the
  reference pages brought up to date.
- New weekly page [2026-W47](weekly/2026-W47.md); [progress report](progress_report.md) rewritten.
- Reference pages: [Tomotaki-Dawoud et al. (2025)](references/tomotaki-dawoud-2025-prithvi-finetuning.md) (authors
  and DOI corrected in the index) and [TESSERA](references/tessera.md).

### 2026-11-20 (STAC download: crash fixed, safe logs)

- Utah 2023/24: 29 of 32 parts finished (17,278 of 18,472 tiles, all readable); 3 parts crashed, leaving 78 blocks.
  Cause: `stackstac` leaves out scenes whose footprint does not reach the block, but the reflectance offsets were
  taken from all search results. Offsets are now matched to the stacked scenes by id.
- Each part writes its own logs (`logs/`); the last part merges them into `tiles_qa.jsonl`, `blocks_done.jsonl`
  and `blocks_failed.jsonl` (32 processes appending to one file over NFS had lost 19 QA rows).
- New wrapper `s2_download/s2_dl.sbatch` (several parts per job) fails if any part fails; usage and memory
  (about 6 GB per part) in its header.

### 2026-11-20 (E05: Prithvi frozen vs fine-tuned vs from scratch)

- New experiment [E05](experiments/E05_prithvi_strategies.md) (`experiments/E05_prithvi_strategies/run.py`,
  `report.py`), Utah: the E03 Prithvi network with the encoder frozen, fully fine-tuned (encoder learning rate
  10⁻⁵) or trained from random weights, each with 10 / 25 / 50 / 100% of the training-fold parcels.
- `tile_common.py`: `GeoFMSegmenter(frozen=False, pretrained=...)` trains every encoder weight; `label_subset`
  keeps a nested, per-class share of the training parcels (validation and test folds unchanged); the training
  loop logs validation loss and cropland macro-F1 per epoch, gives the encoder its own learning rate, optional
  warm-up and gradient clipping, and keeps trained encoder weights in the best model; the seed is set before each
  model is built. `encoders.Prithvi.load_encoder(pretrained=False)` builds the random-weight encoder.
- `05_compare_experiments.py` reads E01–E04 only, so their Holm family and p-values stay as reported.
- LoRA moved out of the RQ2 plan: E05 compares full fine-tuning with frozen and from scratch; LoRA can be added later.

### 2026-11-20 (STAC download: parity mode removed)

- The STAC approach is independent of the Earth Engine tiles (its models are trained on STAC tiles only), so the
  parity mode of `s2_download/02_download_s2_stac.py` and `03_parity_check.py` were removed; 02 now downloads every
  cropland tile of the mask. Morocco 2024/25 added; `S2_SEASONS` selects the year per cluster job.

### 2026-11-19 (E03 and E04 results)

- E04 U-TAE and E03 with Prithvi, Clay, TerraMind and AgriFM finished in both regions; result pages written
  ([E03](experiments/E04_frozen_geofm.md), [E04](experiments/E03_utae.md)). Utah: U-TAE +0.037 and the foundation
  models +0.055 to +0.068 cropland macro-F1 over the random forest, three encoders also significantly above U-TAE.
  Morocco: no significant difference on the cropland metric.
- `05_compare_experiments.py` also tests every run against E04 U-TAE (`paired_vs_E04_utae_utae.csv`); the Holm
  family now holds the eight runs of E01–E04, so the E01 / E02 pages were updated to the final p-values.
- `report_figures.py` writes `scores_e03_e04.png` and `confusion_e03_e04.png`.

### 2026-11-19 (pixel-wise set-up: cropland mask, pixel samples, experiment plan)

- **AlphaEarth removed** from the pixel-wise experiments (the embedding experiment and its Earth Engine sampling
  script; AlphaEarth publishes embeddings only, no weights to fine-tune). Experiments renumbered: E03 frozen
  foundation models + decoder, E04 U-TAE, E05 LoRA (run order E01, E02, E04, E03, E05); pipeline steps 05
  comparison, 06 wall-to-wall tiles. The AlphaEarth papers stay in the references as related work.
- **Code folders reorganised into two independent pipelines, scripts numbered in run order.**
  - `pixelwise_run/` (current): 01 labels, 02 folds, 03 tiles (+ 03b quicklooks), 04 pixel samples (was
    `04c_make_pixel_samples.py`), 05 comparison of experiments, 06 wall-to-wall tiles (was
    `03c_build_cropland_tiles.py`); helper modules `regions.py`,
    `cropland_mask.py`, `pixel_common.py`, `nn_common.py`, `tile_common.py`, `encoders.py` (all six foundation
    models; the four image models with the same weights and bands as the archived embedding scripts).
  - `parcelwise_run/` (archive): 01–03 (copies), 04 views, 05 inspection, 06a–06d embeddings, 07 / 07b / 07c
    training, 08 comparison, 09 breakdown, with `experiment_utils.py`; `experiments/parcel_wise_classification/`
    and `jobs/embed_*.sbatch`, `jobs/make_views.sbatch` point there.
  - `ml_dataset_prep/` and `models_run/` no longer exist. Output folders keep their names (`04c_pixel_samples`,
    `03c_cropland_tiles_128px`), so existing data stays valid. `cropland_extent/` stays (step 0).
- **Two more foundation models: Presto and TESSERA v2 (Medium)**, pixel time-series models with open weights
  (Presto MIT; TESSERA weights CC0). Loaders in `experiments/pixel_encoders.py` (code cloned to `external/presto`,
  `external/tessera`; weights in `checkpoints/presto/default_model.pt`, `checkpoints/tessera/ckpt/student_medium.pt`).
  Both are E03 / E05 encoders like the other four: every pixel of a tile is encoded (128-d), the 10 m map goes to the
  same UPerNet head; Sentinel-2 only (Presto: S1 / ERA5 / SRTM / Dynamic World tokens masked; TESSERA: empty
  Sentinel-1 branch). LoRA on TESSERA's feed-forward layers (its attention packs q, k, v). Checked on a small tile
  subset on the Mac. Pages: [Foundation models](foundation_models/index.md), [E03](experiments/E04_frozen_geofm.md),
  E05 (deferred).
- **Experiment scripts E01–E05** in `experiments/` (one folder per experiment with `run.py`): shared code
  `pixel_common.py` (samples, features, PASTIS rotation, metrics, block bootstrap from per-block confusion matrices),
  `nn_common.py` (L-TAE, TempCNN, MLP), `tile_common.py` (tile data, frozen / LoRA foundation-model segmenter with
  L-TAE and UPerNet head, U-TAE), `05_compare_experiments.py` (comparison table, paired tests with Holm correction);
  Every script was run
  on a small subset on the Mac. One page per experiment in the Experiments menu; the menu is called
  "Experiments" and the pixel-wise experiments are numbered E01–E05 (the parcel-wise ones stay "archived E01–E05").
- **Imagery source for the maps:** the experiments E01–E05 use the existing Earth Engine tiles; the wall-to-wall
  composites for the maps are planned from STAC per 10.24 km block, after a benchmark and a parity check against the
  Earth Engine tiles ([plan](experiments/plan.md#3-after-the-experiments)). Utah 2020/21 tiles downloaded on the
  cluster (2,716 tiles).
- **New folder `cropland_extent/`** with `make_cropland_mask.py` (before `pixelwise_run/00_make_cropland_mask.py`),
  `download_esa_worldcover.py` and `download_lgrip30.py` (before `tools/a7_…`, `tools/a8_…`). All three write to
  `outputs/<region>/cropland_extent/` (`cropland_mask/<season>/`, `esa_worldcover/`, `lgrip30/`) and use the
  region's mapping area of `regions.py` (`map_file`, `map_where`; new helpers `map_area()`, `cropland_dir()`,
  `mask_dir()`).
- **Cropland mask** ([page](archive/cropland_union_mask.md), [D17](decisions.md#d17-cropland-mask-from-four-products-and-a-not-cropland-class)):
  union of 4 products in Earth Engine, downloaded in 1024 px blocks on the tile grid (0.5 s per block), one VRT per
  year, vote count and per-product bit flags kept, tile table with the cropland pixels per 128 px tile. GCEP30
  continental tiles combined with max() (the overlapping tiles disagree in Morocco). Dynamic World dropped (25 s per
  block, Earth Engine memory errors). 2023/24: Morocco 103,068 km² (24.8%), Utah 9,979 km² (4.5%). No parcel data is
  read by the mask script.
- **Labels:** `01_prepare_labels_*` read the mask of each parcel's year through `pixelwise_run/cropland_mask.py`
  and add `mask_frac`, `mask_votes`, `in_mask`, `mask_<product>` and `mask_check.csv`; this replaces the WorldCover
  check (`wc_cropland_frac`, `wc_major`). Parcels outside the mask are kept.
- **`06_build_cropland_tiles.py`** (new): wall-to-wall Sentinel-2 tiles (12 months × 13 bands) for every 128 px tile
  with cropland, same grid and compositing as 03; parcel-store tiles copied (identical to a fresh download).
  Tested on 16 tiles (1.7 s per tile, 2.8 MB); not run: Morocco needs 132,616 tiles (~370 GB per year), Utah 24,861
  (~69 GB); download deferred to the mapping stage.
- **`04_make_pixel_samples.py`** (new): labelled pixels (irrigated, rainfed, not cropland) with folds from the
  parcel tile store and the mask ([page](phase1_data/pixel_samples.md)); Morocco 2023/24: 402,756 pixels.
- **WorldCover and LGRIP30 PNG maps** with legend and AOI boundary (`MAKE_PNG`, `PNG_ONLY`); WorldCover with its
  official palette.
- **Docs:** new pages [Cropland extent and mask](archive/cropland_union_mask.md), [Pixel samples](phase1_data/pixel_samples.md)
  and [Pixel-wise experiment plan](experiments/plan.md); decisions D16 and D17; Phase 1 overview, data sources
  (Esri LULC, GCEP30, GLAD now used), experiments overview; the parcel-wise plan marked as archived;
  `tools/a6_copy_doc_figures.py` copies the new figures and the archived E01 figures from their new paths.
- **Cluster:** pulled to `aca6eb1`; masks for all four years running on the login node (Earth Engine needs the
  internet; compute nodes have none); then labels, pixel samples and copy of the small results to the Mac.

### 2026-11-18 (parcel-wise experiments archived)

- `experiments/E01…E05`, `_template`, `run_experiment.py`, `submit_slurm.py`, `make_report.py` moved to
  `experiments/parcel_wise_classification/`; experiment pages and results moved to
  `docs/archive/parcel_wise_classification/`; new [Archive](archive/index.md) section; `models_run/` scripts write to
  the archive's `results/` folders, so every archived experiment can be re-run
  ([D16](decisions.md#d16-pixel-wise-classification-for-continuous-maps)).
- New pixel-wise [Experiments](experiments/index.md) and [Results](results.md) pages.

### 2026-11-13 (review before running E02–E05: fixes)

An independent code review (no data leakage found; draws identical across scripts; E02 and E03 inputs identical,
checked) and a docs check led to these fixes:
- **Quick checks** (`QUICK_TEST`, `QUICK = True`) write to `experiments/<E>/results_quick/` and write no report;
  before, a quick run left `oof_predictions.csv` in the real folder and the real run would have been skipped.
- **Nested label-efficiency draws:** one random order of the blocks per region, round and draw; a fraction takes
  its first blocks (10% ⊂ 25% ⊂ 50%), accepted if the first 10% hold ≥ 20 rainfed parcels.
- **Single-seed curve points:** 03b and 03c save `oof_per_seed.csv`; the 100% point of a neural learning curve is
  the mean over its seeds scored one by one, like the single-seed label-efficiency runs. Training parcels per
  fraction are reported.
- **04:** the Holm family is the experiment's own runs only; new paired table
  `differences_vs_earlier_experiments.csv` (same input, this experiment's head vs the earlier experiments' heads:
  E03 vs E02, E04 vs E03 and E02); a borrowed experiment without runs or a missing baseline stops the script;
  development-mode paths built after the region override.
- **05:** reports every head (the filter dropped MLP / L-TAE / PSE-TAE); runs without a baseline (E05).
- **Runners:** `run_experiment.py` and `submit_slurm.py` drop stray `EXPERIMENT_*` shell variables and set every
  run variable explicitly; `submit_slurm.py` submits a compare job only when the borrowed experiments are finished
  (or `WAIT_FOR`).
- **E04 config:** `HEAD: ltae` (it would have run the MLP head); breakdown step added to E02–E05.
- **Report:** sections for the head-vs-head table, spread over seeds, L-TAE attention per month, permutation
  importance, training curves and results by zone.
- **Docs:** seeds (42, 1042, 2042), L-TAE time encoding, E04 implementation section, results-page contents (PCA
  explained variance dropped; crop-group breakdown and compute cost marked as later / by hand), status table.

### 2026-11-13 (code for E02–E05 in both regions, with label efficiency)

- New `models_run/experiment_utils.py`: region paths, environment overrides (`EXPERIMENT_REGION`, `_INPUT`,
  `_FRACTION`, `_DRAW`, `_N_SEEDS`, `_QUICK_TEST`) and the label-efficiency block draw (`draw_training_blocks()`:
  blocks with and without rainfed parcels drawn separately, ≥ 20 rainfed parcels, seed from region / round / fraction
  / draw only, so draws are identical in scripts 03, 03b, 03c and for every input; only parcels of the views' years).
- `03_train_evaluate.py`: `REGION` / `VIEWS_NAME` (Utah file names `_2023-24`), gradient boosting removed,
  `TRAIN_FRACTION` / `FRACTION_DRAW` (label-efficiency runs skip random-vs-spatial CV, final models and importance),
  results to `experiments/<E>/results/<region>/`.
- `03b_train_psetae.py`: `N_SEEDS = 3` trainings per round (mean probability; `metrics_per_seed.csv`), label efficiency.
- New `03c_train_ltae.py`: `HEAD = "mlp"` (E03, MLP on the PCA input) and `HEAD = "ltae"` (E04, L-TAE + MLP),
  3 seeds, label efficiency, same output format as script 03; L-TAE attention per month and class.
- `04_compare_models.py`: per region; `EXTRA_RUNS` may be `"<experiment>/*"`; `differs` now requires the CI to
  exclude 0 **and** Holm p < 0.05 (protocol §8; `ci_excludes_0` kept); learning curves (`learning_curve.csv / .png`).
- `05_breakdown_oof.py`: per region (focus zone and irrigated-only zones per region; `focus_zone.csv`).
- `run_experiment.py`: loops over regions, inputs and label-efficiency runs (`plan_runs()`), compare / breakdown per
  region, `QUICK` mode. New `experiments/submit_slurm.py`: one Slurm job per run (`jobs/step_cpu.sbatch`,
  `jobs/step_gpu.sbatch`), then a compare job per region.
- `make_report.py`: one section per region (tables, figures with the region in the file name, learning curves);
  E01's single-region layout still read.
- Configs: E03 / E04 / E05 compare with earlier experiments (`EXTRA_RUNS`); E05 runs both regions and has compare
  and report steps.
- Docs: models pipeline §6.6–6.8 (regions and label efficiency, script 03c, script 03b), §7 (Holm rule, regions,
  learning curves), §7.1, §8, §9; experiment pages (how to run, order); `SERVER.md` §3.3b; `models_run/README.md`.

### 2026-11-13 (how the models handle time)

- Models pipeline §5.2 (new): how Clay, TerraMind, Prithvi (4 months per pass, one embedding per month) and AgriFM
  (12 months merged to one time step inside the network) handle the 12 months, with the consequences for E02–E04 and
  the AgriFM temporal-resolution limitation. File format moved to §5.3. Flowchart: AgriFM normalisation and 2 × 2 grid.

### 2026-11-13 (label efficiency inside E02–E05; no separate E06)

- Label efficiency is run as part of every experiment instead of a separate E06: each of E02–E05 also trains every
  input on 10, 25 and 50% of the training blocks (3 shared block draws, 1 seed per draw for neural runs), and its
  report shows the learning curve next to the main result. Same 270 runs in total.
- `label_efficiency` block added to the E02–E05 configs; label-efficiency section and references (Mughees et al.
  2026; Brown et al. 2025) added to their setup pages; plan §6 rewritten ("Label efficiency (inside E02–E05)"), §9–§11
  updated. The E06 folders were moved to `tmp_trash/E06_label_efficiency_retired/`.

### 2026-11-13 (E06 covers every experiment)

- E06 label efficiency now repeats **all of E02–E05** (every input and head) with 10 / 25 / 50% of the training
  blocks, 3 draws per fraction, the same draws for every experiment, 1 seed per draw for the neural runs: 270 runs
  in total (before: linear probe, SVM and the best neural setting per input, 288 runs). It also shows whether the best
  head and PCA vs L-TAE change when labels are few. Config (`repeat_experiments`, `seeds_per_draw`), setup page and
  plan §6, §9–§11 updated.
- Fixed ranges such as "E02–E05" that the renumbering had turned into "E02–E03" (E06 page, plan page).

### 2026-11-13 (experiments renumbered in run order; "PASTIS validation" dropped from the names)

- Experiments are numbered in the order they run: **E02** PCA + LogReg / RF / SVM, **E03** PCA + MLP head (was E05),
  **E04** L-TAE + MLP head (was E03), **E05** PSE-TAE from scratch (was E04), **E06** label efficiency.
- Folders renamed: `E02_frozen_pca_pastis` → `E02_frozen_pca`, `E03_frozen_ltae_pastis` → `E04_frozen_ltae`,
  `E04_psetae_scratch` → `E05_psetae_scratch`, `E05_frozen_pca_mlp` → `E03_frozen_pca_mlp` (in `experiments/` and
  `docs/experiments/`); all links, configs and script comments updated. Change-log entries before 2026-11-13 and the
  meeting notes keep the old numbers (folder links updated).
- "(PASTIS validation)" is left out of the names: every experiment from E02 on uses the same PASTIS rotation
  (3 folds train, 1 validation, 1 test); only E01 used nested spatial CV, which stays in its name.
- The cluster still has the PSE-TAE results under `experiments/E04_psetae_scratch/results/`; to be moved to
  `E05_psetae_scratch` at the next sync.

### 2026-11-13 (experiment pages: titles and references)

- Every experiment page (E01–E06) has a descriptive title (same as `title` in its `config.yaml`), a one-line summary
  and a section *What this experiment builds on*: each method choice with the paper it comes from, taken from the
  checked [reference list](references/index.md). Experiment list and site menu regenerated.
- Config titles are quoted (the E06 title contains a colon).

### 2026-11-13 (experiment pages for the RQ1 plan)

- New experiments with config and setup page: **E03** PCA + MLP head and **E06** label efficiency. PSE-TAE (now
  **E05**) is listed (status planned, 3 seeds, Sentinel-2 only) and has a setup page.
- E02 and the L-TAE experiment (now **E04**) updated to the plan: Sentinel-2 only, LogReg / RF / SVM, AgriFM chip
  statistics, Morocco and Utah; E04 builds on E03 (same MLP head). E02 status back to planned until scripts 03–05
  have the region setting.
- Configs carry `regions: [morocco, utah]`; it is read once `run_experiment.py` handles regions (P2 of the plan).
- Experiment list, results page and site menu regenerated with `experiments/make_report.py`.
- Embeddings of both regions are complete on the cluster and copied to the local project (Morocco TerraMind and AgriFM
  re-embedded on the cluster with Sentinel-2 only / chip statistics; Utah views feature files copied).
### 2026-11-12 (embeddings for two regions; AgriFM normalisation)

- Scripts `02a`–`02d`: new settings `REGION` and `VIEWS_NAME` (environment variables `EMBED_REGION`,
  `EMBED_VIEWS`); chips are read from `outputs/<REGION>/dataset/03_tiles_128px/agyear/<VIEWS_NAME>/` and embeddings
  written to `outputs/<REGION>/study/02_embeddings/`. Output names: `<model>_agyear_tiles.npz` (`views`),
  `<model>_agyear_tiles_2023-24.npz` (`views_2023-24`). Morocco names unchanged.
- `02d_embed_agrifm.py`: `NORM = "data"` (default) normalises with the per-band statistics of the region's chips,
  saved to `agrifm_norm_stats_<tag>.json`; `NORM = "config"` keeps the fine-tuning config statistics (output
  `agrifm-cfgnorm_*.npz`). Decision [D15](decisions.md#d15-agrifm-normalised-with-the-statistics-of-the-regions-chips).
  Morocco chip statistics: blue 714 ± 344 … SWIR2 2,471 ± 953.
- The Morocco AgriFM embeddings of 6 Nov 2026 (config statistics) were renamed to `agrifm-cfgnorm_agyear_tiles.npz`.
- Morocco re-embedding started locally: AgriFM (chip statistics), then TerraMind (Sentinel-2 only). Clay and Prithvi
  are kept (already Sentinel-2 only). Utah: all four models from `views_2023-24/` on the cluster.

### 2026-11-12 (RQ1 experiment plan)

- New page [RQ1 · Experiment plan](archive/parcel_wise_classification/experiment_plan.md) (Phase 2): decisions, shared settings, inputs,
  design (input × temporal handling × head), E02 PCA + LogReg/RF/SVM, E05 PCA + MLP, E03 L-TAE + MLP, E04 PSE-TAE,
  E06 label efficiency, ablations A1–A5 (incl. a location-shortcut test for Clay and Prithvi), analyses, the tables
  and figures of every experiment's report page, order of work and number of runs.
- D6 updated: three classifiers (LogReg, RF, SVM) plus an MLP head; gradient boosting dropped (not yet in the code).
- Evaluation protocol and Phase 2 overview: Sentinel-2 baseline (180 features), heads updated.

### 2026-11-12 (Sentinel-2 only for every input, D14)

- Decision [D14](decisions.md#d14-sentinel-2-only-for-every-input): all inputs of the model comparison use
  Sentinel-2 only; Sentinel-1 becomes an optional ablation in Morocco.
- `models_run/03_train_evaluate.py`: `S1S2_VARIABLES = "s2"` by default. With Sentinel-2 only the orbit plays no role
  and is left out of the run name (`s1s2-s2_agyear_tiles-inner`).
- `models_run/02c_embed_terramind.py`: `MODALITIES = ["S2L2A"]` by default; the output is `terramind_agyear_tiles.npz`
  for Sentinel-2 only and `terramind-s1s2_agyear_tiles.npz` with Sentinel-1 (`INPUT = "terramind-s1s2"` in script 03).
  With Sentinel-2 only, a month counts as valid only if it has clear Sentinel-2 pixels (before, Sentinel-1 data alone
  also made a month valid).
- The existing local TerraMind embeddings (made with Sentinel-1) were renamed to `terramind-s1s2_agyear_tiles.npz`
  (and `_parts_terramind-s1s2_agyear_tiles/`); TerraMind must be embedded again with Sentinel-2 only. The cluster
  copy still has the old name.
- `models_run/03b_train_psetae.py`: `BANDS = "s2"` by default. E04 runs `morocco_s2` and `utah_s2`;
  `morocco_s2s1` stays as the Sentinel-1 ablation, `utah_s2s1` is no longer run.
- `models_run/04_compare_models.py`: baseline run `s1s2-s2_agyear_tiles-inner` (experiment mode picks the
  Sentinel-2 baseline first); PSE-TAE run `psetae_morocco_views_s2`.
- E02 and E03 configs: Sentinel-2 baseline. Docs: foundation models table (baseline 180 features), models pipeline.

### 2026-11-12 (PSE-TAE baseline for two regions: one config file per run)

- `models_run/03b_train_psetae.py` reads the region and the views folder from the settings (`REGION`, `VIEWS_NAME`)
  instead of fixed Morocco paths. The input paths are built after the config file has been read, so a config that
  sets the region also changes the pixel sets and the folds that are read. The run name now carries the region, the
  views folder and the band set (`psetae_<REGION>_<VIEWS_NAME>_<BANDS>`), so runs of the two regions no longer
  overwrite each other.
- New setting `CONFIG` (or the environment variable `PSETAE_CONFIG`): one file in
  `experiments/E05_psetae_scratch/configs/` holds all settings of one run. Four files define the four runs:
  `morocco_s2`, `morocco_s2s1`, `utah_s2`, `utah_s2s1` (Sentinel-2 only vs Sentinel-2 + Sentinel-1; Morocco
  `views` with the ascending orbit, Utah `views_2023-24` with the descending orbit). Unknown setting names stop the run.
- `experiments/run_experiment.py`: the `psetae` step runs once per file listed in `psetae_configs` of the
  experiment's `config.yaml`. E04 lists the four files; the report step is left out until `make_report.py` handles
  two regions in one experiment.
- Config files are read as UTF-8 in `03_train_evaluate.py`, `03b_train_psetae.py`, `04_compare_models.py` and
  `run_experiment.py`: Slurm jobs on the cluster run without a UTF-8 locale, and the first four PSE-TAE jobs stopped
  on a non-ASCII character in a config comment.
- Checked with `QUICK_TEST` on Morocco (s2 and s2s1, 3 epochs, then deleted) and a path check for Utah. The earlier
  E04 run (`results/psetae_agyear_s2s1`) is kept unchanged. Model, folds and metrics are unchanged.

### 2026-11-12 (tile quick-looks; tile store check on the cluster; Utah 2023/24 tiles downloaded)

- New script `ml_dataset_prep/03b_tile_quicklooks.py`: one figure per tile (monthly true colour, NDVI, Sentinel-1 VH, label rasters, mean NDVI and VH per class); documented in [Morocco training data §6.7](phase1_data/morocco.md#67-visual-check-of-tiles--06_tile_quicklookspy).
- Utah 2023/24 tiles downloaded on the cluster: 2,720 of 2,720 tiles (9.1 GB).
- Check of every downloaded tile of both regions (band order, data type, grid, label consistency with `parcels.csv`, value ranges, missing-data consistency, parcel completeness): Morocco 2,987 tiles without errors; Utah only isolated off-parcel pixel flags (single-band Sentinel-2 gaps in one month, one permanent strong radar reflector). Parcels absent from the label rasters: Morocco 6 (covered by an overlapping parcel), Utah 2 (slivers below 0.13 ha whose pixels collide with a neighbouring parcel).
- Utah 2023/24 Sentinel-1 is descending only (ascending data in 273 of 2,720 tiles, median 0 months), a consequence of the Sentinel-1A-only acquisition plan after the loss of Sentinel-1B; the Utah views have to use the descending orbit.

### 2026-11-12 (Utah: second study area, years 2024 + 2021)
- **[D13](decisions.md#d13-utah-as-a-second-independent-study-area):** Utah is an independent second study area
  (no Morocco → Utah transfer); RQ3 temporal test in Utah: train on WRLU 2024 (`2023/24`), test on WRLU 2021
  (`2020/21`) on the held-out folds. D10, Phase 3, the research plan, the introduction and the progress report reworded.
- Label change between years for all labelled crop fields of WRLU, compared with 2024
  (`outputs/utah/dataset/01_labels/year_change_vs_2024.csv`): crops change 27–41%, class 0.01–0.07% since 2021,
  1.35% in 2019 (sudden jump, possibly a revision of the mapping); 2025 repeats 94% of the 2024 crops.
- `01_prepare_labels_Utah.py`: `YEARS = [2024, 2021]`. Re-run 01, 02 and 03 (plan only): 12,015 fields in 550 cells
  (2024: 5,000 irrigated + 1,013 rainfed; 2021: 4,987 + 1,015), 183 blocks, 5,436 tiles (2,720 + 2,716). The earlier
  2024 + 2025 label rasters were removed (`tmp_trash/`).
- [Utah training data](phase1_data/utah.md) rewritten with the full design: study design, choice of years, the
  label-change table, sampling algorithm (cells, strata, block cap, seed), what is labelled in a tile, why a sample,
  one tile per place and year, temporal test (scores A, B, C), running one year at a time, limitations.

### 2026-11-12 (Utah training data; one pipeline for two regions; outputs per region)
- **Transfer region = Utah** (WRLU, Utah Division of Water Resources), see [D10](decisions.md#d10-transfer-region-under-review)
  and [Utah training data](phase1_data/utah.md). Data copied to `data/Utah_field_data/` (WRLU 2017–2025).
- **One pipeline for both regions.**
  - `ml_dataset_prep/01_prepare_labels.py` renamed `01_prepare_labels_Morocco.py`; new `01_prepare_labels_Utah.py`.
    Both write the same file layout and columns.
  - New `ml_dataset_prep/regions.py`: the settings that differ per region (projection, first month of the
    agricultural year, block size, map boundaries). Scripts 02–04 and `models_run/01_inspect_dataset.py` have
    `REGION = "morocco" | "utah"` at the top.
  - Admin boundaries now FAO GAUL (`data/admin_boundaries/`: 2015 level 0 for Morocco, 2024 level 1 for the US
    states), replacing GADM; the region's features are cached in `outputs/<region>/dataset/admin_boundaries.geojson`.
  - Field survey moved to `data/Morocco_field_survey/`.
- **Outputs per region:** `outputs/morocco/{dataset, study, analysis}` (all existing outputs, moved unchanged) and
  `outputs/utah/dataset`. Paths updated in `ml_dataset_prep/`, `models_run/`, `tools/`, `experiments/make_report.py`.
  **The HPC copy still uses the old layout** (`outputs/dataset`, `outputs/study`); it must be moved the same way
  before the next sync (only when asked).
- **Morocco unchanged:** steps 01–03 (03 without download) re-run into a scratch folder give identical parcels,
  folds, blocks and tile plan (8,781 parcels, 2,987 tiles).
- `02_make_spatial_folds.py`: the class-similarity curve uses only pairs of the same agricultural year (the same
  Utah field in two years is not two samples). Folds are not affected.
- **One year at a time** (`SEASONS` setting): `03_build_tiles.py` still plans and writes label rasters for every
  year in the parcel file (parcel numbers and tile index never change), but downloads only the years in
  `SEASONS`; `04_make_views.py` builds views of the years in `SEASONS` into their own folder (`views_2023-24/`),
  `views/` when `SEASONS = None` (all years, as for Morocco). `models_run/01_inspect_dataset.py`: new setting
  `VIEWS_NAME`. Tested without download (Utah) and on 50 Moroccan parcels of 2024/25 (scratch folder).
- `02_make_spatial_folds.py` now also draws `spatial_folds_blocks.png`: the blocks coloured by fold, with the fold
  number in each block and zooms on the `N_ZOOMS` densest windows of `ZOOM_BLOCKS` × `ZOOM_BLOCKS` blocks. The
  Moroccan figure of the same name was made by hand earlier; a re-run of 02 for Morocco replaces it with this one.
- **Utah dataset** (WRLU 2024 → `2023/24`, 2025 → `2024/25`; water year 1 Oct – 30 Sep):
  - labels: Flood / Sprinkler / Drip / Pivot / Wheel = irrigated, Dry Crop = rainfed; Sub-irrigated dropped; crop
    groups grain/seeds, hay/turf, field crops. WRLU 2025 split *Sprinkler* into Sprinkler / Pivot / Wheel; the first
    run missed Pivot and Wheel (20,000 fewer irrigated fields in 2025) and was corrected.
  - sampling: 550 cells of 1.28 km (400 with rainfed, 150 irrigated only; ≤ 6 per 20 km block), all fields inside
    → 11,804 fields (9,728 irrigated, 2,076 rainfed, 17.6%).
  - folds: class similarity reaches the random level at 15–20 km → 20 km blocks (193 blocks).
  - tile plan: 5,603 tiles, label rasters written; Sentinel download not yet run.
  - only 14 of 5,850 fields change class between 2024 and 2025 → temporal tests must also hold out space.
  - a run of 01 at 15:33 gave 11,806 fields; runs in `condaml` give 11,804 every time (one rainfed alfalfa field,
    `UT2024_62293` / `UT2025_62293`, fewer). The difference probably comes from another GDAL / GEOS version. The
    current files come from `condaml` (11,804); 02 and 03 (plan) were re-run from them. Run the pipeline in
    `condaml` only.
  - `01_prepare_labels_Utah.py` step 4b (`EXPORT_ALL_FIELDS`): all labelled crop fields before sampling
    (2024: 107,348 irrigated + 15,276 rainfed; 2025: 108,536 + 15,186) -> `all_crop_fields.gpkg` with a column
    `sampled`, `all_fields_summary.csv`, `all_fields_by_zone.csv` and figures (map per year, class balance and
    size, crops). The sample holds 4.5% of the irrigated and 6.8% of the rainfed fields.

### 2026-11-12 (results by region and purity; AgriFM input scale examined)

- What: new script `models_run/05_breakdown_oof.py` splits the out-of-fold predictions of an experiment by zone,
  agricultural year, 16-px patch purity and parcel area, with Doukkala-only macro-F1 and the false-rainfed rate in the
  irrigated-only zones (block-bootstrap CIs). Run on E01; results in `experiments/E01_frozen_pca_nested/results/breakdown/`.
  Described in [Frozen encoders §7.1](archive/parcel_wise_classification/models_pipeline.md#71-script-05--breakdown_oof-results-by-region-season-and-purity).
- Why: a review of the dataset found that the class is confounded with the region (94% of the rainfed parcels in
  Doukkala) and that 78% of the parcels have a 16-px patch purity below 0.5.
- Finding (E01): in Doukkala no frozen GeoFM exceeds the baseline; the GeoFM advantage in the hardest fold comes from
  the 69 rainfed parcels of Souss.
- AgriFM: the normalisation statistics of `configs/cropland_mapping.py` do not match the Earth Engine composites
  (blue: chips 728 ± 344, config 4,179 ± 4,042). The AgriFM paper does not report its normalisation; its pretraining
  is supervised on GLC_FCS30D land-cover fractions, with 5-day Sentinel-2 series (16 frames per sample).

### 2026-11-06 (reference summary: GMIA-NEXT)

- New summary page [GMIA-NEXT · Kebede et al. (2026)](references/kebede-2026-gmia-next.md) from the preprint, the
  Zenodo records (maps 17627111, points 20732681) and the code repository: method, reference points, accuracy per
  continent, data records, use in this research (independent test points, comparison map) and limitations (30 m,
  interpreted labels, 45 m clustering only, preprint). Reference row marked ★ and linked; Data sources row linked.

### 2026-11-06 (AgriFM weights were not loaded; fixed)

- What: `models_run/02d_embed_agrifm.py` loads `AgriFM.pth` by name (prefix `encoder.` removed,
  `S2_patch_emd` → `patch_emd.proj`) and stops unless every encoder tensor loads; patch size 4 × 4 × 4 px (the
  pretrained patch embedding), output stride 32 px (`STRIDE_PX = 32`); a check stops the run if the feature grid
  does not match the stride. Decision [D12](decisions.md#d12-agrifm-with-its-pretrained-4-px-patch-embedding).
- Why: the AgriFM embeddings on the local machine and on the cluster disagreed (cosine similarity ≈ 0.05 against
  ≈ 1.0 for TerraMind). The cause: no pretrained weight had been loaded (mmengine reported success despite the
  mismatch), so all earlier AgriFM embeddings, including E01, came from a randomly initialised encoder.
- Where: AgriFM re-embedded and re-trained on the cluster; old outputs kept as `*_random_init` on the cluster.

### 2026-11-06 (setup on the UT EEMCS HPC cluster)

- What: repository cloned to the UT EEMCS HPC cluster (`~/irrimapping-geofm`), conda environment `condaml` built
  with the CUDA build of PyTorch (tested on an NVIDIA L40 node), input data and the 128 px tile dataset copied;
  model weights are downloaded on the cluster on first use.
- Why: the embedding and training runs need a GPU.
- Where: `SERVER.md` in the project root (connection, environment, data transfer, Slurm job scripts).

### 2026-11-06 (content from the results presentation of week 45)

Only content that is still valid for the current pipeline was taken over; numbers from the earlier 30-day pipeline
were not.
- E01 report: new section *Additional analyses* from the E01 result files — random vs spatial CV (all inputs),
  grouped permutation importance of the baseline (variables and months) with figure, settings selected per round.
- RQ1 page §6.2: principle and fixed settings of each classifier (L2/lbfgs, 500 trees, HGB early stopping off and
  why, SVM without probability calibration).
- Evaluation protocol: why a fold rotation instead of one fixed split; no kappa (Pontius & Millones 2011); block
  bootstrap (Künsch 1989).
- ML-ready dataset §6.2: crop calendar and the reasons for the September–August agricultural year.
- References: Valavi 2019, Schratz 2019, Karasiak 2022, Orynbaikyzy 2022, Künsch 1989, Gao 2018, Elwan 2022.
- `tools/a6_copy_doc_figures.py` also copies the two E01 figures.

### 2026-11-06 (reference summary: Moroccan field survey)

- New summary page [Moroccan field survey · Ouassanouan et al. (2026)](references/ouassanouan-2026-morocco-survey.md)
  (from the paper PDF): protocol, attributes, data records (figshare doi:10.6084/m9.figshare.28486022.v2), quality
  control, use in this research, limitations (rainfed concentrated in Doukkala, region–season confounding,
  route-based sampling, single-season labels). Linked from the reference table, the menu and Data sources.

### 2026-11-06 (documentation organised by research phase)

- New [Research plan](research_plan.md): five phases mapped to the objectives and RQs (1 Data preparation;
  2 Model evaluation, RQ1–RQ2; 3 Transferability, RQ3–RQ4; 4 Multi-model fusion, RQ5; 5 Annual maps) plus
  6 Synthesis and dissemination; components added to the proposal structure (mapping model, transfer-region dataset,
  year-transfer test, map accuracy assessment).
- Phase folders: `phase1_data/` (overview, ML-ready dataset), `phase2_models/` (overview, RQ1 frozen encoders,
  RQ2 fine-tuning starter, evaluation protocol); starter pages `phase3_transfer/`, `phase4_fusion/`, `phase5_maps/`.
  Decisions moved to `decisions.md`; the `method/` folder is gone (old copies in `tmp_trash/pre_phase_move/`).
- Dataset figures renumbered 1.1–1.12; `tools/a6_copy_doc_figures.py` writes to `docs/phase1_data/figures/`.
- Experiment configs: new field `phase`. Results table and progress-report timeline grouped by phase; `CLAUDE.md`
  rules for phase pages.

### 2026-11-06 (Method section reordered; dataset figures in the documentation)

- Method pages moved into `docs/method/` in reading order: 1 Overview (`method/overview.md`), 2 Dataset preparation
  (`method/dataset.md`), 3 Model training and inference (`method/models.md`), 4 Evaluation protocol
  (`method/evaluation.md`), 5 Decisions (`method/decisions.md`); the Introduction moved to `docs/introduction.md`.
  All links rewritten; old copies in `tmp_trash/pre_method_move/`. Site URLs change accordingly (e.g. `/method/dataset/`).
- Dataset preparation now shows the 12 figures produced by the pipeline (Figures 2.1–2.12: parcels, class balance,
  survey timing, class similarity by distance, folds and blocks, train–test distance, patch purity, clear
  observations, seasonal profiles, example chips), with captions; new §7.6 *Dataset inspection*.
- New `tools/a6_copy_doc_figures.py`: copies the figures from `outputs/` to `docs/method/figures/` (downscaled; example
  chips as JPEG). Run it after re-running a pipeline step.

### 2026-11-06 (diagram labels no longer cut off)

- Diagram text was clipped in some browsers (e.g. "Dec 2023 – Jan 202"): labels were measured with a fallback
  font and drawn with the site font. `docs/assets/javascripts/mermaid.js` now waits for the web font and uses the
  site font (Roboto); `extra.css` fixes the label font and shows any overflow. Checked: all 25 diagrams, no clipped
  label.

### 2026-11-06 (Foundation models page; academic register)

- New page [Foundation models](foundation_models/index.md) after *Environment Setup*: selection criteria, overview table
  (developer, architecture, pretraining, paper, weights), configuration in this study, notes per model, weights
  folders and references. It is now the only place with per-model tables.
- Removed the duplicated model tables from the Introduction, Data sources, Environment setup, Evaluation protocol §3
  and Models pipeline (table under the workflow, §3, §5.1–5.4); these pages now link to the new page.
  Models pipeline §5.5 renumbered to §5.2.
- Narrative text rewritten in an academic, impersonal register (Method in brief, page introductions of the dataset,
  models, protocol, decisions, results, experiments and setup pages). `CLAUDE.md` style rule updated accordingly.

### 2026-11-06 (model weights in checkpoints/, downloaded on the first run)
- `models_run/02a_embed_clay.py`: downloads `clay-v1.5.ckpt` and `metadata.yaml` into `checkpoints/clay/` if missing
  (new settings CHECKPOINT_URL, METADATA_URL; `.part` file until complete).
- `models_run/02b_embed_prithvi.py`, `02c_embed_terramind.py`: new setting WEIGHTS_DIR; the Hugging Face download folder
  is set to `checkpoints/prithvi/` and `checkpoints/terramind/` before TerraTorch loads the model (was the hidden
  `~/.cache/huggingface`). AgriFM already used `checkpoints/agrifm/`. Copies of the old scripts in `tmp_trash/`.
- Docs: *Getting started* model-weights table (folder, script, source); Introduction models table with paper and
  weights links.

### 2026-11-06 (diagrams: one neutral academic style, readable size)
- All Mermaid diagrams restyled by one theme in `docs/assets/javascripts/mermaid.js` (white boxes, dark grey text and
  lines, light grey groups, 15 px text); the 64 colour lines (`classDef` / `class`) removed from the pages.
- Diagrams render at natural size; slightly wider ones are fitted (text ≥ 12 px), long left-to-right chains are
  redrawn top-down. Restructured the too-wide ones: main workflow (Method in brief), Earth Engine compositing and
  model views (dataset), models workflow (details moved to a table), fairness and inspection diagrams (models).
  Result: all 26 diagrams fit the page, none scrolls. Gantt timeline sized to the column.
- `mkdocs.yml`: empty `extra:` (left after removing the social links) removed — it stopped the build.

### 2026-11-06 (introduction from the proposal; data sources; reference papers; progress report)
- `docs/research/introduction.md` (new, replaces thesis_design.md): background, state of the art, research gap, objectives
  and RQs, study area and data, models, approach, expected outcomes, from the research proposal; the proposal is
  published as `docs/assets/research_proposal.pdf` (exception in `.gitignore`). Home page: no names, no workflow
  (moved to *Method in brief*), generic research wording across the site.
- `docs/data_source/index.md`: tables of ground truth, satellite collections (Earth Engine IDs), auxiliary and reference
  maps, pretrained weights, with provider, use, access link and status; survey details.
- `docs/references/`: index of all papers from the proposal and the method (by topic, with links), summary pages for
  AlphaEarth Foundations, Yang et al. 2026, PANGAEA, PASTIS / U-TAE, L-TAE, IrrMap, Tong & Wang 2025, the heads-and-
  mapping review (from the old literature page), and `_template.md` for new summaries.
- `docs/progress_report.md`: summary, timeline (Gantt), milestones vs the proposal plan, done so far, key results,
  next steps, open points and risks. Menu: Data sources; Progress (report, change log, meetings); References.

### 2026-11-06 (website style as the FOSS4G course site)
- `mkdocs.yml` and `docs/SUMMARY.md` follow the style of the *Scalable Raster Analytics* course site: Material with teal / deep
  orange, one left sidebar (no tabs) with collapsible groups (Method 1–5, Experiments, Meetings), instant navigation,
  LinkedIn / GitHub icons in the footer. Custom CSS reduced to the Mermaid card and table font size.

### 2026-11-06 (project description)
- New one-paragraph thesis description (from the proposal) in `README.md` and `docs/index.md`, replacing the method-oriented summary.

### 2026-11-06 (all documentation in docs/, served by MkDocs; CLAUDE.md)
- **One documentation folder.** Every page now lives in `docs/` (MkDocs `docs_dir`); moved with links rewritten:
  README → `docs/index.md` (home) + `docs/setup.md` (setup, run order, structure); `docs/0x_*.md` →
  `docs/research/` (thesis_design, overview, protocol, decisions, literature); `ml_dataset_prep/README.md` →
  `docs/dataset/index.md`; `models_run/README.md` → `docs/models/index.md`; experiment README / REPORT →
  `docs/experiments/<name>/index.md` (setup) and `report.md`, figures in `docs/experiments/<name>/figures/`;
  PROGRESS.md → `docs/progress.md`; `docs/05_results.md` → `docs/results.md`. Hand-written breadcrumbs and
  previous / next lines removed (the site draws them). Old files in `tmp_trash/pre_docs_migration/`.
- Root `README.md`: short project summary + links to the site; `ml_dataset_prep/`, `models_run/`, `experiments/`:
  pointer READMEs. New `CLAUDE.md`: where every kind of change is documented, experiment workflow, style rules,
  checks before finishing.
- **Site:** top tabs Overview · Methodology · Experiments · Results · Meetings · References, sidebar tree per tab,
  breadcrumbs, home page with cards (`docs/SUMMARY.md` = navigation). The mkdocs-gen-files mirror
  (`mkdocs/gen_pages.py`) is no longer needed and was removed; style and Mermaid script in `docs/assets/`.
- `experiments/make_report.py` writes report pages, figures (incl. one confusion-matrix figure per run) and the
  Experiments menu (between AUTO markers in `docs/SUMMARY.md`) into `docs/`; templates in `experiments/_template/`
  (config, setup page, report page). Workflow: builds on changes in `docs/` or `mkdocs.yml`, `--strict`.

### 2026-11-06 (documentation website with MkDocs; D11 heads and mapping)
- **MkDocs Material website** replaces the hand-built HTML (`docs/build_site.py`, `docs/site/` moved to
  `tmp_trash/old_html_site/`). `mkdocs.yml` (root) + `mkdocs/gen_pages.py` (mkdocs-gen-files): the markdown files stay
  where they are; at build time they are mirrored into the site at the same paths, so links work the same on GitHub
  and on the site; images copied; links to scripts / tables / folders point to GitHub; navigation (tabs: Home,
  Research, Results, Meetings, Code reference) written from the experiment configs (mkdocs-literate-nav).
  Anchors use GitHub's slugs (pymdownx.slugs). Mermaid rendered by `mkdocs/pages/javascripts/mermaid.js` (keeps the
  diagram colours). `.github/workflows/docs.yml` rebuilds and publishes to GitHub Pages on every push to main.
  `environment.yml`: mkdocs<2, mkdocs-material, mkdocs-gen-files, mkdocs-literate-nav. `.gitignore`: `site/`.
  `make_report.py`: `<details markdown="1">` so the collapsed table renders on both.
  Checked: build without warnings; 19 pages, 26 Mermaid diagrams, no broken internal links or anchors.
- **D11** (docs/04_decisions.md): parcel benchmark with classical heads for RQ1; for the maps (RQ2–RQ4) frozen GeoFM +
  UPerNet on the tile label pixels, RF on per-pixel S1/S2 features, and neural baselines TempCNN (pixel) and U-TAE
  (tile); pixel predictions aggregated per parcel for the same scoring. Literature table added to
  docs/research/README.md (references checked against the papers).

### 2026-11-05 (project organised: experiments, documentation hierarchy, HTML site)
- **Experiments.** New `experiments/`: one folder per experiment with `config.yaml` (all settings, same names as the
  scripts), `README.md` (question, why, what changes, how to run), `REPORT.md` (answer first; tables and figures
  generated) and `results/`. `run_experiment.py` runs the steps of a config (train_evaluate per input, compare,
  report), skips finished runs and saves config + git commit + dates in `results/run_info.json`.
  `make_report.py` writes the tables (macro-F1 per input × classifier, differences vs baseline with Holm verdict,
  per-class metrics with CI, macro-F1 per fold) and two figures into REPORT.md, and refreshes
  `experiments/README.md` and `docs/05_results.md`. Template in `experiments/_template/`.
- **Experiment mode in the scripts.** `models_run/03_train_evaluate.py`, `03b_train_psetae.py`, `04_compare_models.py`:
  new setting `EXPERIMENT` (None = as before, results in `outputs/study/`). When set (or by `run_experiment.py`), the
  config's section replaces the settings, unknown names stop the run, results go to
  `experiments/<name>/results/`; finished runs are skipped. 03: derived paths moved below the override; no
  `_nested` suffix inside an experiment. 04: compares all runs of the experiment, baseline found automatically,
  `EXTRA_RUNS` adds runs of other experiments (PCA vs L-TAE); figure title names the experiment.
- **Runs moved:** the five runs of 30 Oct (nested CV) from `outputs/study/03_models/` to
  `experiments/E01_frozen_pca_nested/results/`, compared and reported (8,775 common parcels); the PSE-TAE run to
  `experiments/E05_psetae_scratch/results/` (parked, `listed: false`).
- **E01 result:** no GeoFM differs from the baseline after Holm for Clay, Prithvi, TerraMind; AgriFM worse (RF, SVM).
  Best: Clay + SVM 0.910, baseline SVM 0.906. Fold 0 (rainfed in Doukkala + Souss): baseline 0.80, Clay and Prithvi
  higher with every classifier.
- **Planned:** E02 (PASTIS validation, ready) and E03 (L-TAE pipeline; design in its README and in the protocol §5).
- **Documentation hierarchy:** `docs/README.md` (index with map), `01_thesis_design.md`, `02_overview.md`,
  `03_protocol.md`, `04_decisions.md` (D1–D10: departures from the proposal), `05_results.md`, `weekly/` (one page
  per meeting; first: 2026-W45), `research/README.md` (literature notes). Breadcrumbs and next / previous links on
  every page; main README, `ml_dataset_prep/README.md` and `models_run/README.md` linked into the hierarchy.
- **HTML site:** `docs/build_site.py` (standard library) writes `docs/site/*.html` from the markdown: sidebar by
  hierarchy, page contents, Mermaid diagrams, working links between pages.
- Fixed: Ouassanouan et al. (2026) reference completed (title, DOI, from the proposal); leftover of the chips rename
  in `ml_dataset_prep/README.md` ("land use, chip and irrigation method" -> "crop").
- `.gitignore`: `*.pt` and the final models in experiment results.
- **Fixed tile-store path:** `ml_dataset_prep/03`/`04` write to `outputs/dataset/03_tiles_128px/`, but the readers still
  used `03_tiles/` -> updated in `models_run/01, 02a-02d, 03, 03b`, `tools/a3, a4, a5`, docstrings and READMEs
  (24 places). Without it every models_run script stopped with "views_info.json not found".
- Checked: config override and typo stop (03); `run_experiment.py` on E01 (finished runs skipped, compare + report
  rerun, same numbers); a QUICK_TEST run of the baseline in experiment mode with the PASTIS rotation on the real data
  (5 rounds, 1.4 min); site: 19 pages, 26 Mermaid diagrams, no console errors, no broken page or section links;
  all markdown links and anchors resolve.

### 2026-11-05 (US parcel data: geodatabases converted to shapefiles; IrrMap code checked)
- Data in `IrrMap/US_Parcel_Data` (outside this repo). New script there: `gdb_to_shp.py` (settings at top,
  resumable in chunks). Output next to each source in `<gdb name>_shp/`, original CRS, checked against the source
  (same feature count and total area for every layer).
  - Arizona folder = USGS *Verified irrigated agricultural lands 2002-17*: 14 state layers (AZ, CA, CO, FL, GA, ID, IL,
    MS, MT, NM, TX, UT, WA, WY), **irrigated only** (IRG_STATUS, IRG_SYS, CROP_TYPE, DATA_DATE, DATA_YEAR).
  - Washington = WSDA crop distribution 2025, 222,520 fields; crop names joined from the WSDACrop table.
    **137,185 fields have Irrigation = "None"** -> candidate rainfed/dryland class (to verify: fallow, pasture, CRP).
  - Colorado CRDSS Div 5 (2000-2023) and Utah WRLU (2017-2024) were already shapefiles.
  - Field names shortened to 10 characters (e.g. InitialSurveyDate -> InitSurvey); dates stored as text YYYY-MM-DD.
- IrrMap code check: random 80/20 split of single-date patches; ~100% of test patch locations also appear in train on
  other dates (WA 2018: 31,056 of 31,064) -> their scores are not spatially independent. Test set also used for
  per-epoch evaluation. Minor bugs (missing argparse import, undefined src_path, constant LAND_TYPE band).
  Reusable for phase 2: the label sources only, not their patches.

- Usefulness check (both classes needed):
  - **Washington WSDA 2025 - most useful.** Field crops (cereal, oilseed, vegetable, hay, seed): 53,723 rainfed
    (Irrigation = None) vs 33,172 irrigated; rainfed mainly in the dry east (Whitman, Spokane, Lincoln, Adams).
    Use eastern WA only (semi-arid, winter rain, dryland wheat next to irrigated fields = closest US match to Morocco).
  - **Utah WRLU 2017-2025 - useful, adds years.** 2023: 15,611 "Dry Crop" vs 110,907 irrigated (fallow/pasture removed).
    Yearly maps -> temporal transfer test.
  - USGS verified irrigated lands 2002-17 (Arizona folder) and Colorado CRDSS Div 5: irrigated only -> no rainfed class;
    at most extra irrigated examples.
  - Label definitions: Utah metadata defines "Dry Crop" = no irrigation method applied, crop watered by natural
    processes (rain); "None" there = non-agricultural land. WSDA has no public definition of Irrigation = "None"
    (WSDA's own "Dryland Crops" layer = crops grown without irrigation water). 34,235 of the 53,723 WA "None" crop
    fields come from NASS (CDL), not WSDA ground survey -> irrigation probably not observed. **Use DataSource = WSDA
    only: 19,390 rainfed vs 23,705 irrigated.**

### 2026-11-04 (future phase: US data for spatial and temporal transfer — decision deferred)
Discussed after reading IrrMap (Mandal et al. 2025, arXiv:2505.08273). **Decision: complete Morocco first; come back to this later.**
- **IrrMap itself is not usable as the study area.** It labels irrigation *method* (flood / sprinkler / drip, all else
  "other"); there is **no rainfed class**, so irrigated vs rainfed cannot be studied with it. Its labels come from
  state agency maps (not field survey); inputs are single-season 224 px patches; validation is a random 80/20 split
  per state, with no validation split and no spatial test; only a U-Net (ResNet-34) is benchmarked, no GeoFMs.
  -> Keep Morocco as the AOI (field-surveyed labels, data-scarce region, 12-month time series, spatial folds).
  Cite IrrMap as related work and as a model for the dataset paper (Part 1).
- **Idea for a second phase:** use the **original field boundaries and labels** behind IrrMap (state datasets), build
  chips from scratch with the same pipeline (labels -> 20 km block folds -> tile store -> chips -> embeddings ->
  same classifiers and validation), to test **spatial and temporal transferability**.
  - Why it is valuable: state data often covers many years over the same fields -> clean temporal transfer
    (train earlier years, test later years), which Morocco cannot offer (year and region overlap); a second
    continent tests whether GeoFMs transfer better than S1/S2 features (Morocco <-> US).
  - Conditions: (1) the source data must contain **non-irrigated / dryland parcels** (deal-breaker; e.g. Washington
    agricultural land-use data includes dryland wheat — to be checked state by state); (2) small scope: 1-2 states,
    3-4 years, ~10-20k parcels; (3) only after Morocco is finished.
  - Pipeline changes needed: new label reader in `ml_dataset_prep/01_prepare_labels.py`; **support other UTM zones** in
    `03_build_tiles.py` (now fixed to UTM 29N; western US spans zones 10-13); US season window via `START_MONTH`;
    optional fold by year in 02; a new transfer evaluation (train region/year A, test B). `models_run/` unchanged.
  - Risks: administrative (noisier) labels; different crop systems (Morocco <-> US transfer may be poor for all models);
    ~4-8 extra weeks.
  - First step when resuming: one-day check of which state sources IrrMap used, whether they include
    dryland / non-irrigated fields, which years, and whether field boundaries are downloadable.
  - Fallback if the check fails: keep as future work; use GMIA-NEXT ground-truth points (`tools/a1`) or Tunisia as
    the external test.

### 2026-11-04 (validation design: PASTIS scheme)
- `models_run/03_train_evaluate.py`: new setting `VALIDATION = "pastis"` (default). Per round: 3 folds train,
  the next fold (k + 1) is the validation fold that chooses the hyperparameters, fold k is the test fold; the
  model is trained on the 3 training folds. Same scheme as PASTIS (Garnot & Landrieu 2021) and
  `03b_train_psetae.py`, so classifiers and the neural-network baseline are trained, tuned and tested identically.
  `VALIDATION = "nested"` keeps the earlier design (inner spatial CV on 4 folds, refit on 4) for a sensitivity
  check; its runs get the suffix `_nested`, so run names of the default stay the ones `04_compare_models.py` expects.
- READMEs (main, ml_dataset_prep §5.4, models_run §6.3 + workflow diagram) updated with the rotation table.
- Results produced before this change used the nested design.

### 2026-10-30 (PSE-TAE moved to next phase)
- PSE-TAE removed from the READMEs (main + models_run: workflow diagram, tables, section 6b, run order, settings,
  reference); it will be presented in the next phase. Code kept unchanged: `models_run/03b_train_psetae.py` and the
  PSE-TAE entry in `04_compare_models.py` (RUNS skips it until the run exists). Previous README versions in `tmp_trash/`.

### 2026-10-30 (models_run workflow diagram)
- `models_run/README.md` section 1: new single Mermaid workflow diagram, from the Part 1 outputs to the comparison:
  six inputs with their data, bands, patch size and time handling; embedding pooling + PCA; the four classifiers
  with their grids; PSE-TAE training; nested spatial CV; metrics; comparison; optional sensitivity runs.

### 2026-10-30 (terminology: chips)
- One term for the 64 x 64-px windows cut from the tiles around each parcel: **chips** (was "crops").
  Code: `crops_p8/16` -> `chips_p8/16`, `CROP_PX` -> `CHIP_PX`, `CROP_PATCH_SIZES/PX` -> `CHIP_PATCH_SIZES/PX`,
  index column `n_px_in_crop` -> `n_px_in_chip`, views_info key `s1_orbit_for_crops_and_pixelsets` ->
  `s1_orbit_for_chips_and_pixelsets`, study/03 option `S1_ORBIT = "crops"` -> `"chips"`; the old separately
  downloaded store is now called "legacy". Agricultural uses (cropland, crop type, Seasonal Crop) unchanged.
- Existing outputs renamed in place (folders, CSV headers, JSON keys): no re-run needed. Tested study/01 and 03b.

### 2026-10-30 (deep-learning baseline)
- Classifier choice: keep the 4 classifiers of study/03 (logistic regression, RF, HGB, SVM); headline = RF for all
  inputs + logistic regression (linear probe) for the foundation models; HGB / SVM as robustness checks.
- New `models_run/03b_train_psetae.py`: PSE-TAE (Garnot et al. 2020) trained from scratch on the pixel sets
  (10 S2 bands + S1 VV/VH of the chips' orbit, inner pixels), paper-default architecture, class-weighted
  cross-entropy, early stopping on the next fold, same 5 outer spatial folds, same output format as 03.
  Tested on synthetic pixel sets (learns the signal: macro-F1 0.998; early stop after 16-22 epochs).
- `04_compare_models.py`: run `psetae_agyear_s2s1` added to RUNS; runs with their own model are compared with the
  baseline's `BASELINE_CLASSIFIER = "rf"` (new column `baseline_classifier`). Tested.
- READMEs updated (models_run section 6b with diagrams, run order, settings; main README).

### 2026-10-30 (folders renamed, main README)
- Folders renamed by the user: `dataset/` -> `ml_dataset_prep/`, `study/` -> `models_run/`, `analysis/` -> `tools/`;
  raw data moved from `data/raw/<x>` to `data/<x>`; `archive/` removed. Output folders unchanged (`outputs/dataset`,
  `outputs/study`, `outputs/analysis`).
- Fixed the remaining `data/raw` paths (ml_dataset_prep/01, tools/a1, tools/a2) and `.gitignore` (`data/`).
  Script descriptions, folder READMEs and this file updated to the new folder names (text only).
- Main README rewritten as an overview: the two parts, overall workflow diagram (Mermaid), project structure,
  setup (environment, Earth Engine, input data, model weights), run order, tools, links to the folder READMEs.

### 2026-10-30 (dataset check + parcel explorer)
- Checked the full dataset run (dataset/01-04) and models_run/01: 2,987 tiles, 8,781 parcels in both chip views, 8,775 in the
  feature tables (6 parcels fully covered by overlapping polygons have no own pixel; excluded automatically by
  models_run/04), no missing values, every parcel-month has a clear S2 view, NDVI r = 0.97-0.99 vs the legacy EE table,
  S1 orbit ASC. Purity (median) p8 0.36 -> 0.59, p16 0.09 -> 0.30 with patch alignment. Ready for models_run/02-04.
- New `tools/a5_parcel_explorer.py` -> `outputs/analysis/parcel_explorer.html`: parcels on a satellite / street
  basemap, filters (class, year, zone, fold), colour by class or fold, search; click -> monthly NDVI / NDWI / VH / VV /
  clear-observation profile against class median + IQR of the same agricultural year; pin parcels to compare.
  Standard library only; tested in a headless browser (no errors).

### 2026-10-30 (README: two agricultural years)
- `ml_dataset_prep/README.md`: new section 6.2 explaining how the two agricultural years are handled (season from the
  survey date, tiles keyed by season + grid position, season-only label burning, one Earth Engine image per year,
  same band layout, folds by location so a place in both years stays in one fold, 47 tile positions in both years),
  with a flow diagram; the season split added to the overview diagram. Section 6 renumbered (6.3-6.6).

### 2026-10-30
- New `tools/a4_build_vrt.py`: all tiles combined into GDAL virtual rasters, one per agricultural year (the years
  overlap in space): labels, true colour, false colour and Sentinel-1 ascending for each month; optional 228-band
  full stack (`FULL_STACK`, ~230 MB XML for 2023/24, off by default). Standard library only; relative paths.
  Tested: VRT pixels and band names identical to the source tiles. Built for the current store: 2,183 tiles
  (2023/24) and 804 tiles (2024/25) -> 74 VRTs in `outputs/dataset/03_tiles/agyear/vrt/`.

### 2026-10-29 (documentation)
- New `ml_dataset_prep/README.md` and `models_run/README.md`: full methodology of each part, every script (purpose, steps,
  settings, outputs), Mermaid flow diagrams in the markdown, file formats, limitations and references.
  The main README links to both. TODO: complete the Ouassanouan et al. (2026) reference (title, DOI).
- Docstrings corrected: embedding output names `<model>_agyear_tiles.npz` (02a-02d), baseline source in models_run/03,
  a3 output folder.

### 2026-10-29 (restructure)
- **Code split into two parts.** `ml_dataset_prep/` builds the ML-ready dataset (publishable separately);
  `models_run/` uses only its outputs. `pipeline/` is no longer used.
- Renamed scripts: `pipeline/01`, `02` -> `dataset/01`, `02`; `pipeline/04_build_tiles.py` -> `ml_dataset_prep/03_build_tiles.py`;
  `pipeline/04b_make_views.py` -> `ml_dataset_prep/04_make_views.py`; `pipeline/05a-05d` -> `models_run/02a-02d`;
  `pipeline/06_train_evaluate.py` -> `models_run/03_train_evaluate.py`; `pipeline/07_compare_models.py` -> `models_run/04_compare_models.py`.
  `pipeline/03_extract_s1s2_features.py` (Earth Engine features) moved to `archive/legacy_pipeline/`.
- Outputs moved: `outputs/01_labels`, `02_folds` -> `outputs/dataset/`; tile store in `outputs/dataset/03_tiles/agyear/`;
  `05_embeddings`, `06_models`, `07_comparison` -> `outputs/study/02_embeddings`, `03_models`, `04_comparison`;
  old `03_s1s2_features` and `04_chips` -> `outputs/legacy/`. All paths in the scripts updated.
- **New `models_run/01_inspect_dataset.py`:** inventory per class / season / fold, label QA (overlaps, tiny parcels),
  clear observations per month, patch purity aligned vs centred, seasonal NDVI / NDWI / VH profiles,
  example chips per class, NDVI agreement with the legacy Earth Engine features. Output: `outputs/study/01_inspection/`.
- a3 now reads `views/chips_p16` and writes to `outputs/study/01_inspection/chips_geotiff/`.
- README rewritten for the two-part structure. Backups: `archive/scripts_2026-10-29/`.

### 2026-10-29
- **New data source for all inputs: shared tile store.** `04_build_tiles.py` (non-overlapping 128 x 128-px tiles,
  label / parcel-ID / edge rasters, S1 per orbit in linear power) and `04b_make_views.py` (parcel features, pixel sets,
  patch-aligned chips `chips_p8` / `chips_p16`) replace `04_download_chips.py` and the Earth Engine features of
  script 03. Old scripts and results are kept for reference; old runs keep their names.
- **05a-05d:** new settings `CHIP_SOURCE = "tiles"` and `CHIP_PATCH_PX` (8 for Clay, 16 for Prithvi, TerraMind,
  AgriFM). Output files are now `<model>_agyear_tiles.npz` (old: `<model>_agyear.npz`).
- **06:** new settings `S1S2_SOURCE = "tiles"`, `TILE_FEATURES = "inner"`, `S1_ORBIT = "chips"`, `EMB_SOURCE = "tiles"`.
  The parcel-feature table of 04b is read directly: bookkeeping columns (fold, n_px_used, used_inner) and the
  observation counts (S2_NCLEAR, S1_N_*) are dropped, the chosen Sentinel-1 orbit is renamed to VV/VH (same orbit
  as the foundation-model chips by default), months are labelled Sep ... Aug. New run names:
  `s1s2-all_agyear_tiles-inner-<orbit>` and `<model>_agyear_tiles_concat`.
- **07:** `BASELINE_RUN` and `RUNS` set to the five tile-store runs (old settings in a comment).
- Tested 06 end to end on a synthetic table in the 04b format: 192 features (216 with both orbits), all four
  classifiers, importance by variable and month.
- Backups of the changed scripts: `archive/scripts_2026-10-29/`.

### 2026-10-27
- **New chip design (tile store)** replacing `04_download_chips.py` (moved to `archive/scripts_2026-10-27/`):
  - `04_build_tiles.py`: fixed non-overlapping 128 x 128 px tiles (1.28 km) in EPSG:32629; only tiles needed by the parcels
    (1,755 home + 302 outline + 930 context = 2,987 tiles); 12 monthly composites x 19 bands: S2 median (Cloud Score+),
    S2 clear-observation count, S1 ascending / descending separately as linear-power mean -> dB, S1 scene counts;
    label (0 ignore / 1 irrigated / 2 rainfed), parcel_idx and edge rasters; scene IDs per tile and month; QA per tile;
    GeoParquet tile index with fold (87 tiles hold parcels of two folds -> `mixed_folds`).
  - `04b_make_views.py`: parcel median features (all pixels / without edge pixels), pixel sets (PSE-TAE), and 64 x 64
    chips per patch size (8, 16) shifted so the parcel centroid is at a patch centre; same format as the old chips.
  - Why: old chips overlapped (median 8 other chips per chip, 6.3% across folds), baseline and foundation models used
    different pixels / compositing, small parcels were split over 4 patches (purity 0.37 / 0.10 for 8 / 16 px patches;
    aligned chips: 0.62 / 0.36 in the test sample), S1 was averaged in dB with orbits mixed, no observation counts.
  - Label QA from the parcel geometry: 79 overlapping parcel pairs (2 with different labels, 25 covering > 50% of the
    smaller parcel) -> `parcel_overlaps.csv`; 3,684 shared pixels set to ignore; 65 parcels have no pixel after the
    10 m inner buffer.
  - Design follows PASTIS, Sen4AgriNet, S2-Agri (PSE-TAE), Fields of The World, ClarkCGA / Prithvi crop chips.
- Next: run 04 with `N_TEST_TILES = 20`, inspect tiles in QGIS, full run, then 04b; point the 05 scripts to
  `outputs/04_tiles/agyear/views/chips_p8` (Clay) or `chips_p16` (Prithvi, TerraMind; AgriFM to check).

### 2026-10-16
- `05d_embed_agrifm.py`: downloads the weights automatically from https://glass.hku.hk/casual/AgriFM/AgriFM.pth and clones the AgriFM code if missing.
- `05d_embed_agrifm.py`: checks for mmengine, the AgriFM code (`external/AgriFM`) and the weights before starting, with a clear message for each.
- `06_train_evaluate.py`: `INPUT` reset to `"s1s2"` (it was set to `"clay"` before the Clay embeddings existed).
- S1/S2 features extracted: `outputs/03_s1s2_features/s1s2_features_agyear_30d.csv` (8,781 parcels, 192 features, no empty values).
- Note (macOS): if a script stops with `OMP: Error #15` (two OpenMP copies), install PyTorch from conda-forge instead of pip, or set `KMP_DUPLICATE_LIB_OK=TRUE` as a workaround.

### 2026-10-15
- **Added** `tools/a3_export_chips_geotiff.py`: writes chips of selected parcels as GeoTIFFs (14 bands per month, 12-month NDVI, parcel mask and outline) for QGIS.
- **Restructured the project** into `pipeline/`, `analysis/`, `data/raw/`, `checkpoints/`, `external/`, `secrets/`, `outputs/<step>/`, `docs/`, `archive/`. Old scripts, notebooks and outputs moved to `archive/`.
- **Converted all notebooks to scripts**: `1_training_data_inspect` -> `01_prepare_labels.py`; `3_split_train_test` -> `02_make_spatial_folds.py`; `1b_gmia_next_inspect` -> `tools/a1_gmia_next_points.py`; `map_esa_lgrip_morocco` -> `tools/a2_map_reference_products.py`.
- **New** `04_download_chips.py` (shared chip store) and `05a-05d` embedding scripts (Clay, Prithvi, TerraMind, AgriFM) with a common output format `outputs/05_embeddings/<model>_<window>.npz`.
- **New** `06_train_evaluate.py`: one script for every input (`INPUT` setting), nested spatial CV, 4 classifiers, block-bootstrap CI, paired classifier differences, spatial vs random CV, grouped importance, final models.
- **New** `07_compare_models.py`: all inputs on the same parcels, differences vs the S1/S2 baseline with bootstrap p-values (Holm-adjusted).
- **New** `environment.yml` (conda env `condaml`), README, .gitignore. Clay installed with `--no-deps` (einops conflict with TerraTorch).
- S1/S2 extraction: per-parcel agricultural year, Cloud Score+, 10 m inner buffer, `ag_season` column in the output.
- Training: gap filling by interpolation; SVM added as 4th classifier; spatial-vs-random comparison at fixed hyperparameters.
- Methodology document drafted (Claude Docs: "Thesis Methodology: Irrigated vs Rainfed Mapping with GeoFMs") and reading list of verified references.

### Before 2026-10-15 (summary)
- Field survey inspected; irrigated / rainfed labels defined (pivot irrigation included; cropland only).
- 20 km spatial blocks chosen (random split: 79% of test parcels within 250 m of a training parcel; spatial: ~2%).
- Feature extraction moved from open-source STAC to Google Earth Engine (speed).
- AlphaEarth tested as a first embedding input (not part of the thesis).
