# Comparison of the experiments

!!! success "Status: Morocco done, all runs of E01–E04 (22 November 2026); Utah later"
    **Morocco answer to RQ1:** frozen foundation models give the best scores (TerraMind 0.927 macro-F1). The four
    image encoders score 0.017–0.027 above the same pipeline trained from scratch (U-TAE) and 0.023–0.034 above a
    random forest on the pixel time series. This page holds all runs of E01–E04 side by side. Each experiment page reports only
    its own runs; E05 (Prithvi frozen / LoRA / fine-tuned / from scratch) is compared within itself on its
    [own page](E05_prithvi_strategies.md).

## What is compared

All runs of a region are scored on the **same out-of-fold pixels**: Morocco 2023/24 and 2024/25 pooled, 473,675
labelled pixels of 8,775 surveyed parcels, two classes (irrigated, rainfed).

| Run | Experiment | Model |
| --- | --- | --- |
| E01 random forest | [E01](E01_s2_pixel_baseline.md) | pixel time series, random forest (**reference**) |
| E01 gradient boosting | [E01](E01_s2_pixel_baseline.md) | pixel time series, histogram gradient boosting |
| E02 TempCNN | [E02](E02_temporal_nn.md) | pixel time series, temporal CNN |
| E03 U-TAE | [E03](E03_utae.md) | whole tiles, trained from scratch (**reference** for E04) |
| E04 Prithvi, Clay, TerraMind, AgriFM, Presto, TESSERA | [E04](E04_frozen_geofm.md) | whole tiles, frozen foundation model + L-TAE + UPerNet |

## Tables and figures

| Content | How |
| --- | --- |
| **Scores** | macro-F1 (irrigated, rainfed; headline), rainfed F1, precision and recall, from all out-of-fold pixels together |
| **Difference to the E01 random forest** | does a model beat the pixel baseline? Δ = run − random forest on the same pixels |
| **Difference to E03 U-TAE** | does pretraining add anything beyond the spatial context of the tile? |
| **Figures** | scores of all runs; rainfed recall and F1 per season and zone; confusion matrices of the random forest, U-TAE and the best foundation model |

Table: `experiments/compare_experiments.py` (`experiments/comparison/<region>/comparison.csv`); figures:
`experiments/report_figures.py` (`docs/experiments/figures/`).

## Results

### Morocco: all runs

| Run | Macro-F1 | Rainfed F1 | Rainfed recall | Rainfed precision | Δ macro-F1 vs E01 random forest | Δ macro-F1 vs E03 U-TAE |
| --- | --- | --- | --- | --- | --- | --- |
| E04 TerraMind | **0.927** | **0.872** | 0.894 | 0.850 | +0.034 | +0.027 |
| E04 Clay | 0.923 | 0.864 | 0.894 | 0.836 | +0.029 | +0.023 |
| E04 AgriFM | 0.921 | 0.861 | 0.882 | 0.840 | +0.028 | +0.021 |
| E04 Prithvi | 0.917 | 0.853 | 0.867 | 0.838 | +0.023 | +0.017 |
| E02 TempCNN | 0.912 | 0.845 | 0.877 | 0.815 | +0.018 | +0.012 |
| E04 TESSERA | 0.912 | 0.844 | 0.838 | 0.849 | +0.018 | +0.012 |
| E04 Presto | 0.903 | 0.828 | 0.852 | 0.806 | +0.009 | +0.003 |
| E03 U-TAE | 0.900 | 0.823 | 0.839 | 0.808 | +0.006 | reference |
| E01 random forest | 0.894 | 0.810 | 0.774 | 0.850 | reference | −0.006 |
| E01 gradient boosting | 0.893 | 0.809 | 0.773 | 0.850 | −0.000 | −0.007 |

Out-of-fold scores of all 473,675 pixels. The rainfed F1 differences follow the same order (vs the random forest
+0.018 to +0.061 for the foundation models). Table: `experiments/comparison/morocco/comparison.csv`.

![Scores of E01–E04](figures/scores_e03_e04.png)

![Rainfed recall and F1 per season and zone](figures/groups_e03_e04.png)

![Confusion matrices](figures/confusion_e03_e04.png)

### Answers to the RQ1 questions (Morocco)

| Question | Answer | Evidence |
| --- | --- | --- |
| Q1 · Do frozen GeoFMs beat a classifier on the raw Sentinel-2 time series? | **Yes, by a small margin:** all six score above the random forest (+0.009 to +0.034 macro-F1, +0.018 to +0.061 rainfed F1) | [E04](E04_frozen_geofm.md#comparison-with-the-references) |
| Q2 · Do they beat a network trained from scratch on the same tiles? | **Yes, for the four image encoders** (TerraMind, Clay, AgriFM, Prithvi: +0.017 to +0.027); Presto and TESSERA are close to U-TAE (+0.003, +0.012) | [E04](E04_frozen_geofm.md#comparison-with-the-references) |
| Q3 · Does a temporal neural network beat the random forest? | **Slightly** (TempCNN +0.018 macro-F1) | [E02](E02_temporal_nn.md#results) |
| Q4 · Image models or pixel time-series models? | **Image models** score higher (0.917–0.927 vs 0.903–0.912) and are 3–14 times faster here; the four image encoders lie within 0.010 of each other | [E04](E04_frozen_geofm.md#interpretation) |
| Q5 · Second region | Utah, after Morocco | – |

### What the results show

- **All models are within 0.034 macro-F1 of each other** (0.893–0.927). The separation of irrigated and rainfed
  pixels is largely possible from the Sentinel-2 time series of a single pixel; the shortwave-infrared bands and the
  winter and summer months carry most of it ([E01](E01_s2_pixel_baseline.md#which-months-and-bands-matter)).
- **The differences are in the hard cases:** rainfed fields in the wetter year 2024/25 and in Souss, where few
  rainfed parcels exist. Rainfed recall in Souss rises from 0.32 (random forest) to 0.64–0.68 (TempCNN, U-TAE) and
  0.81–0.84 (TerraMind, Clay); in 2024/25 from 0.66 to 0.85.
- **Pretrained features help beyond spatial context:** with tiles, labels and head identical, the pretrained image
  encoders beat U-TAE trained from scratch. [E05](E05_prithvi_strategies.md) confirms this for Prithvi (pretrained vs
  from scratch: +0.08 to +0.11 at every share of the labels) and shows that fine-tuning the encoder adds nothing over
  keeping it frozen.
- **The lead over the random forest rests on few areas:** the rainfed pixels lie in few 20 km blocks, mostly in
  Doukkala, and the gains of the tile models come from a few of them (fold 0: 0.76 → 0.86–0.88), while in fold 1
  the random forest is best. Utah, with rainfed land spread more widely, will test whether the ranking holds.
