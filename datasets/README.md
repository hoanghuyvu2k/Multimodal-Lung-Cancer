# Dataset description

This folder holds every data file used by the paper and the thesis. All files are tables of derived features or clinical variables.
No CT images, segmentations or pathology slides are included.

* **Source.** MSK MIND lung cohort, released with Vanguri et al., *Multimodal integration of radiology, pathology and genomics for
  prediction of response to PD-(L)1 blockade in patients with non-small cell lung cancer*, Nature Cancer 3, 1151-1164 (2022),
  on Synapse (project [`syn26642505`](https://www.synapse.org/#!Synapse:syn26642505), folder `syn34638177`).
* **Added in this work.** Two cached clinical embeddings: `nlp_clinical_embed.parquet` and `bioclin_embed_v2.parquet`.
* **Patient key.** Every feature table is indexed by `main_index`, the de-identified patient identifier of the release.

Contents: [1. Cohort](#1-cohort) · [2. File overview](#2-file-overview) · [3. Files in detail](#3-files-in-detail) ·
[4. How the code uses the files](#4-how-the-code-uses-the-files) · [5. Known quirks](#5-known-quirks) · [6. Terms of use](#6-terms-of-use)

---

## 1. Cohort

| | Value |
|---|---|
| Patients (discovery cohort) | 247 advanced NSCLC patients treated with PD-(L)1 blockade at Memorial Sloan Kettering |
| Response (`label = 0`) | 62 (best overall response CR or PR) |
| No response (`label = 1`) | 185 (all other best-response codes) |
| PFS events | 209 of 247 (`pfs_censor = 1`) |
| Median PFS | 2.7 months |
| Histology | adenocarcinoma 184, squamous 36, NOS 18, other 9 |

All analyses use the discovery cohort only.

`final_cohort_listing.csv` also lists the two validation cohorts of the original study:

* `rad_valid`: 50 patients, radiomics only;
* `path_valid`: 71 patients, pathology only.

Their feature files (`*_validation.parquet`) are included for completeness. They are not used here.

### Availability of each source (discovery cohort)

| Source | Patients | Features per patient |
|---|---|---|
| CT radiomics, primary/parenchymal lesion (PC) | 163 | 1,688 |
| CT radiomics, pleural lesion (PL) | 21 | 1,688 |
| CT radiomics, lymph node (LN) | 67 | 1,688 |
| CT radiomics, at least one site | 187 | |
| Pathology IHC-A (PD-L1 slide, autocorrelation) | 105 | 18 |
| Pathology IHC-G (PD-L1 slide, GLCM) | 105 | 150 |
| Genomics (MSK-IMPACT) | 247 | 11 |
| PD-L1 tumor proportion score | 201 | 1 |
| Clinical variables | 247 | 13 |
| Clinical embedding | 247 | 384 |

Many patients lack one or more sources. The models handle this with a modality mask: a missing source gets no attention weight and
does not enter the fused score.

---

## 2. File overview

| File | Rows x columns | Index | Used by the models |
|---|---|---|---|
| `final_cohort_listing.csv` | 368 x 2 | column `main_index` | yes (cohort filter and patient order) |
| `18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540-WITH-TB-and-SCANNER.csv` | 366 x 53 | column `dmp_pt_id` | yes (labels, PFS, clinical variables) |
| `lung_radiomics_spacing1.0_mirpon_window1350.250_allimagetypes_bw20.parquet` | 3,996 x 1,690 | `main_index` | yes |
| `lung_radiomics_spacing1.0_mirpon_window1350.250_allimagetypes_bw20_validation.parquet` | 1,176 x 1,690 | `main_index` | no (`rad_valid`) |
| `new_lung_glcm_autocorrelation_v2_20x_stain1_pdl1.parquet` | 105 x 18 | `main_index` | yes (IHC-A) |
| `lung_pathology_pdl1_glcm_v3.parquet` | 105 x 150 | `main_index` | yes (IHC-G) |
| `lung_pathology_pdl1_glcm_v3_validation.parquet` | 52 x 150 | `main_index` | no (`path_valid`) |
| `genomic_data_v3.parquet` | 247 x 11 | `main_index` | yes |
| `pdl1_score.parquet` | 201 x 1 | `main_index` | yes |
| `nlp_clinical_embed.parquet` | 247 x 384 | `main_index` | yes (NLP models) |
| `bioclin_embed_v2.parquet` | 247 x 768 | `main_index` | variant analysis only |

---

## 3. Files in detail

### 3.1 `final_cohort_listing.csv`

There are two columns:

* `main_index`: the patient identifier.
* `cohort`: one of `discovery` (247), `path_valid` (71) or `rad_valid` (50).

The row order of the discovery patients fixes the patient order used by the cross-validation folds. Reordering this file changes the
fold assignment and therefore the results.

### 3.2 Clinical file (`18193MSKMINDProjectM-OmnibusInventory_...csv`)

This file has one row per patient for all three cohorts (366 rows).

**Joining the file to the cohort.** The join key depends on the cohort:

| Cohort | Clinical column | Matches |
|---|---|---|
| `discovery` | `dmp_pt_id` | `main_index` |
| `rad_valid` | `radiology_accession_number` / `did_acc` | the radiomics index |
| `path_valid` | `pdl1_image_id` / `slide_id` | the pathology index |

**Columns used in this work:**

| Column | Meaning | Values in the discovery cohort |
|---|---|---|
| `bor` | best overall response code | `1` = CR, `2` = PR; the label maps 1-2 to response and every other code to no response |
| `label` | binary outcome (recomputed by the loader from `bor`) | 0 = response (62), 1 = no response (185) |
| `pfs` | progression-free survival, months | 0.1 to 49.1, median 2.7 |
| `pfs_censor` | event indicator | `1` = progression or death observed (209), `0` = censored (38) |
| `age` | age, years | 38 to 93, median 68 |
| `pack_years` | smoking history, pack-years (stored as text) | see [Known quirks](#5-known-quirks) |
| `ecog` | ECOG performance status | 0 to 3 |
| `albumin` | serum albumin | 2.4 to 4.7 |
| `dnlr` | derived neutrophil-to-lymphocyte ratio | 0.5 to 33.1, median 2.5 |
| `brain_mets` | brain metastases | 0/1 (68 with) |
| `liver_mets` | liver metastases | 0/1 (64 with) |
| `tumor_burden` | baseline tumor burden | 0 to 287, median 51 |
| `therapy_line` | line of the immunotherapy | 1 to 7, median 2 |
| `recieves_combo_therapy` | combination therapy rather than monotherapy | 0/1 (12 with) |
| `site_lung` | lung site | True/False (109 True, 1 missing) |
| `recieves_pdl1_therapy` | anti-PD-L1 rather than anti-PD-1 agent | 0/1 (50 with) |
| `hist_adeno` | adenocarcinoma histology | True/False (184 True) |

The last 13 rows of this table (from `age` to `hist_adeno`) are the **13 clinical variables** used as the clinical source. The
misspelling `recieves_*` is part of the original column names.

**Other columns, not used by the models:**

* descriptive variables: `sex` (1 = male, 113), `smoking_status`, `histo`, `os_int`;
* PD-L1 scores from other readers: `clinical_pdl1_score`, `js_pdl1_score`;
* CT acquisition settings: `Exposure`, `TableSpeed`, `XRayTubeCurrent_*` and the `scanner_*` flags;
* image, slide and record identifiers and storage paths of the original institution.

`paper_1seed/make_table1.py` uses the descriptive variables for Table 1. Do not try to use the identifier columns to link patients to
other records.

### 3.3 CT radiomics (`lung_radiomics_..._bw20.parquet`)

The original authors extracted these features with PyRadiomics from the radiologist's lesion segmentations on the baseline CT. The
file name gives the settings: 1.0 mm isotropic voxel spacing, CT window 1350/250 HU and bin width 20.

**Rows.** There is one row per (patient, lesion, feature set).

The `lesion_index` column gives the anatomical site:

| `lesion_index` | Site | Patients with this site (discovery) |
|---|---|---|
| 1, 2 | primary / parenchymal lung lesion (PC) | 163 |
| 3, 4 | pleural lesion (PL) | 21 |
| 5, 6 | lymph node (LN) | 67 |

The `job_tag` column gives the feature set:

| `job_tag` | Rows | Use |
|---|---|---|
| `filtered-radiomics` | 333 (one per lesion; 187 patients) | the features given to the models |
| `pertubation-radiomics` | 3,330 (10 perturbed segmentations per lesion) | only for the robustness filter (the spelling is original) |
| `unfiltered-radiomics` | 333 | not used |

**Columns.** There are 1,688 feature columns plus `job_tag` and `lesion_index`. Feature names follow
`<image type>_<feature class>_<feature>`, for example `original_shape_MeshVolume` or `wavelet-LLH_glcm_Contrast`.

* `original` image: 107 features.
  * 14 `shape`;
  * 18 `firstorder`;
  * 24 `glcm`;
  * 16 `glrlm`;
  * 16 `glszm`;
  * 14 `gldm`;
  * 5 `ngtdm`.
* 17 filtered images, 93 intensity and texture features each (no shape features):
  * `exponential`, `gradient`, `logarithm`, `square`, `squareroot`;
  * `lbp-2D`, `lbp-3D-m1`, `lbp-3D-m2`, `lbp-3D-k`;
  * the 8 wavelet decompositions `wavelet-LLL` ... `wavelet-HHH`.
* Total: 107 + 17 x 93 = 1,688.

When a patient has two lesions at the same site, the code keeps the one with the lowest `lesion_index`. Feature selection happens
inside each training fold, on the training patients only:

1. a robustness filter keeps features whose variation across the 10 perturbations is below 0.15 of the variation between lesions;
2. an outlier filter is applied;
3. an L1 selection (strength 0.1) is applied.

### 3.4 Pathology IHC-A (`new_lung_glcm_autocorrelation_v2_20x_stain1_pdl1.parquet`)

These are features of the digitized PD-L1 immunohistochemistry slide (20x, stain channel 1).

There are 18 columns, made of 9 summary values computed over two pixel maps:

* the maps:
  * the stain intensity (`pixel_original_glcm_None_...`);
  * its GLCM autocorrelation map (`pixel_original_glcm_Autocorrelation_...`).
* the 9 summary values for each map:
  * `nobs` (number of pixels);
  * `min`, `max`, `mean`, `variance`, `skewness`, `kurtosis`;
  * `lognorm_fit_p0` and `lognorm_fit_p2` (parameters of a log-normal fit).

All 105 patients with these features have a PD-L1 score of at least 1%. Having pathology features therefore also means being PD-L1
positive.

### 3.5 Pathology IHC-G (`lung_pathology_pdl1_glcm_v3.parquet`)

This file covers the same 105 patients and the same slides, with a wider texture description. It has 150 columns, made of 6
statistics computed over 25 maps:

* the 25 maps:
  * the stain intensity (`original_pixels_channel_1_*`);
  * 24 GLCM texture maps (`original_glcm_<feature>_channel_1_*`): Autocorrelation, ClusterProminence, ClusterShade, ClusterTendency,
    Contrast, Correlation, DifferenceAverage, DifferenceEntropy, DifferenceVariance, Id, Idm, Idmn, Idn, Imc1, Imc2, InverseVariance,
    JointAverage, JointEnergy, JointEntropy, MCC, MaximumProbability, SumAverage, SumEntropy and SumSquares.
* the 6 statistics for each map: `mean`, `variance`, `skewness`, `kurtosis`, `lognorm_fit_p0` and `lognorm_fit_p2`.

### 3.6 Genomics (`genomic_data_v3.parquet`)

These are MSK-IMPACT targeted sequencing results for all 247 patients.

| Column | Meaning | Patients with value 1 (or range) |
|---|---|---|
| `TMB` | tumor mutational burden, mutations per megabase | 0 to 90, median 7 |
| `EGFR driver_binarized` | EGFR driver mutation | 22 |
| `ERBB2 driver_binarized` | ERBB2 driver mutation | 19 |
| `BRAF driver_binarized` | BRAF driver mutation | 7 |
| `MET driver_binarized` | MET driver mutation | 12 |
| `STK11 driver_binarized` | STK11 driver mutation | 44 |
| `ARID1A driver_binarized` | ARID1A driver mutation | 16 |
| `EGFR: AMP_binarized` | EGFR amplification | 10 |
| `ERBB2: AMP_binarized` | ERBB2 amplification | 6 |
| `RET: AMP_binarized` | RET amplification | 1 |
| `MET: AMP_binarized` | MET amplification | 5 |

### 3.7 PD-L1 score (`pdl1_score.parquet`)

The file has one column, `Sauter PD-L1 Score`. It is the pathologist's tumor proportion score in percent, stored as text and given
for 201 patients.

* Values: 0, 1, 5, 10, 20, 30, 50, 60, 70, 75, 80, 90 and 95.
* Distribution: below 1% for 91 patients, 1-49% for 40 and 50% or more for 70.
* The loader converts the column to a number, and the model receives `-score / 100`.

### 3.8 Clinical embeddings (computed in this work)

**`nlp_clinical_embed.parquet`** (247 x 384, columns `nlp_0` ... `nlp_383`). `clinical_nlp_embedding.df_to_text_prompts` writes the
13 clinical variables of each patient as one English sentence:

> The patient is a {age}-year-old. Smoking history in pack-years is {pack_years}. ECOG performance status is {ecog}. Blood albumin
> concentration is {albumin}. Derived neutrophil-to-lymphocyte ratio (dNLR) is {dnlr}. Initial tumor burden stands at {tumor_burden}.
> The patient is diagnosed with {adenocarcinoma / non-adenocarcinoma} at the {lung / extra-pulmonary} site. Metastatic status:
> {with / without} brain metastasis and {with / without} liver metastasis. Currently undergoing therapy line {therapy_line}, utilizing
> {combination therapy / monotherapy}. The patient {received / did not receive} prior PD-L1 immunotherapy.

`sentence-transformers/all-MiniLM-L6-v2` then encodes the sentence. Each row is a unit-length vector. The vectors are cached because
the reference training environment (Python 3.8, torch 1.8) cannot run `sentence-transformers`. They must be passed to the model
without scaling (`no_scale`), because a RobustScaler would destroy the unit length.

**`bioclin_embed_v2.parquet`** (247 x 768). This is the same idea with a shorter, risk-factor oriented sentence
(`df_to_text_prompts_v2`) encoded by Bio_ClinicalBERT. It is used only in the encoder variant analysis (thesis Table S3) and is
produced by `experiments/reference_env/make_bioclin_cache.py`.

---

## 4. How the code uses the files

`experiments/common/data_setup.py` (`load_all()`) reads the files once and builds the inputs of every experiment:

| Modality key | Built from | Thesis name |
|---|---|---|
| `rad_lesion_pc`, `rad_lesion_pl`, `rad_lesion_ln` | radiomics, `filtered-radiomics` rows of each site | Rad (PC, PL, LN) |
| `path_ihc_pdl1` | IHC-A file | IHC-A |
| `path_ihc_glcm` | IHC-G file | IHC-G |
| `gen_driver_mut_amp` | genomics file (all 11 columns) | Gen |
| `cnl_pdl1_score` | PD-L1 file, as `-score / 100` | PD-L1 |
| `cnl_dem_labs` | the 13 clinical variables | Clin |
| NLP clinical source | `nlp_clinical_embed.parquet` | clinical embedding |

The loader also returns:

* `modality_MASK`: a patients x modalities boolean table that marks which source each patient has;
* `df_outcomes`: the `label` column.

PFS comes directly from the clinical file. A minimal example:

```python
from experiments.common.data_setup import load_all
ctx = load_all()                     # cached in .cache/ (or $ATTN_CACHE_DIR) after the first call
ctx.modality_dict["gen_driver_mut_amp"].shape   # (247, 11)
ctx.modality_MASK.sum()              # patients per source
ctx.df_outcomes["label"].value_counts()          # 1: 185, 0: 62
```

---

## 5. Known quirks

These behaviours come from the data release or from the original loading code. They are kept unchanged so that the results stay
comparable with the original study.

* **`pack_years` is stored as text.** The loader (`lung_helpers.get_clinical_table_v2`) sets every value that is not a whole number to
  0. This affects 57 discovery patients: values with a decimal point such as `12.5`, plus `Cigars` and `unk`.
* **`label` is recomputed** from `bor` by the loader. The stored `label` column agrees with it.
* **`site_lung` and `hist_adeno` are booleans**, and one patient has `site_lung` missing. Missing clinical values are treated as 0
  when the sentence for the embedding is written.
* **The radiomics `job_tag` value `pertubation-radiomics`** is spelled this way in the release.
* **File name case.** Some copies of the release use upper-case file names (`LUNG_RADIOMICS_...`). The loader accepts both.

---

## 6. Terms of use

The feature tables are redistributed from the Synapse release of Vanguri et al. (2022) only so that the results can be reproduced.
Please cite that publication and follow the Synapse terms of use when you use them. Do not attempt to re-identify patients.
