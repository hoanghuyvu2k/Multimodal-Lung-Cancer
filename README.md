# NLP-Augmented Multimodal Competitive Attention Fusion for Immunotherapy Response Prediction in NSCLC

Code and data to reproduce the results, tables and figures of the paper
*NLP-Augmented Multimodal Competitive Attention Fusion for Immunotherapy Response Prediction in Non-Small Cell Lung Cancer*
(Huy-Hoang Vu, Duc-Hau Le; Hanoi University of Science and Technology) and of the accompanying master's thesis.

The proposed model, **NOAM**, extends the Dynamic Attention Multimodal model (DyAM) of Vanguri et al. (*Nature Cancer*, 2022) with
(i) one-versus-others (OvO) competitive attention in place of cooperative attention and
(ii) a clinical embedding: the clinical variables of each patient are written as an English sentence and encoded with a pretrained
sentence transformer (`all-MiniLM-L6-v2`, 384 dimensions). The four models compared are DyAM, DyAM-OvO, DyAM-NLP and NOAM.

## Getting started

Everything needed is in the repository, including the data (about 70 MB). There are three Python environments:

| Environment | Used for | Install |
|---|---|---|
| **Reference** (Linux or WSL2, Python 3.8.15) | every training run and the notebook (Jupyter kernel "Python 3.8 (reference)") | `bash experiments/reference_env/setup_ref_env.sh` |
| **Survival AUC** (Linux or WSL2, Python 3.12) | the time-dependent AUC (scikit-survival), called by the notebook | built by the same script (`setup_sksurv_env.sh`) |
| **Analysis** (any OS, Python >= 3.9, optional) | the table and figure scripts alone, without training | `pip install -r requirements.txt` |

The reference environment was tested in WSL2 Ubuntu 22.04; with the survival environment it needs about 1.6 GB of disk space.

### 1. Clone

```bash
git clone https://github.com/hoanghuyvu2k/Multimodal-Lung-Cancer.git
cd Multimodal-Lung-Cancer
```

### 2. Notebook: `reproduce_thesis.ipynb`

The notebook reruns the pipeline of the paper in three parts:

1. **Experiments**: every training run and statistical test, in the order of the paper (main text, then the supplement).
   Each step names the tables and figures it feeds, for example "Supplementary Table S15".
2. **Tables**: runs the table scripts and prints Tables 1-7 and Supplementary Tables S1-S17.
3. **Figures**: runs the figure scripts and shows Figures 1-6 and Supplementary Figures S1-S7.

Install the environments (step 3 below), open the notebook in Jupyter or VS Code, select the kernel
**Python 3.8 (reference)** and run all cells. Part 1 takes about 4 hours on 12 CPU cores with `PARALLEL = 3`. To run it without opening Jupyter (with
any Python that has Jupyter installed):

```bash
jupyter nbconvert --to notebook --execute reproduce_thesis.ipynb --output reproduce_thesis_run.ipynb \
    --ExecutePreprocessor.kernel_name=noam-ref-py38 --ExecutePreprocessor.timeout=-1
```

`PARALLEL` in the first code cell (default 1, or the environment variable `PARALLEL`) is the number of training processes run
at the same time; each uses 4 CPU threads and about 1 GB of memory. `RUN_EXPERIMENTS` in the first code cell: `True` runs every experiment; `False` skips the training, prints the results of
each step from the outputs in `experiments/results/` and builds the tables and figures from them (a few minutes). Part 1 overwrites those outputs; `git diff experiments/results` shows
what changed and `git checkout experiments/results` restores them.

### 3. Reference environment (needed only for training)

On Linux, from the repository folder:

```bash
bash experiments/reference_env/setup_ref_env.sh      # Python 3.8.15 + the exact package versions (./.env/py38), the Jupyter
                                                     # kernel and the scikit-survival environment (./.env/sksurv)
bash experiments/reference_env/run_ref.sh experiments/reference_env/verify_ref_env.py
```

The check trains one model (about 30 seconds) and must print
`SMOKE DyAM (current code) Rad+IHC-A+Gen+PDL1 = 0.798256 ... MATCH`.

**Windows.**
1. Install WSL2 once: `wsl --install -d Ubuntu-22.04`.
2. Run the same commands from the repository folder in PowerShell or cmd, with `wsl -d Ubuntu-22.04 --` in front. WSL starts in
   the current folder:

   ```bat
   wsl -d Ubuntu-22.04 -- bash experiments/reference_env/setup_ref_env.sh
   wsl -d Ubuntu-22.04 -- bash experiments/reference_env/run_ref.sh experiments/reference_env/verify_ref_env.py
   ```

3. In Git Bash, add `MSYS_NO_PATHCONV=1` in front of the command.
4. Run from WSL, `setup_ref_env.sh` also registers the kernel for Jupyter and VS Code on Windows; the kernel starts the
   reference Python inside WSL.

**Why a fixed environment.** All results were produced with Python 3.8.15, torch 1.8.1+cpu, scikit-learn 0.24.2, numpy 1.20.3,
scipy 1.6.3, pandas 1.2.5 and lifelines 0.26.0 on Linux. The exact versions are listed in
`experiments/reference_env/requirements_ref.txt`. Another platform or other library versions give slightly different AUCs, for
example 0.788 instead of 0.798 on Windows, so compare numbers only within one environment. Set `PY38_HOME` to use an environment
installed in another folder.

## Training a model: `train.py`

`train.py` trains one of the four models on one data configuration with 10-fold cross-validation on the 247 patients. It prints
the AUC with its 95% DeLong interval and saves the out-of-fold score of every patient. Always run it through `run_ref.sh`; on
Windows, put `wsl -d Ubuntu-22.04 --` in front.

```bash
R="bash experiments/reference_env/run_ref.sh"
$R train.py --list                                  # the 21 configurations and the modality names
$R train.py --config 17 --model dyam                # best configuration of the original publication: AUC 0.798256
$R train.py --config 21 --model noam                # NOAM, all sources: AUC 0.824324
$R train.py --config 21 --model noam --five         # also the five further partitions: mean 0.7848, SD 0.0218
$R train.py --modalities rad_lesion_pc path_ihc_glcm cnl_pdl1_score cnl_dem_labs --model dyam_nlp --out my_scores.csv
```

| `--model` | Model in the thesis | Attention | Clinical data |
|---|---|---|---|
| `dyam` | DyAM | cooperative | 13 numeric clinical variables |
| `ovo` | DyAM-OvO | one-versus-others (competitive) | 13 numeric clinical variables |
| `dyam_nlp` | DyAM-NLP | cooperative | clinical embedding |
| `noam` (default) | NOAM (proposed) | one-versus-others | clinical embedding |

**Options:**
* `--config N`: configuration 1-21, numbered as in the thesis tables.
* `--modalities ...`: your own combination of modality names instead of `--config` (see `--list`). For the NLP models, the
  numeric clinical variables (`cnl_dem_labs`) are replaced by the clinical embedding, which is added if they are absent.
* `--five`: also run the five further partitions. The labels are permuted with seeds 42, 7, 123, 2024 and 31337; the run reports
  the mean and SD.
* `--out`: where to write the out-of-fold scores. The default is `experiments/results/train_<config>_<model>.csv`.

**Run time and output.** One run takes from a few seconds (one source) to about 1.5 minutes (all sources) on a CPU; `--five`
takes six times as long.
* Output file: a CSV with the columns `main_index`, `label` (0 = response, 1 = no response), `score` (higher = more likely no
  response) and `fold`.
* Stored result: with `--config`, the script also prints the stored result of the thesis run, so you can check that it was
  reproduced.

**Settings.** These are the settings of the thesis and the original DyAM notebook, defined in `experiments/common/benchmarks.py`:
* training: 125 epochs, learning rate 0.01, alpha 0.001, beta 0;
* cross-validation: `KFold(10, shuffle=True, random_state=0)` on the patients in their file order, seed 42;
* radiomics: features selected inside each fold.

## Using the stored training outputs

The outputs of every training run of the thesis are stored in `experiments/results/`, so nothing has to be retrained to analyse
them. Cross-validation trains one model per fold and the runs do not save model weights. What is stored is the out-of-fold
prediction of every patient (each patient scored by the model that did not see that patient), plus JSON summaries.

| Output | Content |
|---|---|
| `ref_all21_part*.json` | AUC of the 21 configurations x 4 models: `single_run` (thesis partition), `mean`, `sd`, `per_seed` (five partitions) |
| `ref/single21/scores/<NN>__<model>.csv` | out-of-fold scores, thesis partition, configuration `NN` (01-21), models `dyam`, `ovo`, and `dyam_nlp`, `ovo_nlp` for configurations 20-21 (for the others they equal `dyam`, `ovo`) |
| `ref/multi21/scores/<NN>__<model>.csv` | the same for the five further partitions (columns `seed_42` ... `seed_31337`) |
| `ref/single/scores/*.csv` | clinical-encoding variants (`IHC-A__labs.csv`, `IHC-A__nlp_raw.csv`, ...) and BM1 models |
| `ref/single/*.json`, `ref/single21/*.json` | bootstrap intervals, fold statistics, survival metrics and time-dependent AUC |

Example: the AUC and the Kaplan-Meier split of NOAM (configuration 21) from the stored scores, in the analysis environment:

```python
import pandas as pd
from sklearn.metrics import roc_auc_score

s = pd.read_csv("experiments/results/ref/single21/scores/21__ovo_nlp.csv", index_col=0)    # NOAM = ovo_nlp
print(len(s), "patients, AUC", round(roc_auc_score(s["label"], s["score"]), 6))           # 247 patients, AUC 0.824324

clin = pd.read_csv("datasets/18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540-WITH-TB-and-SCANNER.csv",
                   index_col="dmp_pt_id")
s = s.join(clin[["pfs", "pfs_censor"]])                                                  # PFS for survival analyses
s["high_risk"] = s["score"] > s["score"].median()
print(s.groupby("high_risk")["pfs"].median())                                             # median PFS (months) per group
```

**Calling the training code from Python.** To train inside your own script, run it with `run_ref.sh`:

```python
from experiments.common.data_setup import load_all
from experiments.common import benchmarks as B
from experiments.nlp_verify.nlp_modality import add_nlp_modality
from experiments.allcombo.run_ovo_singlerun import train_ovo_safe     # OvO attention; DyAM: experiments.allcombo.run_combo.train
from lung_helpers import get_training_data, auc_roc_ci

ctx = load_all()                     # all modalities, the mask of available sources, the labels
add_nlp_modality(ctx)                # the clinical embedding as modality "cnl_nlp"
mods = ["rad_lesion_pc", "rad_lesion_pl", "rad_lesion_ln", "path_ihc_glcm", "gen_driver_mut_amp", "cnl_pdl1_score", "cnl_nlp"]
data, mask, labels = get_training_data(mods, ctx.modality_dict, ctx.modality_MASK, ctx.df_outcomes)
params = dict(B.MODEL_PARAMS, no_scale=[mods.index("cnl_nlp")])      # the embedding must not be rescaled
scores, _ = train_ovo_safe(data, mask, labels, ctx.rad_filters, params, folds=10, seed=42)
print(auc_roc_ci(scores["label"].astype(float), scores["score"].astype(float), 0.95))   # NOAM, configuration 21: 0.824324
```

`ctx.rad_filters` holds the per-fold radiomics feature selection for the three radiomics modalities at positions 0-2. This is
why the radiomics modalities come first; `train.py` builds the filters for any order.

## Repository layout

```
reproduce_thesis.ipynb       notebook that reruns the experiments, tables and figures of the paper
train.py                     train and evaluate one model on one configuration (see "Training a model")
requirements.txt             packages of the analysis environment
lung_helpers.py              DyAM / DyAM-OvO models, training (10-fold CV), evaluation (AUC, C-index, Cox, KM)
clinical_nlp_embedding.py    clinical variables -> sentence -> 384-d embedding
datasets/                    input features of the MSK MIND lung cohort (see "Data" and datasets/README.md)
experiments/
  common/                    data loading, the 21 configurations, model settings
  allcombo/                  training wrappers used for all configurations
  nlp_verify/                clinical-embedding modality and clinical-encoding variants
  reference_env/             reference environment (setup, runner, verification) and the main training runs
  survival/                  progression-free survival analyses (C-index, Cox, Kaplan-Meier, time-dependent AUC)
  ovo_final/, validation/    source-order, leave-one-source-out and missing-source analyses
  context_test/              clinical sentence against controls (key-value text, values only, random projection)
  attn_concentration/        spread of the attention weights
  code_walkthrough/          loss curves, leakage checks, nested CV and feature-selection ablation (source-code slides)
  results/                   stored outputs of the runs (out-of-fold scores, JSON summaries) used by the tables and figures
paper_1seed/                 scripts that write the tables (tables/*.tex) and figures (figures/, supplementary/figures/)
Figures-Finalized.ipynb      original DyAM notebook (Vanguri et al.), source of the 21 configurations
```

## Data

`datasets/` contains the de-identified, derived feature tables of the **MSK MIND lung cohort** released with Vanguri et al. (2022) on
Synapse (project [`syn26642505`](https://www.synapse.org/#!Synapse:syn26642505), folder `syn34638177`), plus two cached clinical
embeddings computed for this work. No images are included; the CT volumes, segmentations and pathology slides are available from the
same Synapse project.

### Cohort and outcome

* **Patients.** 247 patients with advanced non-small cell lung cancer treated with PD-(L)1 blockade at Memorial Sloan Kettering
  Cancer Center (the *discovery* cohort of the original study). All analyses of the paper and the thesis use this cohort only.
  `final_cohort_listing.csv` also lists two small validation cohorts of the original study (`rad_valid`, 50 patients;
  `path_valid`, 71 patients) whose radiomics and pathology features are included for completeness but are not used here.
* **Response label** (`label`): best overall response (RECIST). `label = 0` means response (complete or partial response,
  62 patients); `label = 1` means no response (stable or progressive disease, 185 patients).
* **Progression-free survival**: `pfs` (months) and `pfs_censor` (`1` = progression or death observed, `0` = censored).
* **Patient identifier**: `main_index`. In the discovery cohort it equals `dmp_pt_id` of the clinical file
  (the validation cohorts join by `radiology_accession_number`/`did_acc` and `pdl1_image_id`/`slide_id`).

### Data sources

| Source | Patients (of 247) | Features | Content |
|---|---|---|---|
| CT radiomics, primary/parenchymal lesion (PC) | 163 | 1,688 | PyRadiomics shape, first-order and texture features of the segmented lesion |
| CT radiomics, pleural lesion (PL) | 21 | 1,688 | as above |
| CT radiomics, lymph node (LN) | 67 | 1,688 | as above |
| CT radiomics, any site | 187 | | patients with at least one segmented lesion |
| Pathology IHC-A | 105 | 18 | intensity and GLCM-autocorrelation statistics of the PD-L1 stain (20x) |
| Pathology IHC-G | 105 | 150 | intensity statistics and 24 GLCM texture maps of the PD-L1 stain |
| Genomics (MSK-IMPACT) | 247 | 11 | tumor mutational burden and driver mutation/amplification indicators |
| PD-L1 tumor proportion score | 201 | 1 | pathologist's score, 0-100% |
| Clinical variables | 247 | 13 | demographics, performance status, laboratory values, treatment |
| Clinical embedding | 247 | 384 | the clinical variables written as a sentence and encoded (cached) |

A patient without a source is handled by the modality mask of the model (missing sources receive no attention weight).

### Files

| File | Rows x columns | Description |
|---|---|---|
| `final_cohort_listing.csv` | 368 x 2 | `main_index` and `cohort` (`discovery` 247, `path_valid` 71, `rad_valid` 50); also fixes the patient order |
| `18193MSKMINDProjectM-OmnibusInventory_DATA_2021-12-20_1540-WITH-TB-and-SCANNER.csv` | 366 x 53 | clinical file of all cohorts: the 13 clinical variables, response (`bor`, `label`), PFS, histology, CT scanner and image/slide identifiers |
| `lung_radiomics_spacing1.0_mirpon_window1350.250_allimagetypes_bw20.parquet` | 3,996 x 1,690 | CT radiomics, one row per lesion and feature set (index `main_index`) |
| `lung_radiomics_..._bw20_validation.parquet` | 1,176 x 1,690 | the same for the `rad_valid` cohort (not used) |
| `new_lung_glcm_autocorrelation_v2_20x_stain1_pdl1.parquet` | 105 x 18 | pathology IHC-A features |
| `lung_pathology_pdl1_glcm_v3.parquet` | 105 x 150 | pathology IHC-G features |
| `lung_pathology_pdl1_glcm_v3_validation.parquet` | 52 x 150 | the same for the `path_valid` cohort (not used) |
| `genomic_data_v3.parquet` | 247 x 11 | genomic features |
| `pdl1_score.parquet` | 201 x 1 | `Sauter PD-L1 Score` (tumor proportion score, %) |
| `nlp_clinical_embed.parquet` | 247 x 384 | clinical embedding (`all-MiniLM-L6-v2`), computed by `clinical_nlp_embedding.py` |
| `bioclin_embed_v2.parquet` | 247 x 768 | clinical embedding with Bio_ClinicalBERT (variant analysis only), computed by `experiments/reference_env/make_bioclin_cache.py` |

**CT radiomics.** Features were extracted by the original authors from the radiologist's segmentations of the baseline CT
(settings in the file name: 1.0 mm voxel spacing, intensity window 1350/250, bin width 20) on the original image and 17 filtered images (exponential,
gradient, local binary patterns, logarithm, square, square root and 8 wavelet decompositions): 107 original + 17 x 93 filtered
= 1,688 features. `lesion_index` gives the lesion site: 1-2 primary/parenchymal (PC), 3-4 pleural (PL), 5-6 lymph node (LN);
when a patient has several lesions at a site, the one with the lowest `lesion_index` is used. `job_tag` separates the feature sets: `filtered-radiomics`
(the features used by the model), `pertubation-radiomics` (10 perturbed segmentations per lesion, used only by the robustness filter,
which keeps features whose within-lesion variation is below 0.15 of the between-lesion variation) and `unfiltered-radiomics`.
Inside each training fold the radiomics features also pass an outlier filter and an L1 selection fitted on the training patients only.

**Pathology.** Features of the PD-L1 immunohistochemistry slides. IHC-A: 9 summary values (`nobs`, `min`, `max`, `mean`, `variance`,
`skewness`, `kurtosis`, `p0`, `p2`) of the stain intensity and of its GLCM autocorrelation map. IHC-G: 6 statistics of the stain
intensity and of 24 GLCM texture maps (autocorrelation, contrast, correlation, entropy, ...). All 105 patients with these features are
PD-L1 positive.

**Genomics.** `TMB` (mutations per megabase, MSK-IMPACT) and binary indicators of driver mutations (EGFR, ERBB2, BRAF, MET, STK11,
ARID1A) and amplifications (EGFR, ERBB2, RET, MET).

**PD-L1.** The pathologist's tumor proportion score; the model receives `-score / 100`.

**Clinical variables** (columns of the clinical file): `age` (years), `pack_years` (smoking history), `ecog` (ECOG performance status),
`albumin` (serum albumin), `dnlr` (derived neutrophil-to-lymphocyte ratio), `brain_mets` and `liver_mets` (metastases, 0/1),
`tumor_burden` (baseline tumor burden), `therapy_line` (line of the immunotherapy), `recieves_combo_therapy` (combination therapy rather
than monotherapy, 0/1), `site_lung` (lung site, 0/1), `recieves_pdl1_therapy` (anti-PD-L1 rather than
anti-PD-1 agent, 0/1) and `hist_adeno` (adenocarcinoma histology, 0/1). The column names are those of the original release.

**Clinical embedding.** `clinical_nlp_embedding.df_to_text_prompts` writes the 13 variables of a patient as one English sentence,
*"The patient is a {age}-year-old. Smoking history in pack-years is {pack_years}. ECOG performance status is {ecog}. ..."*, and
`ClinicalTextEmbedder` encodes it with `sentence-transformers/all-MiniLM-L6-v2` into a unit-length 384-dimensional vector. The vectors
are cached because the reference training environment does not include `sentence-transformers`; they are passed to the model without
scaling (`no_scale`).

### Terms of use

The feature tables are redistributed from the Synapse release of Vanguri et al. (2022) for reproducibility. Please cite that
publication when using them and follow the Synapse terms of use; do not attempt to re-identify patients.

## Reproducing the results from the command line

The notebook runs the same commands. Training runs (reference environment; each writes to `experiments/results/`; the outputs
are included, so this step can be skipped to rebuild only the tables and figures):

```bash
R="bash experiments/reference_env/run_ref.sh"
$R experiments/reference_env/run_all21_ref.py --part=0/4              # AUC of the 21 configurations x 4 models (repeat with --part=1/4 ... 3/4)
$R experiments/reference_env/run_single_partition_ref.py              # clinical-encoding variants
$R experiments/reference_env/perfold_single_ref.py                    # fold-level AUC
$R experiments/survival/run_survival_21combos_single.py --part=0/3    # survival, main partition (repeat with --part=1/3, 2/3)
$R experiments/survival/run_survival_21combos_5seed.py --part=0/3     # five further partitions (repeat with --part=1/3, 2/3)
$R experiments/survival/surv_pvalues_single21.py
$R experiments/survival/bm1_single_survival_ref.py
$R experiments/reference_env/run_paper_ref.py surv
$R experiments/reference_env/run_single_partition_ref.py --alt-order  # alternative source order
$R experiments/context_test/run_context_ref.py                        # clinical sentence against controls
$R experiments/attn_concentration/run_attn_ref.py                     # attention-weight spread
$R experiments/reference_env/count_rad_features_ref.py
```

Time-dependent AUC (survival environment):

```bash
S=.env/sksurv/python/bin/python3.12
$S experiments/survival/compute_tdauc_21_single.py
$S experiments/survival/compute_tdauc_single.py
$S experiments/survival/compute_tdauc_bm1_single.py
$S experiments/survival/compute_tdauc.py --ref
```

Checks of the training procedure (NOAM configuration 21 unless stated; outputs in `experiments/results/ref/code_walkthrough/`):

```bash
R="bash experiments/reference_env/run_ref.sh"
$R experiments/code_walkthrough/run_code_slides_data.py      # per-epoch loss curves, parameter counts, held-out labels flipped
$R experiments/code_walkthrough/run_random_label_test.py     # random labels: pipeline vs feature selection on all patients
$R experiments/code_walkthrough/run_nested_cv.py             # nested CV over (lr, alpha): tuning without the test folds
$R experiments/code_walkthrough/run_no_feature_selection.py  # all radiomics columns, no feature selection (4 models)
python experiments/code_walkthrough/plot_loss_curves.py loss_curves.png
```

Steps that need other packages: `sentence-transformers` for `experiments/context_test/make_context.py` and `transformers` for
`experiments/reference_env/make_bioclin_cache.py`. Their outputs are included.

Statistics, tables and figures (any Python >= 3.8 with numpy, pandas, scipy, scikit-learn, lifelines, matplotlib, seaborn,
pyarrow; no training):

```bash
cd paper_1seed
python bootstrap_tests.py           # paired patient-level bootstrap of the AUC differences (5,000 resamples)
python bootstrap_delta_auc.py
python perfold_stats.py
python seed5_tests.py               # five further partitions
python make_table1.py
python make_tables_single.py        # also writes the survival tables
python make_seed5_main_table.py
python make_order_table.py
python make_table_s_attn.py
python make_table_s_context.py
python apply_terms.py               # final model and clinical-data names in the tables
python generate_fig1_demo.py; python generate_fig2_raw_demo.py; python generate_fig_attention_demo.py
python generate_fig_auc_allmod.py; python make_fig5_4mod.py; python make_km_main.py
python make_figs_single.py; python make_real_figs.py; python make_figS1_S2.py; python make_figS_heatmap.py
python check_figures.py             # layout check of the schematic figures
```

## Citation

If you use this code, please cite the paper above and the original DyAM publication:

Vanguri, R. S., Luo, J., Aukerman, A. T., et al. Multimodal integration of radiology, pathology and genomics for prediction of
response to PD-(L)1 blockade in patients with non-small cell lung cancer. *Nature Cancer* 3, 1151–1164 (2022).
