# HGSF

Welcome to the official implementation of **HGSF**.

### Overview

<p align="center">
  <img src="./HGSF_overview.png" alt="HGSF framework" width="100%">
</p>

### 📑 Table of Contents

- [🔗 Overview](#-overview)
- [1. ✅ Run](#1--run)
  - [1.1 Source code list](#11-source-code-list)
  - [1.2 Command-line interface](#12-command-line-interface)
- [2. 🧮 Main Code](#2--main-code)
  - [2.1 Configuration](#21-configuration)
  - [2.2 Hyperparameters](#22-hyperparameters)
  - [2.3 Data Pipeline & Missing-View Simulation](#23-data-pipeline--missing-view-simulation)
  - [2.4 Outputs](#24-outputs)
- [3. 🔬 Loss](#3--loss)
- [4. 📊 Dataset](#4--dataset)
  - [4.1 Spatial Transcriptomics Benchmarks](#41-spatial-transcriptomics-benchmarks)
  - [4.2 Three-View Construction & Gene Panel](#42-three-view-construction--gene-panel)
  - [4.3 Evaluation Metrics](#43-evaluation-metrics)
- [5. 💻 User Guide](#5--user-guide)
  - [5.1 Requirements](#51-requirements)
  - [5.2 HuggingFace Token](#52-huggingface-token)
  - [5.3 Device Selection](#53-device-selection)
  - [5.4 Platform Notes](#54-platform-notes)
- [6. 🙏 Acknowledgments](#6--acknowledgments)

---

## 1. ✅ Run

Put your HuggingFace token into `data/dataset_download_hest1k.py` and `data/preprocess.py` (see [5.2](#52-huggingface-token)), then:

```shell
python -m data.dataset_download_hest1k  # HEST v1.1.0 -> /data/hest1k_datasets/{her2st,cSCC,PRAD,DLPFC}
python -m data.preprocess               # UNI embeddings + ~200-gene panel + slide list
python train.py                         # DATASETS[0], both scenarios, one seed
```

### Selecting datasets, seeds and missing rates

`train.py` is the only entry point; no file needs editing. **An option omitted on the
command line keeps its value in `data/config.py`.**

```shell
python train.py --dataset her2st                       # one dataset
python train.py --all                                  # all four datasets
python train.py --dataset her2st --test_time 3         # repeated seeds
python train.py --dataset her2st --missing_rate 0.5   # one missing rate
python train.py --dataset her2st --missing_rate 0.1 0.3 0.5   # sweep, one dir each
python train.py --dataset her2st --eval_scenario missing   # report missing only
python train.py --dataset her2st --gpu 1
```

> `--eval_scenario` affects the **test** stage only; training always simulates
> missing views with `cfg.missing_rate`.

### Terminal output

- `[cli]` resolved GPU, datasets, missing rates, scenarios, `test_time`;
- `[Data]` view shapes, kept spots;
- `[run k]` missing simulation summary, parameter count;
- `[auto_curv]` curvature calibration; `[ball]` in-ball monitoring every 10 epochs;
- `Epoch: e/200 ==> loss | vel (CDC) | val PCC;
- `[report]` path of each `summary_{scenario}.json`;
- cross-dataset table saved to `HGSF_all_datasets_summary.csv` (with `--all`).

### 1.1 Source code list

```shell
HGSF
├── data/
│   ├── _init_.py   
│   ├── config.py        # CFG + DATASETS registry + clustering configs
│   ├── dataset_download_hest1k.py
│   ├── preprocess.py    # UNI embeddings + gene panel
│   └── data.py          # load_spa_data + .mat loader
├── model/
│   ├── _init_.py   
│   ├── models.py        # Autoencoder / ClusterProject / ProjectionHead / CrossViewNTXent / MultiViewAttention
│   └── flow.py           # FlowNet + FlowScheduler
├── objectives/
│   ├── _init_.py   
│   ├── losses.py         # ClusterLoss / entropy / log_center
│   ├── metrics.py        # PCC / SpotPCC / MAE / MSE / RVD + CSV
│   └── utils.py          # seeding, get_mask, batching
├── visualization.py
├── hgsf.py               # HGSF class + train_poinc + infer_features
├── driver.py             # main() / run_all(): data -> train -> eval -> report
├── train.py              # CLI entry: argparse -> GPU binding -> driver.run_all
└── README.md
```


### 1.2 Command-line interface

All flags are defined in `train.py`. An unset flag keeps the value in `data/config.py`.

| Group | Flag | Maps to | Note |
|---|---|---|---|
| run | `--gpu` | `CFG.gpu` | exported as `CUDA_VISIBLE_DEVICES` |
| | `--dataset` | `DATASETS` entry | default `DATASETS[0]` |
| | `--all` | — | run every dataset |
| | `--test_time` | `test_time` | `>1` adds `_s{k}` suffix |
| data | `--slide_out` | `cfg.slide_out` | comma-separated |
| | `--data_path` | `cfg.data_path` | path |
| | `--missing_rate` | `cfg.missing_rate` | **one or more** values |
| | `--eval_scenario` | `scenarios` | `complete` / `missing` / `both` |
| | `--val_ratio` | `cfg.val_ratio` | |
| | `--zscore_y` | `cfg.zscore_y` | `1` / `0` |
| | `--fit_on` | `cfg.fit_on` | `complete` / `all` |
| | `--seed` | `cfg.seed` | |
| model | `--hidden` | `cfg.hidden` | |
| | `--latent_dim` | `cfg.latent_dim` | also the ball dimension |
| | `--n_clusters` | `cfg.n_clusters` | |
| flow | `--flow_num_steps` | `cfg.flow_num_steps` | Euler step budget |
| | `--flow_beta_t` | `cfg.flow_beta_t` | `t ~ Beta(β, β)` |
| | `--flow_eps` | `cfg.flow_eps` | |
| | `--flow_symmetric` | `cfg.flow_symmetric` | `1` both directions |
| | `--flow_curv` | `cfg.flow_curv` | `auto_curv` overrides it |
| | `--flow_ball_eps` | `cfg.flow_ball_eps` | |
| | `--flow_auto_curv` | `cfg.flow_auto_curv` | `1` / `0` |
| | `--flow_auto_curv_target` | `cfg.flow_auto_curv_target` | target occupancy `s*` |
| | `--flow_auto_curv_epochs` | `cfg.flow_auto_curv_epochs` | e.g. `3 30` |
| train | `--batch_size` | `cfg.batch_size` | typically `256` |
| | `--learning_rate` | `cfg.lr` | Adam |
| | `--epochs` | `cfg.train_epochs` | |
| | `--eval_freq` | `cfg.eval_freq` | validate every N epochs |
| | `--vel_warmup_epoch` | `cfg.vel_warmup_epoch` | `L_cdc` start |
| | `--vel_dt_min` / `--vel_dt_max` | `cfg.vel_dt_*` | unused after CDC |
| | `--vel_bootstrap_missing` | `cfg.vel_bootstrap_missing` | `1` / `0` |
| | `--cdc_num_steps` | `cfg.cdc_num_steps` | |
| | `--reg_alpha` | `cfg.reg_alpha` | Ridge α |
| loss | `--ablation` | `cfg.flagwithAblation` | index into `lamda_List` |
| | `--lamda` | `cfg.lamda_List[i]` | exactly **six** values |
| diag | `--run_diagnostics` | `cfg.run_diagnostics` | `1` / `0`, needs `thop` |
| | `--topk_bar` | `cfg.topk_bar` | |
| | `--spatial_topk` | `cfg.spatial_topk` | |

---

## 2. 🧮 Main Code

### 2.1 Configuration

```py
DATA_ROOT = "/dataset/hest1k_datasets"  # change here if your data live elsewhere
DATASETS = [  # slide naming = prefix + number
    dict(expr_name="DLPFC", prefix="MISC", slide_out="MISC1", data_path=f"{DATA_ROOT}/DLPFC/"),
    dict(expr_name="PRAD",  prefix="MEND", slide_out="MEND139", data_path=f"{DATA_ROOT}/PRAD/"),
    dict(expr_name="cSCC",  prefix="NCBI", slide_out="NCBI759", data_path=f"{DATA_ROOT}/cSCC/"),
    dict(expr_name="her2st", prefix="SPA", slide_out="SPA119", data_path=f"{DATA_ROOT}/her2st/"),
]
```

- `--dataset` is matched **against this registry**, so `dataset_name`, `data_path` and `slide_out`  come from the same entry.
- `slide_out` accepts comma-separated lists for multi-slide holdout.
- Output layout: `./{expr}_HGSF_results/MR{missing_rate}/{first_slide}/`.
- `CFG.gpu` the default for `--gpu`
- Clustering configurations (`get_default_config`).

### 2.2 Parameters


```py
# ---- Data ----
missing_rate = 0.5   # simulated view missingness (train & test)
log_y = True         # log2(x+1)
zscore_y = True      # gene-wise z-score, train statistics
val_ratio = 0.1
# ---- Network ----
latent_dim = 128
hidden = 1024
# ---- Training ----
lr = 1e-4            # Adam
batch_size = 256
train_epochs = 200
seed = 0
# ---- Flow / Poincaré ball ----
flow_num_steps = 10  # Euler step budget
flow_beta_t = 0.5    # t ~ Beta(β, β), arcsine law
flow_curv = 1e-9     # ≈0 at start (Euclidean chords)
flow_auto_curv = True
flow_auto_curv_target = 0.9      # target ball occupancy s*
flow_auto_curv_epochs = [3, 30]  # calibration points
flow_ball_eps = 1e-4
vel_warmup_epoch = 20
# ---- Loss weights [L_sflow, L_cdc, L_cross, L_entropy, L_rad, L_comp] ----
lamda_List = [[1.0, 1.0, 1.0, 1.0, 1e-4, 1e-4]]   # six slots
# ---- Regression probe ----
reg_alpha = 10.0     # Ridge α on the fused representation
# ---- Plotting / diagnostics ----
spatial_topk = 5     # genes drawn as spatial maps
topk_bar = 20        # genes in the PCC bar chart
run_diagnostics = False
```

### 2.3 Data Pipeline & Missing-View Simulation

```py
# data/preprocess.py (once per dataset)
# 1) per-slide h5ad -> common gene set
# 2) UNI (ViT-L/16) embeddings of 224x224 spot-centered H&E patches:
#    local [N,1536] / neighbor [N,9,1536] / global [N,49,1536]
# 3) gene panel: union HVG -> top-300 mean ∩ top-300 std -> ~200 genes
# 4) processed_data/{local,neighbor,global}_ebd/{slide}.pt + gene/slide lists
# train.py (per run)
# 5) log2(x+1) + gene-wise z-score (train statistics)
# 6) neighbor/global aggregated by mean
# 7) get_mask: independent Bernoulli per view; each spot keeps >=1 observed view
# 8) test scenarios via --eval_scenario: complete | missing | both
```

### 2.4 Outputs

One directory per (dataset, missing rate, held-out slide):
`./{expr}_HGSF_results/MR{missing_rate}/{slide}/`. `{tag}` is
`MR0.5_complete` / `MR0.5_missing`, plus `_s{k}` when `test_time > 1`.

| File / Figure | Contents |
|---|---|
| `metrics.csv` | per-run metrics (dataset, MR, seed, eval, all statistics) |
| `per_gene_metrics_{tag}.csv` | per-gene PCC / RVD / MSE / MAE |
| `pred_{tag}.npy` | predicted log2 expression on the held-out slide(s) |
| `test_y.npz` | ground truth + standardization statistics + gene names |
| `summary_complete.json` | complete scenario only |
| `summary_missing.json` | missing scenario only |
| `fig_scatter_{tag}.png` | hexbin predicted vs true, global PCC |
| `fig_pcc_hist_{tag}.png` / `fig_spotpcc_hist_{tag}.png` | per-gene / per-spot PCC histograms |
| `fig_rvd_hist_{tag}.png` / `fig_rvd_vs_pcc_{tag}.png` | variance-fidelity diagnostics |
| `fig_top_genes_{tag}.png` | top-k genes by per-gene PCC |
| `fig_spatial_{gene}_{tag}.png` | true vs predicted spatial maps |
| `fig_train_loss_{k}{sfx}.png` | loss curves: rec / flow / vel / cluster / entropy / rad / comp / total |
| `fig_val_pcc{sfx}.png` | validation gene-PCC |
| `fig_compare_{m}.png` | complete vs missing bars — **only with `--eval_scenario both`** |
| `./HGSF_all_datasets_summary.csv` | cross-dataset summary (only with `--all`) |

---

## 3. 🔬 Loss

The objective:

```
L = L_rec + λ1·L_sflow + λ2·L_cdc + λ3·L_cross + λ4·L_entropy,
L_cross = L_clu (cross-view) + λ_r·L_rad (radius consistency) + λ·L_comp
```

| Term | `loss_hist` key | `lamda_List` slot | Role |
|---|---|---|---|
| Reconstruction | `rec` | — (weight 1) | view-specific autoencoders |
| Secant flow | `flow` | `L1` | secant residual on the calibrated geodesic |
| Cumulative displacement consistency | `vel` | `L2` | closed vector triangle |
| Semantic consistency | `cluster` | `L3` | cross-view contrast |
| Radius consistency | `rad` | `L5` | aligns latent norms of paired views |
| Post-completion consistency | `comp` | `L6` | contrast between flow-completed representations |
| Entropic alignment | `entropy` | `L4` |  entropy-weighted clr-space Alignment |
---

## 4. 📊 Dataset

### 4.1 Spatial Transcriptomics Benchmarks

All four datasets come from **HEST v1.1.0** (`MahmoodLab/hest`) and pair H&E images
with spatially resolved gene expression:

| Dataset | Tissue | Platform | Slides | Spots | Measured Genes | Held-out Test Slide |
|---|---|---|---|---|---|---|
| Her2st | breast cancer | Spatial Transcriptomics | 36 | 13,620 | 11,871 | SPA119 |
| cSCC | cutaneous squamous cell carcinoma | Spatial Transcriptomics | 12 | 12,255 | 13,251 | NCBI759 |
| PRAD | prostate cancer | Spatial Transcriptomics | 26 | 62,710 | 33,538 | MEND139 |
| DLPFC | dorsolateral prefrontal cortex (non-cancer) | 10x Visium | 12 | 47,681 | 33,538 | MISC1 |

**Slide-level holdout** is shared by all compared methods: the held-out slide(s) are removed from training and used only for final testing.

```
/data/hest1k_datasets/
├── her2st/  (st/*.h5ad, wsis/*.tif, processed_data/{local,neighbor,global}_ebd/, gene & slide lists)
├── cSCC/
├── PRAD/
└── DLPFC/
```

### 4.2 Three-View Construction & Gene Panel

Each spot is described by three H&E-derived views extracted with **UNI** (ViT-L/16):

- **local**: the query spot's own 224×224 patch embedding;
- **neighbor**: mean of the 9-spot neighborhood (query spot included);
- **global**: mean of the larger 49-spot region (query spot included).

The gene panel is a fixed set of ≈ 200 genes shared across all slides: union HVG
(2000 per slide, after `normalize_total` + `log1p`) → intersection of the top-300
mean-expressed and top-300 std-expressed genes. Expression is transformed by log2(x+1)
and standardized with training-split statistics.

### 4.3 Evaluation Metrics

Gene expression prediction (computed in log2 space by `objectives.metrics.compute_metrics`):

```python
PCC            # mean per-gene Pearson correlation
PCC-10/50/200  # PCC restricted to the k most highly expressed genes
MAE / MSE      # absolute / squared error over all genes and spots
```

Clustering: ACC / NMI / ARI.

---

## 5. 💻 User Guide

### 5.1 Requirements

| Library | Tested | Purpose |
|---|---|---|
| python | 3.9+ | runtime |
| pytorch | 2.x (cu121) | networks & training (RTX 4090) |
| scanpy / anndata | ≥ 1.10 | h5ad reading, HVG selection |
| timm | ≥ 1.0 | UNI backbone (`hf-hub:MahmoodLab/uni`) |
| huggingface_hub / datasets | latest | HEST download, UNI weights |
| numpy / pandas / scipy | ≥ 1.21 | data handling & metrics |
| scikit-learn | ≥ 1.0 | StandardScaler + Ridge, clustering metrics |
| munkres | — | cluster-label alignment |
| matplotlib | — | figures |
| thop *(optional)* | — | FLOPs profiling (`--run_diagnostics 1`) |

### 5.2 HuggingFace Token

`data/dataset_download_hest1k.py` and `data/preprocess.py` call
`huggingface_hub.login(...)`. Paste your User Access Token from
<https://huggingface.co/settings/tokens> — required for `MahmoodLab/hest` and
`MahmoodLab/uni`.

### 5.3 Device Selection

- `--gpu` sets `CUDA_VISIBLE_DEVICES`; its default is `CFG.gpu` (`"0"`).
- The variable is exported before the first `import torch`, and `driver.py` reads the
  device afterwards.
- `model/models.py` auto-selects `cuda:0` when available and falls back to CPU.

### 5.4 Platform Notes

- **Linux / Windows + NVIDIA GPU** (recommended): install PyTorch from the cu121 wheels.
- **CPU-only**: works but is slow; reduce `--epochs` or run one dataset via `--dataset`.
- **macOS**: no CUDA; useful mainly for inspecting outputs.
- **Data root**: `/data/hest1k_datasets`; change `data/config.DATA_ROOT` and the paths
  in `data/preprocess.py` if needed.
- **Diagnostics**: `--run_diagnostics 1` adds FLOPs and inference-time profiling.
- **Parallel sweeps**: datasets and missing rates get separate directories, so several
  `train.py` processes can run concurrently on different GPUs.

---

## 6. 🙏 Acknowledgments

HGSF builds on the open-source ecosystem:

- [HEST](https://github.com/mahmoodlab/HEST) and [UNI](https://github.com/mahmoodlab/UNI)
  (MahmoodLab) for the spatial transcriptomics data and the H&E foundation-model backbone;
- the SPA three-view protocol of the H&E→expression line of work;
- the MVC baselines SPF / DCG / ProImp / ICMVC / DSIMVC / CPSPAN / APADC / DCP / DVIMVC / SMILE / CAMERA / SURE;
- [PyTorch](https://pytorch.org/), [scanpy](https://scanpy.readthedocs.io/),
  [scikit-learn](https://scikit-learn.org/), [matplotlib](https://matplotlib.org/).
