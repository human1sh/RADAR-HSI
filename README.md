# RADAR-HSI — Radar Anomaly, Dark-vessel & AIS Reconnaissance · Hyperspectral Sea Intelligence

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2B%20INT8%20Guardrail-005ced.svg)](https://onnxruntime.ai/)
[![Tests](https://img.shields.io/badge/pytest-16%20passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RADAR-HSI** (**R**adar **A**nomaly, **D**ark-vessel & **A**IS **R**econnaissance — **H**yperspectral **S**ea **I**ntelligence) is a 100% Indian, multi-sensor **Maritime Domain Awareness (MDA)** and **coastal ocean-color spectroscopy** pipeline modeled after the Indian Navy's **Information Fusion Centre – Indian Ocean Region (IFC-IOR)** workflow. It fuses **ISRO EOS-04 Dual-Pol C-Band SAR (`MRS L2B`, `HH/HV`, `18 m` -> `20 m` UTM grid)** with **ISRO EOS-06 Oceansat-3 10-Band VNIR Spectroscopy (`OCM-3 L2C-RRS`, `412–710 nm`, `360 m`)** and official ISRO **`L2C-CHL` / `L2C-TSM`** geophysical products across **Mumbai / Arabian Sea (Western Naval Command)** and zero-shot over **Andaman & Nicobar / Malacca Approach (ANC)**.

- **Operational Brief (IFC-IOR / Maritime Security):** [outputs/reports/MARITIME_BRIEF.md](outputs/reports/MARITIME_BRIEF.md)
- **Technical Ablation & Verification Report:** [outputs/reports/REPORT_TECHNICAL.md](outputs/reports/REPORT_TECHNICAL.md)
- **Learning Guides (`113` pages total, LaTeX + Compiled PDFs):**
  - [RADAR-HSI Feynman-Style Guide (72 pages, PDF)](docs/feynman_guide/RADAR_HSI_Feynman_Guide.pdf) — Zero-jargon intuition-first guide with analogies, by-hand calculations, real Bhoonidhi pitfalls, all 9 figures embedded, zero-shot Andaman audit, symbol translator, self-check answer key, and a verbatim annotated walkthrough of the core `src/` modules.
  - [RADAR-HSI First-Principles Guide (41 pages, PDF)](docs/first_principles_guide/RADAR_HSI_First_Principles_Guide.pdf) — Graduate-level derivations (EOS-04 radiometry, Bragg damping, OS-CFAR, SAR azimuth Doppler shift, continuum removal, VCA/FISTA-FCLS, RX/ACE GLRT, Spectral Transformer + ONNX), formal proofs appendix, mathematical code walkthrough, and a 22-question Pixxel/GalaxEye/ISRO/TRDDC interview bank.

---

## Research Summary

| | |
|---|---|
| **Question** | Can all-weather ISRO SAR and OCM-3 ocean-colour spectroscopy be fused for vessel detection, slick gating and water-regime classification over Indian waters, with leak-free validation? |
| **Approach** | Dual-pol SAR vessel detection with a controlled AIS-dropout stress test; physics-constrained spectral unmixing and slick gate; spectral-spatial transformer with band pruning and ONNX deployment. |
| **Baselines & validation** | Spatially blocked splits; baselines include uniform band selection and a CNN; zero-shot transfer to the Andaman/Malacca approach. |
| **Headline result** | Regime accuracy 91.50% on the turbid Mumbai shelf; ONNX INT8 deployment with an accuracy-drift guardrail; 16 unit tests pass. |
| **Limitations** | Zero-shot regime accuracy falls to 33.22% (macro F1 0.288) in oligotrophic Andaman waters. AIS data were unavailable, so dark-vessel correlation is a controlled stress test, not a real-AIS evaluation. OCM-3 L2C-RRS omits the three NIR bands. |
| **Open questions** | Per-scene normalisation that transfers across biomes; evaluation against real AIS tracks; additional regions. |
| **Reproduce** | See Quickstart below (Bhoonidhi credentials required for raw data; unit tests run without downloads). |

---

## Architecture Overview

```text
ISRO Bhoonidhi STAC (Online="Y" CQL2)
 ├── EOS-04 SAR MRS L2B (HH / HV, K_cal from product.xml) ──► Windowed UTM (20 m)
 │      ├── CA-CFAR & OS-CFAR + DualPolVesselCNN (~45K) ──► Verified Fleet + AIS Doppler-Hungarian Stress Test
 │      └── SAR Dark-Spot Detector + Bragg Wind-Calm Gate ──┐
 │                                                          ├──► Multi-Sensor Pollution Gate (GeoJSON Alerts)
 └── EOS-06 OCM-3 L2C (10-Band RRS 412–710 nm + CHL + TSM) ─┘──► UTM (360 m, 5×5 Leak-Free Macro-Blocks)
        ├── Spatially Adaptive Local Destriping (W=31) + Convex-Hull Continuum Removal + FLH/Turbidity
        ├── VCA+FCLS vs. PhysicsUnmixingAE (ANC + ASC) ──► Validated vs. ISRO L2C-CHL & L2C-TSM
        ├── RX (Reed-Xiaoli) / ACE / AE Reconstruction Anomaly Detection
        └── MaritimeSpectralTransformer + Differentiable Band Selector ──► ONNX FP32/INT8 Edge Deployment
```

---

## 1. Sovereign Multi-Sensor Datasets & Leak-Free Splits

| AOI | Role | UTM CRS | SAR Grid (`20 m`) | OCM-3 Grid (`360 m`) | Joint Valid Ocean |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`mumbai_arabian_sea`** *(Western Naval Command)* | Train / Val / Test | `EPSG:32643` | `5040 × 5328` | `280 × 296 × 10` | **`3,255.41 km²`** (`30.31%`) |
| **`andaman_malacca`** *(Andaman & Nicobar Command)* | Zero-Shot Held-Out | `EPSG:32646` | `7182 × 5994` | `399 × 333 × 10` | **`2,473.84 km²`** (`14.37%`) |

- **OCM-3 Wavelengths (`L2C-RRS`):** `[412, 443, 490, 510, 555, 566, 620, 670, 681, 710]` nm (`10` ocean-color bands parsed from `BAND.nc`).
- **Leak-Free Partitioning:** Disjoint `5 × 5` spatial macro-blocks stratified across the coastal-to-offshore gradient (`60%` train / `20%` val / `20%` test) with patch guard-band isolation.

![Mumbai Multi-Sensor Overview](outputs/mumbai_arabian_sea/figures/01_aoi_multimodal_overview.png)

---

## 2. Dual-Pol SAR Vessel Detection & Controlled AIS Stress Test (`mumbai_arabian_sea`)

- **CFAR & Deep Verification:** `CA-CFAR` flagged `171` triggers (`5.25` / 100 km²), `OS-CFAR` flagged `141` candidates (`4.33` / 100 km²), and `DualPolVesselCNN` verified **`99` vessel hulls** (`3.04` / 100 km²) with **`Accuracy = 93.98%`**, **`Precision = 100.00%`**, **`Recall = 88.64%`**, **`F1 = 0.9398`**, and **`ROC-AUC = 0.9685`** on held-out spatial blocks.
- **Doppler-Compensated AIS Correlation Stress Test:** Over the `99` verified real SAR hulls (with controlled moving-target azimuth Doppler shifts and `8%` spoofed ghost AIS pings):

| Matching Strategy | Dark-Vessel Precision | Dark-Vessel Recall | Dark-Vessel F1 | False-Dark Rate (↓) | Spoof-Ping Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Nearest-Neighbor (Uncompensated)** | 0.2319 | 0.8889 | 0.3678 | 0.6543 | 0.1356 |
| **Doppler-Compensated Hungarian** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **1.0000** |

| SAR CFAR vs. Dual-Pol CNN | Dark-Vessel AIS Correlation |
| :---: | :---: |
| ![SAR Vessel Detection](outputs/mumbai_arabian_sea/figures/02_sar_cfar_vs_cnn_vessels.png) | ![SAR-AIS Correlation](outputs/mumbai_arabian_sea/figures/03_dark_vessel_ais_correlation.png) |

---

## 3. OCM-3 Spectroscopy, Physics-Constrained Unmixing & Slick Physics Gate

- **Unmixing vs. Official ISRO `L2C-CHL` & `L2C-TSM` (Held-Out Test Blocks):**

| Unmixing Engine | Recon RMSE (↓) | SAD (rad, ↓) | Max CHL Pearson `r` | Max CHL Spearman `ρ` | Max TSM Pearson `r` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VCA + FCLS** *(Simplex Classical)* | **0.00016** | **0.1064** | **0.777** (`R² = 0.604`) | **0.750** | **0.155** |
| **PhysicsUnmixingAE** *(Softmax ANC+ASC)* | 0.00064 | 0.4396 | -0.516 (`R² = 0.267`) | -0.385 | 0.144 |

- **Spectral Anomaly & Oil-Slick Physics Gate:**
  - Mumbai OCM-3 anomaly ROC-AUC: **`RX = 0.8162`**, **`ACE = 0.8731`**, **`AE Reconstruction = 0.7584`**.
  - On Mumbai, `2` SAR dark-spot depressions passed both the Bragg wind-calm gate and OCM-3 algal/FLH gate as verified pollution alerts; on Andaman (`42` dark spots), the Bragg gate rejected **`31` low-wind calm-sea lookalikes**, retaining **`11` verified slick alerts**.

| Continuum Removal & Marine Indices | Unmixing vs. ISRO CHL / TSM | Multi-Sensor Oil-Slick Gate |
| :---: | :---: | :---: |
| ![OCM-3 Spectroscopy](outputs/mumbai_arabian_sea/figures/04_ocm3_continuum_and_indices.png) | ![Spectral Unmixing](outputs/mumbai_arabian_sea/figures/05_spectral_unmixing_vs_isro_gt.png) | ![Slick Gate](outputs/mumbai_arabian_sea/figures/06_multimodal_oil_slick_gate.png) |

---

## 4. Spectral-Spatial Transformer, Band Pruning & ONNX Edge Deployment

- **Onboard Downlink Compression Ablation (`MaritimeSpectralTransformer`):**

| Band Subset | Selected Wavelengths (nm) | Test Accuracy | Kappa (`κ`) | Macro F1 |
| :--- | :--- | :---: | :---: | :---: |
| **All 10 Bands** | `412–710` nm | 91.50% | 0.8298 | 0.9141 |
| **Top-8 Learned** | `412, 443, 490, 510, 555, 566, 620, 670` | **91.60%** | **0.8319** | **0.9152** |
| **Top-6 Learned** *(40% bandwidth cut)* | `412, 443, 490, 510, 555, 620` | **91.56%** | **0.8300** | **0.9145** |
| **Top-6 Uniform** *(baseline)* | `412, 443, 510, 566, 670, 710` | 58.58% | 0.2265 | 0.5814 |
| **Top-4 Learned** | `412, 443, 490, 510` | 43.45% | 0.0111 | 0.3770 |

- **ONNX Runtime CPU Edge Benchmark (`<= 0.02` F1 Drift Guardrail):**

| Model | Runtime | Mean Latency (ms) | Throughput (FPS) | Size (KB) | F1 | `|Δ F1|` | Guardrail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DualPolVesselCNN` | PyTorch FP32 | 0.77 | 1,300 | — | 0.9398 | — | baseline |
| `DualPolVesselCNN` | **ONNX FP32** | **0.13** | **7,886** | 164.9 | 0.9398 | **0.00000** | **PASS** |
| `DualPolVesselCNN` | ONNX INT8 | 0.77 | 1,293 | **54.7** | 0.9398 | **0.00000** | **PASS** |
| `MaritimeSpectralTransformer` | PyTorch FP32 | 1.08 | 924 | — | 0.9141 | — | baseline |
| `MaritimeSpectralTransformer` | ONNX FP32 | 0.53 | 1,871 | 222.9 | 0.9141 | **0.00000** | **PASS** |
| `MaritimeSpectralTransformer` | **ONNX INT8** | **0.36** | **2,764** | **139.1** | 0.9148 | **0.00063** | **PASS** |

| Differentiable Band Selection Ablation | ONNX CPU Edge Benchmark |
| :---: | :---: |
| ![Band Selection](outputs/mumbai_arabian_sea/figures/07_band_selection_and_transformer.png) | ![ONNX Benchmark](outputs/mumbai_arabian_sea/figures/08_onnx_edge_benchmark.png) |

---

## 5. Zero-Shot Held-Out Transfer: Andaman & Nicobar / Malacca Approach

Applying the Mumbai-trained checkpoints directly to **`andaman_malacca`** (`2,473.84 km²` joint valid ocean) with **zero retraining**:
- **SAR Fleet & Slick Gate:** `17` `OS-CFAR` candidates, `8` `DualPolVesselCNN`-verified vessels, and `31 / 42` low-wind SAR dark spots filtered by the Bragg gate (`11` verified slick alerts).
- **Zero-Shot Unmixing & Anomaly Detection:** `PhysicsUnmixingAE` achieved **`SAD = 0.0526 rad`** and correlated strongly with official ISRO Andaman `L2C-CHL` (**`pearson_r = 0.831`, `spearman_rho = 0.915`, `R² = 0.691`**) and `L2C-TSM` (`pearson_r = -0.801`); `RX AUC = 0.7394`.
- **Coastal Regime Domain Shift (Honest Limitation):** Zero-shot `MaritimeSpectralTransformer` regime accuracy drops from `91.50%` (turbid Case-2 Mumbai shelf) to **`33.22%` (`Macro F1 = 0.2884`)** in oligotrophic Andaman waters due to per-scene quantile normalization shifting spectral baselines across biomes.

![Andaman Zero-Shot MDA Panel](outputs/andaman_malacca/figures/09_andaman_zeroshot_mda_panel.png)

---

## 6. Methodological Scope & Honest Limitations

1. **AIS & Scatterometer API Availability:** `Novasar-1_AIS` returned `HTTP 500` on Bhoonidhi and `EOS-06_SCAT_2B` had no `Online="Y"` granules; consequently, AIS dark-vessel correlation is evaluated as a controlled Doppler/AIS-dropout stress test over the real Mumbai SAR vessel fleet, and wind-calm gating relies on calibrated SAR ocean $\sigma^0_{\text{HH}}$.
2. **OCM-3 `L2C-RRS` Band Count:** NRSC's `L2C-RRS` NetCDF delivers the `10` ocean-color bands (`412–710 nm`) and omits the `3` NIR atmospheric-correction bands (`780, 870, 1010 nm`).

---

## 7. Repository Structure & Quickstart

```text
8_RADAR-HSI/
├── .github/workflows/ci.yml            # GitHub Actions CI (pytest on Python 3.11)
├── configs/default.yaml                # Verified Bhoonidhi IDs, UTM grids, CFAR/spectral/ONNX params
├── src/
│   ├── config.py                       # YAML loader & deterministic seeding
│   ├── data/
│   │   ├── bhoonidhi.py                # Bhoonidhi STAC client (Online="Y" CQL2, polite backoff, Range resume)
│   │   ├── ingest.py                   # Windowed EOS-04 SAR calibration + OCM-3 NetCDF UTM reprojection
│   │   └── synthetic.py                # Synthetic maritime scene generator & stratified 5x5 macro-blocks
│   ├── radar/
│   │   ├── cfar.py                     # Dual-Pol CA/OS-CFAR vessel detector + Bragg wind-calm gate
│   │   ├── vessel_cnn.py               # DualPolVesselCNN (~45K params) trainer & chip builder
│   │   └── ais_fusion.py               # Azimuth Doppler shift + Hungarian AIS dark-vessel benchmark
│   ├── spectral/
│   │   ├── spectroscopy.py             # Local moving-window destriping, continuum removal, FLH & turbidity
│   │   ├── unmixing.py                 # VCA+FCLS vs. PhysicsUnmixingAE + ISRO CHL/TSM validation
│   │   └── anomaly.py                  # RX, ACE, AE reconstruction anomaly + multi-sensor slick gate
│   ├── models/spectral_transformer.py  # MaritimeSpectralTransformer + differentiable band selector
│   ├── deploy/onnx_bench.py            # FP32/INT8 ONNX export & <= 0.02 F1 drift guardrail
│   ├── viz/diagnostics.py              # 9 publication figures (300 DPI) + QGIS GeoJSON/GeoTIFF exporter
│   └── pipeline.py                     # End-to-end orchestration & Markdown/JSON reporting
├── tests/                              # 16 self-contained pytest unit tests
├── outputs/                            # Figures, QGIS GeoJSON/GeoTIFFs, and reports
├── main.py                             # Unified CLI
├── Makefile
└── pyproject.toml
```

```bash
pip install -r requirements.txt

# Configure Bhoonidhi credentials (copy .env.example -> .env)
cp .env.example .env

# Run full Mumbai pipeline (download -> ingest -> radar -> spectral -> transformer -> onnx -> reports)
python main.py all

# Run zero-shot transfer on Andaman & Nicobar / Malacca Approach
python main.py aoi --name andaman_malacca

# Run self-contained unit tests (no raw satellite downloads required)
pytest
```
