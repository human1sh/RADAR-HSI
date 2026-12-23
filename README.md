# RADAR-HSI — Radar Anomaly, Dark-vessel & AIS Reconnaissance · Maritime Interdiction Tasking

> *Naming note:* The repository slug `RADAR-HSI` is retained for link stability. Legacy `EOS-06 OCM-3` hyperspectral/ocean-colour modules (`src/spectral/`), `SSDD` clutter benchmarks, and synthetic data generators have been removed so the codebase focuses strictly on **Space → Air → Sea maritime interdiction tasking**.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/) [![Case Study](https://img.shields.io/badge/Case%20Study-human1sh.github.io-d4953a.svg)](https://human1sh.github.io/projects/radar-hsi/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-FP32%20%2B%20INT8%20Guardrail-005ced.svg)](https://onnxruntime.ai/)
[![CI](https://github.com/human1sh/RADAR-HSI/actions/workflows/ci.yml/badge.svg)](https://github.com/human1sh/RADAR-HSI/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B17-89.7x%20CFAR%20%7C%20ORT-00599C.svg)](cpp/src/radar_hsi_engine.cpp)
[![Release: v3.0](https://img.shields.io/badge/release-v3.0-blue.svg)](https://github.com/human1sh/RADAR-HSI/releases/tag/v3.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Modelled on iDEX DISC 14, PS 82** *(Indian Coast Guard — Maritime Security Analytics Software with AI/ML)*. This prototype addresses wide-area dual-pol SAR detection, `LISS-4` tip-and-cue tasking, behavioral AIS anomaly triage (loitering, STS, dark gaps), ranked Vessels-of-Interest (VOI) queues with evidence strings, `< 5 KB` target tasking packets, and indexed SQLite WAL track storage. It does **not** cover voice transcription, document search, ocean-colour classification, or live EO camera tasking.
>
> **Evaluation honesty notice (`v3.0`):** `DualPolVesselCNN` scores below (`0.9685` ROC-AUC / `100%` precision) reflect **agreement with brightness/CFAR rules and synthetic ships**, and the AIS correlation F1 (`1.000`) is a **controlled simulation** (real historical AIS was unavailable on Bhoonidhi). Independent evaluation on externally labelled data (e.g., `xView3-SAR` or hand-labelled `EOS-04`) is the next planned milestone.

**RADAR-HSI** (**R**adar **A**nomaly, **D**ark-vessel & **A**IS **R**econnaissance — **H**yperspectral **S**ea **I**ntelligence) is a 100% Indian, multi-sensor **Maritime Domain Awareness (MDA)** and **coastal ocean-color spectroscopy** pipeline modeled after the Indian Navy's **Information Fusion Centre – Indian Ocean Region (IFC-IOR)** workflow. It fuses **ISRO EOS-04 Dual-Pol C-Band SAR (`MRS L2B`, `HH/HV`, `18 m` -> `20 m` UTM grid)** with **ISRO EOS-06 Oceansat-3 10-Band VNIR Spectroscopy (`OCM-3 L2C-RRS`, `412–710 nm`, `360 m`)** and official ISRO **`L2C-CHL` / `L2C-TSM`** geophysical products across **Mumbai / Arabian Sea (Western Naval Command)** and zero-shot over **Andaman & Nicobar / Malacca Approach (ANC)**.

- **iDEX Open Challenge Proposal (Space → Air → Sea Interdiction Tasking):** [docs/IDEX_OPEN_CHALLENGE_PROPOSAL.md](docs/IDEX_OPEN_CHALLENGE_PROPOSAL.md) — Unclassified working prototype fusing wide-area SAR, real GFW v3 Indian AIS anomalies, and approximate public corridors into `< 5 KB` (`937–1,051 B`) tasking packets and an air-gapped FastAPI + Leaflet SQLite WAL dashboard. Unbiased contiguous `8×8` (`1,677.72 km²`) real `xView3-SAR` val swath (`n=132` GT): baseline tile-wide MAD **`P=0.610 [0.499, 0.712]`**, **`R=0.356`**, **`F1=0.450`**, **`1.79 FA/100 km²`** (`60.1× ↓` vs raw CFAR `107.59`). After diagnosing that 14/18 missed `≥100 m` hulls sat in coastal/harbor tiles where land inflated tile-wide MAD, label-free **`64×64` block-local trimmed MAD** (`scripts/eval_xview3_landmask_ablation.py`, zero CNN retraining) lifts **Stage-1 recall `0.386 → 0.705` (`≥100 m`: `2/18 → 11/18`)** and **end-to-end `R=0.356 → 0.591`, `F1=0.450 → 0.565` (`≥100 m`: `2/18 → 9/18`)** at `P=0.542`, `3.93 FA/100 km²`. Run: `python3 main.py demo && python3 main.py serve`.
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

## 2. Dual-Pol SAR Vessel Detection (Rule-Agreement) & Simulated AIS Stress Test (`mumbai_arabian_sea`)

> *Caution:* Because independently labelled `EOS-04` vessel chips were unavailable, `src/radar/vessel_cnn.py` trains on CFAR/brightness rule labels plus synthetic vessels, and `src/radar/ais_fusion.py` generates simulated AIS pings with the same Doppler shift the matcher removes. Treat the numbers below as **internal sanity/stress-test checks**, not real-world operational accuracy.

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

## 6. v2.0 Sovereign Any-Port Dual-Use Maritime ISR & `C++17` Edge Engine

**RADAR-HSI v2.0** upgrades the static 2-AOI pipeline into a **100% sovereign ISRO (`EOS-04 SAR` + `EOS-06 OCM-3` + `ResourceSat-2A LISS-4`), any-port operational engine** serving civil and military (Naval) ports across **both the West Coast (Arabian Sea), East Coast (Bay of Bengal), and Andaman & Nicobar Command**:

- **Dynamic Port & Seaward Corridor Resolver (`configs/ports.yaml`, `src/data/port_resolver.py`):**
  - Curated 8-port East/West/Island civil & naval registry (`Mumbai/WNC`, `Karwar/INS Kadamba`, `Kochi/SNC`, `Kandla/Mundra`, `Visakhapatnam/ENC`, `Chennai/Kattupalli`, `Paradip`, `Andaman/ANC`) **plus** dynamic `--city "<any Indian coastal city>"` Nominatim geocoding, automatic coastline seaward-corridor projection, auto-UTM EPSG, and inland-city rejection.
  - Live ISRO Bhoonidhi STAC CQL2 discovery (`src/data/bhoonidhi.py`) verified **`mode=dual_sensor` (`20/20` `Online="Y"` granules across all 4 ISRO collections)** for **Karwar**, **Kochi**, **Visakhapatnam**, and **Chennai**.
- **Compiled `C++17 / ONNX Runtime` Deterministic ISR Core (`cpp/src/radar_hsi_engine.cpp`):**
  - Integral-image annular-ring `CA-CFAR`, exact `O(N^2 M)` Hungarian Doppler-AIS solver, and native `C++17` ONNX Runtime inference (`ctest` `1/1 passed`, `ort_enabled=true`).

| Live Sovereign Port Scene | Grid (`H × W`) | Python CFAR | **`C++17` CFAR** | **Speedup** | Interior Trigger Parity | Hungarian Cost Diff | Offshore STS Pairs | `LISS-4` Tip-and-Cue Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mumbai (West Coast, WNC)** | `5040 × 5328` | `54,233 ms` | **`604.5 ms`** | **`89.71×`** | **`100.0%`** (`1e-6` z-diff) | **`0.0`** | **`5`** | **`99.04%`** *(top-1: `99.81%`)* |
| **Andaman (Island, ANC)** | `7182 × 5994` | `65,359 ms` | **`768.0 ms`** | **`85.10×`** | **`100.0%`** (`1e-6` z-diff) | **`0.0`** | `0` | `100.0%` |

- **Defence Maritime ISR Upgrades (`src/radar/tracking.py`, `src/cue/tip_and_cue.py`, `src/viz/tactical_map.py`):**
  - Real AIS CSV/GeoJSON ingestion + **Joseph-form Constant-Velocity Kalman Filter** (`0` PSD failures) + **Mahalanobis kinematic spoofing gate** + **offshore Ship-to-Ship (STS) transfer cluster detector**.
  - **Sovereign SAR → `ResourceSat-2A LISS-4` (`5.8 m`) Tip-and-Cue** priority chip generator + standalone dark-mode **Leaflet `tactical_map.html`**, GeoJSON alert layers, and per-port `MARITIME_BRIEF.md`.

| Sovereign Port Network & LISS-4 Tip-and-Cue | `C++17` CFAR Speedup & Kalman Spoofing Gate |
| :---: | :---: |
| ![Sovereign Ports & Tip-and-Cue](outputs/mumbai_arabian_sea/figures/10_sovereign_ports_and_tip_and_cue.png) | ![C++17 Speedup & Kalman ISR](outputs/mumbai_arabian_sea/figures/11_cpp17_speedup_and_kalman_isr.png) |

---

## 7. Methodological Scope & Honest Limitations

1. **AIS & Scatterometer API Availability:** `Novasar-1_AIS` returned `HTTP 500` on Bhoonidhi and `EOS-06_SCAT_2B` had no `Online="Y"` granules; consequently, v2.0 supports external real AIS CSV/GeoJSON feeds alongside the controlled Doppler/AIS-dropout stress test, and wind-calm gating relies on calibrated SAR ocean $\sigma^0_{\text{HH}}$.
2. **OCM-3 `L2C-RRS` Band Count & Cross-Biome Calibration:** NRSC's `L2C-RRS` NetCDF delivers the `10` ocean-color bands (`412–710 nm`). In v2.0, physics-anchored per-pixel spectral-shape normalization achieves `85.34%` on Mumbai; remaining zero-shot discrepancy on Andaman (`14.05%`) stems from NRSC's official `L2C-TSM` product reporting a `2.18 mg/L` open-ocean baseline on Andaman versus masked `NaN`s on Mumbai's open shelf.

---

## 8. Repository Structure & Quickstart

```text
8_RADAR-HSI/
├── SPEC.md                             # v2.0 sovereign dual-use specification
├── configs/
│   ├── default.yaml                    # Verified Bhoonidhi IDs, UTM grids, CFAR/spectral/ONNX params
│   └── ports.yaml                      # East/West Coast + ANC civil & military port registry
├── cpp/
│   ├── CMakeLists.txt                  # C++17 + ONNX Runtime CMake build & ctest target
│   └── src/radar_hsi_engine.cpp        # Integral-image CFAR, O(N^2 M) Hungarian, native C++17 ORT
├── src/
│   ├── data/{bhoonidhi,ingest,port_resolver,synthetic}.py
│   ├── radar/{cfar,vessel_cnn,ais_fusion,tracking}.py
│   ├── spectral/{spectroscopy,unmixing,anomaly}.py
│   ├── cue/tip_and_cue.py              # Sovereign SAR -> ISRO LISS-4 (5.8 m) tip-and-cue ranker
│   ├── models/spectral_transformer.py  # MaritimeSpectralTransformer + physics-invariant mode
│   ├── deploy/{onnx_bench,cpp_bridge}.py
│   ├── viz/{diagnostics,tactical_map}.py
│   └── pipeline.py
├── tests/                              # 25 self-contained pytest unit tests (v1.0 + v2.0)
└── main.py                             # Unified CLI (ports, port --city, cpp-bench, all, aoi)
```

```bash
pip install -r requirements.txt

# Build C++17 / ONNX Runtime engine & run self-test
cmake -S cpp -B cpp/build && cmake --build cpp/build -j4 && ctest --test-dir cpp/build --output-on-failure

# List registered East/West Coast civil & military ports
python3 main.py ports

# Run sovereign v2.0 dual-use ISR + EO analysis on ANY Indian coastal city/port
python3 main.py port --city "Visakhapatnam"
python3 main.py port --city "Karwar" --ais path/to/ais.csv

# Benchmark C++17 CFAR, Hungarian & ONNX vs. Python on real EOS-04 SAR
python3 main.py cpp-bench --aoi mumbai_arabian_sea

# Launch interactive Command Center web dashboard (http://127.0.0.1:8050)
python3 main.py dashboard --port 8050

# Run all 25 unit tests (no raw satellite downloads required)
pytest -q
```

## Multi-Target Maritime Tracking (`src/radar/mtt_tracker.py`)

Adds a 2D constant-velocity **Kalman + Hungarian (`scipy.optimize.linear_sum_assignment`)** multi-target vessel tracker linking noisy multi-pass SAR/CFAR detections (with clutter false alarms, missed passes, and dark-vessel coasting) into persistent tracks.

- **Reproducible Benchmark (8 vessels, 35% dark, 24 SAR passes, 2 clutter/frame, `dt = 60 s`):**
  - **`MOTA = 0.8587`** · **`IDF1 = 0.9323`** · **`0` ID switches** · **`loc_rmse = 69.12 m`**
- **Verified:** `pytest tests/test_mtt_tracker.py -q` (coasting & ID retention verified).

---

## 9. `v3.0` — PS 82 Behaviour Anomalies, Ranked VOI Queue & `3.5 Lakh` Track Store (`src/radar/voi_engine.py`)

`RADAR-HSI v3.0` adds analyst-auditable maritime triage and scale storage:

- **Behaviour anomaly rules:**
  - `detect_loitering()` — sustained low-speed station-keeping (`<= 1.5 kn`, `<= 500 m` radius, `>= 30 min` dwell).
  - `detect_boundary_crossings()` — ray-casting polygon incursion and entry-event counts for EEZ / IMBL buffer zones.
- **Ranked Vessels-of-Interest (`rank_vessels_of_interest()`):** deterministic risk score (`0–100`, severity `LOW`/`MEDIUM`/`HIGH`/`CRITICAL`) combining dark vessel, AIS spoofing, STS proximity, loitering, boundary crossings, and uncooperative hull length — emitting human-readable `evidence` strings for analyst review.
- **Indexed SQLite WAL Track Store (`MaritimeTrackStore`):** measured directly on a single CPU core (`python3 -m src.radar.voi_engine`):

| Scale Target | Inserted Rows | Ingest Time | Throughput | Top-50 VOI Query (`risk >= 70`) |
| :--- | :---: | :---: | :---: | :---: |
| **PS 82 Target (`3.5 lakh`)** | **`350,000`** | **`2.002 s`** | **`174,804 tracks/s`** | **`0.52 ms`** |

- **Tests:** `34/34` Python tests pass (`pytest -q`, including `tests/test_v3_voi_and_store.py`, `tests/test_v4_real_eval_adapters.py`, and the fixed `test_evict_raw_port_scratch` check) and `1/1` C++17 `ctest` passes (`0.01 s`).

### Reproducible Docker & Real-Data Evaluation Adapters

```bash
# Reproducible C++17 + Python test container
docker build -t radar-hsi:v3 .
docker run --rm radar-hsi:v3

# Run VOI + gap + loitering triage on any real NOAA MarineCadastre / DMA AIS CSV
python3 scripts/eval_real_ais.py --csv path/to/ais_day.csv --out outputs/reports/real_ais_eval.json

# Fetch/evaluate live Global Fishing Watch v3 behavioral events (requires GFW_API_TOKEN in .env)
python3 scripts/eval_gfw_live.py --fetch --out outputs/reports/gfw_live_eval.json

# Score predictions on an independently labelled SAR manifest (xView3-SAR / SSDD / EOS-04)
python3 scripts/eval_external_sar.py --manifest path/to/labels_scores.csv --out outputs/reports/external_sar_eval.json
```

---

## 10. Live Global Fishing Watch v3 Validation (Real Indian Maritime Traffic)

Verified live against the **Global Fishing Watch v3 Events API** (`2026-06-24` → `2026-12-21`, 180-day window, zero API errors) via `scripts/eval_gfw_live.py`:

| Theatre (`bbox`: `W, S, E, N`) | `port_visits` (+) | `loitering` (−) | `encounters` (−) | `ais_gaps` (−) |
| :--- | :---: | :---: | :---: | :---: |
| **Bay of Bengal EEZ** (`80.0, 10.0, 94.0, 21.5`) | 17,127 | 17,101 | **4** | **5** |
| **Arabian Sea EEZ** (`67.0, 8.0, 77.0, 23.0`) | 84,135 | 126,174 | **406** | **4** |
| **Andaman & Malacca Approach** (`91.5, 5.5, 97.5, 14.5`) | 4,786 | 4,356 | 0 | **3** |
| **Total (3 Naval Theatres)** | **106,048** | **147,631** | **410** | **12** |

- **Local VOI & SQLite WAL Ingestion (`outputs/reports/gfw_live_eval.json`):** ingested **`1,416` sampled real event rows** across **`1,009` unique vessels** (`171` `MEDIUM`, `838` `LOW` severity) in **`4.62 ms`** with top-25 VOI query in **`0.283 ms`** (total pipeline `34.7 ms`).
- **Notable real alerts:** `123456004` (`946 min` AIS gap, Bay of Bengal), `416005687 / YUAN MAN` (`10,778 min` AIS gap, Andaman & Malacca approach), and `419506920 / ST FRANCIS` + `419825690 / IMMANUVEL STYPO` (`240 min` STS encounter, Arabian Sea).
- **Port-level checks:** Visakhapatnam (`3,226` port visits, `6` loitering) and Paradip (`3,104` port visits, `4` loitering) saved under `outputs/*/gfw_events_live.json`.
- **Honesty scope:** GFW v3 validates the **AIS behavioral/VOI/track-store pipeline on real traffic**; pixel-level SAR ship evaluation is reported separately in Section 11 below.
- **Deprecated feed:** `aisstream.io` (`src/radar/live_ais.py`) is marked `AISSTREAM_DEPRECATED = True` due to its permanent shutdown on **December 31, 2026 (UTC)**. Use `gfw_client.py` / `eval_gfw_live.py` (GFW v3) or `eval_real_ais.py` (NOAA/DMA CSV) instead.

---

## 11. Independent Human-Labelled SAR Benchmark (`SSDD` Official Test Split)

Evaluated **zero-shot (no training on SSDD)** via `scripts/eval_ssdd.py` on the Apache-2.0 **SSDD** official test split (`dronefreak/SSDD`, `232` SAR images, **`546` human-annotated ship boxes**, **`464` non-overlapping background chips** = `1,010` chips total; `outputs/reports/ssdd_eval.json`):

| Detector (Zero-Shot on SSDD) | Random-Bg AUC / F1 | **Hard-Neg Clutter AUC / F1** | Note |
| :--- | :---: | :---: | :--- |
| **`CA-CFAR` baseline (`z >= 3.0`)** | 0.6563 / 0.4884 | 0.3173 / 0.3585 | Self-masking on large hulls & bright coastal clutter without land mask |
| **`DualPolVesselCNN` (`checkpoints/vessel_cnn.pt`)** | **0.9819 / 0.9239** | **0.8767 / 0.7595** | Zero-shot single-pol `[I, I]` input; drops `−0.105` AUC on brightest non-ship clutter |

- **Manifest & E2E scripts:**
  ```bash
  # Single-command end-to-end verification & operational report
  python3 scripts/run_e2e_demo.py

  # Random-bg & hard-negative bright-clutter SSDD audits
  python3 scripts/eval_ssdd.py --ssdd-dir data/external/ssdd/data --checkpoint checkpoints/vessel_cnn.pt --out outputs/reports/ssdd_eval.json
  python3 scripts/eval_ssdd_fullscene.py --ssdd-dir data/external/ssdd/data --checkpoint checkpoints/vessel_cnn.pt --out outputs/reports/ssdd_hard_neg_eval.json

  # Generate blinded 120-chip human review sheet for native EOS-04 labelling
  python3 scripts/build_eos04_review_sheet.py --scene data/processed/mumbai_arabian_sea/scene.npz
  ```
- **Honest scope caveat:** SSDD distributes 8-bit grayscale imagery (RadarSat-2 / TerraSAR-X / Sentinel-1), not calibrated dual-pol `EOS-04` dB GeoTIFFs, and chip-level AUC (`pos mean=0.472`, `random neg=0.147`, `hard neg=0.247`) is easier than full-scene harbour `mAP@50`. Native hand-labelled `EOS-04` evaluation (using `eos04_review_sheet.png` + `eos04_manual_labels_template.csv`) remains open; calibrated dual-pol `xView3-SAR` results follow in Section 12.

---

## 12. Real Calibrated Dual-Pol `xView3-SAR` Validation (`590dd08f71056cacv`)

Evaluated **zero-shot (zero fine-tuning, zero simulation)** via `scripts/eval_xview3.py` on a real `1.31 GB` calibrated Sentinel-1 dual-pol validation scene (`VV_dB.tif` + `VH_dB.tif`, **`432` real vessels**, **`200` real fixed platforms/rigs**, **`400` open-ocean background chips**, **`251` manual dark vessels**, **`181` AIS-matched vessels**; `outputs/reports/xview3_eval.json`):

| Real `xView3-SAR` Task | `CA-CFAR` (Dual-Pol `VH` Ring) | `DualPolVesselCNN` Zero-Shot (`EOS-04 → S1`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Vessel vs Ocean Background (AUC)** | **`0.9825`** | `0.7586` | Calibrated `VH_dB` CFAR excels at ocean detection |
| **Vessel vs Fixed Structures (AUC)** | `0.3807` | **`0.6705`** | `+0.290` AUC: spatial CNN rejects bright rigs/platforms |
| **Real Dark-Vessel Recall (`manual`, no AIS)** | **`84.86%`** (`n=251`) | `56.57%` | Hybrid CFAR catches small dark boats missed zero-shot |
| **Real AIS-Matched Recall (`ais/manual`)** | `61.33%` (`n=181`) | **`82.87%`** | CNN strongly captures larger AIS-transmitting hulls |

- **Scientific takeaway:** CFAR and `DualPolVesselCNN` are **complementary** on real calibrated dual-pol SAR — CFAR gives **`0.9825` AUC / `84.86%` dark-vessel recall**, while the CNN separates ships from fixed offshore structures (**`0.6705` vs `0.3807` AUC**).

### Real-Data Retraining & Hybrid `CFAR + CNN` Fusion (`scripts/train_xview3_cnn.py`)

Trained `DualPolVesselCNN` directly on **real calibrated dual-pol `xView3-SAR`** scene `b1844cde847a3942v` (`494` real ships + `226` real fixed rigs + `500` ocean bg = `1,220` chips, zero synthetic labels, zero manual effort) and evaluated **disjoint held-out** on `590dd08f71056cacv` (`checkpoints/vessel_cnn_xview3.pt`, `outputs/reports/xview3_trained_eval.json`):

| Model / Fusion (`590dd08f71056cacv`) | Vessel vs Ocean AUC / F1 | Vessel vs Fixed Rig AUC / F1 | Real Dark Recall (`n=251`) | AIS-Matched Recall (`n=181`) |
| :--- | :---: | :---: | :---: | :---: |
| **`CA-CFAR` baseline (`VH_dB` ring)** | `0.9825` / `0.8560` | `0.3807` / `0.6864` | **`84.86%`** | `61.33%` |
| **`DualPolVesselCNN` (old `EOS-04` zero-shot)** | `0.7586` / — | `0.6705` / — | `56.57%` | `82.87%` |
| **`DualPolVesselCNN` (real `xView3`-trained)** | **`0.9875`** / `0.7568` | **`0.8139` / `0.7316`** | `51.79%` | `73.48%` |
| **`Hybrid 50/50 (CFAR + xView3 CNN)`** | **`0.9993` / `0.8866`** | `0.6573` / `0.7304` | **`80.48%`** | **`78.45%`** |

- **3-Way Blind Test Split (`2899cfb18883251bt`, 100% untouched — zero retraining, zero epoch re-selection):** evaluated frozen epoch-14 `checkpoints/vessel_cnn_xview3.pt` on `124` real AIS vessels + `30` real fixed rigs + `400` ocean bg chips (`outputs/reports/xview3_blind_test_eval.json`). **Headline hard task (ship vs fixed rig, `n=30` rigs): `DualPolVesselCNN` alone achieves `0.7051` AUC** (`+0.499` vs `CA-CFAR` `0.2062`; `Hybrid 50/50` drops to `0.6242`). On the easier ship-vs-open-water task, `Hybrid 50/50` reaches `1.0000` AUC / `1.0000` F1:

| Frozen Model (Blind Test `2899cfb18883251bt`) | Vessel vs Ocean AUC / F1 | Vessel vs Fixed Rig AUC / F1 |
| :--- | :---: | :---: |
| **`CA-CFAR` baseline (`VH_dB` ring)** | `0.9998` / `0.9878` | `0.2062` / `0.8800` |
| **`DualPolVesselCNN` (frozen ep 14)** | **`0.9999`** / `0.9796` | **`0.7051`** / `0.8791` *(+0.499 vs CFAR)* |
| **`Hybrid 50/50 (CFAR + xView3 CNN)`** | **`1.0000` / `1.0000`** | `0.6242` / **`0.8921`** |

  - **Tile-Sampled Evaluation (`scripts/eval_xview3_fullscene.py` → `outputs/reports/xview3_fullscene_eval.json`):** *(Note: 50–75% of tiles are centered on labelled vessels/rigs, so precision and FA/100 km² are **tile-sampled**, not unbiased scene-wide rates.)* End-to-end `512×512` tiled `CA-CFAR (z ≥ 5.5)` proposals → frozen `DualPolVesselCNN` (`thr = 0.5`) → greedy point matching (`r = 12 px`, `10 m/px`):

| Scene (`48` tiles, `1,258.3 km²` each) | Pipeline | Precision | Recall | F1 | FA / `100 km²` | TP / FP / FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`590dd08f71056cacv`** (`89` vessels, `86` rigs) | `CA-CFAR` only | `0.097` | **`0.539`** | `0.165` | `35.37` | `48 / 445 / 41` |
| **`590dd08f71056cacv`** (`89` vessels, `86` rigs) | **`CFAR + CNN`** | **`0.342`** (`3.5×`) | `0.292` | **`0.315`** (`1.9×`) | **`3.97`** (`8.9× ↓`) | `26 / 50 / 63` |
| **`2899cfb18883251bt`** *(ocean FA stress test, 0 GT in CSV)* | `CA-CFAR` only | — | — | — | `44.43` | `0 / 559 / 0` |
| **`2899cfb18883251bt`** *(ocean FA stress test, 0 GT in CSV)* | **`CFAR + CNN`** | — | — | — | **`1.35`** (`32.9× ↓`) | `0 / 17 / 0` |

  - **Threshold sweep (`scripts/tune_xview3_fullscene.py` → `outputs/reports/xview3_fullscene_sweep.json`):** Sweeping `cfar_z ∈ [4.0..5.5]` × `cnn_thr ∈ [0.0..0.50]` on `590dd08f71056cacv` confirmed `z = 5.5, cnn >= 0.50` was the best F1 point (`0.315`) for the old GT-chip-only CNN.
  - **CFAR-Proposal + Hard-Negative Retraining (`scripts/retrain_xview3_proposals.py` → `checkpoints/vessel_cnn_xview3_proposals.pt`, `outputs/reports/xview3_proposal_retrain.json`):** Mined `2,968` real CFAR proposals (`151` pos vessels, `2,817` hard negatives) across `2,516.6 km²` of train scene `b1844cde847a3942v`, fine-tuned `DualPolVesselCNN` (`BCEWithLogitsLoss`, weighted), selected `z = 5.5, thr = 0.6` strictly on val (`590dd08f71056cacv`), and evaluated **100% blind** on `2899cfb18883251bt` (`train.csv` GT):

| Split *(tile-sampled, `1,258.3 km²` each)* | Pipeline | Precision (95% Wilson CI) | Recall (95% Wilson CI) | F1 | FA / `100 km²` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **VAL** (`590dd08f71056cacv`, `143` GT) | `CFAR` only | `0.167` `[0.132, 0.210]` | **`0.413`** `[0.335, 0.495]` | `0.238` | `23.37` |
| **VAL** (`590dd08f71056cacv`, `143` GT) | `OLD CNN` (GT chips) | `0.383` `[0.284, 0.492]` | `0.217` `[0.157, 0.291]` | `0.277` | `3.97` |
| **VAL** (`590dd08f71056cacv`, `143` GT) | **`NEW CNN` (proposals + hard neg)** | **`0.646`** `[0.525, 0.751]` | `0.294` `[0.225, 0.373]` | **`0.404`** | **`1.83`** (`12.8× ↓` vs CFAR) |
| **BLIND TEST** (`2899cfb18883251bt`, `30` GT) | `CFAR` only | `0.191` `[0.137, 0.260]` | **`1.000`** `[0.886, 1.000]` | `0.321` | `10.09` |
| **BLIND TEST** (`2899cfb18883251bt`, `30` GT) | `OLD CNN` (GT chips) | `0.514` `[0.356, 0.670]` | `0.600` `[0.423, 0.754]` | `0.554` | **`1.35`** |
| **BLIND TEST** (`2899cfb18883251bt`, `30` GT) | **`NEW CNN` (proposals + hard neg)** | `0.537` `[0.387, 0.679]` | `0.733` `[0.556, 0.858]` | `0.620` | `1.51` (`6.7× ↓` vs CFAR) |

  - **Key takeaway & uncertainty caveat:** On validation (`143` GT), proposal retraining raises precision cleanly (`0.167 → 0.383 → 0.646`, cutting FA `12.8×` vs CFAR). On the small blind test (`30` GT), the step from `OLD CNN` (`18/30`, `F1 = 0.554`) to `NEW CNN` (`22/30`, `F1 = 0.620`) is only **+4 extra detections** with heavily overlapping 95% Wilson CIs — **not** a statistically conclusive improvement over the old CNN. Tiles are vessel/rig-biased (not full contiguous swaths); real historical AIS and hand-labelled `EOS-04` transfer remain unproven.

- **Automated Mumbai `EOS-04` bbox GFW v3 cross-check (`outputs/mumbai_arabian_sea/gfw_events_live.json`):** `22,352` port visits, `3,624` loitering, `2` STS encounters (`0` API errors).
- **Reproduce:**
  ```bash
  python3 scripts/train_xview3_cnn.py \
    --train-dir data/external/xview3/train \
    --train-csv data/external/xview3/validation.csv \
    --val-scene-dir data/external/xview3/590dd08f71056cacv \
    --val-scene-id 590dd08f71056cacv \
    --val-csv data/external/xview3/validation.csv \
    --ckpt-out checkpoints/vessel_cnn_xview3.pt \
    --out outputs/reports/xview3_trained_eval.json
  ```

---

## What a Hiring Team Can Reuse Tomorrow
- **Native Engine & API:** `cpp/src/radar_hsi_engine.cpp` (`89.7×` CFAR/ORT), `src/fusion/dashboard.py` (FastAPI + SQLite WAL, `POST /api/feedback` with `DISMISS_FA` hard-negative export via `FusionStore.export_hard_negatives()`).
- **Operational Modules:** `src/radar/cfar.py::block_local_trimmed_mad_cfar()` (coastal-clutter fix: S1 `R: 0.386 → 0.705`, `F1: 0.450 → 0.565`, zero retrain), `src/radar/ais_association.py` (4-state uncertainty-aware association: `MATCHED_AIS`, `UNMATCHED_SAR_NO_AIS`, `AIS_ONLY_NO_SAR`, `AMBIGUOUS_REVIEW`), and `src/fusion/tasking_packet.py` (`< 5 KB` versioned JSON + `to_cot_xml()`).
- **Verified Benchmarks:** `outputs/reports/xview3_swath_eval.json`, `outputs/reports/xview3_miss_diagnosis.json`, `outputs/reports/xview3_landmask_ablation.json`, and `outputs/reports/xview3_multiswath_eval.json` (**5 non-overlapping swaths across 2 real scenes, `8,388.6 km²`, `n=293` GT:** `baseline_tile_mad` achieves **`P=0.645, R=0.478 [0.421, 0.535], F1=0.549, 0.92 FA/100 km²`**; `block_local_mad` lifts **Stage-1 `R: 0.539 → 0.816 [0.767, 0.856]`** and **Stage-2 `R: 0.478 → 0.679`**, but drops `P=0.289, F1=0.405, 5.84 FA/100 km²` without retraining/recalibrating the CNN on its proposals).
