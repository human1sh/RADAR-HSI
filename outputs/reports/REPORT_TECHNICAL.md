# RADAR-HSI Technical Ablation & Verification Report

## 1. Sensor Ingestion & Leak-Free Spatial Splits
- **Primary AOI:** `mumbai_arabian_sea` (`EPSG:32643`, SAR `20.0 m`, OCM-3 `360.0 m`, `10` bands `[412.0, 443.0, 490.0, 510.0, 555.0, 566.0, 620.0, 670.0, 681.0, 710.0]` nm).
- **Calibration:** Parsed from `product.xml` (`K_HH = 69.261856 dB`, `K_HV = 69.261856 dB`).
- **Leak-Free Partitioning:** Disjoint `5 × 5` spatial macro-blocks (`60% train / 20% val / 20% test`) with patch guard-band isolation.

## 2. Dual-Pol SAR Vessel Detection & Controlled AIS Stress Test
- **CA-CFAR Detections:** `171` (`5.25` / 100 km²)
- **OS-CFAR Detections:** `141` (`4.33` / 100 km²)
- **DualPolVesselCNN Test Metrics:** Acc `0.9398` | Prec `1.0000` | Rec `0.8864` | F1 `0.9398` | ROC-AUC `0.9685`
- **AIS Correlation Stress Test (Doppler Hungarian vs Naive):** Dark F1 `1.0000` vs `0.3678` | False-Dark `0.0000` vs `0.6543`

## 3. OCM-3 Spectral Unmixing vs. ISRO L2C-CHL & L2C-TSM
| Method | Recon RMSE ↓ | SAD (rad) ↓ | Max CHL Pearson r | Max TSM Pearson r |
| :--- | :---: | :---: | :---: | :---: |
| VCA + FCLS | 0.00016 | 0.1064 | 0.777 | 0.155 |
| PhysicsUnmixingAE | 0.00064 | 0.4396 | -0.516 | 0.144 |

## 4. Spectral Anomaly Detection & Onboard Band-Selection Transformer
- **RX ROC-AUC:** `0.8162` | **Reconstruction AE AUC:** `0.7584` | **ACE AUC:** `0.8731`
- **Spectral-Spatial Transformer (All 10 bands):** Acc `91.50%`, Macro F1 `0.9141`, Kappa `0.8298`
  - **Top-4 Bands:** Learned F1 `0.3770` ([412.0, 443.0, 490.0, 510.0]) vs Uniform F1 `0.4549`
  - **Top-6 Bands:** Learned F1 `0.9145` ([412.0, 443.0, 490.0, 510.0, 555.0, 620.0]) vs Uniform F1 `0.5814`
  - **Top-8 Bands:** Learned F1 `0.9152` ([412.0, 443.0, 490.0, 510.0, 555.0, 566.0, 620.0, 670.0]) vs Uniform F1 `0.3713`

## 5. Edge ONNX Runtime CPU Deployment & Drift Guardrail (`<= 0.02` F1)
| Model | Runtime | Mean (ms) | Size (KB) | F1 | |Δ F1| | Guardrail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| DualPolVesselCNN | PyTorch FP32 | 0.77 | — | 0.9398 | — | baseline |
| DualPolVesselCNN | ONNX FP32 | 0.13 | 164.9 | 0.9398 | 0.00000 | True |
| DualPolVesselCNN | ONNX INT8 | 0.77 | 54.7 | 0.9398 | 0.00000 | True |
| MaritimeSpectralTransformer | PyTorch FP32 | 1.08 | — | 0.9141 | — | baseline |
| MaritimeSpectralTransformer | ONNX FP32 | 0.53 | 222.9 | 0.9141 | 0.00000 | True |
| MaritimeSpectralTransformer | ONNX INT8 | 0.36 | 139.1 | 0.9148 | 0.00063 | True |

## 6. Methodological Scope & Honest Limitations
- `Novasar-1_AIS` returned HTTP 500 on Bhoonidhi and `EOS-06_SCAT_2B` had no `Online=Y` granules; therefore, AIS correlation is evaluated as a controlled Doppler/AIS-dropout stress test anchored on the real Mumbai SAR fleet, and wind-calm gating relies on calibrated SAR ocean σ0_HH.
- `EOS-06 OCM-LAC L2C-RRS` supplies the 10 ocean-color bands (`412–710 nm`); atmospheric correction NIR bands (`780, 870, 1010 nm`) are omitted by NRSC in L2C-RRS.

## 7. Zero-Shot Held-Out Naval Hub (`andaman_malacca`)
- Verified Vessels: `8` | PhysicsAE SAD: `0.0526 rad` | CHL r: `0.831` | TSM r: `-0.801` | Transformer Acc: `33.22%` (Macro F1 `0.2884`).
