# IFC-IOR Maritime Domain Awareness Brief (RADAR-HSI)

> **100% Indian ISRO Space Assets:** `EOS-04 Dual-Pol C-Band SAR (MRS L2B)` + `EOS-06 Oceansat-3 10-Band VNIR Spectroscopy (OCM-3 L2C-RRS/CHL/TSM)`

## 1. Western Naval Command — Mumbai / Arabian Sea Approach
- **Valid Joint Ocean Area Audited:** `3255.4 km²` (`30.3%` SAR-OCM overlap)
- **Surface Fleet Detection (`EOS-04 HH/HV`):** `OS-CFAR` flagged `141` candidates; `DualPolVesselCNN` verified **`99`** vessel hulls (`Test F1 = 0.940`, `ROC-AUC = 0.969`).
- **Dark-Vessel Correlation Stress Test:** Over the verified fleet, Doppler-Compensated Hungarian matching achieved **Dark-Vessel F1 = `1.000`** (False-Dark Rate `0.000`) vs. Naive Nearest-Neighbor F1 = `0.368`.
- **Oil Slick & Coastal Pollution Physics Gate:** Out of `2` SAR dark-spot depressions, the Bragg low-wind gate filtered `0` calm-sea patches and OCM-3 chlorophyll/FLH spectroscopy filtered `0` biogenic algal lookalikes, leaving **`2` verified pollution alert(s)**.

## 2. Andaman & Nicobar Command — Malacca Approach (Zero-Shot Transfer)
- **Valid Joint Ocean Area Audited:** `2473.8 km²`
- **Zero-Shot Surface Fleet:** `8` verified vessel hulls (`17` OS-CFAR candidates).
- **Zero-Shot Slick Gate:** `11` verified pollution alert(s) out of `42` dark spots.
- **Zero-Shot Coastal Regime Accuracy:** `33.22%` (`Macro F1 = 0.288`).

## 3. Tactical GIS Deliverables (QGIS-Ready)
- `vessels.geojson`, `dark_vessel_alerts.geojson`, `slick_alerts.geojson`
- `unmixing_abundances.tif`, `rx_anomaly.tif`
