# RADAR-HSI v2.0 Operational Maritime Brief — Kochi / Cochin Port & Southern Naval Command (SNC)

- **Command / Coast:** Southern Naval Command (SNC) (`WEST` Coast)
- **Port Role:** `civil_military` | **CRS:** `EPSG:32643` | **BBox:** `[75.6, 9.5, 76.45, 10.4]`
- **Sovereign Sensor Mode:** `dual_sensor` (100% ISRO EOS-04 SAR + EOS-06 OCM-3 + ResourceSat-2A LISS-4)

## 1. Defence / Maritime Domain Awareness (MDA) Summary
- **Verified SAR Vessel Hulls:** `55`
- **Unmatched Dark Vessels (Doppler-Compensated Hungarian):** `0`
- **AIS Kinematic Spoofing Alerts (Joseph-Form Kalman):** `1` (PSD failures: `0`)
- **Offshore Ship-to-Ship (STS) Transfer Clusters:** `1`

## 2. Coastal EO & Pollution Gate Summary
- **Verified Multi-Sensor Oil-Slick Alerts:** `0`
- **Cross-Biome Spectral Transformer (Physics-Invariant):** `0.1431`

## 3. Sovereign SAR → LISS-4 (5.8 m) Tip-and-Cue Tasking
- **Priority Optical Cue Chips Generated:** `1` (`2500 m × 2500 m`)
- **Total Cue Footprint vs. Ocean Area:** `6.25 km²` / `294.86 km²` (**`97.88%` optical downlink savings**)

| Rank | Primary Alert | Priority Score | Center (Lon, Lat) | Reason |
| :---: | :--- | :---: | :---: | :--- |
| #1 | `sts_transfer` | 6.46 | `76.0517, 9.7591` | Offshore STS pair (151 m sep, 0 dark) |
