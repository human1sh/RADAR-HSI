# RADAR-HSI v2.0 Operational Maritime Brief — Mumbai / JNPT & Western Naval Command (WNC)

- **Command / Coast:** Western Naval Command (WNC) (`WEST` Coast)
- **Port Role:** `civil_military` | **CRS:** `EPSG:32643` | **BBox:** `[72.2, 18.5, 73.2, 19.4]`
- **Sovereign Sensor Mode:** `dual_sensor` (100% ISRO EOS-04 SAR + EOS-06 OCM-3 + ResourceSat-2A LISS-4)

## 1. Defence / Maritime Domain Awareness (MDA) Summary
- **Verified SAR Vessel Hulls:** `141`
- **Unmatched Dark Vessels (Doppler-Compensated Hungarian):** `0`
- **AIS Kinematic Spoofing Alerts (Joseph-Form Kalman):** `1` (PSD failures: `0`)
- **Offshore Ship-to-Ship (STS) Transfer Clusters:** `5`

## 2. Coastal EO & Pollution Gate Summary
- **Verified Multi-Sensor Oil-Slick Alerts:** `0`
- **Cross-Biome Spectral Transformer (Physics-Invariant):** `0.8534`

## 3. Sovereign SAR → LISS-4 (5.8 m) Tip-and-Cue Tasking
- **Priority Optical Cue Chips Generated:** `5` (`2500 m × 2500 m`)
- **Total Cue Footprint vs. Ocean Area:** `31.25 km²` / `3255.41 km²` (**`99.04%` optical downlink savings**)

| Rank | Primary Alert | Priority Score | Center (Lon, Lat) | Reason |
| :---: | :--- | :---: | :---: | :--- |
| #1 | `sts_transfer` | 6.84 | `72.3838, 18.8933` | Offshore STS pair (247 m sep, 0 dark) |
| #2 | `sts_transfer` | 6.79 | `72.2836, 18.7839` | Offshore STS pair (347 m sep, 0 dark) |
| #3 | `sts_transfer` | 6.64 | `72.5227, 18.8887` | Offshore STS pair (234 m sep, 0 dark) |
| #4 | `sts_transfer` | 6.58 | `72.5007, 18.9746` | Offshore STS pair (327 m sep, 0 dark) |
| #5 | `sts_transfer` | 6.52 | `72.3760, 18.7378` | Offshore STS pair (162 m sep, 0 dark) |
