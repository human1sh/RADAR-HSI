# Project Specification: RADAR-HSI v2.0 — Sovereign Any-Port Dual-Use Maritime ISR & Coastal EO Engine

## 1. Objective & Scope
- **Goal**: Upgrade `8_RADAR-HSI` from a static 2-AOI research pipeline into a **100% sovereign ISRO, dynamic any-port Dual-Use Maritime ISR (Defence) & Coastal Spectroscopy (EO) operational engine** (`python main.py port --city "<Indian coastal city or naval/civil port>"`), covering **both West Coast (Arabian Sea) and East Coast (Bay of Bengal) civil and military ports** plus **Andaman & Nicobar Command**, accelerated by a deterministic **`C++17 / ONNX Runtime`** core.
- **Success Criteria**:
  1. **100% Sovereign ISRO Sensor Stack**: Zero Sentinel/Copernicus/commercial foreign EO dependencies — exclusively **ISRO EOS-04 SAR (`MRS L2B`, `HH/HV`, `20 m`)**, **ISRO EOS-06 Oceansat-3 (`OCM-3 L2C-RRS/CHL/TSM`, `10-band VNIR 412–710 nm`, `360 m`)**, and **ISRO ResourceSat-2A `LISS-4` (`5.8 m` VNIR)** via **ISRO Bhoonidhi STAC**.
  2. **Dynamic East + West Coast Civil & Military Port Coverage**:
     - Curated dual-use port registry + dynamic `--city "<any Indian coastal city>"` resolver (auto-geocoding, coastline seaward-corridor bbox projection, auto-UTM EPSG, live Bhoonidhi CQL2 `Online="Y"` granule pairing with progressive temporal window `±14d → ±60d` and graceful SAR-only / OCM-only fallback).
     - Live end-to-end verified runs across **>= 4 Indian ports spanning both coasts and civil/military roles** (baseline **Mumbai [WNC/Civil]** + **Andaman [ANC/Military]** + at least 1 new **West Coast** port e.g. **Kochi [SNC/Civil]** or **Karwar [INS Kadamba]** + at least 1 new **East Coast** port e.g. **Visakhapatnam [ENC/Civil]** or **Chennai [Civil/Naval]**).
  3. **Deterministic `C++17` ISR Engine (`cpp/`)**:
     - Compiled `C++17` integral-image `CA-CFAR` / `OS-CFAR` + exact `O(N^3)` azimuth-Doppler Hungarian assignment + native `C++17` ONNX Runtime inference (`DualPolVesselCNN` & `MaritimeSpectralTransformer`).
     - **`>= 10×` speedup** over Python on full `~5000 × 5000` SAR grids, **`0.0` numerical parity drift** on CFAR/Hungarian, **`|ΔF1| <= 0.005`** on ONNX FP32/INT8, and `ctest` + `pytest` passing.
  4. **Zero-Shot Cross-Biome Spectral Generalization Fix**:
     - Eliminate the v1.0 per-scene quantile normalization collapse (`91.50%` Mumbai → `33.22%` Andaman) using physics-anchored reflectance/continuum-removed band-ratio invariants, achieving **`>= 75%` zero-shot regime accuracy** across Case-1 (oligotrophic Andaman/East Coast) and Case-2 (turbid West Coast) waters without retraining.
  5. **Defence Maritime ISR Upgrade (Real AIS + Multi-Epoch Tracking + Spoofing + STS Transfers)**:
     - Support live/archived AIS ingestion (CSV/GeoJSON) alongside controlled stress tests, plus **Joseph-form Constant-Velocity Kalman** multi-pass tracking, **Mahalanobis kinematic spoofing gate**, and **Ship-to-Ship (STS) illicit transfer / offshore loitering** cluster detection.
  6. **Sovereign SAR → `LISS-4` (`5.8 m`) Tip-and-Cue & Interactive Tactical Dashboard**:
     - Prioritize top dark-vessel / STS / oil-slick hotspots from `20 m` SAR into `5.8 m` ISRO `LISS-4` optical cue boxes (**`>= 85%` optical area savings**) and emit a standalone dark-mode **Leaflet/Folium HTML Tactical & EO Situational Map**, GeoJSON layers, and per-port `MARITIME_BRIEF.md`.
  7. **Zero Regressions**: All `16` existing v1.0 `pytest` tests continue to pass untouched alongside new v2.0 test suites.
- **Non-Goals**:
  - No Sentinel-1/2/3 or foreign commercial satellite fallbacks (strictly 100% sovereign ISRO).
  - No inland/landlocked cities (maritime/coastal corridor engine only; non-coastal inputs fail gracefully with a clear diagnostic).
  - No astrodynamics / orbital TLE propagation or live paid AIS API subscriptions (open/local AIS feeds + realistic kinematic simulation only).

---

## 2. Architecture & Data Flow

### Pipeline Overview
```text
CLI: python main.py port --city "<Port / Coastal City>" [--ais tracks.csv] [--cue-liss4]
  │
  ├─► 1. Port & Seaward Corridor Resolver (src/data/port_resolver.py)
  │      ├── Preset Registry (East + West Coast Civil & Naval) OR Nominatim Geocode
  │      ├── Coastline-Aware Seaward BBox Shift (ensures >= 25% offshore approach corridor)
  │      └── Auto-UTM EPSG: 32600 + floor((lon + 180) / 6) + 1
  │
  ├─► 2. Live Sovereign Bhoonidhi STAC Discovery (src/data/bhoonidhi.py)
  │      ├── CQL2 Online="Y" search: EOS-04_SAR-MRS_L2B + EOS-06_OCM-LAC_L2C-{RRS,CHL,TSM}
  │      ├── Temporal-overlap ranker (±14d → ±30d → ±60d) + local granule cache
  │      └── Optional LISS-4 (IRS-R2A_LISS4_FMX) catalog search for Tip-and-Cue
  │
  ├─► 3. Dual-Sensor Ingest & Physics Normalization (src/data/ingest.py, src/spectral/)
  │      ├── EOS-04 HH/HV (20 m UTM, K_cal dB) + OCM-3 10-band Rrs/CHL/TSM (360 m UTM)
  │      └── Physics-Anchored Cross-Biome Features (log-Rrs ratios, continuum-removed depths, FLH)
  │
  ├─► 4. C++17 Deterministic ISR & ONNX Edge Core (cpp/src/radar_hsi_engine.cpp)
  │      ├── Integral-image CA-CFAR / OS-CFAR (20 m dual-pol SAR)
  │      ├── ONNX Runtime DualPolVesselCNN (hull verification) & MaritimeSpectralTransformer
  │      └── O(N^3) Azimuth-Doppler Hungarian AIS Assignment
  │
  ├─► 5. Multi-Epoch Defence ISR & EO Analytics (src/radar/tracking.py, src/spectral/, src/cue/)
  │      ├── Joseph-form CV Kalman Track-to-Track + Mahalanobis Spoofing Gate
  │      ├── Offshore Ship-to-Ship (STS) Proximity & Loitering Cluster Detector
  │      ├── Bragg Wind-Calm + OCM-3 FLH/Algal Oil-Slick Physics Gate + VCA/FCLS + RX/ACE
  │      └── Sovereign SAR → LISS-4 (5.8 m) Priority Tip-and-Cue Tasking Generator
  │
  └─► 6. Operational Deliverables (outputs/<port_slug>/)
         ├── tactical_map.html (interactive Leaflet/Folium dark-mode situational picture)
         ├── geojson/{vessels,dark_vessels,spoof_alerts,sts_clusters,slicks,liss4_cues}.geojson
         ├── MARITIME_BRIEF.md (automated IFC-IOR style port threat & water-quality brief)
         └── metrics.json + diagnostic PNGs
```

### Curated Sovereign Port Registry (`configs/ports.yaml`, Extensible via `--city`)
| Port Slug | Name | Coast / Command | Role | Default UTM |
| :--- | :--- | :--- | :--- | :---: |
| `mumbai_arabian_sea` | Mumbai / JNPT | West Coast (WNC) | Civil + Naval HQ *(Train/Eval)* | `EPSG:32643` |
| `karwar` | Karwar / INS Kadamba | West Coast (WNC) | Military (Project Seabird) | `EPSG:32643` |
| `kochi` | Kochi / Cochin Port | West Coast (SNC) | Civil + Naval HQ | `EPSG:32643` |
| `kandla` | Kandla / Mundra | West Coast (Arabian Sea) | Civil (Major Commercial) | `EPSG:32642` |
| `visakhapatnam` | Visakhapatnam | East Coast (ENC) | Military HQ + Civil | `EPSG:32644` |
| `chennai` | Chennai / Ennore / Kattupalli | East Coast (Bay of Bengal) | Civil + Naval Shipbuilding | `EPSG:32644` |
| `paradip` | Paradip Port | East Coast (Bay of Bengal) | Civil (Eastern Bulk Corridor) | `EPSG:32645` |
| `andaman_malacca` | Port Blair / Malacca Approach | Island Command (ANC) | Military *(Zero-Shot Baseline)* | `EPSG:32646` |

### Core Equations & Algorithms
1. **SAR Azimuth Doppler Displacement & Hungarian Assignment**:
   $$\Delta y_{\text{az}} = -\frac{R_s \cdot v_r}{V_{\text{sat}}}$$
   where $R_s$ is slant range, $v_r$ is radial vessel velocity projected from AIS heading/speed onto SAR look vector, and $V_{\text{sat}} \approx 7500\text{ m/s}$ for EOS-04. Cost matrix $C_{ij} = \|\mathbf{p}^{\text{SAR}}_i - (\mathbf{p}^{\text{AIS}}_j + \Delta\mathbf{p}_{\text{az},j})\|_2$ solved via exact `C++17` Jonker–Volgenant / Hungarian algorithm with gating radius $d_{\max} = 1500\text{ m}$.
2. **Joseph-Form Constant-Velocity Kalman & Kinematic Spoofing Gate**:
   - State $\mathbf{x}_k = [x, y, v_x, v_y]^\top$, covariance update in numerically stable Joseph form:
     $$\mathbf{P}_{k|k} = (\mathbf{I} - \mathbf{K}_k \mathbf{H}) \mathbf{P}_{k|k-1} (\mathbf{I} - \mathbf{K}_k \mathbf{H})^\top + \mathbf{K}_k \mathbf{R}_k \mathbf{K}_k^\top$$
   - AIS spoofing / teleportation flagged when Mahalanobis innovation $d^2_M = \mathbf{y}_k^\top \mathbf{S}_k^{-1} \mathbf{y}_k > \chi^2_{2, 0.999}$ or implied speed $v_{\text{implied}} > 45\text{ knots}$.
3. **Offshore Ship-to-Ship (STS) Transfer Detection**:
   - Flag verified vessel hull pairs $(i, j)$ with inter-hull distance $d_{ij} \le 350\text{ m}$, distance from shoreline $> 3.0\text{ km}$ (outside port anchorage/berths), and at least one vessel dark or speed $< 3\text{ knots}$.
4. **Physics-Anchored Cross-Biome Spectral Normalization (Zero-Shot Fix)**:
   - Replace per-scene quantile scaling with physically invariant features computed from calibrated $R_{\text{rs}}(\lambda)$:
     - Log-band ratios $\log\frac{\max(R_{\text{rs}}(443), R_{\text{rs}}(490))}{R_{\text{rs}}(555)}$ (OC3-style chlorophyll invariant), $\log\frac{R_{\text{rs}}(670)}{R_{\text{rs}}(490)}$ (sediment/turbidity invariant),
     - Fluorescence Line Height $\text{FLH} = R_{\text{rs}}(681) - \left[R_{\text{rs}}(670) + \frac{681-670}{710-670}(R_{\text{rs}}(710) - R_{\text{rs}}(670))\right]$,
     - Convex-hull continuum-removed absorption depths $D(\lambda) = 1 - R_{\text{rs}}(\lambda)/R_{\text{hull}}(\lambda)$ plus global physical clip bounds (`[0, 0.04] sr⁻¹`) instead of per-scene quantiles.
5. **Sovereign SAR → `LISS-4` (`5.8 m`) Tip-and-Cue Ranking**:
   - Score each connected alert cluster (dark vessel, STS pair, verified oil slick) by $S = w_{\text{dark}} \mathbb{I}_{\text{dark}} + w_{\text{sts}} \mathbb{I}_{\text{sts}} + w_{\text{slick}} \mathbb{I}_{\text{slick}} + \log(1 + \text{SNR}_{\text{dB}})$, merge into padded `2.5 km × 2.5 km` optical cue chips, and compute area savings $1 - A_{\text{cue}} / A_{\text{ocean}}$.

---

## 3. File Map & Verification
- `configs/ports.yaml`: East/West coast civil & military port registry + seaward offset parameters and Bhoonidhi collection names.
- `src/data/port_resolver.py`: Dynamic `--city` geocoding, Indian coastline seaward-corridor bbox projection, auto-UTM EPSG calculation, and port metadata resolution.
- `src/data/bhoonidhi.py`: Extend `BhoonidhiClient` with dynamic CQL2 `Online="Y"` search, SAR+OCM-3 temporal pair ranker (`±14d → ±60d`), `LISS-4` cue catalog query, and local cache manager.
- `src/models/spectral_transformer.py`: Add physics-anchored cross-biome feature normalization mode (`physics_invariant`) eliminating per-scene quantile drift; re-export ONNX weights.
- `src/radar/tracking.py`: Real AIS CSV/GeoJSON loader, Joseph-form CV Kalman tracker, Mahalanobis kinematic spoofing gate, and offshore Ship-to-Ship (STS) cluster detector.
- `src/cue/tip_and_cue.py`: Sovereign SAR → `ResourceSat-2A LISS-4` (`5.8 m`) priority cue generator, area-savings calculator, and Bhoonidhi `LISS-4` chip fetcher.
- `src/viz/tactical_map.py`: Interactive dark-mode Leaflet/Folium HTML tactical situational map + GeoJSON exporter + automated per-port `MARITIME_BRIEF.md`.
- `cpp/CMakeLists.txt`, `cpp/src/radar_hsi_engine.cpp`, `cpp/tests/test_engine.cpp`: Compiled `C++17` integral-image CFAR, `O(N^3)` Doppler-Hungarian matcher, and native `C++17` ONNX Runtime runner.
- `src/deploy/cpp_bridge.py`: Python subprocess/ctypes bridge + benchmark & `0.0`-drift parity verifier against Python reference.
- `src/pipeline.py` & `main.py`: Add `port --city "<name>"`, `cue`, and `cpp-bench` CLI subcommands while preserving all v1.0 commands (`download`, `ingest`, `radar`, `spectral`, `transformer`, `onnx`, `aoi`, `all`).
- **Verification**:
  - `pytest -q` → all `16` existing v1.0 tests + new tests in `tests/test_port_resolver.py`, `tests/test_tracking_sts.py`, `tests/test_cross_biome_spectral.py`, `tests/test_cpp_parity.py`, `tests/test_tip_and_cue.py`.
  - `cmake -S cpp -B cpp/build && cmake --build cpp/build && ctest --test-dir cpp/build --output-on-failure` → `100%` pass.
  - Live sovereign end-to-end validation runs on **West Coast** (`mumbai_arabian_sea`, `kochi` / `karwar`) + **East Coast** (`visakhapatnam` / `chennai`) + **ANC** (`andaman_malacca`).
