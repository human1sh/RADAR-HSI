# RADAR-HSI: Space → Air → Sea Interdiction Tasking & Multi-Sensor Fusion

**iDEX Open Challenge Technical Proposal (Modelled on DISC 14, PS 82)**  
*Status: Unclassified Working Prototype | Public Data Only | Generic Platform Envelopes*

---

## 1. The Unasked Operational Problem

In international waters beyond coastal radar—where **air patrol hours, ship fuel, and satcom bandwidth** are tightly constrained—coastal dark-vessel detectors are only half the problem. Raw CFAR radar sweeps flood operators with tens to hundreds of false alarms per 100 km², while static "ship vs oil rig" classifiers solve a problem that inside an EEZ is largely handled by known-infrastructure masks.

**Our core question:**
> *How do we fuse wide-area satellite SAR, AIS behavioral anomalies, and public maritime corridor context into a **< 5 KB, confidence-calibrated, time-decayed target packet** that tasks **fast scout aircraft** (generic MPA class) and hands off confirmed contacts to **surface patrol ships / fast interceptors**—so expected interdiction value beats false-alarm cost?*

---

## 2. System Architecture (End-to-End Implemented)

1. **Wide-Area SAR Proposal & Verification (`C++17` + PyTorch)**
   - `C++17` CA-CFAR engine (**`89.71×`** speedup vs reference Python).
   - Dual-pol `[VV, VH]` `DualPolVesselCNN` retrained on mined real CFAR proposals and hard negatives (`checkpoints/vessel_cnn_xview3_proposals.pt`).
   - Optical tip-and-cue (`LISS-4 5.8 m`, **`99.04%`** area saved) with explicit **graceful degradation** when cloud-blocked (`OPTICAL: BLOCKED` widens `p_vessel_ci95` and appends an evidence line instead of failing).
2. **Real Indian AIS Behavioral Triage (Global Fishing Watch v3)**
   - Live downloaded 180-day event snapshots across three theatres:
     - **Arabian Sea EEZ:** `84,135` port visits · `406` encounters · `126,174` loitering · `4` AIS gaps
     - **Bay of Bengal EEZ:** `17,127` port visits · `4` encounters · `17,101` loitering · `5` AIS gaps
     - **Andaman–Malacca Approach:** `4,786` port visits · `0` encounters · `4,356` loitering · `3` AIS gaps
3. **Compact Tasking Packet (`src/fusion/tasking_packet.py`)**
   - Versioned JSON schema (`v1.0`) with **strict `< 5,120`-byte enforcement** (measured demo packets: **`907–1,051 B`**, mean **`942.1 B`**).
   - Includes `p_vessel`, `p_vessel_ci95`, `voi_score`, provenance tag (`REAL_GFW_AIS` / `REAL_XVIEW3_SAR` / `SIM_SCENARIO`), time-decayed `drift_ellipse` (isotropic or heading-constrained), approximate public corridor flags, and **Cursor-on-Target (CoT) XML export**.
4. **3-Tier Space → Air → Sea Tasking Optimizer (`src/fusion/asset_router.py`)**
   - Uses **only unclassified generic envelopes** (`configs/generic_assets.yaml`): `MPA_LONG_RANGE`, `MPA_COASTAL`, `OPV_SURFACE`, `FAST_INTERCEPTOR`.
   - Greedy + 2-opt endurance-constrained routing maximizing `VOI / flight_hour`, benchmarked against a **blind uniform lawnmower sweep** under the exact same endurance budget.
   - Surface handoff computes closest feasible `OPV` intercept vector and optional embarked fast-interceptor time savings.
5. **Human-in-the-Loop Persistence & Dashboard (`src/fusion/store.py`, `src/fusion/dashboard.py`)**
   - Single-screen **FastAPI + Leaflet** operator dashboard backed by **SQLite WAL** (`350k`-track stress test: `2.002 s` ingest, `0.52 ms` VOI query).
   - Operator verdicts (`ACCEPT_CUE`, `CONFIRM_TARGET`, `DISMISS_FA`, `TRACK`) persist immediately, and `export_hard_negatives()` exports `DISMISS_FA` contacts directly back into CNN retraining.

---

## 3. Verified Quantitative Results & Honest Caveats

> Every metric below states its data provenance (`REAL` vs `SIM`), evaluation protocol, and 95% Wilson confidence intervals where sample sizes are small.

### A. Unbiased Contiguous-Swath Detection (Real `xView3-SAR`, `8×8 = 64` tiles = `1,677.72 km²`)
*Protocol: Zero GT-centered tile selection. Contiguous `4096×4096 px` grid placed strictly by valid-pixel fraction. Blind test uses `train.csv` ground truth.*

| Split (Scene) | GT Vessels | Pipeline | Precision [95% CI] | Recall [95% CI] | F1 | FA / 100 km² |
| --- | ---: | --- | --- | --- | ---: | ---: |
| **VAL** (`590dd08f71056cacv`) | 132 | `CFAR only` (`z=5.5`) | `0.028` `[0.021, 0.036]` | `0.386` `[0.308, 0.472]` | `0.051` | **`107.59`** (`1,805` FP) |
| **VAL** (`590dd08f71056cacv`) | 132 | `OLD CNN` (GT chips) | `0.128` `[0.096, 0.169]` | `0.311` `[0.238, 0.394]` | `0.181` | `16.63` (`279` FP) |
| **VAL** (`590dd08f71056cacv`) | 132 | **`NEW CNN` (proposals)** | **`0.610`** `[0.499, 0.712]` | `0.356` `[0.280, 0.441]` | **`0.450`** | **`1.79`** (`30` FP, **`60.1× ↓`**) |
| **BLIND** (`2899cfb18883251bt`) | 4* | `CFAR only` (`z=5.5`) | `0.005` `[0.002, 0.014]` | `1.000` `[0.510, 1.000]` | `0.011` | **`45.00`** (`755` FP) |
| **BLIND** (`2899cfb18883251bt`) | 4* | `OLD CNN` (GT chips) | `0.051` `[0.020, 0.125]` | `1.000` `[0.510, 1.000]` | `0.098` | `4.41` (`74` FP) |
| **BLIND** (`2899cfb18883251bt`) | 4* | **`NEW CNN` (proposals)** | **`0.200`** `[0.081, 0.416]` | `1.000` `[0.510, 1.000]` | **`0.333`** | **`0.95`** (`16` FP, **`47.4× ↓`**) |

*\*Sparse open-ocean blind swath (`n=4` GT vessels out of `124` in the full blind scene `train.csv`): too small to estimate blind recall reliably — do **not** draw recall conclusions from `n=4`. Expanding blind evaluation across the entire valid scene is a required next benchmark.*

### B. Operating-Point Sweep & Miss Breakdown (`xView3-SAR` Val `8×8` Swath, `n=132` GT)
*Lowering `cnn_thr` from `0.75 → 0.20` barely shifts recall (`0.356 → 0.386`), proving **`DualPolVesselCNN` is NOT the recall bottleneck** — it retains **`47/51` (`92.2%`)** of Stage-1 CFAR proposals while eliminating **`98.7%`** of raw CFAR false alarms (`1,805 → 24`).*

| Mode | `cfar_z` | `cnn_thr` | VAL P | VAL R | VAL F1 | VAL FA / 100 km² | BLIND FA / 100 km² (`n=4`*) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw CFAR baseline | `5.5` | — | `0.028` | `0.386` | `0.051` | `107.59` | `45.00` |
| High-Recall Cueing | `4.5` | `0.20` | `0.418` | `0.386` | `0.402` | `4.23` | `3.69` |
| Balanced Watch | `5.5` | `0.50` | `0.565` | `0.364` | `0.442` | `2.21` | `1.19` |
| Default Interdiction | `5.5` | `0.60` | `0.610` | `0.356` | `0.450` | `1.79` | `0.95` |
| **Ultra-Low-FA (Best)** | **`5.5`** | **`0.75`** | **`0.662`** | **`0.356`** | **`0.463`** | **`1.43` (`75.2× ↓`)** | **`0.78` (`57.7× ↓`)** |

**Why Stage-1 CFAR recall stops at `38.6%` (`51/132`) — Miss Breakdown (`scripts/diagnose_swath_misses.py`):**

| By `xView3` Label Confidence | Hit / Total | Stage-1 Recall | | By Vessel Length (`m`)* | Hit / Total | Stage-1 Recall |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| **`HIGH`** | `18 / 21` | **`85.7%`** | | **`50–100 m`** | `11 / 11` | **`100.0%`** |
| `MEDIUM` | `21 / 47` | `44.7%` | | `25–50 m` | `4 / 9` | `44.4%` |
| **`LOW`** *(48.5% of GT)* | `12 / 64` | **`18.8%`** | | `< 25 m` | `2 / 5` | `40.0%` |
| | | | | **`>= 100 m`** *(land-inflated tile)* | `2 / 18` | **`11.1%`** |
| | | | | `unknown` *(89/132 lack length)* | `32 / 89` | `36.0%` |

*\*Weak size breakdown: `89 / 132` (`67%`) labels lack `vessel_length_m`. Inspection of all 18 `>= 100 m` chips ruled out the `12 px` match radius — switching to a length-dependent radius `max(12 px, 0.75 × length_m / 10 m)` produced identical hit counts (`4/18` in the `diagnose_swath_misses` peak cap, `near_px = 48–327 px` on misses vs `1.4–5.4 px` on hits). The real cause is **land-pixel inflation of the tile-wide median/MAD background**: e.g., a `183 m` hull at `pkVH=+11.2 dB / pkVV=+17.9 dB` only scored `z=3.28` inside a harbor/coastal tile, whereas open-ocean `>= 100 m` hulls hit `4/4` (`z=21.4–28.8`).*

*Ablation:* Switching Stage-1 proposals from `VH z=5.5, NMS=15` (`51/132`, `1,990` proposals) to dual-pol `max(VV_z, VH_z) z=5.5, NMS=7` doubles proposals (`4,144`) for only **`+3` vessels (`54/132`, `R=0.409`)**. Replacing tile-wide median/MAD with a **land-masked local sliding-window CFAR ring** (plus full-scene blind evaluation across all `124` blind vessels) is the clear next engineering upgrade.

### C. Human-Labelled Indian `EOS-04` Zero-Shot Transfer Audit (`n=120`: `47` pos, `73` neg)
*Protocol & disclosure:* Labelled by the **project author** (single human annotator; second pass after reviewing SAR morphology criteria). Chips were sampled as **`60` local bright HH peaks + `60` random valid ocean/coastal background** — **brightness-selected candidates inherently favor the plain `peak_hh_db` baseline**. Treat this strictly as an exploratory cross-sensor transfer audit (`Sentinel-1 VV/VH 10 m → EOS-04 HH/HV 20 m`), not unbiased scene F1.

| Model | ROC-AUC | Threshold | Precision [95% CI] | Recall [95% CI] | F1 | TP / FP / FN |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `peak_hh_db` brightness baseline | `0.9244` | `≥ 12 dB` | `0.783 [0.664, 0.869]` | `1.000 [0.924, 1.000]` | `0.878` | `47 / 13 / 0` |
| **`xview3_old_cnn` (GT chips)** | **`0.8330`** | `≥ 0.50` | `0.719 [0.599, 0.814]` | **`0.979 [0.889, 0.996]`** | **`0.829`** | `46 / 18 / 1` |
| `xview3_proposals_cnn` (hard-neg tuned) | `0.7820` | `≥ 0.50` | `0.600 [0.358, 0.802]` | `0.192 [0.104, 0.325]` | `0.290` | `9 / 6 / 38` |

*Key finding:* `xview3_old_cnn` transfers at **`97.9%` recall (`0.829` F1)** zero-shot on Indian `EOS-04`, whereas `xview3_proposals_cnn` over-specializes to Sentinel-1 `VV/VH 10 m` — directly motivating **Phase-1 Indian `EOS-04` fine-tuning** via a **gated Champion–Challenger human-in-the-loop flywheel** (collect operator verdicts daily → retrain Challenger offline in batches → promote only when passing locked `xView3-SAR` swath + `EOS-04` holdout checks; never blind daily retraining).

### D. Earlier Benchmarks & Lean Sovereign Multi-Sensor Stack
- **Chip-level hard task (ship vs fixed rig, blind `n=30` rigs):** `DualPolVesselCNN` **`0.7051` AUC** (`+0.499` vs `CA-CFAR` `0.2062`).
- **Tile-sampled detection (50–75% GT-centered, NOT unbiased):** Blind test `NEW CNN` `22/30` (`F1=0.620`, `1.51 FA/100 km²`) vs `OLD CNN` `18/30` (`F1=0.554`, `1.35 FA/100 km²`) — overlapping 95% Wilson CIs, **not claimed as statistically conclusive**.
- **Core sovereign SAR:** ISRO **`EOS-04`** (`MRS L2B`, `HH/HV`, `18–20 m`) — all-weather, day/night vessel detection.
- **Sovereign optical cue:** ISRO **`ResourceSat-2/2A LISS-4`** (`5.8 m`) — optional clear-sky verification (`99.04%` area saved; gracefully degrades to `CLOUD_BLOCKED`).
- **Validation benchmark (public):** **`xView3-SAR`** (Sentinel-1 `VV/VH`, `10 m`) — unbiased contiguous-swath false-alarm suppression proof.
- **Behavioral AIS feed (public proxy → authorized Indian feed in trial):** **Global Fishing Watch v3** (Indian EEZ) → **IFC-IOR / DGLL** authorized AIS.
- **Context & Air-Gapped Basemap:** Approximate public maritime corridors (`configs/public_corridors.json`), `INSAT-3DR` / `INCOIS` environment adapter (`src/fusion/env_context.py`), and offline local coastline GeoJSON (`configs/india_coast_offline.geojson`). *Legacy `EOS-06 OCM-3` (360 m ocean colour) and `SSDD` chip benchmarks are intentionally excluded from the interdiction stack.*

### E. Planning Calculation Demo (`scripts/run_interdiction_demo.py` — *Not a Headline Operational Gain*)
- **Demo dataset mix:** `28` contacts (`24 REAL_GFW_AIS` + `3 REAL_XVIEW3_SAR` + `1 SIM_SCENARIO` handoff demo).
- **Satcom footprint:** `937–1,051 B` per packet (mean `995.7 B`, **5.1× under** the `5,120 B` budget).
- **Planning-level routing vs blind lawnmower (generic `SCOUT-LR-1`, `7.25 h` usable endurance):**
  - `VOI Route`: `11` contacts visited in `5.26 h` (`E[targets] = 8.37`)
  - `Lawnmower`: `6.9%` box coverage (`E[targets] = 1.298`) → **`6.45×` planning ratio** *(strictly a routing calculation under assumed calibrated priors on 28 demo contacts incl. 1 simulated — NOT an observed field interdiction gain)*.
- **Sea Handoff (`RH-SIM-001`, explicitly simulated):** `OPV-WEST-1` ETA **`2.6 h`** (`86.63 km`).

---

## 4. Known Limitations & Explicit Non-Claims
- **Corridor geometries** (`configs/public_corridors.json`) are approximate public reference polylines, not official hydrographic charts or naval patrol lanes.
- **No classified specs:** All aircraft, vessel, and interceptor envelopes are generic unclassified proxies.
- **GFW events** validate real Indian AIS behavioral triage and VOI ranking, **not** pixel-level SAR hull detection.
- **Recall trade-off:** On the dense val swath, `NEW CNN` achieves `61.0%` precision at `35.6%` recall; further recall gains require domain-adapted Indian coastal SAR labels.

---

## 5. Funded Milestone Roadmap (iDEX DISC / Open Challenge)

1. **Months 1–2 (Domain Adaptation — EOS-04 / Indian Waters):** Hand-label `outputs/reports/eos04_review_sheet.png` + multi-scene Indian coastal SAR archive; run cross-sensor transfer & recalibration (Platt/temperature scaling).
2. **Months 3–4 (Live Sovereign Data Feeds):** Integrate authorized Indian AIS / coastal radar feeds with `FusionStore` and benchmark real satcom/CoT relay latency over constrained links.
3. **Months 5–6 (Shadow Field Trial with Coast Guard / Navy):** Deploy containerized dashboard in shadow mode (read-only) to measure operator false-alarm dismissal rate, hard-negative retraining lift, and real sortie-hour savings.
