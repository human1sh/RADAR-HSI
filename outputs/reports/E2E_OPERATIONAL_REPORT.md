# RADAR-HSI v3.0 — End-to-End Operational Report

Generated UTC: `2026-12-21T11:16:56Z`

## 1. Live Global Fishing Watch v3 (3 Indian Naval Theatres)
- **API Totals:** `{'port_visits': 106048, 'encounters': 410, 'loitering': 147631, 'ais_gaps': 12}`
- **Ingested:** `1416` rows / `1009` unique vessels
- **SQLite WAL:** ingest `6.05 ms`, top-25 VOI query `0.207 ms`

## 2. Independent Human-Labelled SSDD SAR Benchmark (Zero-Shot)
| Eval Mode | `CA-CFAR` AUC / F1 | `DualPolVesselCNN` AUC / F1 |
|---|---:|---:|
| Random non-ship bg | `0.6563` / `0.4884` | `0.9819` / `0.9239` |
| Hard-negative bright clutter | `0.3173` / `0.3585` | `0.8767` / `0.7595` |
