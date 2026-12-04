# Reproducing the synthetic-validation results

`vessel_blender_code/reproduce_synthetic.py` recomputes every synthetic-validation
number in the paper from the reconstruction exports and Blender ground truth. It runs
on a CPU in about 1.5 minutes and needs only `numpy` and `scipy`:

```bash
pip install numpy==2.4.1 scipy==1.17.0
python vessel_blender_code/reproduce_synthetic.py --data-root data/synthetic --out results_synthetic
```

It writes `results.json`, the per-ROI peak tables used for the agreement analysis
(`roi_peaks_scf.csv`, `roi_peaks_setA.csv`, `roi_peaks_no_scf.csv`), and `comparison.md`. That last file
compares each value with arXiv v1 (`expected_arxiv_v1.json`) at the precision the paper
printed. A reference run is checked in under `vessel_blender_code/reference_results/`.

This covers everything downstream of the 4DGS reconstruction. Re-running 4DGS,
clustering, or the benchtop analysis needs the raw multi-view data and a CUDA GPU (see
the main README).

## Data layout

| Path under `--data-root` | Size | MD5 |
|---|---|---|
| `regions.json` | <1 kB | `28037da02776fea6d8d75eb3df9455f4` |
| `gt/translate.npz` | 56.2 MB | `5e7c8b50522df591ed1b32aaef2f25c7` |
| `gt/pull_1mm.npz` | 56.2 MB | `e63c140db474d4c89a05d24379facfbc` |
| `gt/pull_2mm.npz` | 56.2 MB | `2138b597ca78623ba2179e4ed1eea7ea` |
| `gt/pull_3mm.npz` | 56.2 MB | `2ed01b86eac40f107989684e8103bcb4` |
| `gt/pull_4mm.npz` | 56.2 MB | `a4006d0c92cfa1f88948da30a1820f3c` |
| `gt/pull_5mm.npz` | 56.2 MB | `a5ed37dd7dfa19828c788b1b656ebdab` |
| `recon/translate/translate.npy` | 9.2 MB | `09d88ee09084bb9959640fa4e52f4320` |
| `recon/pull_scf_A/pull_1mm.npy` | 8.1 MB | `ecf3233c21704f1da6e6954bec81d34d` |
| `recon/pull_scf_A/pull_2mm.npy` | 9.2 MB | `ba561e074de81dd3eebb32cddf4a2635` |
| `recon/pull_scf_A/pull_3mm.npy` | 9.2 MB | `6d4cef92ac3c6eec6916a6a6362659e3` |
| `recon/pull_scf_A/pull_4mm.npy` | 9.1 MB | `a8484968aa5e7cc2a3698efe341d19ea` |
| `recon/pull_scf_A/pull_5mm.npy` | 9.2 MB | `cbd8bd135e46ccb8f41023badbb5347b` |
| `recon/pull_scf_B/pull_1mm.npy` | 8.1 MB | `bca130ef297bf9be5bf58053f5adfd14` |
| `recon/pull_scf_B/pull_2mm.npy` | 9.2 MB | `28f117d3a4f32ed14c2718d5f7e8ff98` |
| `recon/pull_scf_B/pull_3mm.npy` | 9.2 MB | `145efc65a9de83823f14dff9d7e62f93` |
| `recon/pull_scf_B/pull_4mm.npy` | 9.1 MB | `c9bb3214f4fd6cdd5bc59214baef12ea` |
| `recon/pull_scf_B/pull_5mm.npy` | 9.2 MB | `8773d603f392ab373398c287e6568fe4` |
| `recon/pull_no_scf/pull_1mm.npy` | 9.2 MB | `6cce9e2ad6f4207b7d708234ba281ea5` |
| `recon/pull_no_scf/pull_2mm.npy` | 10.5 MB | `974c09716b02143e11a5cb72e918d470` |
| `recon/pull_no_scf/pull_3mm.npy` | 10.5 MB | `f98407082c5317cee03b8fc634205784` |
| `recon/pull_no_scf/pull_4mm.npy` | 10.3 MB | `ba1f2f76002220b53f24c7a70e3e50ba` |
| `recon/pull_no_scf/pull_5mm.npy` | 10.5 MB | `d0deec629414693aee7d2f936f41a684` |

Total about 520 MB. The `n mm` pulls correspond to Blender lattice strengths
0.25–1.25. `gt/*.npz` files are Blender `mesh_data_single.npz` exports (`coords`,
`frame_numbers`, `times`). `recon/*.npy` files are pickled dicts from
`cluster_mesh_export` (`cluster_positions` (T, K, 3), `edges`, `initial_lengths`).

## Which export produced which result in arXiv v1

| Result in the paper | Reconstruction export |
|---|---|
| Table 1, Table S1 (pull rows) | `pull_scf_A` |
| Fig. 8 agreement, Table S2 (Ours), Table S3 (w/ SCF) | `pull_scf_B` |
| Table S3 (w/o SCF), Fig. S1–S2 | `pull_no_scf` |
| Table 1 Bulk row, rigid-translation statistics | `translate` |

`pull_scf_A` and `pull_scf_B` have identical clusters and edges. Their positions differ
by at most 0.08 mm, and `pull_scf_B` matches one additional spatial-coherence pass
(α = 0.1, κ = 2.5) applied to `pull_scf_A`. A future version should use one export
throughout.

## Which export produces which result in the revised manuscript

The revised manuscript (after arXiv v1) uses one export throughout.

| Result | Reconstruction export | Key in `results.json` |
|---|---|---|
| Table 1, Table S1 (pull rows) | `pull_scf_B` | `table1_setB` (regional errors: `disp_mae_median_mm`, `disp_mape_median_pct`, `stress_mae_mpa`) |
| Fig. 8 agreement, Table S2, Table S3 (with SCF) | `pull_scf_B` | `agreement_scf`, `roi_peaks_scf.csv` |
| Table S3 (without SCF), Fig. S1 | `pull_scf_A` | `agreement_setA`, `roi_peaks_setA.csv` |
| Table 1 Bulk row, rigid-translation statistics | `translate` | `table1`, `bulk_stress` |

The SCF ablation compares `pull_scf_A` with `pull_scf_B`, which share clusters and
edges and differ only by the spatial-coherence pass. `pull_no_scf` is a separate,
noisier export and is no longer used as the no-SCF control; `table1_no_scf` and
`agreement_no_scf` are kept for comparison with arXiv v1.

## Known differences from the text of arXiv v1

- **Bulk row of Table 1 / S1.** CD, CD_norm and P/R/F differ in the third decimal
  (e.g. CD 1.886 vs 1.881 mm). The bulk GT file now available has a different point
  spacing from the one used for the table. Bulk ROI metrics match.
- **Displacement error in Table 1** is the mean over the five ROIs of the absolute
  difference in peak ROI-*mean* displacement. The text describes a signed difference
  of peak ROI-*median* displacement.
- **ROI stress** uses edges with *at least one* endpoint in the ROI (the text says
  both endpoints).
- **Ground-truth edge graph** is a Delaunay graph on the Blender vertices, keeping
  edges ≤ 1.8 × the median length. It is not Blender's own mesh connectivity.
- **Rigid-translation statistics** (median ≈ 0, 90th percentile 0.028 MPa) are for the
  signed stress proxy. For |σ| they are 0.008 and 0.051 MPa (`results.json`,
  `bulk_stress.abs_*`).
- **Table S2 ground-truth rows** were taken from a clustered-GT run. The agreement
  statistics use the raw GT in `roi_peaks_scf.csv`.
- **Bland–Altman limits** use the population SD (ddof = 0), as in the paper.
