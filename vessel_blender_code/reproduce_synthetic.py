#!/usr/bin/env python3
"""
Reproduce every synthetic-validation number reported in the paper from the
released reconstruction exports and Blender ground truth, and check them
against the values printed in arXiv v1 (expected_arxiv_v1.json).

This is a numerics-only consolidation of the scripts that produced the paper
(data_analysis/make_summary_latex_table.py, visualization/interactive/
analyze_regions.py, data_analysis/summarize_region_analysis.py and
data_analysis/statistical_agreement_analysis.py). It makes no plots; use those
scripts for figures.

Usage:
    python reproduce_synthetic.py --data-root /path/to/data/synthetic --out results/

Expected data layout (see docs/reproducing_synthetic_results.md):
    regions.json
    gt/translate.npz, gt/pull_{1..5}mm.npz            Blender ground truth
    recon/translate/translate.npy                     reconstruction, bulk translation
    recon/pull_scf_A/pull_{1..5}mm.npy                reconstruction used for Table 1
    recon/pull_scf_B/pull_{1..5}mm.npy                reconstruction used for Fig. 8 / Tables S2-S3
    recon/pull_no_scf/pull_{1..5}mm.npy               SCF ablation (Table S3, no SCF)
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.spatial import Delaunay, cKDTree

# ---------------------------------------------------------------------------
# Constants (identical to the values used for the paper)
# ---------------------------------------------------------------------------
# Synthetic scene units -> mm: chessboard square length / calibration scale,
# times an empirical correction from reconstructed vs. physical board length.
CHESS_SQUARE_LENGTH_M = (6.195 / 100.0) / 8
CALIB_SCALING_FACTOR = 0.667125
CORRECTION_FACTOR = 6.195 / 5.053
UNIT_TO_MM = CHESS_SQUARE_LENGTH_M / CALIB_SCALING_FACTOR * 1000.0 * CORRECTION_FACTOR

YOUNG_MODULUS_PA = 1.15e6
POISSON_RATIO = 0.5
SHEAR_MODULUS_PA = YOUNG_MODULUS_PA / (2 * (1 + POISSON_RATIO))

# Ground-truth edge graph: Delaunay on GT vertices, drop edges longer than
# 1.8 x median edge length. (The original scripts also applied a "1 mm" cap
# computed with the benchtop unit scale, i.e. ~35 mm, which never binds.)
GT_EDGE_MEDIAN_FACTOR = 1.8

TAUS_MM = (1.0, 2.0, 3.0)
PULLS_MM = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_gt(path):
    """Blender export -> (T, N, 3) positions plus a Delaunay edge graph."""
    data = np.load(path)
    coords, frame_numbers = data["coords"], data["frame_numbers"]
    frames = np.unique(frame_numbers)
    positions = np.stack([coords[frame_numbers == f] for f in frames])

    tri = Delaunay(positions[0])
    pairs = np.concatenate([tri.simplices[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    lengths = np.linalg.norm(positions[0][edges[:, 0]] - positions[0][edges[:, 1]], axis=1)
    keep = lengths <= np.median(lengths) * GT_EDGE_MEDIAN_FACTOR
    return positions, edges[keep], lengths[keep]


def load_recon(path):
    """Reconstruction export (pickled dict) -> (T, K, 3) positions, edges, initial lengths."""
    data = np.load(path, allow_pickle=True).item()
    return data["cluster_positions"], data["edges"], data["initial_lengths"]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def edge_stress(positions, edges, initial_lengths):
    """Neo-Hookean uniaxial stress proxy sigma = mu (lambda^2 - 1/lambda), in Pa."""
    lam = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1) / initial_lengths
    return SHEAR_MODULUS_PA * (lam ** 2 - 1.0 / lam)


def directed_chamfer(P, G):
    """Mean nearest-neighbour distances P->G and G->P (scene units)."""
    d_pg, _ = cKDTree(G).query(P)
    d_gp, _ = cKDTree(P).query(G)
    return d_pg, d_gp


def roi_indices(positions0, edges, regions):
    """Vertices within each sphere at t=0; edges with at least one endpoint inside."""
    out = {}
    for r in regions:
        inside = np.linalg.norm(positions0 - np.asarray(r["center"]), axis=1) <= r["radius"]
        out[r["title"]] = (np.where(inside)[0], np.where(inside[edges[:, 0]] | inside[edges[:, 1]])[0])
    return out


def roi_timeseries(positions, edges, initial_lengths, regions):
    """Per-frame ROI mean/median displacement (mm) and mean/median |stress| (Pa)."""
    idx = roi_indices(positions[0], edges, regions)
    series = {name: {"disp_mean": [], "disp_median": [], "stress_mean": [], "stress_median": []} for name in idx}
    for frame in positions:
        disp = np.linalg.norm(frame - positions[0], axis=1) * UNIT_TO_MM
        stress = np.abs(edge_stress(frame, edges, initial_lengths))
        for name, (pts, eds) in idx.items():
            s = series[name]
            s["disp_mean"].append(np.mean(disp[pts]))
            s["disp_median"].append(np.median(disp[pts]))
            s["stress_mean"].append(np.mean(stress[eds]))
            s["stress_median"].append(np.median(stress[eds]))
    return series


def table1_row(gt, recon, regions):
    """One row of Table 1 / Table S1 (geometry at the last frame, temporal CD, ROI errors)."""
    gt_pos, gt_edges, gt_len = gt
    rc_pos, rc_edges, rc_len = recon
    T = min(len(gt_pos), len(rc_pos))

    nn, _ = cKDTree(gt_pos[0]).query(gt_pos[0], k=2)
    gt_spacing_mm = np.median(nn[:, 1]) * UNIT_TO_MM

    d_pg, d_gp = directed_chamfer(rc_pos[-1], gt_pos[-1])
    o2g, g2o = d_pg.mean() * UNIT_TO_MM, d_gp.mean() * UNIT_TO_MM
    overlap = {}
    for tau in TAUS_MM:
        p = np.mean(d_pg * UNIT_TO_MM < tau)
        r = np.mean(d_gp * UNIT_TO_MM < tau)
        overlap[tau] = (p, r, 2 * p * r / (p + r) if p + r > 0 else 0.0)

    cd_gt, cd_rc = [], []
    for t in range(T - 1):
        a, b = directed_chamfer(gt_pos[t], gt_pos[t + 1])
        cd_gt.append(a.mean() + b.mean())
        a, b = directed_chamfer(rc_pos[t], rc_pos[t + 1])
        cd_rc.append(a.mean() + b.mean())
    cd_gt, cd_rc = np.array(cd_gt) * UNIT_TO_MM, np.array(cd_rc) * UNIT_TO_MM
    delta_cd_mm = np.mean(np.abs(cd_rc - cd_gt))
    median_gt_cd = np.median(cd_gt)
    delta_cd_rel = delta_cd_mm / median_gt_cd if median_gt_cd > 1e-8 else 0.0

    # ROI errors exactly as reported in arXiv v1: displacement error is the
    # mean over ROIs of |peak ROI-MEAN displacement (Ours) - (GT)|; stress bias
    # is the mean over ROIs of signed peak ROI-MEDIAN |stress| (Ours - GT).
    gt_ts = roi_timeseries(gt_pos[:T], gt_edges, gt_len, regions)
    rc_ts = roi_timeseries(rc_pos[:T], rc_edges, rc_len, regions)
    disp_abs, disp_pct, stress_diff = [], [], []
    disp_med_abs, disp_med_pct, disp_med_signed, stress_med_abs = [], [], [], []
    for name in gt_ts:
        g, o = max(gt_ts[name]["disp_mean"]), max(rc_ts[name]["disp_mean"])
        disp_abs.append(abs(o - g))
        disp_pct.append(100.0 * abs(o - g) / g if g > 1e-4 else 0.0)
        stress_diff.append(max(rc_ts[name]["stress_median"]) - max(gt_ts[name]["stress_median"]))
        # Journal version: same max-over-time ROI-median summary as Fig. 8 / Table S2.
        gm, om = max(gt_ts[name]["disp_median"]), max(rc_ts[name]["disp_median"])
        disp_med_abs.append(abs(om - gm))
        disp_med_signed.append(om - gm)
        disp_med_pct.append(100.0 * abs(om - gm) / gm if gm > 1e-4 else 0.0)
        stress_med_abs.append(abs(stress_diff[-1]))

    return {
        "cd_o2g_mm": o2g, "cd_g2o_mm": g2o, "cd_mm": o2g + g2o,
        "cd_norm": (o2g + g2o) / gt_spacing_mm, "gt_spacing_mm": gt_spacing_mm,
        "delta_cd_mm": delta_cd_mm, "delta_cd_rel": delta_cd_rel,
        **{f"{k}_tau{int(t)}": v for t, prf in overlap.items() for k, v in zip(("precision", "recall", "fscore"), prf)},
        "disp_err_mm": np.mean(disp_abs), "disp_err_pct": np.mean(disp_pct),
        "stress_bias_mpa": np.mean(stress_diff) / 1e6,
        "disp_mae_median_mm": np.mean(disp_med_abs), "disp_bias_median_mm": np.mean(disp_med_signed),
        "disp_mape_median_pct": np.mean(disp_med_pct), "stress_mae_mpa": np.mean(stress_med_abs) / 1e6,
    }


def peak_roi_table(gt_by_pull, recon_by_pull, regions):
    """Max-over-time of ROI median displacement / |stress| for every pull and ROI (Table S2, Fig. 8)."""
    rows = []
    for pull in PULLS_MM:
        gt_ts = roi_timeseries(*gt_by_pull[pull], regions)
        rc_ts = roi_timeseries(*recon_by_pull[pull], regions)
        for r in regions:
            name = r["title"]
            rows.append({
                "pull_mm": pull, "roi": name,
                # summarize_region_analysis.py wrote these at 6 dp (mm) / 2 dp (Pa)
                # before the agreement statistics were computed.
                "gt_disp_mm": round(max(gt_ts[name]["disp_median"]), 6),
                "ours_disp_mm": round(max(rc_ts[name]["disp_median"]), 6),
                "gt_stress_pa": round(max(gt_ts[name]["stress_median"]), 2),
                "ours_stress_pa": round(max(rc_ts[name]["stress_median"]), 2),
            })
    return rows


def agreement(gt, ours):
    """Linear fit and Bland-Altman (bias +/- 1.96 SD, population SD as in the paper)."""
    gt, ours = np.asarray(gt), np.asarray(ours)
    fit = stats.linregress(gt, ours)
    diff = ours - gt
    bias, sd = diff.mean(), diff.std()
    return {"slope": fit.slope, "intercept": fit.intercept, "r2": fit.rvalue ** 2,
            "bias": bias, "loa_lower": bias - 1.96 * sd, "loa_upper": bias + 1.96 * sd}


def agreement_block(rows):
    pa_to_mpa = 1e-6
    disp = agreement([r["gt_disp_mm"] for r in rows], [r["ours_disp_mm"] for r in rows])
    stress = agreement([r["gt_stress_pa"] * pa_to_mpa for r in rows], [r["ours_stress_pa"] * pa_to_mpa for r in rows])
    return {"displacement_mm": disp, "stress_mpa": stress}


def bulk_stress_stats(recon):
    pos, edges, lengths = recon
    s = edge_stress(pos[-1], edges, lengths) / 1e6
    a = np.abs(s)
    return {"signed_median": np.median(s), "signed_p90": np.percentile(s, 90), "signed_max": s.max(),
            "abs_median": np.median(a), "abs_p90": np.percentile(a, 90), "abs_p99": np.percentile(a, 99), "abs_max": a.max()}


# ---------------------------------------------------------------------------
# Comparison against the paper
# ---------------------------------------------------------------------------
def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        out.update(flatten(v, key) if isinstance(v, dict) else {key: v})
    return out


def compare(results, expected):
    """Round each computed value to the decimals printed in the paper and compare."""
    computed = flatten(results)
    rows, n_match = [], 0
    for key, (value, decimals) in flatten_expected(expected).items():
        got = computed.get(key)
        match = got is not None and round(got, decimals) == round(value, decimals)
        n_match += match
        rows.append((key, value, None if got is None else round(got, decimals + 1), "ok" if match else "DIFF"))
    return rows, n_match


def flatten_expected(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten_expected(v, key))
        else:
            out[key] = (v[0], v[1])  # [value, decimals printed in paper]
    return out


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results_synthetic"))
    ap.add_argument("--expected", type=Path, default=here / "expected_arxiv_v1.json")
    args = ap.parse_args()
    root, out = args.data_root, args.out
    out.mkdir(parents=True, exist_ok=True)

    regions = json.loads((root / "regions.json").read_text())
    print(f"UNIT_TO_MM = {UNIT_TO_MM:.6f} mm per scene unit; {len(regions)} ROIs")

    print("Loading ground truth ...")
    gt_bulk = load_gt(root / "gt/translate.npz")
    gt_pull = {p: load_gt(root / f"gt/pull_{p}mm.npz") for p in PULLS_MM}
    recon = {name: {p: load_recon(root / f"recon/{name}/pull_{p}mm.npy") for p in PULLS_MM}
             for name in ("pull_scf_A", "pull_scf_B", "pull_no_scf")}
    recon_bulk = load_recon(root / "recon/translate/translate.npy")

    results = {"table1": {}, "table1_setB": {}}
    print("Table 1 / S1 (bulk) ...")
    results["table1"]["bulk"] = table1_row(gt_bulk, recon_bulk, regions)
    results["table1_setB"]["bulk"] = results["table1"]["bulk"]
    for p in PULLS_MM:
        print(f"Table 1 / S1 ({p} mm) ...")
        results["table1"][f"{p}mm"] = table1_row(gt_pull[p], recon["pull_scf_A"][p], regions)
        results["table1_setB"][f"{p}mm"] = table1_row(gt_pull[p], recon["pull_scf_B"][p], regions)

    print("ROI peak tables and agreement (SCF / no SCF) ...")
    roi_scf = peak_roi_table(gt_pull, recon["pull_scf_B"], regions)
    roi_noscf = peak_roi_table(gt_pull, recon["pull_no_scf"], regions)
    roi_A = peak_roi_table(gt_pull, recon["pull_scf_A"], regions)
    results["agreement_scf"] = agreement_block(roi_scf)
    results["agreement_no_scf"] = agreement_block(roi_noscf)
    # Clean SCF ablation: pull_scf_A has the same clusters and centroids as pull_scf_B
    # but no spatial-coherence pass (pull_scf_B ~= SCF(pull_scf_A)).
    results["agreement_setA"] = agreement_block(roi_A)
    results["table1_no_scf"] = {f"{p}mm": table1_row(gt_pull[p], recon["pull_no_scf"][p], regions) for p in PULLS_MM}
    results["bulk_stress"] = bulk_stress_stats(recon_bulk)

    (out / "results.json").write_text(json.dumps(to_builtin(results), indent=2))
    for name, rows in (("roi_peaks_scf.csv", roi_scf), ("roi_peaks_no_scf.csv", roi_noscf), ("roi_peaks_setA.csv", roi_A)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    expected = json.loads(args.expected.read_text())
    rows, n_match = compare(results, expected)
    lines = ["| quantity | paper | reproduced | status |", "|---|---|---|---|"]
    lines += [f"| {k} | {v} | {g} | {s} |" for k, v, g, s in rows]
    report = "\n".join(lines) + f"\n\n{n_match}/{len(rows)} values match the paper at its printed precision.\n"
    (out / "comparison.md").write_text(report)
    print("\n" + report)
    notes = expected.get("_notes", {})
    for k, v, g, s in rows:
        if s != "ok":
            note = next((n for prefix, n in notes.items() if k.startswith(prefix)), "")
            print(f"  DIFF {k}: paper {v}, reproduced {g}" + (f"  [{note}]" if note else ""))
    print(f"\nOutputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
