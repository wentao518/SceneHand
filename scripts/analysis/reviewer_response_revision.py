#!/usr/bin/env python3
"""Reviewer-critical revision utilities.

This script uses existing logs only. It does not run model inference.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper/figures"
EVID = ROOT / "paper/evidence"


def setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": 8,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )


def crop_center(img: Image.Image, aspect: float = 16 / 9) -> Image.Image:
    w, h = img.size
    current = w / h
    if current > aspect:
        new_w = int(h * aspect)
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = int(w / aspect)
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def load_img(path: Path, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = crop_center(img)
    img = img.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(img)


def instruction(dataset: str, sid: str) -> str:
    root = ROOT / ("data/samples_v1_canonical" if dataset == "Custom-20" else "data/samples_v2_ho3d180")
    return (root / sid / "instruction.txt").read_text(encoding="utf-8").strip()


def make_qualitative_figure() -> None:
    """Create real rendered source/final panels for the main text."""
    setup()
    cases = [
        ("Custom-20", "sample_03", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_scenehand_all"),
        ("Custom-20", "sample_13", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_scenehand_all"),
        ("HO-3D-180", "sample_076", ROOT / "data/samples_v2_ho3d180", ROOT / "logs/2026-06-23/ho3d180_clean_ablation_full"),
    ]
    panel_size = (560, 315)
    fig, axes = plt.subplots(len(cases), 2, figsize=(6.25, 4.7))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.018, top=0.92, wspace=0.035, hspace=0.08)
    column_titles = ["Source RGB-D frame", "SceneHand rendered output"]
    for row, (dataset, sid, data_root, log_root) in enumerate(cases):
        src = load_img(data_root / sid / "rgb.jpg", panel_size)
        final_path = log_root / sid / f"{sid}_final_frame.png"
        if not final_path.exists():
            final_path = log_root / sid / f"{sid}_overlay_preview.jpg"
        final = load_img(final_path, panel_size)
        instr = instruction(dataset, sid)
        if len(instr) > 70:
            instr = instr[:67].rstrip() + "..."
        for col, img in enumerate([src, final]):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(column_titles[col], fontweight="bold", fontsize=10, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_edgecolor("#D0D5DD")
            ax.text(
                0.015,
                0.955,
                f"{dataset} {sid}" if col == 0 else instr,
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.5,
                color="white",
                bbox=dict(facecolor="black", alpha=0.58, edgecolor="none", pad=2.2),
            )
            if col == 1:
                ax.text(
                    0.985,
                    0.045,
                    "rendered overlay",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=7,
                    color="#F2F4F7",
                    bbox=dict(facecolor="#17212B", alpha=0.58, edgecolor="none", pad=2.0),
                )
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig2_qualitative_renderings.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig2_qualitative_renderings.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (FIG / "fig2_caption.md").write_text(
        "# Figure 2 caption draft\n\n"
        "**Fig. 2 | Qualitative source-scene renderings.** Each row shows the source RGB-D frame and the corresponding SceneHand rendered output from existing run artifacts. The examples span Custom-20 and HO-3D-180 and are included to show actual visual outputs rather than only trajectory plots.\n",
        encoding="utf-8",
    )


def read_success(path: Path) -> dict[str, bool]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        r["sample_id"]: (
            str(r.get("status", "")).strip().lower() == "success"
            or str(r.get("failure_type", "")).strip().upper() == "OK"
        )
        for r in rows
    }


def exact_mcnemar_like(better: int, worse: int) -> float:
    """Two-sided exact binomial sign test on discordant pairs."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    prob = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2 * prob)


def make_success_significance() -> None:
    pairs = [
        (
            "Custom-20",
            EVID / "custom20_b1_baseline/per_sample.csv",
            EVID / "custom20_scenehand_all/per_sample.csv",
        ),
        (
            "HO-3D-180",
            EVID / "ho3d180_b1_wilor_linear/per_sample.csv",
            EVID / "ho3d180_clean_ablation_full/per_sample.csv",
        ),
    ]
    rows = []
    for dataset, base_path, scene_path in pairs:
        base = read_success(base_path)
        scene = read_success(scene_path)
        ids = sorted(set(base) & set(scene))
        scene_only = sum(scene[i] and not base[i] for i in ids)
        base_only = sum(base[i] and not scene[i] for i in ids)
        both_ok = sum(scene[i] and base[i] for i in ids)
        both_fail = sum((not scene[i]) and (not base[i]) for i in ids)
        rows.append(
            {
                "dataset": dataset,
                "n_pairs": len(ids),
                "both_success": both_ok,
                "both_fail": both_fail,
                "scenehand_only_success": scene_only,
                "b1_only_success": base_only,
                "exact_two_sided_p": exact_mcnemar_like(scene_only, base_only),
            }
        )
    out = EVID / "success_rate_significance_audit.json"
    out.write_text(json.dumps({"test": "exact two-sided binomial sign test on discordant paired success outcomes", "rows": rows}, indent=2), encoding="utf-8")
    md = ["# Success-rate significance audit", "", "| Dataset | n pairs | both success | both fail | SceneHand-only success | B1-only success | exact p |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(
            f"| {r['dataset']} | {r['n_pairs']} | {r['both_success']} | {r['both_fail']} | "
            f"{r['scenehand_only_success']} | {r['b1_only_success']} | {r['exact_two_sided_p']:.3f} |"
        )
    md.append("\nInterpretation: paired success-rate differences are not statistically significant at conventional thresholds; the manuscript should lead with velocity-distribution and auditability evidence, not success-rate superiority.")
    (EVID / "success_rate_significance_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def sync_bundle_and_zip() -> None:
    bundle = ROOT / "paper/overleaf_bundle"
    (bundle / "figures").mkdir(parents=True, exist_ok=True)
    (bundle / "tables").mkdir(parents=True, exist_ok=True)
    for src in [
        ROOT / "paper/eccv_main.tex",
        ROOT / "paper/main.bib",
    ]:
        shutil.copy2(src, bundle / ("main.tex" if src.name == "eccv_main.tex" else src.name))
    for table in sorted((ROOT / "paper/tables").glob("table*.tex")):
        shutil.copy2(table, bundle / "tables" / table.name)
    for fig in [
        "fig1_pipeline_overview.png",
        "fig2_qualitative_renderings.pdf",
        "fig3_cross_domain_ablation.pdf",
        "fig4_trajectory_profiles.pdf",
        "fig5_paired_trajectory_scatter.pdf",
        "fig6_stage_timing.pdf",
        "fig7_instruction_type_heatmap.pdf",
    ]:
        shutil.copy2(FIG / fig, bundle / "figures" / fig)
    subprocess.run(["zip", "-qr", "overleaf_bundle.zip", "overleaf_bundle"], cwd=ROOT / "paper", check=True)
    shutil.copy2(ROOT / "paper/overleaf_bundle.zip", ROOT / "paper/scenehand_eccv_20260624_reviewer_revision.zip")


def main() -> None:
    make_qualitative_figure()
    make_success_significance()
    sync_bundle_and_zip()


if __name__ == "__main__":
    main()
