from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.5

CUSTOM = "#4C78A8"
HO3D = "#C46A3D"
RED = "#B84A4A"
BLUE = "#3569A8"
GREY = "#9A9A9A"
LIGHT_GREY = "#D6D6D6"


VARIANTS = [
    ("B1\nbaseline", "B1 baseline", "custom20_b1_baseline", "ho3d180_b1_wilor_linear"),
    ("+MANO\nrefine", "B1 + MANO refinement", "custom20_b1_plus_refinement", "ho3d180_b1_plus_refinement"),
    ("+structured\nparse", "B1 + structured parsing", "custom20_b1_plus_parsing", "ho3d180_b1_plus_parsing"),
    ("SceneHand\ncore", "SceneHand (core)", "custom20_b1_plus_minjerk", "ho3d180_b1_plus_minjerk"),
    ("Optional\nfull stack", "Optional full stack", "custom20_scenehand_all", "ho3d180_clean_ablation_full"),
]

RUN_ROOTS = {
    "custom20_b1_baseline": ROOT / "logs/2026-06-25/custom20_b1_baseline",
    "custom20_b1_plus_refinement": ROOT / "logs/2026-06-25/custom20_b1_plus_refinement",
    "custom20_b1_plus_parsing": ROOT / "logs/2026-06-25/custom20_b1_plus_parsing",
    "custom20_b1_plus_minjerk": ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk",
    "custom20_scenehand_all": ROOT / "logs/2026-06-25/custom20_scenehand_all",
    "ho3d180_b1_wilor_linear": ROOT / "logs/2026-06-23/ho3d180_b1_wilor_linear",
    "ho3d180_b1_plus_refinement": ROOT / "logs/2026-06-23/ho3d180_b1_plus_refinement",
    "ho3d180_b1_plus_parsing": ROOT / "logs/2026-06-23/ho3d180_b1_plus_parsing",
    "ho3d180_b1_plus_minjerk": ROOT / "logs/2026-06-23/ho3d180_b1_plus_minjerk",
    "ho3d180_clean_ablation_full": ROOT / "logs/2026-06-23/ho3d180_clean_ablation_full",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10,
        }
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stage_summary(root: Path, sample_id: str, stage: int, name: str) -> dict | None:
    path = root / sample_id / f"stage_{stage:02d}_{name}" / "summary.json"
    if not path.exists():
        return None
    return load_json(path)


def sample_ids(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("sample_*") if p.is_dir())


def trajectory_delta_and_pass(root: Path, sample_id: str) -> tuple[float, bool]:
    summary = stage_summary(root, sample_id, 7, "trajectory")
    if summary is None:
        return math.nan, False
    outputs = summary.get("outputs") or {}
    value = outputs.get("max_velocity_delta_mps")
    passed = bool(outputs.get("validation_passed")) if value is not None else False
    if value is None:
        text = str(outputs.get("error", ""))
        match = re.search(r"adjacent velocity delta ([0-9.]+) >=", text)
        if not match:
            raise ValueError(f"cannot recover max velocity delta from {root}/{sample_id}")
        value = float(match.group(1))
    return float(value), passed


def trajectory_values(root: Path) -> list[float]:
    values = [trajectory_delta_and_pass(root, sid)[0] for sid in sample_ids(root)]
    return [value for value in values if math.isfinite(value)]


def reprojection_pairs(root: Path) -> list[tuple[str, float, float]]:
    pairs = []
    for sid in sample_ids(root):
        summary = stage_summary(root, sid, 5, "hand")
        if not summary:
            continue
        outputs = summary.get("outputs") or {}
        before = outputs.get("keypoint_error_before")
        after = outputs.get("keypoint_error_after")
        if before and after:
            pairs.append((sid, float(before["mean_px"]), float(after["mean_px"])))
    return pairs


def success_rows() -> list[dict]:
    table = load_json(ROOT / "paper/evidence/cross_domain_ablation_table.json")
    rows = []
    by_variant = {row["variant"]: row for row in table["rows"]}
    for _, label, _, _ in VARIANTS:
        rows.append(by_variant[label])
    return rows


def draw_success_panel(ax: plt.Axes) -> None:
    rows = success_rows()
    x = np.arange(len(rows))
    width = 0.36
    custom_rates = [r["custom20"]["success_count"] / r["custom20"]["sample_count"] * 100 for r in rows]
    ho_rates = [r["ho3d180"]["success_count"] / r["ho3d180"]["sample_count"] * 100 for r in rows]
    ax.bar(x - width / 2, custom_rates, width, color=CUSTOM, label="Custom-20")
    ax.bar(x + width / 2, ho_rates, width, color=HO3D, label="HO-3D-180")
    for i, r in enumerate(rows):
        ax.text(i - width / 2, custom_rates[i] + 1.2, r["custom20"]["success"], ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, ho_rates[i] + 1.2, r["ho3d180"]["success"], ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([v[0] for v in VARIANTS])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Pipeline success rate (%)")
    ax.set_title("a  Cross-domain paired ablation", loc="left", fontweight="bold")
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.01), handlelength=1.2, columnspacing=1.2)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.set_axisbelow(True)


def draw_violin(ax: plt.Axes, dataset: str, linear_root: Path, mj_root: Path, color: str) -> None:
    data = [trajectory_values(linear_root), trajectory_values(mj_root)]
    parts = ax.violinplot(data, positions=[0, 1], widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(color)
        body.set_edgecolor("#404040")
        body.set_alpha(0.28)
        body.set_linewidth(0.7)
    bp = ax.boxplot(data, positions=[0, 1], widths=0.22, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set(facecolor="white", edgecolor="#404040", linewidth=0.8)
    for key in ["whiskers", "caps", "medians"]:
        for artist in bp[key]:
            artist.set(color="#404040", linewidth=0.8)
    rng = np.random.default_rng(42)
    for i, values in enumerate(data):
        ax.scatter(np.full(len(values), i) + rng.normal(0, 0.035, len(values)), values, s=8, color=color, alpha=0.45, edgecolors="none")
    ax.axhline(THRESHOLD, color="#6E6E6E", linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Linear", "Min-jerk"])
    ax.set_title(dataset)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.set_axisbelow(True)


def draw_reprojection(ax: plt.Axes, dataset: str, root: Path, display_reduction: str) -> None:
    pairs = reprojection_pairs(root)
    before = np.array([p[1] for p in pairs], dtype=float)
    after = np.array([p[2] for p in pairs], dtype=float)
    order = np.argsort(before)
    rng = np.random.default_rng(7)
    for idx in order:
        jitter = rng.normal(0, 0.015)
        ax.plot([0 + jitter, 1 + jitter], [before[idx], after[idx]], color=LIGHT_GREY, linewidth=0.55, zorder=1)
    ax.scatter(np.zeros_like(before), before, s=15, color=RED, alpha=0.75, label="Before", zorder=2, edgecolors="white", linewidths=0.25)
    ax.scatter(np.ones_like(after), after, s=15, color=BLUE, alpha=0.80, label="After", zorder=3, edgecolors="white", linewidths=0.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "After"])
    ymax = max(float(np.nanmax(before)), float(np.nanmax(after))) * 1.08
    ax.set_ylim(0, ymax)
    ax.set_title(dataset)
    ax.text(0.98, 0.94, f"mean reduction\n{display_reduction}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
    ax.set_axisbelow(True)


def make_fig3() -> None:
    setup_style()
    fig = plt.figure(figsize=(7.2, 7.9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.82, wspace=0.34)
    ax_a = fig.add_subplot(gs[0, :])
    draw_success_panel(ax_a)
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1], sharey=ax_b1)
    draw_violin(ax_b1, "Custom-20", RUN_ROOTS["custom20_b1_baseline"], RUN_ROOTS["custom20_b1_plus_minjerk"], CUSTOM)
    draw_violin(ax_b2, "HO-3D-180", RUN_ROOTS["ho3d180_b1_wilor_linear"], RUN_ROOTS["ho3d180_b1_plus_minjerk"], HO3D)
    ax_b1.set_title("", loc="center")
    ax_b2.set_title("", loc="center")
    ax_b1.set_ylabel("Max velocity Δv (m/s)")
    ax_b1.set_title("b  Trajectory smoothness: Custom-20", loc="left", fontweight="bold", pad=10, fontsize=9)
    ax_b2.set_title("Trajectory smoothness: HO-3D-180", loc="left", fontweight="bold", pad=10, fontsize=9)
    ax_b2.text(1.02, THRESHOLD, "validator threshold", transform=ax_b2.get_yaxis_transform(), va="center", fontsize=7, color="#555555")
    ax_c1 = fig.add_subplot(gs[2, 0])
    ax_c2 = fig.add_subplot(gs[2, 1], sharey=ax_c1)
    draw_reprojection(ax_c1, "Custom-20", RUN_ROOTS["custom20_scenehand_all"], "76.1%")
    draw_reprojection(ax_c2, "HO-3D-180", RUN_ROOTS["ho3d180_clean_ablation_full"], "80.6%")
    ax_c1.set_title("", loc="center")
    ax_c2.set_title("", loc="center")
    ax_c1.set_ylabel("Mean reprojection error (px)")
    ax_c1.set_title("c  MANO refinement reprojection error:\nCustom-20", loc="left", fontweight="bold", pad=10, fontsize=9)
    ax_c2.set_title("MANO refinement reprojection error:\nHO-3D-180", loc="left", fontweight="bold", pad=10, fontsize=9)
    ax_c2.legend(loc="lower right", handletextpad=0.4)
    out = ROOT / "paper/figures/fig3_cross_domain_ablation.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def paired_rows() -> list[dict]:
    pairs = [
        ("Custom-20", RUN_ROOTS["custom20_b1_plus_minjerk"], RUN_ROOTS["custom20_b1_baseline"]),
        ("HO-3D-180", RUN_ROOTS["ho3d180_b1_plus_minjerk"], RUN_ROOTS["ho3d180_b1_wilor_linear"]),
    ]
    rows = []
    for dataset, mj_root, linear_root in pairs:
        ids = sorted(set(sample_ids(mj_root)) & set(sample_ids(linear_root)))
        for sid in ids:
            mj_delta, mj_pass = trajectory_delta_and_pass(mj_root, sid)
            linear_delta, linear_pass = trajectory_delta_and_pass(linear_root, sid)
            diff = mj_delta - linear_delta if math.isfinite(mj_delta) and math.isfinite(linear_delta) else math.nan
            rows.append(
                {
                    "sample_id": sid,
                    "dataset": dataset,
                    "MJ_delta_v_mps": mj_delta,
                    "Linear_delta_v_mps": linear_delta,
                    "MJ_pass": mj_pass,
                    "Linear_pass": linear_pass,
                    "MJ_minus_Linear": diff,
                }
            )
    return rows


def write_paired_table(rows: list[dict]) -> None:
    csv_path = ROOT / "paper/evidence/paired_trajectory_robustness_table.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            clean = {key: ("NA" if isinstance(value, float) and math.isnan(value) else value) for key, value in row.items()}
            writer.writerow(clean)
    lines = ["# Paired trajectory robustness table", ""]
    for dataset in ["Custom-20", "HO-3D-180"]:
        sub = [row for row in rows if row["dataset"] == dataset]
        lines += [f"## {dataset}", ""]
        lines.append("| Metric | MJ Δv | Linear Δv | MJ - Linear |")
        lines.append("|---|---:|---:|---:|")
        for stat_name, fn in [
            ("mean", np.mean),
            ("median", np.median),
            ("p25", lambda a: np.percentile(a, 25)),
            ("p75", lambda a: np.percentile(a, 75)),
            ("min", np.min),
            ("max", np.max),
        ]:
            mj = np.array([r["MJ_delta_v_mps"] for r in sub if math.isfinite(r["MJ_delta_v_mps"])], dtype=float)
            lin = np.array([r["Linear_delta_v_mps"] for r in sub if math.isfinite(r["Linear_delta_v_mps"])], dtype=float)
            diff = np.array([r["MJ_minus_Linear"] for r in sub if math.isfinite(r["MJ_minus_Linear"])], dtype=float)
            lines.append(f"| {stat_name} | {fn(mj):.3f} | {fn(lin):.3f} | {fn(diff):.3f} |")
        rescued = sum((not r["Linear_pass"]) and r["MJ_pass"] for r in sub)
        linear_fail = sum(not r["Linear_pass"] for r in sub)
        mj_fail = sum(not r["MJ_pass"] for r in sub)
        lines += ["", f"Violator counts: Linear fail / MJ pass = {rescued}; Linear fails = {linear_fail}; MJ fails = {mj_fail}.", ""]
    (ROOT / "paper/evidence/paired_trajectory_robustness_table.md").write_text("\n".join(lines), encoding="utf-8")


def make_fig5(rows: list[dict]) -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    finite_rows = [r for r in rows if math.isfinite(r["MJ_delta_v_mps"]) and math.isfinite(r["Linear_delta_v_mps"])]
    for dataset, color, marker in [("Custom-20", CUSTOM, "o"), ("HO-3D-180", HO3D, "o")]:
        sub = [r for r in finite_rows if r["dataset"] == dataset]
        ax.scatter(
            [r["MJ_delta_v_mps"] for r in sub],
            [r["Linear_delta_v_mps"] for r in sub],
            s=18 if dataset == "HO-3D-180" else 26,
            color=color,
            marker=marker,
            alpha=0.72,
            edgecolors="white",
            linewidths=0.25,
            label=dataset,
        )
    lim = max(max(r["MJ_delta_v_mps"] for r in finite_rows), max(r["Linear_delta_v_mps"] for r in finite_rows), 1.25) * 1.06
    ax.plot([0, lim], [0, lim], color=GREY, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axvline(THRESHOLD, color="#6E6E6E", linewidth=0.8, linestyle=(0, (4, 3)))
    ax.axhline(THRESHOLD, color="#6E6E6E", linewidth=0.8, linestyle=(0, (4, 3)))
    rescued = sum((not r["Linear_pass"]) and r["MJ_pass"] for r in rows)
    ax.text(0.08, 0.92, f"n = {len(rows)} paired samples", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.text(0.96, 0.58, f"Linear fails,\nMJ passes\n{rescued} samples", transform=ax.transAxes, ha="right", va="center", fontsize=8)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Min-jerk max velocity Δv (m/s)")
    ax.set_ylabel("Linear max velocity Δv (m/s)")
    ax.set_title("Paired trajectory robustness", loc="left", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(color="#E8E8E8", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.savefig(ROOT / "paper/figures/fig5_paired_trajectory_scatter.pdf", bbox_inches="tight")
    plt.close(fig)


def write_caption() -> None:
    caption = """# Figure 3 caption draft

**Fig. 3 | Cross-domain paired ablation evidence.** **a,** Pipeline success rate for five paired variants on Custom-20 and HO-3D-180, using a shared valid grounding cache within each dataset. Fractions above bars indicate successful samples over total samples. **b,** Distribution of per-sample maximum adjacent velocity change (Δv) for linear interpolation versus min-jerk interpolation. The dashed line marks the Stage-7 validator threshold of 0.5 m/s. **c,** Paired MANO keypoint reprojection error before and after refinement for samples with refinement diagnostics. Grey lines connect matched samples; red and blue points denote before and after refinement, respectively. Insets report the mean reduction used in the manuscript summary.
"""
    (ROOT / "paper/figures/fig3_caption.md").write_text(caption, encoding="utf-8")


def main() -> None:
    make_fig3()
    rows = paired_rows()
    if len(rows) != 200:
        raise RuntimeError(f"expected 200 paired trajectory rows, got {len(rows)}")
    write_paired_table(rows)
    make_fig5(rows)
    write_caption()


if __name__ == "__main__":
    main()
