from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.common.contracts import BoundingBox
from code.common.data_io import load_sample
from code.object_hand_estimation.geometry import build_geometry
from code.object_hand_estimation.hand_estimation import HandEstimationContext, estimate_hand
from code.object_hand_estimation.segmentation import SegmentationContext, segment_from_bbox
from code.trajectory_prediction.interpolation import interpolate_keyframes
from code.trajectory_prediction.keyframes import build_keyframes
from code.trajectory_prediction.validation import validate_trajectory


STAGES = [
    (1, "load"), (2, "grounding"), (3, "segmentation"), (4, "geometry"),
    (5, "hand"), (6, "parse"), (7, "trajectory"), (8, "render"),
]

VARIANTS = [
    ("B1 baseline", "custom20_b1_baseline", "ho3d180_b1_wilor_linear"),
    ("B1 + MANO refinement", "custom20_b1_plus_refinement", "ho3d180_b1_plus_refinement"),
    ("B1 + structured parsing", "custom20_b1_plus_parsing", "ho3d180_b1_plus_parsing"),
    ("B1 + min-jerk", "custom20_b1_plus_minjerk", "ho3d180_b1_plus_minjerk"),
    ("SceneHand (all)", "custom20_scenehand_all", "ho3d180_clean_ablation_full"),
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

SAMPLE_ROOTS = {
    "Custom-20": ROOT / "data/samples_v1_canonical",
    "HO-3D-180": ROOT / "data/samples_v2_ho3d180",
}
CUSTOM_IDS = {f"sample_{i:02d}" for i in range(1, 21)}

COLORS = {
    "load": "#B9B9B9", "grounding": "#5B8CC0", "segmentation": "#68A87D",
    "geometry": "#B8A257", "hand": "#8C6BB1", "parse": "#D08B45",
    "trajectory": "#C65A5A", "render": "#6E7F8D",
}


def setup_plot() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
    })


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def sample_ids(run_root: Path) -> list[str]:
    return sorted(p.name for p in run_root.glob("sample_*") if p.is_dir())


def stage_summary(run_root: Path, sample_id: str, index: int, name: str) -> dict[str, Any]:
    return load_json(run_root / sample_id / f"stage_{index:02d}_{name}" / "summary.json", {}) or {}


def stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ["mean", "median", "std", "p25", "p75", "min", "max", "n"]}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size), "mean": float(np.mean(arr)), "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "p25": float(np.percentile(arr, 25)), "p75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def generate_efficiency() -> None:
    out = ROOT / "paper/evidence/efficiency_analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    means: dict[tuple[str, str], dict[str, float]] = {}
    for label, custom_name, ho_name in VARIANTS:
        for dataset, run_name in [("Custom-20", custom_name), ("HO-3D-180", ho_name)]:
            run_root = RUN_ROOTS[run_name]
            means[(dataset, label)] = {}
            for _, stage in STAGES:
                values = []
                for sid in sample_ids(run_root):
                    for idx, name in STAGES:
                        if name == stage:
                            elapsed = stage_summary(run_root, sid, idx, name).get("elapsed_seconds")
                            if isinstance(elapsed, (int, float)):
                                values.append(float(elapsed))
                            break
                s = stats(values)
                means[(dataset, label)][stage] = s["mean"] or 0.0
                rows.append({"dataset": dataset, "variant": label, "run_name": run_name, "stage": stage, **s})
    (out / "timing_breakdown.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    write_csv(out / "timing_breakdown.csv", rows)
    lines = ["# Table 5. Stage-wise wall-clock breakdown", "", "| Dataset | Variant | Stage | mean | median | std | p25 | p75 | n |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        fmt = lambda x: "NA" if x is None else f"{float(x):.3f}"
        lines.append(f"| {r['dataset']} | {r['variant']} | {r['stage']} | {fmt(r['mean'])} | {fmt(r['median'])} | {fmt(r['std'])} | {fmt(r['p25'])} | {fmt(r['p75'])} | {r['n'] or 0} |")
    (out / "timing_breakdown.md").write_text("\n".join(lines) + "\n")

    setup_plot()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True)
    short = ["B1", "+refine", "+parse", "+MJ", "all"]
    for ax, dataset in zip(axes, ["Custom-20", "HO-3D-180"]):
        x = np.arange(len(VARIANTS))
        bottom = np.zeros(len(VARIANTS))
        for _, stage in STAGES:
            vals = np.array([means[(dataset, label)].get(stage, 0.0) for label, _, _ in VARIANTS])
            ax.bar(x, vals, bottom=bottom, color=COLORS[stage], label=stage, width=0.72)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=25, ha="right")
        ax.set_title(dataset)
        ax.grid(axis="y", color="#E8E8E8", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean wall-clock time (s)")
    axes[0].set_title("Custom-20", loc="center")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.tight_layout(rect=(0, 0, 0.88, 1.0))
    (ROOT / "paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "paper/figures/fig6_stage_timing.pdf", bbox_inches="tight")
    plt.close(fig)


def instruction(sample_id: str) -> str:
    root = SAMPLE_ROOTS["Custom-20"] if sample_id in CUSTOM_IDS else SAMPLE_ROOTS["HO-3D-180"]
    return (root / sample_id / "instruction.txt").read_text(encoding="utf-8").strip()


def verb_from_instruction(text: str) -> str:
    lower = text.lower().strip()
    rules = [
        ("pick up", "pick up"), ("turn on", "turn on"), ("unplug", "unplug"),
        ("rotate", "rotate"), ("move", "move"), ("pull", "pull"), ("open", "open"),
        ("grasp", "grasp"), ("lift", "lift"),
    ]
    for needle, label in rules:
        if lower.startswith(needle) or f" {needle} " in lower:
            return label
    return lower.split()[0].strip(".,") if lower else "unknown"


def run_success(run_root: Path, sample_id: str) -> bool:
    summary = load_json(run_root / "inference_20_summary.json", {"samples": {}})
    return (summary.get("samples", {}).get(sample_id, {}) or {}).get("status") == "success"


def generate_primitive_and_instruction() -> None:
    prim_out = ROOT / "paper/evidence/primitive_diversity_analysis"
    prim_out.mkdir(parents=True, exist_ok=True)
    main_runs = [("Custom-20", RUN_ROOTS["custom20_scenehand_all"]), ("HO-3D-180", RUN_ROOTS["ho3d180_clean_ablation_full"])]
    simple = ["approach", "grasp", "lift", "retreat"]
    records = []
    for dataset, root in main_runs:
        summary = load_json(root / "inference_20_summary.json", {"samples": {}})
        for sid in sample_ids(root):
            parse = stage_summary(root, sid, 6, "parse")
            seq = ((parse.get("outputs") or {}).get("primitive_sequence") or [])
            complex_prims = sorted(set(seq) - set(simple))
            status = (summary.get("samples", {}).get(sid, {}) or {}).get("status", "missing")
            records.append({"dataset": dataset, "sample_id": sid, "sequence": seq, "is_simple": seq == simple, "complex_primitives": complex_prims, "status": status})
    summary = {
        "sample_count": len(records),
        "simple_count": sum(r["is_simple"] for r in records),
        "complex_count": sum(bool(r["complex_primitives"]) for r in records),
        "primitive_counts": dict(Counter(p for r in records for p in r["sequence"])),
        "by_status": {},
    }
    for status in sorted(set(r["status"] for r in records)):
        sub = [r for r in records if r["status"] == status]
        summary["by_status"][status] = {"n": len(sub), "simple": sum(r["is_simple"] for r in sub), "complex": sum(bool(r["complex_primitives"]) for r in sub)}
    (prim_out / "summary.json").write_text(json.dumps({"summary": summary, "records": records}, indent=2) + "\n")
    setup_plot()
    counts = Counter(p for r in records for p in r["sequence"])
    labels = sorted(counts, key=counts.get, reverse=True)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.bar(labels, [counts[l] for l in labels], color="#5B8CC0")
    ax.set_ylabel("Primitive occurrences")
    ax.set_title("Primitive diversity across main paired runs", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(prim_out / "plot.pdf", bbox_inches="tight")
    plt.close(fig)

    # Instruction-type breakdown across the five paired variants.
    all_ids = [f"sample_{i:02d}" for i in range(1, 21)] + [f"sample_{i:03d}" for i in range(21, 201)]
    verbs = sorted(set(verb_from_instruction(instruction(sid)) for sid in all_ids))
    rows = []
    for label, custom_name, ho_name in VARIANTS:
        for verb in verbs:
            ids = [sid for sid in all_ids if verb_from_instruction(instruction(sid)) == verb]
            ok = 0
            for sid in ids:
                run = RUN_ROOTS[custom_name] if sid in CUSTOM_IDS else RUN_ROOTS[ho_name]
                ok += int(run_success(run, sid))
            rows.append({"variant": label, "verb": verb, "success_count": ok, "sample_count": len(ids), "success_rate": ok / len(ids) if ids else None})
    by_verb = defaultdict(dict)
    for r in rows:
        by_verb[r["verb"]][r["variant"]] = r["success_rate"]
    dependencies = []
    for verb, vals in by_verb.items():
        base = vals.get("B1 baseline")
        if base is None:
            continue
        dependencies.append({
            "verb": verb,
            "structured_parsing_delta": (vals.get("B1 + structured parsing") or 0) - base,
            "min_jerk_delta": (vals.get("B1 + min-jerk") or 0) - base,
            "refinement_delta": (vals.get("B1 + MANO refinement") or 0) - base,
        })
    best_parse = max(dependencies, key=lambda r: r["structured_parsing_delta"]) if dependencies else None
    best_mj = max(dependencies, key=lambda r: r["min_jerk_delta"]) if dependencies else None
    out = {"rows": rows, "dependencies": dependencies, "most_structured_parsing_dependent": best_parse, "most_min_jerk_dependent": best_mj}
    (ROOT / "paper/evidence/instruction_type_breakdown.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["# Instruction-type breakdown", "", "| Verb | Variant | success | rate |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['verb']} | {r['variant']} | {r['success_count']}/{r['sample_count']} | {r['success_rate']:.3f} |")
    lines += ["", f"Most structured-parsing-dependent verb: `{best_parse}`", f"Most min-jerk-dependent verb: `{best_mj}`"]
    (ROOT / "paper/evidence/instruction_type_breakdown.md").write_text("\n".join(lines) + "\n")

    mat = np.array([[by_verb[v].get(label, np.nan) for label, _, _ in VARIANTS] for v in verbs], dtype=float)
    fig, ax = plt.subplots(figsize=(6.6, max(2.2, 0.35 * len(verbs) + 1.0)))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap=mpl.colors.LinearSegmentedColormap.from_list("succ", ["#F2F0ED", "#6FA6C9", "#1F5A85"]))
    ax.set_yticks(np.arange(len(verbs)))
    ax.set_yticklabels(verbs)
    ax.set_xticks(np.arange(len(VARIANTS)))
    ax.set_xticklabels(["B1", "+refine", "+parse", "+MJ", "all"], rotation=25, ha="right")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if mat[i,j] > 0.65 else "#303030")
    ax.set_title("Success rate by instruction type", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Success rate")
    fig.tight_layout()
    fig.savefig(ROOT / "paper/figures/fig7_instruction_type_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def cached_bbox(run_root: Path, sid: str) -> BoundingBox:
    data = load_json(run_root / sid / "grounding_diagnostics.json", {})
    return BoundingBox(*(float(v) for v in data["final_bbox"]))


def compute_profile(sample_root: Path, cache_root: Path, sid: str) -> dict[str, Any]:
    sample = load_sample(sample_root / sid)
    bbox = cached_bbox(cache_root, sid)
    with SegmentationContext() as seg_ctx:
        seg = segment_from_bbox(sample.rgb, bbox, cached_model=seg_ctx)
    geom = build_geometry(sample.rgb, sample.depth_m, seg.mask, bbox, sample.intrinsics)
    focal = (sample.intrinsics.fx + sample.intrinsics.fy) * 0.5 * 256.0 / max(sample.rgb.shape[:2])
    with HandEstimationContext(focal) as hand_ctx:
        hand = estimate_hand(sample.rgb, sample.depth_m, sample.intrinsics, geom.object_center, cached_pipeline=hand_ctx)
    primitives = [{"type": "approach"}, {"type": "grasp"}, {"type": "lift", "height_m": 0.10}, {"type": "retreat"}]
    keyframes = build_keyframes(primitives, geom, hand)
    out = {}
    for mode in ["linear", "min_jerk"]:
        traj = interpolate_keyframes(keyframes, profile=mode)
        val = validate_trajectory(traj)
        pos = traj.hand_transforms[:, :3, 3]
        vel = np.diff(pos, axis=0) * traj.fps
        dv = np.linalg.norm(np.diff(vel, axis=0), axis=1)
        out[mode] = {"positions": pos, "max_dv": float(dv.max()) if dv.size else 0.0, "max_dv_frame": int(np.argmax(dv) + 1) if dv.size else 0, "passed": val.passed}
    return out


def generate_trajectory_profiles() -> None:
    paired = list(csv.DictReader(open(ROOT / "paper/evidence/paired_trajectory_robustness_table.csv", encoding="utf-8")))
    ho = [r for r in paired if r["dataset"] == "HO-3D-180" and r["MJ_delta_v_mps"] != "NA" and r["Linear_delta_v_mps"] != "NA"]
    case_b = max([r for r in ho if float(r["Linear_delta_v_mps"]) > 0.5 and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]))
    case_c = max([r for r in ho if r["Linear_pass"] == "True" and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]) - float(r["MJ_delta_v_mps"]))
    cases = [
        ("A", "Custom-20", "sample_13", SAMPLE_ROOTS["Custom-20"], RUN_ROOTS["custom20_b1_baseline"], "Linear fails; MJ passes"),
        ("B", "HO-3D-180", case_b["sample_id"], SAMPLE_ROOTS["HO-3D-180"], RUN_ROOTS["ho3d180_b1_wilor_linear"], "Linear fails; MJ passes"),
        ("C", "HO-3D-180", case_c["sample_id"], SAMPLE_ROOTS["HO-3D-180"], RUN_ROOTS["ho3d180_b1_wilor_linear"], "Both pass; MJ smoother"),
    ]
    profiles = []
    for label, dataset, sid, sample_root, cache_root, desc in cases:
        profiles.append((label, dataset, sid, desc, compute_profile(sample_root, cache_root, sid)))
    setup_plot()
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 5.8), sharex="col")
    coords = ["x", "y", "z"]
    for col, (label, dataset, sid, desc, prof) in enumerate(profiles):
        for row, coord in enumerate(coords):
            ax = axes[row, col]
            for mode, color, name in [("min_jerk", "#3569A8", "min-jerk"), ("linear", "#C46A3D", "linear")]:
                pos = prof[mode]["positions"][:, row]
                ax.plot(np.arange(len(pos)), pos, color=color, lw=1.2, label=name if row == 0 else None)
                ax.axvline(prof[mode]["max_dv_frame"], color=color, ls=(0, (3, 2)), lw=0.7, alpha=0.7)
            if col == 0:
                ax.set_ylabel(f"wrist {coord} (m)")
            if row == 0:
                ax.set_title(f"Case {label}: {dataset} {sid}\n{desc}", fontsize=9)
                ax.text(0.02, 0.95, f"MJ Δv={prof['min_jerk']['max_dv']:.3f}\nLin Δv={prof['linear']['max_dv']:.3f}\nthr=0.5", transform=ax.transAxes, va="top", fontsize=7)
            if row == 2:
                ax.set_xlabel("Frame index")
            ax.grid(color="#E8E8E8", lw=0.5)
    axes[0, 2].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper/figures/fig4_trajectory_profiles.pdf", bbox_inches="tight")
    plt.close(fig)
    caption = ["# Figure 4 caption draft", "", "**Fig. 4 | Paired trajectory profiles.** Wrist x/y/z positions are shown for matched min-jerk and linear trajectory generation. Dashed vertical lines mark the frame where each trajectory attains its maximum adjacent velocity change. The 0.5 m/s validator threshold is reported in each column with the observed maximum Δv values.", ""]
    for label, dataset, sid, desc, prof in profiles:
        caption.append(f"- Case {label}: `{dataset} {sid}` — {desc}; min-jerk Δv `{prof['min_jerk']['max_dv']:.3f}` m/s, linear Δv `{prof['linear']['max_dv']:.3f}` m/s.")
    (ROOT / "paper/figures/fig4_trajectory_profiles_caption.md").write_text("\n".join(caption) + "\n")


def write_b2_blocker_report() -> None:
    out = ROOT / "paper/evidence/b2_llm_traj"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "blocked",
        "reason": "No backend completed the 5-sample schema preflight.",
        "attempts": [
            {"backend": "qwen-vl-max", "result": "sample_01 APIConnectionError after long timeout; terminated as unavailable"},
            {"backend": "gpt-5.4", "result": "first visual request hung beyond timeout window; terminated"},
            {"backend": "gpt-5.4-mini", "result": "first visual request hung beyond timeout window; terminated"},
        ],
        "full_200_run_started": False,
        "estimated_api_cost_usd": 0.0,
    }
    (out / "blocker_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps({"experiment": "b2_llm_traj", "status": "blocked", "sample_count": 0, "success_count": 0, "api_cost_estimate": {"estimated_usd": 0.0}}, indent=2) + "\n")


def write_indexes_and_report() -> None:
    evidence_entries = [
        ("paper/evidence/cross_domain_ablation_table.json", "Cross-domain paired ablation summary."),
        ("paper/evidence/grounding_failure_analysis_main_vs_b1.json", "A1 cache-bug diagnosis for HO-3D main failures."),
        ("paper/evidence/paired_trajectory_robustness_table.csv", "Per-sample min-jerk vs linear trajectory robustness table."),
        ("paper/evidence/efficiency_analysis/timing_breakdown.md", "Table 5 stage-wise timing breakdown."),
        ("paper/evidence/primitive_diversity_analysis/summary.json", "Primitive sequence diversity across main paired runs."),
        ("paper/evidence/instruction_type_breakdown.json", "Instruction verb success-rate breakdown."),
        ("paper/evidence/b2_llm_traj/blocker_report.json", "B2 backend preflight blocker report."),
        ("manual_annotation/ga_audit_50/README.md", "Manual GA annotation package instructions."),
        ("manual_annotation/ga_audit_50/manifest.json", "Seed-42 50-sample GA audit manifest."),
    ]
    lines = ["# Master Evidence Index", ""] + [f"- `{path}` — {desc}" for path, desc in evidence_entries]
    (ROOT / "paper/evidence/MASTER_EVIDENCE_INDEX.md").write_text("\n".join(lines) + "\n")
    figure_entries = [
        ("Fig. 3", "paper/figures/fig3_cross_domain_ablation.pdf", "Cross-domain ablation success, velocity, and reprojection evidence."),
        ("Fig. 4", "paper/figures/fig4_trajectory_profiles.pdf", "Paired wrist trajectory profiles for representative cases."),
        ("Fig. 5", "paper/figures/fig5_paired_trajectory_scatter.pdf", "Paired min-jerk vs linear trajectory scatter."),
        ("Fig. 6", "paper/figures/fig6_stage_timing.pdf", "Stage-wise wall-clock timing stacked bars."),
        ("Fig. 7", "paper/figures/fig7_instruction_type_heatmap.pdf", "Instruction-type success-rate heatmap."),
    ]
    lines = ["# Master Figures Index", ""] + [f"- {num}: `{path}` — {cap}" for num, path, cap in figure_entries]
    (ROOT / "paper/figures/MASTER_FIGURES_INDEX.md").write_text("\n".join(lines) + "\n")
    report = """# Run Completion Report

## Completed

- Custom-20 and HO-3D paired ablations were already complete and were reused.
- Manual GA 50-sample LabelMe package and evaluator were generated.
- Stage-wise timing analysis and Fig. 6 were generated.
- Primitive diversity and instruction-type breakdown analyses were generated.
- Fig. 4 trajectory profile and Fig. 7 instruction heatmap were generated.
- Master evidence and figure indexes were generated.

## B2 LLM-Traj status

B2 is blocked. The fallback sequence was attempted, but no backend completed a usable 5-sample schema preflight: `qwen-vl-max` returned an API connection failure after a long timeout, while `gpt-5.4` and `gpt-5.4-mini` visual requests hung beyond the timeout window. The 200-sample B2 run was not started. Estimated API cost recorded from completed usage is $0.00.

## Notes

GPU memory was not reconstructed because historical `nvidia-smi` telemetry was not available; timing analysis uses persisted `stage_*/summary.json` wall-clock values only.
"""
    (ROOT / "paper/RUN_COMPLETION_REPORT.md").write_text(report)


def main() -> None:
    generate_efficiency()
    generate_primitive_and_instruction()
    generate_trajectory_profiles()
    write_b2_blocker_report()
    write_indexes_and_report()


if __name__ == "__main__":
    main()
