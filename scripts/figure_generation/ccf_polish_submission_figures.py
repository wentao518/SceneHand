#!/usr/bin/env python3
"""CCF-style polish pass for the ACCV submission figures.

The script redraws only figures used by the current main manuscript. It uses
persisted evidence/log artifacts and does not change any experimental result.
"""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [
    ROOT / "paper/figures",
    ROOT / "paper/accv2026_submission_bundle/figures",
    ROOT / "paper/manuscript/figures",
    ROOT / "paper/overleaf_bundle/figures",
]

INK = "#17212B"
MUTED = "#667085"
GRID = "#E5E7EB"
LINE = "#D0D5DD"
BLUE = "#2F67B1"
ORANGE = "#C96B3C"
TEAL = "#238276"
GOLD = "#C9942F"
RED = "#B84A4A"
PURPLE = "#6E62B6"
BG = "#FFFFFF"
SOFT = "#F7F9FC"

THRESHOLD = 0.5


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.6,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_all(fig: plt.Figure, name: str, dpi: int = 420) -> None:
    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")


def cover(path: Path, aspect: float = 16 / 9, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if box is not None:
        img = img.crop(box)
    w, h = img.size
    cur = w / h
    if cur > aspect:
        nw = int(h * aspect)
        x = (w - nw) // 2
        img = img.crop((x, 0, x + nw, h))
    else:
        nh = int(w / aspect)
        y = max(0, (h - nh) // 2)
        img = img.crop((0, y, w, y + nh))
    return img


def add_panel_label(ax: plt.Axes, label: str, dark: bool = True) -> None:
    ax.text(
        0.018,
        0.955,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        fontweight="bold",
        color="white" if dark else INK,
        bbox=dict(facecolor=INK if dark else "white", edgecolor="none", alpha=0.86, pad=2.0),
    )


def image_axes(fig: plt.Figure, rect: list[float], img: Image.Image, label: str, title: str, subtitle: str = "") -> plt.Axes:
    ax = fig.add_axes(rect)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(LINE)
        spine.set_linewidth(0.7)
    add_panel_label(ax, label)
    ax.text(0.0, -0.105, title, transform=ax.transAxes, va="top", ha="left", fontsize=6.8, fontweight="bold", color=INK)
    if subtitle:
        ax.text(0.0, -0.205, subtitle, transform=ax.transAxes, va="top", ha="left", fontsize=5.55, color=MUTED)
    return ax


def arrow(fig: plt.Figure, ax0: plt.Axes, ax1: plt.Axes, y_frac: float = 0.50) -> None:
    p0, p1 = ax0.get_position(), ax1.get_position()
    y = p0.y0 + p0.height * y_frac
    fig.add_artist(
        FancyArrowPatch(
            (p0.x1 + 0.006, y),
            (p1.x0 - 0.006, y),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=9,
            lw=0.8,
            color="#98A2B3",
        )
    )


def metric_card(fig: plt.Figure, x: float, y: float, w: float, h: float, title: str, value: str, note: str, color: str) -> None:
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.010,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor="white",
            edgecolor=LINE,
            linewidth=0.75,
        )
    )
    fig.text(x + 0.014, y + h - 0.021, title, va="top", ha="left", fontsize=6.2, fontweight="bold", color=INK)
    fig.text(x + 0.014, y + h * 0.48, value, va="center", ha="left", fontsize=12.0, fontweight="bold", color=color)
    fig.text(x + 0.014, y + 0.017, note, va="bottom", ha="left", fontsize=5.35, color=MUTED, linespacing=1.05)


def draw_fig1() -> None:
    setup_style()
    fig = plt.figure(figsize=(7.2, 3.65), facecolor="white")

    bg = cover(ROOT / "背景.jpg", aspect=4 / 3, box=(55, 65, 1410, 1210))
    source = cover(ROOT / "data/samples_v1_canonical/sample_13/rgb.jpg")
    output = cover(ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk/sample_13/sample_13_final_frame.png")
    replay_source = ROOT / "paper/figures/previews/ccf_before/fig8_mujoco_replay_feasibility.png"
    if not replay_source.exists():
        replay_source = ROOT / "paper/figures/fig8_mujoco_replay_feasibility.png"
    replay_src = Image.open(replay_source).convert("RGB")
    rw, rh = replay_src.size
    # Use only the clean MuJoCo lift snapshot, not the old metric card embedded in
    # the previous figure.
    replay = cover(
        replay_source,
        aspect=16 / 9,
        box=(int(rw * 0.510), int(rh * 0.225), int(rw * 0.742), int(rh * 0.780)),
    )

    ax0 = image_axes(fig, [0.045, 0.515, 0.245, 0.345], bg, "a", "Competition-style task brief", "source scene + language goal")
    ax1 = image_axes(fig, [0.342, 0.570, 0.170, 0.235], source, "b", "Input RGB-D frame")
    ax2 = image_axes(fig, [0.562, 0.570, 0.170, 0.235], output, "c", "Rendered output")
    ax3 = image_axes(fig, [0.782, 0.570, 0.170, 0.235], replay, "d", "MuJoCo replay")
    arrow(fig, ax1, ax2)
    arrow(fig, ax2, ax3)

    fig.text(0.045, 0.900, "SceneHand makes generated manipulation data inspectable", fontsize=12.0, fontweight="bold", color=INK, ha="left")
    fig.text(
        0.342,
        0.870,
        "source-scene preservation",
        fontsize=6.2,
        color=MUTED,
        ha="left",
        va="top",
    )
    fig.text(0.563, 0.870, "structured trajectory record", fontsize=6.2, color=MUTED, ha="left", va="top")
    fig.text(0.783, 0.870, "robot-side sanity check", fontsize=6.2, color=MUTED, ha="left", va="top")

    # Auditable stage ribbon.
    y, h = 0.315, 0.095
    steps = [
        ("1", "target", BLUE),
        ("2", "mask", TEAL),
        ("3", "geometry", GOLD),
        ("4", "hand state", PURPLE),
        ("5", "primitive", ORANGE),
        ("6", "trajectory", TEAL),
        ("7", "validator", RED),
        ("8", "render", BLUE),
    ]
    x0, w, gap = 0.055, 0.100, 0.015
    for i, (num, name, color) in enumerate(steps):
        x = x0 + i * (w + gap)
        fig.add_artist(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.007,rounding_size=0.010",
                transform=fig.transFigure,
                facecolor=SOFT,
                edgecolor=color,
                linewidth=0.8,
            )
        )
        fig.text(x + 0.010, y + h - 0.024, num, fontsize=7.1, fontweight="bold", color=color, va="top")
        fig.text(x + 0.010, y + 0.020, name, fontsize=5.9, color=INK, va="bottom")
        if i < len(steps) - 1:
            fig.add_artist(
                FancyArrowPatch(
                    (x + w + 0.002, y + h / 2),
                    (x + w + gap - 0.002, y + h / 2),
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=6.0,
                    lw=0.65,
                    color="#A7B0BC",
                )
            )

    metric_card(fig, 0.072, 0.090, 0.175, 0.125, "paired study", "200", "Custom-20 + HO-3D", BLUE)
    metric_card(fig, 0.300, 0.090, 0.175, 0.125, "core outputs", "187", "successful trajectory records", TEAL)
    metric_card(fig, 0.528, 0.090, 0.175, 0.125, "MuJoCo latch", "187/187", "B1: 184/184", RED)
    metric_card(fig, 0.756, 0.090, 0.175, 0.125, "stress test", "52/187", "no-latch direct tracking", GOLD)

    save_all(fig, "fig1_pipeline_overview", dpi=450)
    for out in OUT_DIRS:
        fig.savefig(out / "fig1_pipeline_overview.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def instruction(dataset: str, sid: str) -> str:
    root = ROOT / ("data/samples_v1_canonical" if dataset == "Custom-20" else "data/samples_v2_ho3d180")
    return (root / sid / "instruction.txt").read_text(encoding="utf-8").strip()


def draw_fig2() -> None:
    setup_style()
    cases = [
        ("Custom-20", "sample_03", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_scenehand_all"),
        ("Custom-20", "sample_13", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_scenehand_all"),
        ("HO-3D-180", "sample_076", ROOT / "data/samples_v2_ho3d180", ROOT / "logs/2026-06-23/ho3d180_clean_ablation_full"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.025, right=0.985, top=0.935, bottom=0.025, wspace=0.045, hspace=0.105)
    for row, (dataset, sid, data_root, log_root) in enumerate(cases):
        src = cover(data_root / sid / "rgb.jpg")
        final_path = log_root / sid / f"{sid}_final_frame.png"
        if not final_path.exists():
            final_path = log_root / sid / f"{sid}_overlay_preview.jpg"
        final = cover(final_path)
        instr = textwrap.shorten(instruction(dataset, sid), width=62, placeholder="...")
        for col, (img, title) in enumerate([(src, "Source RGB-D"), (final, "Rendered SceneHand output")]):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(LINE)
                spine.set_linewidth(0.75)
            if row == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5, color=INK)
            add_panel_label(ax, chr(ord("a") + row * 2 + col))
            label = f"{dataset} {sid}" if col == 0 else instr
            ax.text(
                0.018,
                0.055,
                label,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=6.45,
                color="white",
                bbox=dict(facecolor="#111827", alpha=0.66, edgecolor="none", pad=2.2),
            )
    save_all(fig, "fig2_qualitative_renderings", dpi=420)
    plt.close(fig)


def load_paired_rows() -> list[dict[str, str]]:
    with (ROOT / "paper/evidence/paired_trajectory_robustness_table.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def draw_fig4() -> None:
    setup_style()
    rows = load_paired_rows()
    ho = [r for r in rows if r["dataset"] == "HO-3D-180" and r["MJ_delta_v_mps"] != "NA" and r["Linear_delta_v_mps"] != "NA"]
    case_b = max([r for r in ho if float(r["Linear_delta_v_mps"]) > 0.5 and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]))
    case_c = max([r for r in ho if r["Linear_pass"] == "True" and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]) - float(r["MJ_delta_v_mps"]))
    row_a = next(r for r in rows if r["dataset"] == "Custom-20" and r["sample_id"] == "sample_13")
    cases = [
        ("A", "Custom-20\nsample_13", "linear fails; MJ passes", float(row_a["MJ_delta_v_mps"]), float(row_a["Linear_delta_v_mps"])),
        ("B", f"HO-3D-180\n{case_b['sample_id']}", "linear fails; MJ passes", float(case_b["MJ_delta_v_mps"]), float(case_b["Linear_delta_v_mps"])),
        ("C", f"HO-3D-180\n{case_c['sample_id']}", "both pass; MJ lower Δv", float(case_c["MJ_delta_v_mps"]), float(case_c["Linear_delta_v_mps"])),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.15), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.205, top=0.82, wspace=0.22)
    for ax, (label, sample, desc, mj, linear) in zip(axes, cases):
        bars = ax.bar([0, 1], [mj, linear], color=[BLUE, ORANGE], width=0.56, edgecolor="white", linewidth=0.6)
        ax.axhline(THRESHOLD, color="#697586", lw=0.8, ls=(0, (4, 3)))
        for b, val in zip(bars, [mj, linear]):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["min-jerk", "linear"], rotation=0)
        ax.set_title(f"Case {label}: {sample}\n{desc}", fontsize=8.2, fontweight="bold", color=INK, pad=6)
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(1.02, linear * 1.18))
    axes[0].set_ylabel("Max adjacent velocity Δv (m/s)")
    axes[-1].text(1.02, THRESHOLD, "validator\nthreshold", transform=axes[-1].get_yaxis_transform(), va="center", fontsize=6.4, color=MUTED)
    save_all(fig, "fig4_trajectory_profiles", dpi=420)
    plt.close(fig)


def draw_fig5() -> None:
    setup_style()
    rows = [
        r
        for r in load_paired_rows()
        if r["MJ_delta_v_mps"] != "NA" and r["Linear_delta_v_mps"] != "NA"
    ]
    fig, ax = plt.subplots(figsize=(4.35, 3.65))
    for dataset, color, size, z in [("HO-3D-180", ORANGE, 16, 2), ("Custom-20", BLUE, 26, 3)]:
        sub = [r for r in rows if r["dataset"] == dataset]
        ax.scatter(
            [float(r["MJ_delta_v_mps"]) for r in sub],
            [float(r["Linear_delta_v_mps"]) for r in sub],
            s=size,
            color=color,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.35,
            label=dataset,
            zorder=z,
        )
    lim = 1.28
    ax.plot([0, lim], [0, lim], color="#8A8F98", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.axvline(THRESHOLD, color="#697586", lw=0.8, ls=(0, (4, 3)))
    ax.axhline(THRESHOLD, color="#697586", lw=0.8, ls=(0, (4, 3)))
    ax.fill_between([0, THRESHOLD], THRESHOLD, lim, color="#EAF3F2", alpha=0.95, zorder=0)
    ax.text(0.035, 0.93, "linear rejected,\nmin-jerk accepted", transform=ax.transAxes, fontsize=7.0, color=TEAL, va="top")
    ax.text(0.965, 0.060, "points below diagonal\nfavor min-jerk", transform=ax.transAxes, fontsize=6.8, color=MUTED, ha="right", va="bottom")
    rescued = sum((r["Linear_pass"] == "False") and (r["MJ_pass"] == "True") for r in rows)
    ax.text(0.62, 0.77, f"{rescued} rescued\npaired cases", transform=ax.transAxes, fontsize=8.3, fontweight="bold", color=INK, ha="center")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Min-jerk max velocity Δv (m/s)")
    ax.set_ylabel("Linear max velocity Δv (m/s)")
    ax.set_title("Paired trajectory robustness", loc="left", fontsize=9.2, fontweight="bold", color=INK)
    ax.grid(color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=LINE)
    save_all(fig, "fig5_paired_trajectory_scatter", dpi=420)
    plt.close(fig)


def draw_fig8() -> None:
    setup_style()
    summary = json.loads((ROOT / "paper/evidence/mujoco_replay/summary.json").read_text(encoding="utf-8"))
    source = ROOT / "paper/figures/previews/ccf_before/fig8_mujoco_replay_feasibility.png"
    if not source.exists():
        source = ROOT / "paper/figures/fig8_mujoco_replay_feasibility.png"
    existing = Image.open(source).convert("RGB")
    # Crop the three original MuJoCo snapshots from the previous figure as visual evidence.
    w, h = existing.size
    # The source image contains three replay panels plus an old metric card.
    # Crop tightly to the three replay panels to avoid carrying old text into the
    # polished figure.
    boxes = [
        (int(w * 0.016), int(h * 0.225), int(w * 0.248), int(h * 0.780)),
        (int(w * 0.265), int(h * 0.225), int(w * 0.495), int(h * 0.780)),
        (int(w * 0.511), int(h * 0.225), int(w * 0.742), int(h * 0.780)),
    ]
    snaps = [cover_from_image(existing.crop(box), aspect=4 / 3) for box in boxes]

    fig = plt.figure(figsize=(7.2, 3.20), facecolor="white")
    xs = [0.045, 0.235, 0.425]
    for i, (x, img, title) in enumerate(zip(xs, snaps, ["start", "grasp", "lift"])):
        ax = fig.add_axes([x, 0.330, 0.160, 0.485])
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=9.4, fontweight="bold", pad=4, color=INK)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(LINE)
            spine.set_linewidth(0.75)
        add_panel_label(ax, chr(ord("a") + i))

    ax = fig.add_axes([0.650, 0.260, 0.315, 0.595])
    conds = summary["by_condition"]
    names = ["Latch", "No latch"]
    scene_vals = [
        conds["SceneHand core (latch)"]["success_rate"] * 100,
        conds["SceneHand core (no-latch)"]["success_rate"] * 100,
    ]
    b1_vals = [
        conds["B1 linear (latch)"]["success_rate"] * 100,
        conds["B1 linear (no-latch)"]["success_rate"] * 100,
    ]
    x = np.arange(2)
    bw = 0.32
    ax.bar(x - bw / 2, scene_vals, bw, color=TEAL, label="SceneHand core", edgecolor="white", linewidth=0.5)
    ax.bar(x + bw / 2, b1_vals, bw, color="#7A8BA6", label="B1 linear", edgecolor="white", linewidth=0.5)
    for xi, vals, nums in [
        (x - bw / 2, scene_vals, ["187/187", "52/187"]),
        (x + bw / 2, b1_vals, ["184/184", "44/184"]),
    ]:
        for xx, val, num in zip(xi, vals, nums):
            ax.text(xx, val + 3.0, num, ha="center", va="bottom", fontsize=7.4, color=INK)
    ax.set_ylim(0, 112)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Replay success (%)", fontsize=8.3)
    ax.set_title("d  Replay success", loc="left", fontsize=9.2, fontweight="bold", pad=4, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)
    fig.text(
        0.650,
        0.150,
        "Latch uses a low-level contact/proximity grasp aid; no-latch is direct tracking.",
        fontsize=6.8,
        color=MUTED,
    )

    fig.text(0.045, 0.940, "MuJoCo replay: generated trajectories consumed by a simple controller", fontsize=10.8, fontweight="bold", color=INK)
    fig.text(0.045, 0.135, "Waypoint-consumability sanity check; not a full dexterous robot benchmark.", fontsize=7.0, color=MUTED)
    save_all(fig, "fig8_mujoco_replay_feasibility", dpi=420)
    plt.close(fig)


def cover_from_image(img: Image.Image, aspect: float = 16 / 9) -> Image.Image:
    w, h = img.size
    cur = w / h
    if cur > aspect:
        nw = int(h * aspect)
        x = (w - nw) // 2
        img = img.crop((x, 0, x + nw, h))
    else:
        nh = int(w / aspect)
        y = max(0, (h - nh) // 2)
        img = img.crop((0, y, w, y + nh))
    return img


def main() -> None:
    draw_fig1()
    draw_fig2()
    draw_fig4()
    draw_fig5()
    draw_fig8()


if __name__ == "__main__":
    main()
