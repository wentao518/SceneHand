#!/usr/bin/env python3
"""Redraw ACCV submission figures at final LNCS single-column size.

The figures are rebuilt from persisted evidence and log artifacts only. The
script follows the SciPilot data-figure constraints where applicable: no hidden
data edits, no dual y-axes, colorblind-safe colors, direct units, and visual QA
via raster previews.
"""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [
    ROOT / "paper/figures",
    ROOT / "paper/accv2026_submission_bundle/figures",
    ROOT / "paper/manuscript/figures",
    ROOT / "paper/overleaf_bundle/figures",
]

# LNCS text width is approximately 12.2 cm = 4.8 in. Draw directly at final
# size so LaTeX does not shrink 7.2-inch labels into unreadability.
W = 4.85

INK = "#111827"
MUTED = "#5B6472"
LIGHT = "#F4F6F8"
LINE = "#D7DCE3"
GRID = "#E7EAF0"
BLUE = "#2D62A8"
ORANGE = "#D9783B"
TEAL = "#21867A"
GOLD = "#C9972B"
RED = "#B84A4A"
PURPLE = "#6E62B6"
GRAY = "#7B8AA0"
DARK = "#17202A"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.3,
            "lines.linewidth": 1.05,
        }
    )


def save_all(fig: plt.Figure, name: str, dpi: int = 500, tiff: bool = False) -> None:
    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
        if tiff:
            fig.savefig(out / f"{name}.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})


def cover_image(path: Path, aspect: float = 16 / 9, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    return cover_from_image(im, aspect)


def cover_from_image(im: Image.Image, aspect: float = 16 / 9) -> Image.Image:
    w, h = im.size
    cur = w / h
    if cur > aspect:
        nw = int(h * aspect)
        x0 = max(0, (w - nw) // 2)
        im = im.crop((x0, 0, x0 + nw, h))
    else:
        nh = int(w / aspect)
        y0 = max(0, (h - nh) // 2)
        im = im.crop((0, y0, w, y0 + nh))
    return im


def rounded_panel(fig: plt.Figure, xywh: tuple[float, float, float, float], fc: str = "white", ec: str = LINE, lw: float = 0.7, radius: float = 0.012) -> None:
    x, y, w, h = xywh
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            transform=fig.transFigure,
            boxstyle=f"round,pad=0.006,rounding_size={radius}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
    )


def panel_label(ax: plt.Axes, label: str, dark: bool = True) -> None:
    ax.text(
        0.018,
        0.955,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.0,
        fontweight="bold",
        color="white" if dark else INK,
        bbox=dict(facecolor=INK if dark else "white", edgecolor="none", alpha=0.88, pad=1.7),
    )


def image_panel(fig: plt.Figure, rect: list[float], im: Image.Image, label: str, title: str = "", dark_label: bool = True) -> plt.Axes:
    ax = fig.add_axes(rect)
    ax.imshow(im, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(LINE)
        s.set_linewidth(0.65)
    panel_label(ax, label, dark_label)
    if title:
        ax.set_title(title, fontsize=7.2, fontweight="bold", color=INK, pad=3)
    return ax


def fig_arrow(fig: plt.Figure, ax0: plt.Axes, ax1: plt.Axes, y_frac: float = 0.50) -> None:
    p0, p1 = ax0.get_position(), ax1.get_position()
    y = p0.y0 + p0.height * y_frac
    fig.add_artist(
        FancyArrowPatch(
            (p0.x1 + 0.006, y),
            (p1.x0 - 0.006, y),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=8,
            lw=0.7,
            color="#8E99A8",
        )
    )


def add_micro_card(fig: plt.Figure, x: float, y: float, w: float, h: float, title: str, value: str, note: str, color: str) -> None:
    rounded_panel(fig, (x, y, w, h), fc="white", ec=LINE, lw=0.65, radius=0.010)
    fig.text(x + 0.012, y + h - 0.020, title, fontsize=5.6, fontweight="bold", color=INK, va="top")
    fig.text(x + 0.012, y + h * 0.48, value, fontsize=10.3, fontweight="bold", color=color, va="center")
    fig.text(x + 0.012, y + 0.014, note, fontsize=5.1, color=MUTED, va="bottom")


def draw_fig1() -> None:
    """Overview figure in the older submission style, now with MuJoCo replay."""
    setup_style()
    base = Image.open(ROOT / "paper/ebd6162c-9ed5-4273-9a87-a57619f63923.png").convert("RGB")
    mujoco = cover_image(
        ROOT / "paper/evidence/mujoco_replay/render_demo/demo_scenehand_sample_01_latch_grasp.png",
        aspect=16 / 9,
        box=(40, 40, 1040, 680),
    ).resize((145, 82), Image.Resampling.LANCZOS)
    strip_h = 105
    canvas = Image.new("RGB", (base.width, base.height + strip_h), "white")
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)

    def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        ]
        for path in candidates:
            if Path(path).exists():
                return ImageFont.truetype(path, size)
        return ImageFont.load_default()

    y0 = base.height + 8
    panel = (92, y0, base.width - 92, y0 + 76)
    draw.rounded_rectangle(panel, radius=14, fill=(246, 250, 255), outline=(185, 74, 74), width=3)
    draw.text((128, y0 + 18), "Robot validation", fill=(20, 28, 40), font=font(24, True))
    draw.text((128, y0 + 50), "SceneHand wrist waypoints  →  MuJoCo Cartesian gripper replay", fill=(70, 78, 92), font=font(18))
    draw.rounded_rectangle((925, y0 + 8, 1090, y0 + 94), radius=8, fill=(255, 255, 255), outline=(210, 218, 230), width=2)
    canvas.paste(mujoco, (935, y0 + 12))
    draw.text((1130, y0 + 22), "187/187", fill=(185, 74, 74), font=font(28, True))
    draw.text((1130, y0 + 56), "latch replay", fill=(70, 78, 92), font=font(16))
    draw.text((1325, y0 + 22), "52/187", fill=(201, 151, 43), font=font(28, True))
    draw.text((1325, y0 + 56), "no-latch stress", fill=(70, 78, 92), font=font(16))

    # Arrow from the original Generation module downward to the new strip.
    draw.line((1535, 835, 1535, y0 - 8), fill=(50, 50, 50), width=3)
    draw.polygon([(1535, y0 - 2), (1524, y0 - 20), (1546, y0 - 20)], fill=(50, 50, 50))

    fig = plt.figure(figsize=(W, W * canvas.height / canvas.width), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(canvas, interpolation="lanczos")
    ax.axis("off")
    save_all(fig, "fig1_pipeline_overview", dpi=500, tiff=True)
    plt.close(fig)
    return

    fig = plt.figure(figsize=(W, 3.56), facecolor="white")

    fig.text(
        0.5,
        0.965,
        "SceneHand: instruction-grounded hand-object animation with robot replay",
        fontsize=8.7,
        fontweight="bold",
        color=INK,
        ha="center",
        va="top",
    )

    src = cover_image(ROOT / "data/samples_v1_canonical/sample_01/rgb.jpg", aspect=16 / 9)
    planned = cover_image(ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk/sample_01/sample_01_final_frame.png", aspect=16 / 9)
    final = cover_image(ROOT / "logs/2026-06-25/custom20_scenehand_all/sample_01/sample_01_final_frame.png", aspect=16 / 9)
    mujoco_img = cover_image(
        ROOT / "paper/evidence/mujoco_replay/render_demo/demo_scenehand_sample_01_latch_grasp.png",
        aspect=16 / 9,
        box=(80, 70, 1020, 650),
    )

    top_y, top_h, top_w = 0.735, 0.145, 0.205
    xs = [0.040, 0.285, 0.530, 0.775]
    top = [
        image_panel(fig, [xs[0], top_y, top_w, top_h], src, "a", "Source scene"),
        image_panel(fig, [xs[1], top_y, top_w, top_h], planned, "b", "Planned motion"),
        image_panel(fig, [xs[2], top_y, top_w, top_h], final, "c", "Rendered output"),
        image_panel(fig, [xs[3], top_y, top_w, top_h], mujoco_img, "d", "MuJoCo replay"),
    ]
    for a0, a1 in zip(top[:-1], top[1:]):
        fig_arrow(fig, a0, a1, y_frac=0.50)
    fig.text(0.040, 0.688, 'Instruction: "Grasp the Sprite."  The output is both a rendered clip and a replayable trajectory record.', fontsize=5.6, color=MUTED)
    fig.add_artist(plt.Line2D([0.040, 0.960], [0.655, 0.655], transform=fig.transFigure, color="#AAB4C2", lw=0.65, ls=(0, (5, 4))))
    fig.add_artist(FancyArrowPatch((0.500, 0.655), (0.500, 0.625), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=7, lw=0.65, color="#8E99A8"))

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#9AA5B5", scale: float = 8) -> None:
        fig.add_artist(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=scale,
                lw=0.75,
                color=color,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def icon_scene(ax: plt.Axes) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(Rectangle((0.08, 0.15), 0.84, 0.52, facecolor="#EEF2F7", edgecolor="#C8D1DD", lw=0.7))
        ax.add_patch(Rectangle((0.18, 0.34), 0.12, 0.20, facecolor="#F1A340", edgecolor="#A9621D", lw=0.7))
        ax.add_patch(Rectangle((0.45, 0.28), 0.12, 0.28, facecolor="#35A66F", edgecolor="#1E6E49", lw=0.7))
        ax.add_patch(plt.Circle((0.72, 0.42), 0.10, facecolor="#E3A72F", edgecolor="#966A15", lw=0.7))
        ax.add_patch(Rectangle((0.42, 0.25), 0.18, 0.34, fill=False, edgecolor=TEAL, lw=1.1))

    def icon_hand(ax: plt.Axes) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        cx, cy = 0.50, 0.60
        ax.add_patch(plt.Circle((cx, cy - 0.12), 0.026, facecolor=PURPLE, edgecolor="white", lw=0.5))
        for dx in [-0.14, -0.07, 0.00, 0.07, 0.14]:
            x0, y0 = cx, cy - 0.10
            pts = [(x0, y0), (cx + dx * 0.50, cy + 0.01), (cx + dx, cy + 0.16)]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=INK, lw=0.55)
            for p in pts[1:]:
                ax.add_patch(plt.Circle(p, 0.012, facecolor=RED, edgecolor="white", lw=0.35))

    def icon_traj(ax: plt.Axes) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        xx = np.linspace(0.70, 0.94, 80)
        xx = np.linspace(0.08, 0.92, 80)
        yy = 0.25 + 0.50 * (10 * ((xx - 0.08) / 0.84) ** 3 - 15 * ((xx - 0.08) / 0.84) ** 4 + 6 * ((xx - 0.08) / 0.84) ** 5)
        ax.plot(xx, yy, color=ORANGE, lw=1.3)
        ax.scatter([xx[0], xx[-1]], [yy[0], yy[-1]], s=13, color=ORANGE, edgecolor="white", lw=0.4, zorder=3)
        ax.text(0.12, 0.82, "minimum-jerk", fontsize=5.2, color=INK, ha="left", fontweight="bold")

    def icon_robot(ax: plt.Axes) -> None:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(Rectangle((0.10, 0.20), 0.80, 0.22, facecolor="#E1E6ED", edgecolor="#B2BDCB", lw=0.8))
        ax.add_patch(Rectangle((0.48, 0.42), 0.09, 0.12, facecolor="#D65F31", edgecolor="#8F3C25", lw=0.7))
        ax.plot([0.18, 0.34, 0.48, 0.55], [0.76, 0.66, 0.58, 0.56], color=BLUE, lw=2.4, solid_capstyle="round")
        ax.add_patch(Rectangle((0.52, 0.58), 0.16, 0.04, facecolor=BLUE, edgecolor="#153C66", lw=0.6))
        ax.add_patch(Rectangle((0.52, 0.47), 0.025, 0.12, facecolor=INK, edgecolor="none"))
        ax.add_patch(Rectangle((0.655, 0.47), 0.025, 0.12, facecolor=INK, edgecolor="none"))
        ax.plot([0.22, 0.37, 0.51, 0.61], [0.62, 0.58, 0.56, 0.68], color=GOLD, lw=1.15, ls="-")
    def module_card(x: float, y: float, w: float, h: float, title: str, color: str, lines: list[str], drawer=None) -> None:
        ax = fig.add_axes([x, y, w, h])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (0.0, 0.0),
                1.0,
                1.0,
                transform=ax.transAxes,
                boxstyle="round,pad=0.003,rounding_size=0.035",
                facecolor="white",
                edgecolor=color,
                linewidth=0.85,
                zorder=0,
                clip_on=False,
            )
        )
        ax.text(0.07, 0.90, title, fontsize=6.2, fontweight="bold", color=INK, ha="left", va="top")
        if drawer:
            inset = ax.inset_axes([0.08, 0.36, 0.84, 0.40])
            drawer(inset)
        for i, line in enumerate(lines):
            ax.text(0.08, 0.245 - 0.080 * i, line, fontsize=4.75, color=MUTED, ha="left", va="center")

    y, h = 0.330, 0.245
    widths = [0.132, 0.142, 0.152, 0.190, 0.142, 0.150]
    starts = [0.038]
    for ww in widths[:-1]:
        starts.append(starts[-1] + ww + 0.018)
    modules = [
        ("Input", BLUE, ["RGB-D scene", "language instruction"], icon_scene),
        ("Perception", TEAL, ["GroundingDINO box", "SAM2 mask, RGB-D"], None),
        ("Hand reasoning", PURPLE, ["WiLoR 21 joints", "MANO optional refine"], icon_hand),
        ("Trajectory", GOLD, ["primitive expansion", "minimum-jerk timing"], icon_traj),
        ("Generation", ORANGE, ["source-scene overlay", "24-frame video"], None),
        ("Robot replay", RED, ["MuJoCo gripper", "latch + no-latch tests"], icon_robot),
    ]
    for x, w, (title, color, lines, drawer) in zip(starts, widths, modules):
        module_card(x, y, w, h, title, color, lines, drawer)
    for i in range(len(widths) - 1):
        arrow(starts[i] + widths[i] + 0.004, y + h / 2, starts[i + 1] - 0.004, y + h / 2, scale=5.5)

    rounded_panel(fig, (0.055, 0.135, 0.890, 0.105), fc="#F7F9FC", ec=LINE, lw=0.65, radius=0.010)
    evidence = [
        ("200", "paired scenes", BLUE),
        ("187", "validated trajectories", TEAL),
        ("187/187", "MuJoCo latch", RED),
        ("52/187", "no-latch stress", GOLD),
    ]
    for i, (value, text, color) in enumerate(evidence):
        x = 0.090 + i * 0.218
        fig.text(x, 0.193, value, fontsize=9.0, fontweight="bold", color=color, ha="left", va="center")
        fig.text(x, 0.160, text, fontsize=5.1, color=MUTED, ha="left", va="center")

    fig.text(0.055, 0.076, "Design principle: expose every intermediate state, then test both rendering quality and robot-side waypoint consumability.", fontsize=5.45, color=MUTED, ha="left", va="center")
    save_all(fig, "fig1_pipeline_overview", dpi=600, tiff=True)
    plt.close(fig)


def get_instruction(dataset: str, sid: str) -> str:
    root = ROOT / ("data/samples_v1_canonical" if dataset == "Custom-20" else "data/samples_v2_ho3d180")
    return (root / sid / "instruction.txt").read_text(encoding="utf-8").strip()


def draw_fig2() -> None:
    setup_style()
    cases = [
        ("Custom-20", "sample_03", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_scenehand_all"),
        ("Custom-20", "sample_13", ROOT / "data/samples_v1_canonical", ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk"),
        ("HO-3D-180", "sample_076", ROOT / "data/samples_v2_ho3d180", ROOT / "logs/2026-06-23/ho3d180_clean_ablation_full"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(W, 4.70))
    fig.subplots_adjust(left=0.030, right=0.985, top=0.935, bottom=0.040, wspace=0.045, hspace=0.095)
    for r, (dataset, sid, data_root, log_root) in enumerate(cases):
        src = cover_image(data_root / sid / "rgb.jpg", aspect=16 / 9)
        final_path = log_root / sid / f"{sid}_final_frame.png"
        if not final_path.exists():
            final_path = log_root / sid / f"{sid}_overlay_preview.jpg"
        out = cover_image(final_path, aspect=16 / 9)
        instr = textwrap.shorten(get_instruction(dataset, sid), width=48, placeholder="...")
        for c, (im, title) in enumerate([(src, "Source RGB-D"), (out, "Logged SceneHand output")]):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(LINE)
                s.set_linewidth(0.65)
            if r == 0:
                ax.set_title(title, fontsize=7.8, fontweight="bold", color=INK, pad=4)
            panel_label(ax, chr(ord("a") + r * 2 + c))
            label = f"{dataset} {sid}" if c == 0 else instr
            ax.text(
                0.020,
                0.050,
                label,
                transform=ax.transAxes,
                fontsize=5.7,
                color="white",
                ha="left",
                va="bottom",
                bbox=dict(facecolor="#0B1220", alpha=0.70, edgecolor="none", pad=1.7),
            )
    save_all(fig, "fig2_qualitative_renderings", dpi=550)
    plt.close(fig)


def draw_fig3() -> None:
    setup_style()
    data = json.loads((ROOT / "paper/evidence/cross_domain_ablation_table.json").read_text())
    ci = json.loads((ROOT / "paper/evidence/success_confidence_intervals.json").read_text())
    ci_by_variant = {r["variant"]: r for r in ci["rows"]}
    variants = [r["variant"] for r in data["rows"]]
    labels = ["B1", "+MANO", "+parse", "core", "full"]
    x = np.arange(len(variants))

    fig, axes = plt.subplots(3, 1, figsize=(W, 4.85), gridspec_kw={"height_ratios": [1.15, 1.0, 0.82]})
    fig.subplots_adjust(left=0.115, right=0.985, top=0.965, bottom=0.085, hspace=0.58)

    ax = axes[0]
    for offset, key, color, name in [(-0.13, "custom20", BLUE, "Custom-20"), (0.13, "ho3d180", ORANGE, "HO-3D-180")]:
        rates, lo, hi = [], [], []
        for r in data["rows"]:
            c = ci_by_variant[r["variant"]][key]
            rates.append(c["rate"] * 100)
            lo.append((c["rate"] - c["wilson95"][0]) * 100)
            hi.append((c["wilson95"][1] - c["rate"]) * 100)
        ax.errorbar(x + offset, rates, yerr=[lo, hi], fmt="o", color=color, ms=4.2, lw=0.85, capsize=2.5, label=name)
    ax.set_ylim(55, 103)
    ax.set_ylabel("Success (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("a  Paired ablation success with Wilson 95% intervals", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.legend(frameon=False, ncol=2, loc="lower right")

    ax = axes[1]
    for key, color, name, marker in [("custom20", BLUE, "Custom-20", "o"), ("ho3d180", ORANGE, "HO-3D-180", "s")]:
        vals = [r[key]["mean_velocity_delta_mps"] for r in data["rows"]]
        ax.plot(x, vals, marker=marker, color=color, label=name)
    ax.axhline(0.5, color=GRAY, lw=0.75, ls=(0, (4, 3)))
    ax.text(4.05, 0.505, "validator threshold", fontsize=5.6, color=MUTED, va="bottom")
    ax.set_ylabel("Mean max Δv (m/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("b  Trajectory validation signal", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.55)

    ax = axes[2]
    before = [25.629, 40.268]
    after = [6.321, 8.362]
    xx = np.arange(2)
    bw = 0.32
    ax.bar(xx - bw / 2, before, bw, color="#A9B4C4", label="before")
    ax.bar(xx + bw / 2, after, bw, color=PURPLE, label="after")
    ax.set_xticks(xx)
    ax.set_xticklabels(["Custom-20", "HO-3D-180"])
    ax.set_ylabel("Reproj. err. (px)")
    ax.set_title("c  Optional MANO refinement improves reprojection error", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save_all(fig, "fig3_cross_domain_ablation", dpi=550)
    plt.close(fig)


def load_paired_rows() -> list[dict[str, str]]:
    with (ROOT / "paper/evidence/paired_trajectory_robustness_table.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw_fig4() -> None:
    setup_style()
    rows = load_paired_rows()
    ho = [r for r in rows if r["dataset"] == "HO-3D-180" and r["MJ_delta_v_mps"] != "NA" and r["Linear_delta_v_mps"] != "NA"]
    case_b = max([r for r in ho if float(r["Linear_delta_v_mps"]) > 0.5 and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]))
    case_c = max([r for r in ho if r["Linear_pass"] == "True" and r["MJ_pass"] == "True"], key=lambda r: float(r["Linear_delta_v_mps"]) - float(r["MJ_delta_v_mps"]))
    row_a = next(r for r in rows if r["dataset"] == "Custom-20" and r["sample_id"] == "sample_13")
    cases = [
        ("A", "Custom-20\nsample_13", "linear rejected", float(row_a["MJ_delta_v_mps"]), float(row_a["Linear_delta_v_mps"])),
        ("B", f"HO-3D-180\n{case_b['sample_id']}", "linear rejected", float(case_b["MJ_delta_v_mps"]), float(case_b["Linear_delta_v_mps"])),
        ("C", f"HO-3D-180\n{case_c['sample_id']}", "both accepted", float(case_c["MJ_delta_v_mps"]), float(case_c["Linear_delta_v_mps"])),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), sharey=True)
    fig.subplots_adjust(left=0.110, right=0.985, bottom=0.230, top=0.790, wspace=0.24)
    for ax, (case, sample, subtitle, mj, lin) in zip(axes, cases):
        ax.bar([0, 1], [mj, lin], color=[BLUE, ORANGE], width=0.55, edgecolor="white", linewidth=0.5)
        ax.axhline(0.5, color=GRAY, lw=0.75, ls=(0, (4, 3)))
        for xi, val in enumerate([mj, lin]):
            ax.text(xi, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontsize=6.0, color=INK)
        ax.set_title(f"{case}. {sample}\n{subtitle}", fontsize=7.0, fontweight="bold", color=INK, pad=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["MJ", "linear"])
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Max adjacent Δv (m/s)")
    axes[-1].text(1.05, 0.5, "0.5 m/s", transform=axes[-1].get_yaxis_transform(), fontsize=5.6, color=MUTED, va="center")
    save_all(fig, "fig4_trajectory_profiles", dpi=550)
    plt.close(fig)


def draw_fig5() -> None:
    setup_style()
    df = pd.read_csv(ROOT / "paper/evidence/paired_trajectory_robustness_table.csv")
    df = df.dropna(subset=["MJ_delta_v_mps", "Linear_delta_v_mps"])
    fig, ax = plt.subplots(figsize=(W, 3.50))
    for dataset, color, marker, size in [("HO-3D-180", ORANGE, "o", 17), ("Custom-20", BLUE, "s", 25)]:
        sub = df[df["dataset"] == dataset]
        ax.scatter(
            sub["MJ_delta_v_mps"],
            sub["Linear_delta_v_mps"],
            s=size,
            color=color,
            marker=marker,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
            label=dataset,
        )
    lim = 1.28
    ax.plot([0, lim], [0, lim], color="#8792A0", lw=0.75, ls=(0, (4, 3)))
    ax.axvline(0.5, color="#697586", lw=0.75, ls=(0, (4, 3)))
    ax.axhline(0.5, color="#697586", lw=0.75, ls=(0, (4, 3)))
    ax.add_patch(Rectangle((0, 0.5), 0.5, lim - 0.5, facecolor="#E8F3F1", edgecolor="none", zorder=-2))
    rescued = int(((df["Linear_pass"] == False) & (df["MJ_pass"] == True)).sum())
    ax.text(0.055, 0.955, "linear rejected\nMJ accepted", transform=ax.transAxes, va="top", fontsize=6.7, color=TEAL)
    ax.text(0.67, 0.73, f"{rescued} paired\nrescues", transform=ax.transAxes, fontsize=8.2, fontweight="bold", color=INK, ha="center")
    ax.text(0.96, 0.08, "below diagonal\nfavours MJ", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color=MUTED)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Minimum-jerk max adjacent Δv (m/s)")
    ax.set_ylabel("Linear max adjacent Δv (m/s)")
    ax.set_title("Paired trajectory robustness", loc="left", fontsize=8.4, fontweight="bold", color=INK)
    ax.grid(color=GRID, lw=0.55)
    ax.legend(loc="lower right", frameon=False)
    save_all(fig, "fig5_paired_trajectory_scatter", dpi=550)
    plt.close(fig)


def draw_fig6() -> None:
    setup_style()
    data = json.loads((ROOT / "paper/evidence/PAPER_NUMBERS.json").read_text())
    stage = data["efficiency"]["stage_breakdown"]
    order = ["grounding", "render", "trajectory", "segmentation", "geometry", "hand", "load", "parse"]
    labels = ["grounding", "render", "trajectory", "seg.", "geometry", "hand", "load", "parse"]
    means = [stage[k]["mean"] for k in order]
    pct = [stage[k]["pct_total"] for k in order]
    colors = [ORANGE, BLUE, TEAL, GOLD, PURPLE, "#8DA0B6", "#BAC3CF", "#D6DCE5"]
    fig, ax = plt.subplots(figsize=(W, 2.45))
    y = np.arange(len(order))
    ax.barh(y, means, color=colors, edgecolor="white", linewidth=0.5)
    for yi, m, p in zip(y, means, pct):
        ax.text(m + 0.035, yi, f"{m:.2f}s  ({p:.1f}%)", va="center", fontsize=6.0, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean stage time (s)")
    ax.set_title("Stage-wise runtime from persisted timing logs", loc="left", fontsize=8.3, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.55)
    ax.set_xlim(0, max(means) * 1.50)
    save_all(fig, "fig6_stage_timing", dpi=550)
    plt.close(fig)


def draw_fig7() -> None:
    setup_style()
    data = json.loads((ROOT / "paper/evidence/instruction_type_breakdown.json").read_text())
    rows = pd.DataFrame(data["rows"])
    variants = ["B1 baseline", "B1 + MANO refinement", "B1 + structured parsing", "SceneHand (core)", "Optional full stack"]
    vlabels = ["B1", "+MANO", "+parse", "core", "full"]
    verbs = ["grasp", "pick up", "open", "pull", "turn on", "unplug"]
    mat = np.full((len(verbs), len(variants)), np.nan)
    counts = [["" for _ in variants] for __ in verbs]
    for i, verb in enumerate(verbs):
        for j, var in enumerate(variants):
            r = rows[(rows["verb"] == verb) & (rows["variant"] == var)]
            if len(r):
                mat[i, j] = float(r.iloc[0]["success_rate"])
                counts[i][j] = f"{int(r.iloc[0]['success_count'])}/{int(r.iloc[0]['sample_count'])}"
    cmap = LinearSegmentedColormap.from_list("success", ["#FFF7EC", "#BEE3DB", "#238276"])
    fig, ax = plt.subplots(figsize=(W, 2.95))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(vlabels)))
    ax.set_xticklabels(vlabels, rotation=0)
    ax.set_yticks(np.arange(len(verbs)))
    ax.set_yticklabels(verbs)
    for i in range(len(verbs)):
        for j in range(len(variants)):
            val = mat[i, j]
            color = "white" if val > 0.82 else INK
            ax.text(j, i, f"{val:.2f}\n{counts[i][j]}", ha="center", va="center", fontsize=5.7, color=color)
    ax.set_title("Instruction-type success rates are dominated by high-frequency grasp cases", loc="left", fontsize=8.0, fontweight="bold", color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(vlabels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(verbs), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Success rate")
    save_all(fig, "fig7_instruction_type_heatmap", dpi=550)
    plt.close(fig)


def draw_fig8() -> None:
    setup_style()
    summary = json.loads((ROOT / "paper/evidence/mujoco_replay/summary.json").read_text())
    fig = plt.figure(figsize=(W, 2.46), facecolor="white")
    fig.text(0.035, 0.940, "MuJoCo waypoint replay: consumability, not dexterous deployment", fontsize=8.3, fontweight="bold", color=INK)

    shot_paths = [
        ROOT / "paper/evidence/mujoco_replay/render_demo/demo_scenehand_sample_01_latch_start.png",
        ROOT / "paper/evidence/mujoco_replay/render_demo/demo_scenehand_sample_01_latch_grasp.png",
        ROOT / "paper/evidence/mujoco_replay/render_demo/demo_scenehand_sample_01_latch_lift.png",
    ]
    xs = [0.038, 0.230, 0.422]
    for i, (x, phase, path) in enumerate(zip(xs, ["start", "grasp", "lift"], shot_paths)):
        im = cover_image(path, aspect=1.10, box=(55, 55, 1035, 665))
        ax = fig.add_axes([x, 0.362, 0.172, 0.395])
        ax.imshow(im, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(phase, fontsize=7.1, fontweight="bold", pad=2, color=INK)
        panel_label(ax, chr(ord("a") + i))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(LINE)
            spine.set_linewidth(0.65)

    ax = fig.add_axes([0.705, 0.300, 0.260, 0.520])
    cond = summary["by_condition"]
    scene = [cond["SceneHand core (latch)"]["success_rate"] * 100, cond["SceneHand core (no-latch)"]["success_rate"] * 100]
    b1 = [cond["B1 linear (latch)"]["success_rate"] * 100, cond["B1 linear (no-latch)"]["success_rate"] * 100]
    x = np.arange(2)
    bw = 0.32
    ax.bar(x - bw / 2, scene, bw, color=TEAL, label="core", edgecolor="white", linewidth=0.5)
    ax.bar(x + bw / 2, b1, bw, color=GRAY, label="B1", edgecolor="white", linewidth=0.5)
    label_offsets = {
        "187/187": (-0.030, 2.7),
        "184/184": (0.030, 2.7),
        "52/187": (-0.006, 3.0),
        "44/184": (0.006, 3.0),
    }
    for xi, vals, txts in [(x - bw / 2, scene, ["187/187", "52/187"]), (x + bw / 2, b1, ["184/184", "44/184"])]:
        for xx, val, txt in zip(xi, vals, txts):
            if val > 85:
                continue
            else:
                dx, dy = label_offsets[txt]
                ax.text(xx + dx, val + dy, txt, ha="center", va="bottom", fontsize=5.55, color=INK)
    ax.text(x[0], 104.0, "100% each", ha="center", va="bottom", fontsize=5.55, color=INK)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Replay success (%)", labelpad=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["latch", "no latch"])
    ax.set_title("d  controller outcome", loc="left", fontweight="bold", fontsize=7.4)
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.legend(frameon=False, loc="upper right")
    fig.text(0.045, 0.160, "Latch tests waypoint consumability; no-latch direct tracking is the controller stress case.", fontsize=5.7, color=MUTED)
    save_all(fig, "fig8_mujoco_replay_feasibility", dpi=550)
    plt.close(fig)


def main() -> None:
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
    draw_fig5()
    draw_fig6()
    draw_fig7()
    draw_fig8()


if __name__ == "__main__":
    main()
