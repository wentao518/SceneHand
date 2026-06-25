#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
OUTS = [
    ROOT / "paper/figures",
    ROOT / "paper/accv2026_submission_bundle/figures",
    ROOT / "paper/manuscript/figures",
]

SAMPLE = "sample_13"
DATA = ROOT / "data/samples_v1_canonical" / SAMPLE
RUN = ROOT / "logs/2026-06-25/custom20_b1_plus_minjerk" / SAMPLE
BACKGROUND = ROOT / "背景.jpg"
MUJOCO = ROOT / "paper/figures/fig8_mujoco_replay_feasibility.png"

INK = "#17212B"
MUTED = "#667085"
LINE = "#D0D5DD"
BLUE = "#0F4D92"
TEAL = "#1F8A7A"
GOLD = "#D79B2B"
RED = "#B84A4A"
BG = "#F8FAFC"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def cover(path: Path, aspect: float = 16 / 9, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    w, h = im.size
    cur = w / h
    if cur > aspect:
        nw = int(h * aspect)
        left = (w - nw) // 2
        im = im.crop((left, 0, left + nw, h))
    else:
        nh = int(w / aspect)
        top = (h - nh) // 2
        im = im.crop((0, top, w, top + nh))
    return im


def contain(path: Path, aspect: float = 16 / 9, box: tuple[int, int, int, int] | None = None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    w, h = im.size
    target = (1200, int(1200 / aspect))
    im.thumbnail(target, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", target, "white")
    canvas.paste(im, ((target[0] - im.width) // 2, (target[1] - im.height) // 2))
    return canvas


def image_panel(fig, rect, image: Image.Image, label: str, title: str, subtitle: str | None = None):
    ax = fig.add_axes(rect)
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
        spine.set_color(LINE)
    ax.text(
        0.015,
        0.965,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        color="white",
        bbox=dict(facecolor=INK, alpha=0.82, edgecolor="none", pad=2.4),
    )
    ax.text(0.0, -0.105, title, transform=ax.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color=INK)
    if subtitle:
        ax.text(0.0, -0.190, subtitle, transform=ax.transAxes, ha="left", va="top", fontsize=5.9, color=MUTED)
    return ax


def arrow_between(fig, ax0, ax1):
    p0 = ax0.get_position()
    p1 = ax1.get_position()
    y = p0.y0 + p0.height * 0.50
    arr = FancyArrowPatch(
        (p0.x1 + 0.006, y),
        (p1.x0 - 0.006, y),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=9,
        lw=0.9,
        color="#98A2B3",
    )
    fig.add_artist(arr)


def evidence_box(fig, x, y, w, h, label, value, detail, color):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor="white",
        edgecolor=LINE,
        linewidth=0.7,
    )
    fig.add_artist(patch)
    fig.text(x + 0.018, y + h - 0.026, label, fontsize=6.7, fontweight="bold", color=INK, va="top")
    fig.text(x + 0.018, y + h * 0.48, value, fontsize=11.8, fontweight="bold", color=color, va="center")
    fig.text(x + 0.018, y + 0.020, detail, fontsize=5.25, color=MUTED, va="bottom", linespacing=1.05)


def pipeline_step(fig, x, y, w, h, number, title, detail, color):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor="#FFFFFF",
        edgecolor=color,
        linewidth=0.75,
    )
    fig.add_artist(patch)
    fig.text(x + 0.016, y + h - 0.030, number, fontsize=8, fontweight="bold", color=color, va="top")
    fig.text(x + 0.048, y + h - 0.031, title, fontsize=7.3, fontweight="bold", color=INK, va="top")
    fig.text(x + 0.016, y + 0.027, detail, fontsize=6.1, color=MUTED, va="bottom", linespacing=1.16)


def main() -> None:
    fig = plt.figure(figsize=(7.2, 4.55), facecolor=BG)

    fig.text(
        0.5,
        0.965,
        "SceneHand converts real RGB-D manipulation scenes into auditable trajectory data",
        ha="center",
        va="top",
        fontsize=12.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.5,
        0.922,
        "source scene  ->  auditable hand-object state  ->  rendered trajectory  ->  MuJoCo replay",
        ha="center",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )

    top_y, top_h = 0.620, 0.230
    w, gap, x0 = 0.190, 0.045, 0.055
    panels = [
        (
            cover(BACKGROUND, box=(70, 100, 1360, 1190)),
            "a",
            "Task brief",
            "object, hand pose, trajectory",
        ),
        (cover(DATA / "rgb.jpg"), "b", "Source RGB-D", "single scene + instruction"),
        (cover(RUN / f"{SAMPLE}_final_frame.png"), "c", "SceneHand output", "rendered trajectory overlay"),
        (
            contain(MUJOCO, box=(35, 175, 1320, 505)),
            "d",
            "MuJoCo replay",
            "start, grasp, lift",
        ),
    ]
    axes = []
    for i, (im, lab, title, subtitle) in enumerate(panels):
        axes.append(image_panel(fig, [x0 + i * (w + gap), top_y, w, top_h], im, lab, title, subtitle))
    for i in range(3):
        arrow_between(fig, axes[i], axes[i + 1])

    fig.add_artist(plt.Line2D([0.055, 0.945], [0.555, 0.555], transform=fig.transFigure, color=LINE, lw=0.8))

    step_y, step_h = 0.350, 0.126
    step_w, step_gap = 0.164, 0.022
    steps = [
        ("1", "Perception", "target box + mask\nmetric object center", BLUE),
        ("2", "Hand state", "WiLoR/MANO wrist\nexplicit joint trace", "#7766B8"),
        ("3", "Trajectory", "24-frame wrist path\nStage-7 validation", TEAL),
        ("4", "Rendering", "source-scene overlay\nfailure label if broken", GOLD),
        ("5", "Replay", "canonical gripper\nreach-close-lift check", RED),
    ]
    for i, item in enumerate(steps):
        x = 0.055 + i * (step_w + step_gap)
        pipeline_step(fig, x, step_y, step_w, step_h, *item)
        if i < 4:
            fig.add_artist(
                FancyArrowPatch(
                    (x + step_w + 0.004, step_y + step_h / 2),
                    (x + step_w + step_gap - 0.004, step_y + step_h / 2),
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    lw=0.75,
                    color="#98A2B3",
                )
            )

    evidence_box(fig, 0.075, 0.118, 0.185, 0.135, "Paired evidence", "200", "Custom-20 + HO-3D\npaired samples", BLUE)
    evidence_box(fig, 0.302, 0.118, 0.185, 0.135, "Pipeline output", "187", "successful core\ntrajectory outputs", TEAL)
    evidence_box(fig, 0.529, 0.118, 0.185, 0.135, "Latch replay", "187/187", "SceneHand MuJoCo\nB1 also 184/184", RED)
    evidence_box(fig, 0.756, 0.118, 0.185, 0.135, "No-latch stress", "52/187", "direct tracking\nB1: 44/184", GOLD)

    fig.text(
        0.5,
        0.045,
        "Core claim: the generated output is not only a rendered clip; it is an auditable trajectory record that can drive a simple robot-side replay.",
        ha="center",
        va="center",
        fontsize=7.1,
        color=INK,
    )

    for out in OUTS:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "fig1_pipeline_overview.pdf", bbox_inches="tight")
        fig.savefig(out / "fig1_pipeline_overview.png", dpi=420, bbox_inches="tight")
        fig.savefig(out / "fig1_pipeline_overview.tiff", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
