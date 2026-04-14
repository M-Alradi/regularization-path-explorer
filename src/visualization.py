from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from src.regularization_path import RegularizationPath

# ── Aesthetic constants ────────────────────────────────────────────
DARK_BG    = "#0f1117"
PANEL_BG   = "#161b22"
GRID_COLOR = "#21262d"
TEXT_COLOR = "#e6edf3"
MUTED      = "#8b949e"

# 12-colour palette (high contrast on dark bg)
PALETTE = [
    "#58a6ff", "#3fb950", "#ff7b72", "#d2a8ff",
    "#ffa657", "#79c0ff", "#56d364", "#f78166",
    "#bc8cff", "#ffb758", "#a5f3fc", "#86efac",
]


def _top_features(path: RegularizationPath, top_n: int = 8) -> list[str]:
    """Return the top_n features ranked by max absolute coefficient."""
    max_abs = np.max(np.abs(path.coef_matrix), axis=0)
    idx = np.argsort(max_abs)[::-1][:top_n]
    return [path.feature_names[i] for i in idx]


def _annotate_zeroed(ax: plt.Axes, path: RegularizationPath,
                     zeroed_order: list[str], color_map: dict[str, str]) -> None:
    """
    For L1: place a ✕ marker at the (C, 0) point where each top feature
    is first driven to zero, and annotate with the feature name.
    """
    threshold = path.zero_threshold
    annotated = 0
    for feat in zeroed_order[:6]:           # annotate at most 6
        j = path.feature_names.index(feat)
        col = path.coef_matrix[:, j]
        # find the highest C (weakest regularisation) where coef ≈ 0
        zero_mask = np.abs(col) < threshold
        if not np.any(zero_mask):
            continue
        last_zero_idx = np.where(zero_mask)[0][-1]
        c_val = path.C_values[last_zero_idx]
        color = color_map.get(feat, MUTED)
        ax.axvline(c_val, color=color, linewidth=0.4, linestyle=":", alpha=0.5)
        ax.scatter([c_val], [0], color=color, s=40, zorder=5,
                   marker="x", linewidths=1.5)
        y_offset = 0.01 + annotated * 0.025
        ax.text(c_val * 1.05, y_offset, feat, color=color,
                fontsize=6.5, va="bottom", ha="left",
                fontstyle="italic", alpha=0.9)
        annotated += 1


def plot_regularization_paths(
    path_l1: RegularizationPath,
    path_l2: RegularizationPath,
    *,
    top_n: int = 8,
    output_path: str = "outputs/regularization_paths.png",
    dpi: int = 180,
) -> plt.Figure:
    matplotlib.rcParams.update({
        "font.family":        "monospace",
        "text.color":         TEXT_COLOR,
        "axes.labelcolor":    TEXT_COLOR,
        "xtick.color":        TEXT_COLOR,
        "ytick.color":        TEXT_COLOR,
        "axes.edgecolor":     GRID_COLOR,
        "axes.facecolor":     PANEL_BG,
        "figure.facecolor":   DARK_BG,
        "grid.color":         GRID_COLOR,
        "grid.linewidth":     0.6,
        "axes.grid":          True,
        "axes.grid.which":    "both",
        "legend.framealpha":  0.15,
        "legend.edgecolor":   MUTED,
        "legend.facecolor":   PANEL_BG,
    })

    top_feats_l1 = _top_features(path_l1, top_n)
    top_feats_l2 = _top_features(path_l2, top_n)
    all_top      = list(dict.fromkeys(top_feats_l1 + top_feats_l2))[:len(PALETTE)]
    color_map    = {f: PALETTE[i % len(PALETTE)] for i, f in enumerate(all_top)}

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 11),
        gridspec_kw={"hspace": 0.38},
    )

    # ── Shared header ────────────────────────────────────────────
    fig.text(
        0.5, 0.97,
        "Regularization Path  ·  Telecom Churn  ·  Logistic Regression",
        ha="center", va="top",
        fontsize=13, fontweight="bold", color=TEXT_COLOR,
        fontfamily="monospace",
    )
    fig.text(
        0.5, 0.935,
        "Standardised features  |  C = inverse regularisation strength  |  20 log-spaced values  [0.001 → 100]",
        ha="center", va="top",
        fontsize=8, color=MUTED, fontfamily="monospace",
    )

    for ax, path, label, top_feats in [
        (axes[0], path_l1, "L1  (Lasso / sparse)",  top_feats_l1),
        (axes[1], path_l2, "L2  (Ridge / shrinkage)", top_feats_l2),
    ]:
        # ── Background (non-highlighted) features ──────────────
        for feat in path.feature_names:
            if feat not in color_map:
                j = path.feature_names.index(feat)
                ax.plot(path.C_values, path.coef_matrix[:, j],
                        color=MUTED, linewidth=0.5, alpha=0.25, zorder=1)

        # ── Highlighted features ────────────────────────────────
        for feat in all_top:
            if feat not in path.feature_names:
                continue
            j = path.feature_names.index(feat)
            color = color_map[feat]
            is_top = feat in top_feats
            ax.plot(
                path.C_values, path.coef_matrix[:, j],
                color=color,
                linewidth=1.8 if is_top else 0.9,
                alpha=0.95 if is_top else 0.45,
                zorder=3 if is_top else 2,
                label=feat if is_top else None,
            )

        # ── Zero line ───────────────────────────────────────────
        ax.axhline(0, color=MUTED, linewidth=0.7, linestyle="--", alpha=0.6, zorder=4)

        # ── L1-specific: annotate zeroed features ───────────────
        if path.penalty == "l1":
            zeroed_order = path.zeroed_order()
            _annotate_zeroed(ax, path, zeroed_order, color_map)

            # Right-side annotation box listing zeroed features
            zeroed_set = path.features_ever_zero()
            if zeroed_set:
                label_text = "Zeroed under L1:\n" + "\n".join(
                    f"  {f}" for f in zeroed_order[:8]
                )
                ax.text(
                    0.995, 0.97, label_text,
                    transform=ax.transAxes,
                    fontsize=6.2, va="top", ha="right",
                    color=MUTED, fontfamily="monospace",
                    bbox=dict(boxstyle="round,pad=0.4",
                              facecolor=DARK_BG, edgecolor=GRID_COLOR,
                              alpha=0.8),
                )

        # ── Axis labels / ticks ─────────────────────────────────
        ax.set_xscale("log")
        ax.set_xlabel("C  (inverse regularisation strength)", fontsize=9,
                       labelpad=6)
        ax.set_ylabel("Standardised coefficient", fontsize=9, labelpad=6)
        ax.tick_params(labelsize=7.5)

        # Panel label
        ax.set_title(
            label,
            loc="left", fontsize=10, fontweight="bold", pad=8,
            color=TEXT_COLOR,
        )

        # Arrow annotation: strong ← → weak regularisation
        ax.annotate(
            "", xy=(path.C_values[-1] * 0.6, ax.get_ylim()[0]),
            xytext=(path.C_values[0] * 1.5, ax.get_ylim()[0]),
            arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8),
        )
        ax.text(
            path.C_values[2], ax.get_ylim()[0],
            " strong regularisation ◀                        ▶ weak regularisation ",
            color=MUTED, fontsize=6.5, va="bottom", ha="left",
        )

        # Legend
        handles, labels_ = ax.get_legend_handles_labels()
        ax.legend(
            handles, labels_,
            loc="upper left", fontsize=6.8,
            ncol=2, title="Top features",
            title_fontsize=6.5,
            handlelength=1.6, handletextpad=0.5,
            borderpad=0.6, labelspacing=0.4,
        )

    # ── Difference callout between panels ───────────────────────
    fig.text(
        0.5, 0.495,
        "▲ L1 drives coefficients to exactly 0  ·  L2 shrinks but rarely zeros  ▼",
        ha="center", va="center",
        fontsize=8, color="#ffa657",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.35",
                  facecolor=DARK_BG, edgecolor="#ffa657", alpha=0.9),
    )

    plt.savefig(output_path, dpi=dpi, bbox_inches="tight",
                facecolor=DARK_BG)
    print(f"Plot saved → {output_path}")
    return fig
