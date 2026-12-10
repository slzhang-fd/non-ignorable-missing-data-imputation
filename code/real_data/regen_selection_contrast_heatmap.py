"""Regenerate the selection-contrast heatmap from the aggregated decomposition
CSV, with country-code-only labels (no missing-rate percentages) and a clearer
colorbar label. Supports both vertical (countries on y-axis) and horizontal
(countries on x-axis) layouts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BINARY_HEATMAP_VARIABLES = ["topinfr", "btminfr", "sofrdst", "sofrwrk"]
SHORT_LABELS = {
    "topinfr": "G18 top unfairly high",
    "btminfr": "G19 bottom unfairly low",
    "sofrdst": "Equality norm",
    "sofrwrk": "Equity norm",
}
CBAR_LABEL = "Difference in % responding 'yes'\n(nonrespondents − respondents)"


def _prepare(long_csv: Path):
    df = pd.read_csv(long_csv)
    plot_df = df[df["variable"].isin(BINARY_HEATMAP_VARIABLES)].copy()
    if plot_df.empty:
        raise RuntimeError(f"No rows matching binary heatmap variables in {long_csv}")

    g18 = plot_df[plot_df["variable"] == "topinfr"][["country", "cc_distortion"]].copy()
    g18 = g18.sort_values("cc_distortion", ascending=False)
    ordered_countries = g18["country"].tolist()

    col_order = [v for v in BINARY_HEATMAP_VARIABLES if v in plot_df["variable"].unique()]
    labels = [SHORT_LABELS[v] for v in col_order]
    matrix = (
        plot_df.pivot(index="country", columns="variable", values="selection_contrast")
        .reindex(index=ordered_countries, columns=col_order)
        .to_numpy()
        * 100.0
    )
    return ordered_countries, col_order, labels, matrix


def _annotate_cells(ax, mat, threshold):
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if not np.isfinite(val):
                continue
            color = "white" if abs(val) > threshold else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.5, color=color)


def plot_vertical(long_csv: Path, output_path: Path) -> None:
    ordered_countries, col_order, labels, matrix = _prepare(long_csv)
    vmax = float(np.nanmax(np.abs(matrix)))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(5.0, 8.0))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ordered_countries)))
    ax.set_yticklabels(ordered_countries, fontsize=8)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Model-implied difference between item nonrespondents and respondents",
        fontsize=9,
        pad=8,
    )
    _annotate_cells(ax, matrix, 0.6 * vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label(CBAR_LABEL, fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")


def plot_horizontal(long_csv: Path, output_path: Path) -> None:
    ordered_countries, col_order, labels, matrix = _prepare(long_csv)
    matrix_T = matrix.T  # rows = variables, cols = countries
    vmax = float(np.nanmax(np.abs(matrix_T)))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    im = ax.imshow(matrix_T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(ordered_countries)))
    ax.set_xticklabels(ordered_countries, fontsize=8)
    ax.set_yticks(range(len(col_order)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        "Model-implied difference between item nonrespondents and respondents",
        fontsize=9,
        pad=8,
    )
    _annotate_cells(ax, matrix_T, 0.6 * vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.015, aspect=12)
    cbar.set_label(CBAR_LABEL, fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "results" / "nonresponse_decomp"
    csv_path = base / "nonresponse_decomposition_long.csv"
    plot_vertical(csv_path, base / "figures" / "selection_contrast_heatmap_nomiss.png")
    plot_horizontal(csv_path, base / "figures" / "selection_contrast_heatmap_horizontal.png")
