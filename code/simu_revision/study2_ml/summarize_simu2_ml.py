"""Summary tables and figures of the comparison with missForest and RF-MICE (Figures S14 and S15).

Reads the 100-replication pickles produced by

    simu2_prop_ign.py, simu2_prop_nonign.py,
    simu2_missforest.py, simu2_rfmice.py

and writes LaTeX tables and PDF figures to
``summary_simu2_ml/``.  Metrics are computed via the shared utilities
in ``common/eval_utils.py``; this script only formats and renders.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
sys.path.insert(0, str(REVISION_DIR))

from common.eval_utils import (  # noqa: E402
    choose_truth,
    load_pickle_results,
    result_beta,
)
from common.sim_params import STUDY2_DIMS  # noqa: E402


METHODS = [
    ("prop_ign", "Proposed (Ig.)"),
    ("prop_nonign", "Proposed (Non-ig.)"),
    ("missforest", "missForest"),
    ("rfmice", "RF-MICE"),
]
GROUP_ORDER = ["continuous", "binary", "all"]
GROUP_LABEL = {"continuous": "Continuous", "binary": "Binary", "all": "Overall"}
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def fmt(x: float, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{digits}f}"


def stack_method_results(
    res_root: Path, use_population_truth: bool
) -> Dict[str, Dict]:
    """Load all reps for every method and return arrays needed downstream."""
    bundle: Dict[str, Dict] = {}
    for key, _ in METHODS:
        paths = sorted((res_root / key).glob("res_*.pkl"))
        if not paths:
            raise FileNotFoundError(f"No pickles under {res_root / key}")
        results = load_pickle_results(paths)
        beta_hats: List[np.ndarray] = []
        beta_vars: List[np.ndarray] = []
        truths: List[np.ndarray] = []
        runtimes: List[float] = []
        for r in results:
            if r.get("failed", False):
                continue
            bh, bv = result_beta(r)
            beta_hats.append(bh)
            beta_vars.append(bv)
            truths.append(choose_truth(r, use_population_truth=use_population_truth))
            runtimes.append(float(r.get("runtime", np.nan)))
        beta_hats_arr = np.asarray(beta_hats)
        truths_arr = np.asarray(truths)
        # Use the across-replication mean of the per-rep complete-data sample
        # mean as the fixed estimand, matching simu2_2_summary.py (which uses
        # the population mean from N=1e6 generated complete data).
        truth_fixed = truths_arr.mean(axis=0)
        bundle[key] = {
            "results": results,
            "beta_hats": beta_hats_arr,
            "beta_vars": np.asarray(beta_vars),
            "truths": truths_arr,
            "truth_fixed": truth_fixed,
            "errors": beta_hats_arr - truth_fixed[None, :],
            "runtimes": np.asarray(runtimes),
            "variance_label": next(
                (r.get("variance_label") for r in results if r.get("variance_label")),
                None,
            ),
        }
    return bundle


def _per_variable_metrics_simu2_2(
    bundle: Dict[str, Dict], n_cont: int
) -> Dict[str, np.ndarray]:
    """Per-method per-variable metrics using the simu2_2_summary.py methodology.

    For each method, every variable j gets:
      * ``truth_j``     := mean over replications of ``true_mean_sample[r, j]``
                          (proxy for the population mean, avoiding the
                          ``true_mean_population is None`` fallback while
                          using the same target for every replication).
      * ``ese_j``       := sample SD over replications of ``beta_hat[r, j]``.
      * ``ase_j``       := **median** over replications of
                          ``sqrt(beta_vars[r, j])``  (matches
                          ``simu2_2_summary.py:381``).
      * ``cov_j``       := empirical fraction of replications for which
                          ``beta_hat[r, j] +/- 1.96 * se[r, j]`` covers
                          ``truth_j``, with the standard error estimated in
                          the same replication.
    """
    out: Dict[str, np.ndarray] = {}
    for key, _ in METHODS:
        bh = bundle[key]["beta_hats"]              # (R, P)
        bv = bundle[key]["beta_vars"]              # (R, P)
        truths = bundle[key]["truths"]             # (R, P)
        truth_j = truths.mean(axis=0)              # (P,)
        se = np.sqrt(np.maximum(bv, 0.0))          # (R, P)
        ase_j = np.median(se, axis=0)              # (P,)
        ese_j = bh.std(axis=0, ddof=1)             # (P,)
        bias_j = (bh - truth_j).mean(axis=0)       # (P,)
        rmse_j = np.sqrt(((bh - truth_j) ** 2).mean(axis=0))
        margin = 1.96 * se                         # each replicate's own standard error
        cov_j = ((bh - margin <= truth_j) & (truth_j <= bh + margin)).mean(axis=0)
        out[key] = {
            "truth": truth_j,
            "bias": bias_j,
            "rmse": rmse_j,
            "ese": ese_j,
            "ase": ase_j,
            "coverage": cov_j,
            "se_full": se,            # (R, P) — kept for diagnostics
            "beta_hats": bh,
            "truths": truths,
        }
    return out


def build_grouped_summary(
    bundle: Dict[str, Dict], n_cont: int, use_population_truth: bool
) -> pd.DataFrame:
    """Aggregate per-variable simu2_2-style metrics into group-level rows.

    Returns one row per (method × {continuous, binary, all}) with bias,
    RMSE, ESE, ASE, Cov95, MCSEs, and mean runtime.  Metrics are first
    computed per variable using the ``simu2_2_summary.py`` methodology
    (median across-replication SE, fixed mean-truth target) and then
    averaged across the variables in each group.
    """
    pvm = _per_variable_metrics_simu2_2(bundle, n_cont=n_cont)
    rows = []
    for key, label in METHODS:
        m = pvm[key]
        runtimes = bundle[key]["runtimes"]
        n_reps = bundle[key]["beta_hats"].shape[0]
        for group_name, idx in (
            ("continuous", np.arange(0, n_cont)),
            ("binary", np.arange(n_cont, m["bias"].shape[0])),
            ("all", np.arange(0, m["bias"].shape[0])),
        ):
            row = {
                "method_key": key,
                "method_label": label,
                "type": group_name,
                "n_reps_ok": n_reps,
                "bias": float(m["bias"][idx].mean()),
                "abs_bias": float(np.abs(m["bias"][idx]).mean()),
                "rmse": float(m["rmse"][idx].mean()),
                "ese": float(m["ese"][idx].mean()),
                "ase": float(m["ase"][idx].mean()),
                "coverage": float(m["coverage"][idx].mean()),
                "runtime_mean": float(np.nanmean(runtimes)) if runtimes.size else np.nan,
                "variance_label": bundle[key]["variance_label"],
            }
            row["mcse_bias"] = row["ese"] / np.sqrt(row["n_reps_ok"])
            row["mcse_coverage"] = float(np.sqrt(
                np.maximum(row["coverage"] * (1.0 - row["coverage"]), 0.0)
                / row["n_reps_ok"]
            ))
            rows.append(row)
    return pd.DataFrame(rows)


def build_per_variable_summary(
    bundle: Dict[str, Dict], n_cont: int, use_population_truth: bool
) -> pd.DataFrame:
    pvm = _per_variable_metrics_simu2_2(bundle, n_cont=n_cont)
    rows = []
    for key, label in METHODS:
        m = pvm[key]
        n_reps = bundle[key]["beta_hats"].shape[0]
        n_items = m["bias"].shape[0]
        for j in range(n_items):
            row = {
                "method_key": key,
                "method_label": label,
                "variable": j + 1,
                "type": "continuous" if j < n_cont else "binary",
                "n_reps_ok": n_reps,
                "bias": float(m["bias"][j]),
                "abs_bias": float(abs(m["bias"][j])),
                "rmse": float(m["rmse"][j]),
                "ese": float(m["ese"][j]),
                "ase": float(m["ase"][j]),
                "coverage": float(m["coverage"][j]),
            }
            row["mcse_bias"] = row["ese"] / np.sqrt(row["n_reps_ok"])
            row["mcse_coverage"] = float(np.sqrt(
                np.maximum(row["coverage"] * (1.0 - row["coverage"]), 0.0)
                / row["n_reps_ok"]
            ))
            rows.append(row)
    return pd.DataFrame(rows)


def render_grouped_tex(grouped: pd.DataFrame, n_cont: int, n_bin: int) -> str:
    """Render the main grouped-summary LaTeX table (booktabs)."""
    n_reps = int(grouped["n_reps_ok"].iloc[0])
    metrics = ["bias", "rmse", "ese", "ase", "coverage"]
    metric_labels = {
        "bias": "Bias",
        "rmse": "RMSE",
        "ese": "ESE",
        "ase": "ASE",
        "coverage": "Cov95",
    }

    n_metrics = len(metrics)
    block_cols = "c" * n_metrics
    col_spec = "l" + (block_cols * len(GROUP_ORDER)) + "c"

    lines: List[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    cap = (
        rf"Performance of the proposed Bayesian estimators and two random-forest "
        rf"imputation baselines under Study~II non-ignorable missingness "
        rf"($N={STUDY2_DIMS.n_responses}$, ${n_cont}$ continuous and ${n_bin}$ "
        rf"binary items, $R={n_reps}$ replications). "
        rf"Following the protocol of \textit{{simu2\_2\_summary.py}}, "
        rf"each item's estimand is the across-replication mean of the "
        rf"complete-data sample mean; ESE is the across-replication "
        rf"standard deviation of $\hat{{\beta}}_j$; ASE is the "
        rf"across-replication \emph{{median}} of the plug-in standard "
        rf"error; Cov95 is the empirical $95\%$ Wald coverage using "
        rf"$\hat{{\beta}}_j \pm 1.96$ times the standard error of the same replication. "
        rf"Reported metrics are averaged over items within each group; "
        rf"Runtime is the mean wall-clock time per replication. "
        rf"Monte-Carlo standard errors are in parentheses."
    )
    lines.append(rf"\caption{{{cap}}}")
    lines.append(r"\label{tab:simu2-ml-grouped}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # multicolumn header for the three groups + Runtime
    head1 = ["Method"]
    for g in GROUP_ORDER:
        head1.append(rf"\multicolumn{{{n_metrics}}}{{c}}{{{GROUP_LABEL[g]}}}")
    head1.append("Runtime")
    lines.append(" & ".join(head1) + r" \\")

    # cmidrules for each group block
    cmid = []
    start = 2
    for _ in GROUP_ORDER:
        end = start + n_metrics - 1
        cmid.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    lines.append("".join(cmid))

    head2 = [""]
    for _ in GROUP_ORDER:
        head2.extend(metric_labels[m] for m in metrics)
    head2.append("(s)")
    lines.append(" & ".join(head2) + r" \\")
    lines.append(r"\midrule")

    for key, label in METHODS:
        sub = grouped[grouped["method_key"] == key].set_index("type")
        # Row 1: point estimates
        cells = [label]
        for g in GROUP_ORDER:
            row = sub.loc[g]
            cells.append(fmt(row["bias"], 3))
            cells.append(fmt(row["rmse"], 3))
            cells.append(fmt(row["ese"], 3))
            cells.append(fmt(row["ase"], 3))
            cells.append(fmt(row["coverage"], 2))
        rt = float(sub.loc["all", "runtime_mean"])
        cells.append(fmt(rt, 1))
        lines.append(" & ".join(cells) + r" \\")
        # Row 2: MCSEs (under Bias and Cov95 only; blanks elsewhere)
        cells = [""]
        for g in GROUP_ORDER:
            row = sub.loc[g]
            cells.append(rf"\scriptsize ({fmt(row['mcse_bias'], 3)})")
            cells.append("")
            cells.append("")
            cells.append("")
            cells.append(rf"\scriptsize ({fmt(row['mcse_coverage'], 2)})")
        cells.append("")
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(
        rf"\multicolumn{{{1 + n_metrics * len(GROUP_ORDER) + 1}}}{{p{{0.95\linewidth}}}}{{"
        r"\footnotesize \textit{Note:} ESE is the across-replication "
        r"standard deviation of $\hat{\beta}_j$; ASE is the mean of the "
        r"plug-in standard errors. For \emph{missForest}, ASE and Cov95 "
        r"are computed from the naive completed-data variance "
        r"$\widehat{\Var}(\hat{\beta}_j)=s_j^2/N$ of the singly-imputed "
        r"data and therefore understate the true sampling variability "
        r"under non-ignorable missingness; they are reported for "
        r"completeness only and are not directly comparable to the other "
        r"three methods, which combine multiple imputations through "
        r"Rubin's rules (RF-MICE) or use the full Bayesian posterior "
        r"(proposed).}\\"
    )
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_per_variable_tex(per_var: pd.DataFrame, n_cont: int, n_items: int) -> str:
    """Render the supplement per-variable table (Bias / RMSE / Cov95 by method)."""
    n_reps = int(per_var["n_reps_ok"].iloc[0])
    method_keys = [k for k, _ in METHODS]
    method_labels = {k: lbl for k, lbl in METHODS}
    n_methods = len(method_keys)
    metrics = ["bias", "rmse", "coverage"]
    metric_labels = {"bias": "Bias", "rmse": "RMSE", "coverage": "Cov95"}

    col_spec = "cl" + ("c" * len(metrics) * n_methods)

    lines: List[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    cap = (
        rf"Per-variable bias, RMSE, and 95\% Wald coverage of $\hat{{\beta}}_j$ "
        rf"on the Study~II non-ignorable design ($N={STUDY2_DIMS.n_responses}$, "
        rf"$R={n_reps}$ replications). Variables 1--{n_cont} are continuous; "
        rf"{n_cont+1}--{n_items} are binary."
    )
    lines.append(rf"\caption{{{cap}}}")
    lines.append(r"\label{tab:simu2-ml-pervar}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    head1 = ["", "Variable"]
    for k in method_keys:
        head1.append(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{method_labels[k]}}}")
    lines.append(" & ".join(head1) + r" \\")

    cmid = []
    start = 3
    for _ in method_keys:
        end = start + len(metrics) - 1
        cmid.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    lines.append("".join(cmid))

    head2 = ["Type", ""]
    for _ in method_keys:
        head2.extend(metric_labels[m] for m in metrics)
    lines.append(" & ".join(head2) + r" \\")
    lines.append(r"\midrule")

    type_pretty = {"continuous": "Cont.", "binary": "Bin."}
    for j in range(1, n_items + 1):
        var_type = "continuous" if j <= n_cont else "binary"
        cells = [type_pretty[var_type], str(j)]
        for k in method_keys:
            row = per_var[(per_var["method_key"] == k) & (per_var["variable"] == j)]
            row = row.iloc[0]
            cells.append(fmt(row["bias"], 3))
            cells.append(fmt(row["rmse"], 3))
            cells.append(fmt(row["coverage"], 2))
        lines.append(" & ".join(cells) + r" \\")
        if j == n_cont:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return plt


def plot_bias_boxplot(bundle: Dict[str, Dict], n_cont: int, n_items: int, out_path: Path):
    """Two-panel bias boxplot, organized as method-blocks on the x-axis.

    Within each panel (continuous / binary) the 4 methods occupy 4
    contiguous blocks of boxes; each block contains one box per variable
    in panel order.  This is easier to read than the interleaved layout
    when there are many variables.
    """
    plt = setup_mpl()
    method_keys = [k for k, _ in METHODS]
    method_labels = [lbl for _, lbl in METHODS]
    n_methods = len(method_keys)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=False)
    panels = [
        ("Continuous items", list(range(0, n_cont))),
        ("Binary items", list(range(n_cont, n_items))),
    ]
    block_gap = 1.5

    for ax, (title, idx) in zip(axes, panels):
        n_vars = len(idx)
        all_positions: list[float] = []
        all_data: list[np.ndarray] = []
        all_colors: list[str] = []
        block_centers: list[float] = []
        block_edges: list[float] = []
        cur = 1.0
        for m, key in enumerate(method_keys):
            errors = bundle[key]["errors"][:, idx]  # (R, n_vars)
            block_start = cur
            for c in range(n_vars):
                all_positions.append(cur)
                all_data.append(errors[:, c])
                all_colors.append(PALETTE[m])
                cur += 1.0
            block_end = cur - 1.0
            block_centers.append(0.5 * (block_start + block_end))
            block_edges.append(cur - 0.5)
            cur += block_gap

        bp = ax.boxplot(
            all_data,
            positions=all_positions,
            widths=0.7,
            whis=(5, 95),
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 0.9},
            boxprops={"linewidth": 0.5, "edgecolor": "black"},
            whiskerprops={"linewidth": 0.5, "color": "black"},
            capprops={"linewidth": 0.5, "color": "black"},
        )
        for patch, color in zip(bp["boxes"], all_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.axhline(0.0, color="black", linewidth=0.5, linestyle="--")
        # x-tick = variable index inside each method block
        ax.set_xticks(all_positions)
        ax.set_xticklabels([str(idx[c] + 1) for _ in method_keys for c in range(n_vars)],
                           fontsize=7)
        ax.set_xlabel("Variable index")
        ax.set_title(title)

        # vertical block separators (skip the last one)
        for edge in block_edges[:-1]:
            ax.axvline(edge, color="0.7", linewidth=0.4, linestyle=":")

        # method labels above each block, just inside the top of the axes
        ymax = max(np.max(d) for d in all_data)
        ymin = min(np.min(d) for d in all_data)
        pad = 0.08 * (ymax - ymin)
        ax.set_ylim(ymin - pad, ymax + 2.4 * pad)
        for c, lbl in zip(block_centers, method_labels):
            ax.text(c, ymax + 1.4 * pad, lbl, ha="center", va="bottom",
                    fontsize=8, fontweight="semibold")

    axes[0].set_ylabel(r"$\hat{\beta}_j - \beta_{0,j}$")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_point_estimate_boxplot(
    bundle: Dict[str, Dict],
    var_cont: int,
    var_bin: int,
    out_path: Path,
):
    """Side-by-side boxplots of point estimates across replications.

    For one continuous variable and one binary variable, plot the
    distribution of beta_hat across the 100 replications for each of
    the four methods.  A horizontal reference line marks the mean of
    the per-replication ``true_mean_sample`` for that variable.
    """
    plt = setup_mpl()
    method_keys = [k for k, _ in METHODS]
    method_labels = [lbl for _, lbl in METHODS]
    n_methods = len(method_keys)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))
    panels = [
        (var_cont, "Continuous"),
        (var_bin, "Binary"),
    ]
    positions = np.arange(n_methods) + 1

    for ax, (var_idx, type_label) in zip(axes, panels):
        j = var_idx - 1  # 1-based to 0-based
        data = [bundle[k]["beta_hats"][:, j] for k in method_keys]
        truth_mean = float(np.mean(
            np.concatenate([bundle[k]["truths"][:, j] for k in method_keys])
        ))
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.55,
            whis=(5, 95),
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": "0.4",
                        "markeredgecolor": "none", "alpha": 0.7},
            medianprops={"color": "firebrick", "linewidth": 1.4},
            boxprops={"linewidth": 0.7, "edgecolor": "black"},
            whiskerprops={"linewidth": 0.6, "color": "black"},
            capprops={"linewidth": 0.6, "color": "black"},
        )
        for patch, color in zip(bp["boxes"], PALETTE[:n_methods]):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.axhline(truth_mean, color="black", linestyle="--", linewidth=0.7,
                   label=rf"$\overline{{\beta}}_{{0,{var_idx}}}={truth_mean:.3f}$")
        ax.set_xticks(positions)
        ax.set_xticklabels(method_labels, rotation=20, ha="right")
        ax.set_title(rf"{type_label} item: $\hat{{\beta}}_{{{var_idx}}}$")
        ax.set_ylabel(rf"$\hat{{\beta}}_{{{var_idx}}}$ across $R=100$ replications")
        ax.legend(frameon=False, loc="best", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_two_vars(
    per_var: pd.DataFrame,
    var_cont: int,
    var_bin: int,
    out_path: Path,
):
    """Per-method coverage rates for the two selected variables (simu2_2 style)."""
    plt = setup_mpl()
    method_keys = [k for k, _ in METHODS]
    method_labels = [lbl for _, lbl in METHODS]
    n_methods = len(method_keys)
    markers = ["o", "s", "^", "D"]
    positions = np.arange(n_methods) + 1

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    panels = [(var_cont, "Continuous"), (var_bin, "Binary")]

    for ax, (var_idx, type_label) in zip(axes, panels):
        cov = [
            float(per_var[(per_var["method_key"] == k) &
                          (per_var["variable"] == var_idx)]["coverage"].iloc[0])
            for k in method_keys
        ]
        mcse = [
            float(per_var[(per_var["method_key"] == k) &
                          (per_var["variable"] == var_idx)]["mcse_coverage"].iloc[0])
            for k in method_keys
        ]
        for m, (x, y, e) in enumerate(zip(positions, cov, mcse)):
            ax.errorbar(x, y, yerr=1.96 * e, fmt="none", ecolor="black",
                        elinewidth=0.6, capsize=2.5, zorder=2)
            ax.scatter(x, y, marker=markers[m], s=60,
                       facecolor=PALETTE[m], edgecolor="black",
                       linewidth=0.6, zorder=3)
            ax.text(x, min(y + 0.025, 1.01), f"{y:.2f}",
                    ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.95, color="firebrick", linestyle="--", linewidth=0.9,
                   label="$95\\%$ nominal", zorder=1)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6, zorder=0)
        ax.set_xticks(positions)
        ax.set_xticklabels(method_labels, rotation=20, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_xlim(0.4, n_methods + 0.6)
        ax.set_title(rf"{type_label} item: $\hat{{\beta}}_{{{var_idx}}}$ coverage")
        ax.legend(frameon=False, loc="lower right", fontsize=7)

    axes[0].set_ylabel("Coverage rate")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_bar(per_var: pd.DataFrame, n_cont: int, n_items: int, out_path: Path):
    """Two-panel coverage scatter, organized as method-blocks on the x-axis.

    Mirrors ``plot_analysis_coverage`` in ``depend_funcs.py``: scatter
    markers per variable, dashed reference line at the nominal 0.95,
    light dashed grid, y-axis from 0 to 1.  The four methods occupy
    four contiguous blocks within each panel (continuous / binary),
    each block containing one marker per variable in panel order.
    """
    plt = setup_mpl()
    method_keys = [k for k, _ in METHODS]
    method_labels = [lbl for _, lbl in METHODS]
    markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharey=True)
    panels = [
        ("Continuous items", list(range(1, n_cont + 1))),
        ("Binary items", list(range(n_cont + 1, n_items + 1))),
    ]
    block_gap = 1.5

    for ax, (title, vars_) in zip(axes, panels):
        n_vars = len(vars_)
        all_positions: list[float] = []
        all_var_labels: list[str] = []
        block_centers: list[float] = []
        block_edges: list[float] = []
        cur = 1.0
        for m, key in enumerate(method_keys):
            sub = per_var[(per_var["method_key"] == key) &
                          (per_var["variable"].isin(vars_))]
            sub = sub.set_index("variable").loc[vars_]
            xs = []
            ys = []
            block_start = cur
            for v in vars_:
                xs.append(cur)
                ys.append(float(sub.loc[v, "coverage"]))
                all_positions.append(cur)
                all_var_labels.append(str(v))
                cur += 1.0
            block_end = cur - 1.0
            block_centers.append(0.5 * (block_start + block_end))
            block_edges.append(cur - 0.5)
            cur += block_gap
            ax.scatter(xs, ys, marker=markers[m], s=34,
                       facecolor=PALETTE[m], edgecolor="black",
                       linewidth=0.5, zorder=3, label=method_labels[m]
                       if ax is axes[0] else None)

        ax.axhline(0.95, color="firebrick", linewidth=0.9,
                   linestyle="--", label="$95\\%$ nominal" if ax is axes[0] else None,
                   zorder=2)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6, zorder=1)

        ax.set_xticks(all_positions)
        ax.set_xticklabels(all_var_labels, fontsize=7)
        ax.set_xlabel("Variable index")
        ax.set_ylim(0.0, 1.10)
        ax.set_title(title)

        for edge in block_edges[:-1]:
            ax.axvline(edge, color="0.75", linewidth=0.4, linestyle=":")
        for c, lbl in zip(block_centers, method_labels):
            ax.text(c, 1.05, lbl, ha="center", va="bottom",
                    fontsize=8, fontweight="semibold")

    axes[0].set_ylabel("Coverage rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-root", default=str(THIS_DIR / "res2_ml"))
    parser.add_argument("--out", default=str(THIS_DIR / "summary_simu2_ml"))
    parser.add_argument(
        "--use-sample-truth",
        action="store_true",
        default=True,
        help="Use the per-replication complete-data sample mean as truth "
        "(default; only true_mean_population is used otherwise, but "
        "Study II pickles do not store it).",
    )
    parser.add_argument(
        "--var-cont", type=int, default=4,
        help="1-based index of the continuous variable used in the "
             "head-to-head boxplot/coverage figure (default: 4, the "
             "continuous item where between-method bias differs the most).",
    )
    parser.add_argument(
        "--var-bin", type=int, default=15,
        help="1-based index of the binary variable used in the "
             "head-to-head boxplot/coverage figure (default: 15).",
    )
    args = parser.parse_args()
    if not (1 <= args.var_cont <= STUDY2_DIMS.n_cont):
        parser.error(f"--var-cont must be in [1, {STUDY2_DIMS.n_cont}]")
    if not (STUDY2_DIMS.n_cont + 1 <= args.var_bin <= STUDY2_DIMS.n_items):
        parser.error(f"--var-bin must be in [{STUDY2_DIMS.n_cont+1}, {STUDY2_DIMS.n_items}]")

    res_root = Path(args.res_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = stack_method_results(res_root, use_population_truth=False)

    grouped = build_grouped_summary(bundle, n_cont=STUDY2_DIMS.n_cont,
                                    use_population_truth=False)
    per_var = build_per_variable_summary(bundle, n_cont=STUDY2_DIMS.n_cont,
                                         use_population_truth=False)
    grouped.to_csv(out_dir / "grouped_summary.csv", index=False)
    per_var.to_csv(out_dir / "per_variable_summary.csv", index=False)

    tex_grouped = render_grouped_tex(grouped, n_cont=STUDY2_DIMS.n_cont,
                                     n_bin=STUDY2_DIMS.n_bin)
    (out_dir / "tab_grouped.tex").write_text(tex_grouped)

    tex_pervar = render_per_variable_tex(per_var, n_cont=STUDY2_DIMS.n_cont,
                                         n_items=STUDY2_DIMS.n_items)
    (out_dir / "tab_per_variable.tex").write_text(tex_pervar)

    plot_bias_boxplot(bundle, n_cont=STUDY2_DIMS.n_cont,
                      n_items=STUDY2_DIMS.n_items,
                      out_path=out_dir / "fig_bias_boxplot.pdf")
    plot_coverage_bar(per_var, n_cont=STUDY2_DIMS.n_cont,
                      n_items=STUDY2_DIMS.n_items,
                      out_path=out_dir / "fig_coverage_bar.pdf")
    plot_point_estimate_boxplot(
        bundle, var_cont=args.var_cont, var_bin=args.var_bin,
        out_path=out_dir / "fig_point_box_pair.pdf",
    )
    plot_coverage_two_vars(
        per_var, var_cont=args.var_cont, var_bin=args.var_bin,
        out_path=out_dir / "fig_coverage_pair.pdf",
    )

    # Concise console summary
    display_cols = ["method_label", "type", "n_reps_ok", "bias", "rmse",
                    "ese", "ase", "coverage", "runtime_mean"]
    pretty = grouped[display_cols].copy()
    pretty.columns = ["Method", "Group", "R", "Bias", "RMSE", "ESE",
                      "ASE", "Cov95", "Runtime(s)"]
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(pretty.to_string(index=False))
    print(f"\nWrote {out_dir}/")
    for f in sorted(out_dir.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
