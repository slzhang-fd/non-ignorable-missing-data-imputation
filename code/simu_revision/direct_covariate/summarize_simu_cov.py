"""Summary tables and figures of the direct-covariate study (Figures S17 and S18).

Reads the pickles produced by

    simu_cov_full.py, simu_cov_restricted.py

and writes CSV summaries, LaTeX tables, and PDF figures to
``summary_cov/``.  The formatting and plotting style follow
``study2_ml/summarize_simu2_ml.py``.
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

from common.eval_utils import choose_truth, load_pickle_results, result_beta  # noqa: E402
from common.sim_params import DIRECT_COV_DIMS  # noqa: E402


METHODS = [
    ("restricted", "Restricted latent-only"),
    ("full", "Full unrestricted"),
]
GROUP_ORDER = ["continuous", "binary", "all"]
GROUP_LABEL = {"continuous": "Continuous", "binary": "Binary", "all": "Overall"}
PALETTE = ["#0072B2", "#D55E00"]
MARKERS = ["o", "s"]


def fmt(x: float, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{digits}f}"


def _strength_label(delta: float) -> str:
    return f"delta_{delta:.3f}".replace(".", "p").replace("-", "m")


def _strength_from_label(label: str) -> float:
    value = label.removeprefix("delta_").replace("m", "-").replace("p", ".")
    return float(value)


def discover_strengths(res_root: Path) -> list[float]:
    strengths = []
    for path in sorted(res_root.glob("delta_*")):
        if path.is_dir():
            try:
                strengths.append(_strength_from_label(path.name))
            except ValueError:
                continue
    return strengths


def stack_method_results(
    res_root: Path,
    strengths: Sequence[float],
    use_population_truth: bool,
) -> Dict[tuple[float, str], Dict]:
    """Load all available reps by strength and method."""
    bundle: Dict[tuple[float, str], Dict] = {}
    for delta in strengths:
        label = _strength_label(delta)
        for key, method_label in METHODS:
            paths = sorted((res_root / label / key).glob("res_*.pkl"))
            if not paths:
                print(f"No pickles under {res_root / label / key}")
                continue
            results = load_pickle_results(paths)
            beta_hats: List[np.ndarray] = []
            beta_vars: List[np.ndarray] = []
            truths: List[np.ndarray] = []
            runtimes: List[float] = []
            failed = 0
            for r in results:
                if r.get("failed", False):
                    failed += 1
                    continue
                bh, bv = result_beta(r)
                beta_hats.append(bh)
                beta_vars.append(bv)
                truths.append(choose_truth(r, use_population_truth=use_population_truth))
                runtimes.append(float(r.get("runtime", np.nan)))
            if not beta_hats:
                raise RuntimeError(f"All results failed for delta={delta}, method={key}")
            beta_hats_arr = np.asarray(beta_hats)
            truths_arr = np.asarray(truths)
            truth_fixed = truths_arr.mean(axis=0)
            bundle[(delta, key)] = {
                "results": results,
                "method_key": key,
                "method_label": method_label,
                "direct_strength": delta,
                "strength_label": label,
                "n_reps_failed": failed,
                "beta_hats": beta_hats_arr,
                "beta_vars": np.asarray(beta_vars),
                "truths": truths_arr,
                "truth_fixed": truth_fixed,
                "errors": beta_hats_arr - truth_fixed[None, :],
                "runtimes": np.asarray(runtimes),
            }
    if not bundle:
        raise FileNotFoundError(f"No result pickles found under {res_root}")
    return bundle


def _per_variable_metrics(bundle: Dict[tuple[float, str], Dict], n_cont: int) -> Dict[tuple[float, str], Dict]:
    out: Dict[tuple[float, str], Dict] = {}
    for key, item in bundle.items():
        bh = item["beta_hats"]
        bv = item["beta_vars"]
        truth_j = item["truth_fixed"]
        errors = bh - truth_j[None, :]
        se = np.sqrt(np.maximum(bv, 0.0))
        ase_j = np.median(se, axis=0)
        ese_j = bh.std(axis=0, ddof=1) if bh.shape[0] > 1 else np.full(bh.shape[1], np.nan)
        bias_j = errors.mean(axis=0)
        rmse_j = np.sqrt((errors**2).mean(axis=0))
        margin = 1.96 * se
        cov_j = ((bh - margin <= truth_j[None, :]) & (truth_j[None, :] <= bh + margin)).mean(axis=0)
        out[key] = {
            "bias": bias_j,
            "abs_bias": np.abs(bias_j),
            "rmse": rmse_j,
            "ese": ese_j,
            "ase": ase_j,
            "coverage": cov_j,
            "se_full": se,
            "beta_hats": bh,
            "truths": item["truths"],
            "truth_fixed": truth_j,
        }
    return out


def build_grouped_summary(bundle: Dict[tuple[float, str], Dict], n_cont: int) -> pd.DataFrame:
    pvm = _per_variable_metrics(bundle, n_cont=n_cont)
    rows = []
    for delta in sorted({k[0] for k in bundle}):
        for method_key, method_label in METHODS:
            bkey = (delta, method_key)
            if bkey not in bundle:
                continue
            m = pvm[bkey]
            item = bundle[bkey]
            n_reps = item["beta_hats"].shape[0]
            for group_name, idx in (
                ("continuous", np.arange(0, n_cont)),
                ("binary", np.arange(n_cont, m["bias"].shape[0])),
                ("all", np.arange(0, m["bias"].shape[0])),
            ):
                row = {
                    "direct_strength": delta,
                    "strength_label": item["strength_label"],
                    "method_key": method_key,
                    "method_label": method_label,
                    "type": group_name,
                    "n_reps_ok": n_reps,
                    "n_reps_failed": item["n_reps_failed"],
                    "bias": float(m["bias"][idx].mean()),
                    "abs_bias": float(m["abs_bias"][idx].mean()),
                    "rmse": float(m["rmse"][idx].mean()),
                    "ese": float(m["ese"][idx].mean()),
                    "ase": float(m["ase"][idx].mean()),
                    "coverage": float(m["coverage"][idx].mean()),
                    "runtime_mean": float(np.nanmean(item["runtimes"])) if item["runtimes"].size else np.nan,
                }
                row["mcse_bias"] = row["ese"] / np.sqrt(n_reps)
                row["mcse_coverage"] = float(
                    np.sqrt(np.maximum(row["coverage"] * (1.0 - row["coverage"]), 0.0) / n_reps)
                )
                rows.append(row)
    return pd.DataFrame(rows)


def build_per_variable_summary(bundle: Dict[tuple[float, str], Dict], n_cont: int) -> pd.DataFrame:
    pvm = _per_variable_metrics(bundle, n_cont=n_cont)
    rows = []
    for delta in sorted({k[0] for k in bundle}):
        for method_key, method_label in METHODS:
            bkey = (delta, method_key)
            if bkey not in bundle:
                continue
            m = pvm[bkey]
            item = bundle[bkey]
            n_reps = item["beta_hats"].shape[0]
            n_items = m["bias"].shape[0]
            for j in range(n_items):
                row = {
                    "direct_strength": delta,
                    "strength_label": item["strength_label"],
                    "method_key": method_key,
                    "method_label": method_label,
                    "variable": j + 1,
                    "type": "continuous" if j < n_cont else "binary",
                    "n_reps_ok": n_reps,
                    "n_reps_failed": item["n_reps_failed"],
                    "truth": float(m["truth_fixed"][j]),
                    "bias": float(m["bias"][j]),
                    "abs_bias": float(m["abs_bias"][j]),
                    "rmse": float(m["rmse"][j]),
                    "ese": float(m["ese"][j]),
                    "ase": float(m["ase"][j]),
                    "coverage": float(m["coverage"][j]),
                }
                row["mcse_bias"] = row["ese"] / np.sqrt(n_reps)
                row["mcse_coverage"] = float(
                    np.sqrt(np.maximum(row["coverage"] * (1.0 - row["coverage"]), 0.0) / n_reps)
                )
                rows.append(row)
    return pd.DataFrame(rows)


def render_grouped_tex(grouped: pd.DataFrame, n_cont: int, n_bin: int) -> str:
    n_reps = int(grouped["n_reps_ok"].iloc[0])
    strengths = ", ".join(fmt(x, 1) for x in sorted(grouped["direct_strength"].unique()))
    metrics = ["bias", "rmse", "ese", "ase", "coverage"]
    metric_labels = {"bias": "Bias", "rmse": "RMSE", "ese": "ESE", "ase": "ASE", "coverage": "Cov95"}
    col_spec = "ll" + ("c" * len(metrics) * len(GROUP_ORDER)) + "c"

    lines: List[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    cap = (
        rf"Performance of the full unrestricted and restricted latent-only "
        rf"non-ignorable estimators in the direct-covariate-effect sensitivity "
        rf"simulation ($N={DIRECT_COV_DIMS.n_responses}$, ${n_cont}$ continuous "
        rf"and ${n_bin}$ binary items, $R={n_reps}$ replications, "
        rf"direct-effect strengths {strengths}). ESE is the across-replication "
        rf"standard deviation of $\hat{{\beta}}_j$; ASE is the across-replication "
        rf"median plug-in standard error; Cov95 is empirical Wald coverage."
    )
    lines.append(rf"\caption{{{cap}}}")
    lines.append(r"\label{tab:direct-covariate-grouped}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    head1 = ["Strength", "Method"]
    for g in GROUP_ORDER:
        head1.append(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{GROUP_LABEL[g]}}}")
    head1.append("Runtime")
    lines.append(" & ".join(head1) + r" \\")

    cmid = []
    start = 3
    for _ in GROUP_ORDER:
        end = start + len(metrics) - 1
        cmid.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    lines.append("".join(cmid))

    head2 = ["", ""]
    for _ in GROUP_ORDER:
        head2.extend(metric_labels[m] for m in metrics)
    head2.append("(s)")
    lines.append(" & ".join(head2) + r" \\")
    lines.append(r"\midrule")

    for delta in sorted(grouped["direct_strength"].unique()):
        for method_key, method_label in METHODS:
            sub = grouped[
                (grouped["direct_strength"] == delta) & (grouped["method_key"] == method_key)
            ].set_index("type")
            if sub.empty:
                continue
            cells = [fmt(delta, 1), method_label]
            for g in GROUP_ORDER:
                row = sub.loc[g]
                cells.append(fmt(row["bias"], 3))
                cells.append(fmt(row["rmse"], 3))
                cells.append(fmt(row["ese"], 3))
                cells.append(fmt(row["ase"], 3))
                cells.append(fmt(row["coverage"], 2))
            cells.append(fmt(float(sub.loc["all", "runtime_mean"]), 1))
            lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_per_variable_tex(per_var: pd.DataFrame, n_cont: int, n_items: int) -> str:
    n_reps = int(per_var["n_reps_ok"].iloc[0])
    strengths = sorted(per_var["direct_strength"].unique())
    strength_text = ", ".join(fmt(x, 1) for x in strengths)
    metrics = ["bias", "rmse", "coverage"]
    metric_labels = {"bias": "Bias", "rmse": "RMSE", "coverage": "Cov95"}
    col_spec = "cl" + ("c" * len(metrics) * len(METHODS))

    lines: List[str] = []
    lines.append(r"\begin{table}[!t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    cap = (
        rf"Per-variable bias, RMSE, and 95\% Wald coverage in the "
        rf"direct-covariate-effect sensitivity simulation ($R={n_reps}$, "
        rf"direct-effect strengths {strength_text}). Variables 1--{n_cont} "
        rf"are continuous; {n_cont+1}--{n_items} are binary."
    )
    lines.append(rf"\caption{{{cap}}}")
    lines.append(r"\label{tab:direct-covariate-pervar}")
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    head1 = ["", "Variable"]
    for _, label in METHODS:
        head1.append(rf"\multicolumn{{{len(metrics)}}}{{c}}{{{label}}}")
    lines.append(" & ".join(head1) + r" \\")

    cmid = []
    start = 3
    for _ in METHODS:
        end = start + len(metrics) - 1
        cmid.append(rf"\cmidrule(lr){{{start}-{end}}}")
        start = end + 1
    lines.append("".join(cmid))

    head2 = ["Type", ""]
    for _ in METHODS:
        head2.extend(metric_labels[m] for m in metrics)
    lines.append(" & ".join(head2) + r" \\")
    lines.append(r"\midrule")

    for delta in strengths:
        if len(strengths) > 1:
            lines.append(rf"\multicolumn{{{2 + len(metrics) * len(METHODS)}}}{{l}}{{Direct strength {fmt(delta, 1)}}}\\")
        sub_delta = per_var[per_var["direct_strength"] == delta]
        for j in range(1, n_items + 1):
            var_type = "continuous" if j <= n_cont else "binary"
            cells = ["Cont." if var_type == "continuous" else "Bin.", str(j)]
            for method_key, _ in METHODS:
                row = sub_delta[
                    (sub_delta["method_key"] == method_key) & (sub_delta["variable"] == j)
                ].iloc[0]
                cells.append(fmt(row["bias"], 3))
                cells.append(fmt(row["rmse"], 3))
                cells.append(fmt(row["coverage"], 2))
            lines.append(" & ".join(cells) + r" \\")
            if j == n_cont:
                lines.append(r"\midrule")
        if delta != strengths[-1]:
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


def plot_bias_boxplot(bundle: Dict[tuple[float, str], Dict], delta: float, n_cont: int, n_items: int, out_path: Path):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=False)
    panels = [
        ("Continuous items", list(range(0, n_cont))),
        ("Binary items", list(range(n_cont, n_items))),
    ]
    block_gap = 1.2

    for ax, (title, idx) in zip(axes, panels):
        n_vars = len(idx)
        all_positions: list[float] = []
        all_data: list[np.ndarray] = []
        all_colors: list[str] = []
        block_centers: list[float] = []
        block_edges: list[float] = []
        cur = 1.0
        for m, (method_key, method_label) in enumerate(METHODS):
            errors = bundle[(delta, method_key)]["errors"][:, idx]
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
        ax.set_xticks(all_positions)
        ax.set_xticklabels([str(idx[c] + 1) for _ in METHODS for c in range(n_vars)], fontsize=7)
        ax.set_xlabel("Variable index")
        ax.set_title(title)
        for edge in block_edges[:-1]:
            ax.axvline(edge, color="0.7", linewidth=0.4, linestyle=":")

        ymax = max(np.max(d) for d in all_data)
        ymin = min(np.min(d) for d in all_data)
        pad = max(0.08 * (ymax - ymin), 1e-6)
        ax.set_ylim(ymin - pad, ymax + 2.2 * pad)
        for c, (_, label) in zip(block_centers, METHODS):
            ax.text(c, ymax + 1.2 * pad, label, ha="center", va="bottom", fontsize=8, fontweight="semibold")

    axes[0].set_ylabel(r"$\hat{\beta}_j - \beta_{0,j}$")
    fig.suptitle(f"Direct strength {delta:.1f}", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_bar(per_var: pd.DataFrame, delta: float, n_cont: int, n_items: int, out_path: Path):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
    panels = [
        ("Continuous items", list(range(1, n_cont + 1))),
        ("Binary items", list(range(n_cont + 1, n_items + 1))),
    ]
    block_gap = 1.2

    sub_delta = per_var[per_var["direct_strength"] == delta]
    for ax, (title, vars_) in zip(axes, panels):
        all_positions: list[float] = []
        all_var_labels: list[str] = []
        block_centers: list[float] = []
        block_edges: list[float] = []
        cur = 1.0
        for m, (method_key, method_label) in enumerate(METHODS):
            sub = sub_delta[(sub_delta["method_key"] == method_key) & (sub_delta["variable"].isin(vars_))]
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
            ax.scatter(
                xs,
                ys,
                marker=MARKERS[m],
                s=34,
                facecolor=PALETTE[m],
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
                label=method_label if ax is axes[0] else None,
            )

        ax.axhline(0.95, color="firebrick", linewidth=0.9, linestyle="--", label="$95\\%$ nominal" if ax is axes[0] else None)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6, zorder=1)
        ax.set_xticks(all_positions)
        ax.set_xticklabels(all_var_labels, fontsize=7)
        ax.set_xlabel("Variable index")
        ax.set_ylim(0.0, 1.10)
        ax.set_title(title)
        for edge in block_edges[:-1]:
            ax.axvline(edge, color="0.75", linewidth=0.4, linestyle=":")
        for c, (_, label) in zip(block_centers, METHODS):
            ax.text(c, 1.05, label, ha="center", va="bottom", fontsize=8, fontweight="semibold")

    axes[0].set_ylabel("Coverage rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"Direct strength {delta:.1f}", y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_point_estimate_boxplot(
    bundle: Dict[tuple[float, str], Dict],
    delta: float,
    var_cont: int,
    var_bin: int,
    out_path: Path,
):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3))
    positions = np.arange(len(METHODS)) + 1
    panels = [(var_cont, "Continuous"), (var_bin, "Binary")]

    for ax, (var_idx, type_label) in zip(axes, panels):
        j = var_idx - 1
        data = [bundle[(delta, k)]["beta_hats"][:, j] for k, _ in METHODS]
        truth_mean = float(np.mean([bundle[(delta, k)]["truth_fixed"][j] for k, _ in METHODS]))
        bp = ax.boxplot(
            data,
            positions=positions,
            widths=0.55,
            whis=(5, 95),
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": "0.4", "markeredgecolor": "none", "alpha": 0.7},
            medianprops={"color": "firebrick", "linewidth": 1.4},
            boxprops={"linewidth": 0.7, "edgecolor": "black"},
            whiskerprops={"linewidth": 0.6, "color": "black"},
            capprops={"linewidth": 0.6, "color": "black"},
        )
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        ax.axhline(truth_mean, color="black", linestyle="--", linewidth=0.7, label=rf"$\overline{{\beta}}_{{0,{var_idx}}}={truth_mean:.3f}$")
        ax.set_xticks(positions)
        ax.set_xticklabels([label for _, label in METHODS], rotation=20, ha="right")
        ax.set_title(rf"{type_label} item: $\hat{{\beta}}_{{{var_idx}}}$")
        ax.set_ylabel(rf"$\hat{{\beta}}_{{{var_idx}}}$ across replications")
        ax.legend(frameon=False, loc="best", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_two_vars(per_var: pd.DataFrame, delta: float, var_cont: int, var_bin: int, out_path: Path):
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True)
    positions = np.arange(len(METHODS)) + 1
    sub_delta = per_var[per_var["direct_strength"] == delta]
    panels = [(var_cont, "Continuous"), (var_bin, "Binary")]

    for ax, (var_idx, type_label) in zip(axes, panels):
        cov = []
        mcse = []
        for method_key, _ in METHODS:
            row = sub_delta[(sub_delta["method_key"] == method_key) & (sub_delta["variable"] == var_idx)].iloc[0]
            cov.append(float(row["coverage"]))
            mcse.append(float(row["mcse_coverage"]))
        for m, (x, y, e) in enumerate(zip(positions, cov, mcse)):
            ax.errorbar(x, y, yerr=1.96 * e, fmt="none", ecolor="black", elinewidth=0.6, capsize=2.5, zorder=2)
            ax.scatter(x, y, marker=MARKERS[m], s=60, facecolor=PALETTE[m], edgecolor="black", linewidth=0.6, zorder=3)
            ax.text(x, min(y + 0.025, 1.01), f"{y:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(0.95, color="firebrick", linestyle="--", linewidth=0.9, label="$95\\%$ nominal", zorder=1)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.6, zorder=0)
        ax.set_xticks(positions)
        ax.set_xticklabels([label for _, label in METHODS], rotation=20, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.set_title(rf"{type_label} item: $\hat{{\beta}}_{{{var_idx}}}$ coverage")
        ax.legend(frameon=False, loc="lower right", fontsize=7)

    axes[0].set_ylabel("Coverage rate")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_group_metrics(grouped: pd.DataFrame, out_path: Path):
    plt = setup_mpl()
    metrics = [("bias", "Bias"), ("rmse", "RMSE"), ("coverage", "Cov95")]
    strengths = sorted(grouped["direct_strength"].unique())
    x = np.arange(len(strengths))
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2))

    for ax, (metric, label) in zip(axes, metrics):
        for m, (method_key, method_label) in enumerate(METHODS):
            y = []
            for delta in strengths:
                row = grouped[
                    (grouped["direct_strength"] == delta)
                    & (grouped["method_key"] == method_key)
                    & (grouped["type"] == "all")
                ].iloc[0]
                y.append(float(row[metric]))
            ax.plot(x, y, marker=MARKERS[m], color=PALETTE[m], label=method_label)
        if metric == "coverage":
            ax.axhline(0.95, color="firebrick", linestyle="--", linewidth=0.9)
            ax.set_ylim(0.0, 1.05)
        elif metric == "bias":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([fmt(s, 1) for s in strengths])
        ax.set_xlabel("Direct strength")
        ax.set_ylabel(label)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)

    axes[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_markdown_summary(grouped: pd.DataFrame, out_path: Path):
    rows = grouped[grouped["type"] == "all"].copy()
    rows = rows[["direct_strength", "method_label", "n_reps_ok", "n_reps_failed", "bias", "rmse", "ese", "ase", "coverage", "runtime_mean"]]
    lines = ["# Direct Covariate Simulation Summary", ""]
    lines.append("| Strength | Method | R ok | Failed | Bias | RMSE | ESE | ASE | Cov95 | Runtime (s) |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows.itertuples(index=False):
        lines.append(
            f"| {row.direct_strength:.1f} | {row.method_label} | {int(row.n_reps_ok)} | "
            f"{int(row.n_reps_failed)} | {row.bias:.4f} | {row.rmse:.4f} | "
            f"{row.ese:.4f} | {row.ase:.4f} | {row.coverage:.3f} | {row.runtime_mean:.1f} |"
        )
    lines.append("")
    lines.append(f"Metrics are averaged over all {DIRECT_COV_DIMS.n_items} response variables.")
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-root", default=str(THIS_DIR / "res_cov"))
    parser.add_argument("--out", default=str(THIS_DIR / "summary_cov"))
    parser.add_argument("--strengths", nargs="+", type=float, default=None)
    parser.add_argument("--use-population-truth", action="store_true")
    parser.add_argument("--var-cont", type=int, default=4)
    parser.add_argument("--var-bin", type=int, default=15)
    args = parser.parse_args()

    if not (1 <= args.var_cont <= DIRECT_COV_DIMS.n_cont):
        parser.error(f"--var-cont must be in [1, {DIRECT_COV_DIMS.n_cont}]")
    if not (DIRECT_COV_DIMS.n_cont + 1 <= args.var_bin <= DIRECT_COV_DIMS.n_items):
        parser.error(f"--var-bin must be in [{DIRECT_COV_DIMS.n_cont + 1}, {DIRECT_COV_DIMS.n_items}]")

    res_root = Path(args.res_root)
    strengths = args.strengths if args.strengths is not None else discover_strengths(res_root)
    if not strengths:
        raise FileNotFoundError(f"No delta_* result directories found under {res_root}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = stack_method_results(res_root, strengths, use_population_truth=args.use_population_truth)
    grouped = build_grouped_summary(bundle, n_cont=DIRECT_COV_DIMS.n_cont)
    per_var = build_per_variable_summary(bundle, n_cont=DIRECT_COV_DIMS.n_cont)

    grouped.to_csv(out_dir / "grouped_summary.csv", index=False)
    per_var.to_csv(out_dir / "per_variable_summary.csv", index=False)
    (out_dir / "tab_grouped.tex").write_text(
        render_grouped_tex(grouped, n_cont=DIRECT_COV_DIMS.n_cont, n_bin=DIRECT_COV_DIMS.n_bin)
    )
    (out_dir / "tab_per_variable.tex").write_text(
        render_per_variable_tex(per_var, n_cont=DIRECT_COV_DIMS.n_cont, n_items=DIRECT_COV_DIMS.n_items)
    )
    write_markdown_summary(grouped, out_dir / "summary_report.md")

    for delta in sorted({k[0] for k in bundle}):
        label = _strength_label(delta)
        plot_bias_boxplot(
            bundle,
            delta=delta,
            n_cont=DIRECT_COV_DIMS.n_cont,
            n_items=DIRECT_COV_DIMS.n_items,
            out_path=out_dir / f"fig_bias_boxplot_{label}.pdf",
        )
        plot_coverage_bar(
            per_var,
            delta=delta,
            n_cont=DIRECT_COV_DIMS.n_cont,
            n_items=DIRECT_COV_DIMS.n_items,
            out_path=out_dir / f"fig_coverage_bar_{label}.pdf",
        )
        plot_point_estimate_boxplot(
            bundle,
            delta=delta,
            var_cont=args.var_cont,
            var_bin=args.var_bin,
            out_path=out_dir / f"fig_point_box_pair_{label}.pdf",
        )
        plot_coverage_two_vars(
            per_var,
            delta=delta,
            var_cont=args.var_cont,
            var_bin=args.var_bin,
            out_path=out_dir / f"fig_coverage_pair_{label}.pdf",
        )
    plot_group_metrics(grouped, out_dir / "fig_group_metrics_by_strength.pdf")

    display_cols = ["direct_strength", "method_label", "type", "n_reps_ok", "n_reps_failed", "bias", "rmse", "ese", "ase", "coverage", "runtime_mean"]
    pretty = grouped[display_cols].copy()
    pretty.columns = ["Strength", "Method", "Group", "R", "Failed", "Bias", "RMSE", "ESE", "ASE", "Cov95", "Runtime(s)"]
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(pretty.to_string(index=False))
    print(f"\nWrote {out_dir}/")
    for f in sorted(out_dir.iterdir()):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
