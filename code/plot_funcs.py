# Plotting functions of the application: country-level estimates with confidence
# intervals, multiple imputation next to complete-case analysis (Figures 4, 5, S19, S20, S22).
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

cntry_names = [
    "AT",
    "BE",
    "BG",
    "CH",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GB",
    "HR",
    "HU",
    "IE",
    "IS",
    "IT",
    "LT",
    "LV",
    "ME",
    "NL",
    "NO",
    "PL",
    "PT",
    "RS",
    "SE",
    "SI",
    "SK",
]


def plot_cntry_props(prop_data, var_name, save=False):
    # Example data
    data = {
        "Country": [
            "AT",
            "BE",
            "BG",
            "CH",
            "CY",
            "CZ",
            "DE",
            "DK",
            "EE",
            "ES",
            "FI",
            "FR",
            "GB",
            "HR",
            "HU",
            "IE",
            "IS",
            "IT",
            "LT",
            "LV",
            "ME",
            "NL",
            "NO",
            "PL",
            "PT",
            "RS",
            "SE",
            "SI",
            "SK",
        ],
        "Agreement": (prop_data[:, [0, 1]].sum(1) * 100).tolist(),
        "Neither": (prop_data[:, 2] * 100).tolist(),
        "Disagreement": (prop_data[:, [3, 4]].sum(1) * 100).tolist(),
    }

    # Convert the data to a DataFrame
    df = pd.DataFrame(data)

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))  # Adjust the figure size as needed

    # Stacked bar plot
    ax.bar(df["Country"], df["Agreement"], label="Agreement")
    ax.bar(df["Country"], df["Neither"],
           bottom=df["Agreement"], label="Neither")
    ax.bar(
        df["Country"],
        df["Disagreement"],
        bottom=df["Agreement"] + df["Neither"],
        label="Disagreement",
    )

    # Adding labels and title
    ax.set_ylabel("Percent")
    ax.set_title(var_name)

    # Display the legend
    ax.legend()

    if save:
        plt.savefig("figures/" + var_name + ".png", format="png", dpi=300)
    # Show the plot
    plt.show()


def plot_part2(prop_data, var_name, save=False):
    # Example data
    data = {
        "Country": [
            "AT",
            "BE",
            "BG",
            "CH",
            "CY",
            "CZ",
            "DE",
            "DK",
            "EE",
            "ES",
            "FI",
            "FR",
            "GB",
            "HR",
            "HU",
            "IE",
            "IS",
            "IT",
            "LT",
            "LV",
            "ME",
            "NL",
            "NO",
            "PL",
            "PT",
            "RS",
            "SE",
            "SI",
            "SK",
        ],
        "Underpaid": (prop_data[:, 0] * 100).tolist(),
        "Fair paid": (prop_data[:, 1] * 100).tolist(),
        "Overpaid": (prop_data[:, 2] * 100).tolist(),
    }

    # Convert the data to a DataFrame
    df = pd.DataFrame(data)

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))  # Adjust the figure size as needed

    # Stacked bar plot
    ax.bar(df["Country"], df["Underpaid"], label="Underpaid")
    ax.bar(df["Country"], df["Fair paid"],
           bottom=df["Underpaid"], label="Fair paid")
    ax.bar(
        df["Country"],
        df["Overpaid"],
        bottom=df["Underpaid"] + df["Fair paid"],
        label="Overpaid",
    )

    # Adding labels and title
    ax.set_ylabel("Percent")
    ax.set_title(var_name)

    # Display the legend
    ax.legend()

    if save:
        plt.savefig("figures/" + var_name + ".png", format="png", dpi=300)
    # Show the plot
    plt.show()


def plot_part3(prop_data, var_name, save=False):
    # Example data
    data = {
        "Country": [
            "AT",
            "BE",
            "BG",
            "CH",
            "CY",
            "CZ",
            "DE",
            "DK",
            "EE",
            "ES",
            "FI",
            "FR",
            "GB",
            "HR",
            "HU",
            "IE",
            "IS",
            "IT",
            "LT",
            "LV",
            "ME",
            "NL",
            "NO",
            "PL",
            "PT",
            "RS",
            "SE",
            "SI",
            "SK",
        ],
        "Low1": (prop_data[:, 0] * 100).tolist(),
        "Low2": (prop_data[:, 1] * 100).tolist(),
        "Middle3": (prop_data[:, 2] * 100).tolist(),
        "High4": (prop_data[:, 3] * 100).tolist(),
        "High5": (prop_data[:, 4] * 100).tolist(),
    }

    # Convert the data to a DataFrame
    df = pd.DataFrame(data)

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))  # Adjust the figure size as needed

    # Stacked bar plot
    ax.bar(df["Country"], df["Low1"], label="Low1")
    ax.bar(df["Country"], df["Low2"], bottom=df["Low1"], label="Low2")
    ax.bar(
        df["Country"], df["Middle3"], bottom=df["Low1"] + df["Low2"], label="Middle3"
    )
    ax.bar(
        df["Country"],
        df["High4"],
        bottom=df["Low1"] + df["Low2"] + df["Middle3"],
        label="High4",
    )
    ax.bar(
        df["Country"],
        df["High5"],
        bottom=df["Low1"] + df["Low2"] + df["Middle3"] + df["High4"],
        label="High5",
    )

    # Adding labels and title
    ax.set_ylabel("Percent")
    ax.set_title(var_name)

    # Display the legend
    ax.legend()

    if save:
        plt.savefig("figures/" + var_name + ".png", format="png", dpi=300)
    # Show the plot
    plt.show()


def plot_part5(ori_data, imputed_data):
    list1_np = [tensor.numpy().flatten() for tensor in ori_data]
    list2_np = [tensor.numpy().flatten() for tensor in imputed_data]

    num_pairs = 27
    # Set up the figure
    plt.figure(figsize=(20, 8))  # Adjust the size as needed

    # Plotting each pair of boxplots
    for i in range(num_pairs):
        # Position for each boxplot in the pair
        position1 = 2 * i + 1  # for list1
        position2 = 2 * i + 2  # for list2

        plt.boxplot(list1_np[i], positions=[position1], widths=0.6)
        plt.boxplot(list2_np[i], positions=[position2], widths=0.6)

    # Setting the x-tick labels to denote pairs
    plt.xticks(
        [pos for pair in range(1, num_pairs * 2, 2)
         for pos in [pair, pair + 1]],
        [f"{i+1}" for i in range(num_pairs)] * 2,
    )

    plt.title("Boxplot of Tensor Pairs")
    plt.xlabel("Tensor Pairs")
    plt.ylabel("Values")
    plt.grid(True)

    # Show plot
    plt.show()


def plot_part1(beta_hat, beta_vars1, var_name, ylim_val=None):
    cntry_names = [
        "AT",
        "BE",
        "BG",
        "CH",
        "CY",
        "CZ",
        "DE",
        "DK",
        "EE",
        "ES",
        "FI",
        "FR",
        "GB",
        "HR",
        "HU",
        "IE",
        "IS",
        "IT",
        "LT",
        "LV",
        "ME",
        "NL",
        "NO",
        "PL",
        "PT",
        "RS",
        "SE",
        "SI",
        "SK",
    ]
    # Generating sample data: 10 point estimates and their confidence intervals
    point_estimates = beta_hat.numpy()
    confidence_intervals = beta_vars1.sqrt().numpy()
    desc_indices = point_estimates.argsort()[::-1]

    # Adjusting confidence intervals to be around the point estimates
    confidence_intervals = np.array(
        [
            point_estimates - 1.95 * confidence_intervals,
            point_estimates + 1.95 * confidence_intervals,
        ]
    ).T

    # Plotting
    plt.figure(figsize=(len(beta_hat), 6))
    if ylim_val is not None:
        plt.ylim(ylim_val)
    # Plot each point and its confidence interval
    for i in desc_indices:
        plt.errorbar(
            cntry_names[i],
            point_estimates[i],
            yerr=[
                [point_estimates[i] - confidence_intervals[i, 0]],
                [confidence_intervals[i, 1] - point_estimates[i]],
            ],
            fmt="o",
            color="black",
            ecolor="gray",
            elinewidth=3,
            capsize=0,
        )

    plt.title("Point Estimates with Confidence Intervals for " + var_name)
    plt.xlabel("Point Index")
    plt.ylabel("Estimate Value")
    plt.grid(True)
    plt.savefig(
        "figures1/" + var_name + "_point_ci.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


def plot_estimates_with_confidence_intervals6(
    beta_hat_1,
    beta_vars_1,
    beta_hat_2,
    beta_vars_2,
    var_name,
):
    cntry_names = [
        "AT",
        "BE",
        "BG",
        "CH",
        "CY",
        "CZ",
        "DE",
        "DK",
        "EE",
        "ES",
        "FI",
        "FR",
        "GB",
        "HR",
        "HU",
        "IE",
        "IS",
        "IT",
        "LT",
        "LV",
        "ME",
        "NL",
        "NO",
        "PL",
        "PT",
        "RS",
        "SE",
        "SI",
        "SK",
    ]
    # Calculate standard deviations
    beta_sd_1 = torch.sqrt(beta_vars_1)
    beta_sd_2 = torch.sqrt(beta_vars_2)

    # Calculate confidence intervals (+- 1.95 sd)
    ci_1 = 1.95 * beta_sd_1
    ci_2 = 1.95 * beta_sd_2

    # Sort the first set of estimates in descending order
    sorted_indices_1 = torch.argsort(beta_hat_1, descending=True)
    beta_hat_1_sorted = beta_hat_1[sorted_indices_1]
    ci_1_sorted = ci_1[sorted_indices_1]
    cntry_names_sorted_1 = [cntry_names[i] for i in sorted_indices_1]

    # Sort the second set of estimates in descending order
    sorted_indices_2 = torch.argsort(beta_hat_2, descending=True)
    beta_hat_2_sorted = beta_hat_2[sorted_indices_2]
    ci_2_sorted = ci_2[sorted_indices_2]
    cntry_names_sorted_2 = [cntry_names[i] for i in sorted_indices_2]

    # Create x values for the plot
    x = np.arange(1, 30)

    # Plotting
    plt.figure(figsize=(16, 6))

    # Plot for the first set of estimates
    plt.errorbar(
        x - 0.15,
        beta_hat_1_sorted,
        yerr=ci_1_sorted,
        fmt="o",
        label="Proposed Method",
        capsize=5,
        markersize=5,
    )

    # Plot for the second set of estimates
    plt.errorbar(
        x + 0.15,
        beta_hat_2_sorted,
        yerr=ci_2_sorted,
        fmt="s",
        label="Complete-case Analysis",
        capsize=5,
        markersize=5,
    )

    # Combine and display country names at the x-axis
    combined_country_names = [
        f"{cntry_names_sorted_1[i]}\n{cntry_names_sorted_2[i]}"
        for i in range(len(cntry_names))
    ]

    # Add country names as x-tick labels with improved readability
    plt.xticks(
        ticks=x, labels=combined_country_names, rotation=45, ha="center", fontsize=10
    )

    plt.xlabel("Country")
    plt.ylabel("Estimate with Confidence Interval")
    plt.title("Estimates with Confidence Intervals for " + var_name)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        "figures2/" + var_name + "_point_ci.png",
        format="png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.show()


def plot_estimates_with_confidence_intervals7(
    beta_hat_1,
    beta_vars_1,
    beta_hat_2,
    beta_vars_2,
    var_name,
    output_dir="figures_aic",
    orientation="horizontal",
    missing_rates=None,
    ylabel="Estimate",
    label_1="MNAR-MI",
    label_2="Complete case",
):
    """Forest-style plot of two estimates with 95% CIs across 29 ESS countries.

    Matches the manuscript style used in self_interest_gap_forest_cc_vs_mnar.png:
    flat horizontal layout, dual markers (black circle / grey square), dodged
    by ±0.18, with the proposed (MNAR-MI) estimate sorted ascending.
    """
    import os

    country_codes = [
        "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE", "ES",
        "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT", "LT", "LV",
        "ME", "NL", "NO", "PL", "PT", "RS", "SE", "SI", "SK",
    ]

    def _to_np(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    e1, e2 = _to_np(beta_hat_1), _to_np(beta_hat_2)
    v1, v2 = _to_np(beta_vars_1), _to_np(beta_vars_2)
    ci1 = 1.96 * np.sqrt(np.maximum(v1, 0))
    ci2 = 1.96 * np.sqrt(np.maximum(v2, 0))

    order = np.argsort(-e1)  # descending by the proposed estimate
    e1, e2 = e1[order], e2[order]
    ci1, ci2 = ci1[order], ci2[order]
    names = [country_codes[i] for i in order]
    if missing_rates is not None:
        mr = _to_np(missing_rates)[order]
        tick_labels = [
            f"{c}  ({m*100:.1f}%)" if np.isfinite(m) else c
            for c, m in zip(names, mr)
        ]
    else:
        tick_labels = names

    idx = np.arange(len(names))
    offset = 0.18
    cc_color = "#888888"
    lo = float(min(np.nanmin(e1 - ci1), np.nanmin(e2 - ci2)))
    hi = float(max(np.nanmax(e1 + ci1), np.nanmax(e2 + ci2)))
    draw_zero = lo < 0.0 < hi

    if orientation == "horizontal":
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        if draw_zero:
            ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        else:
            ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.4, zorder=0)
            ax.set_axisbelow(True)
        ax.errorbar(
            idx + offset, e2, yerr=ci2,
            fmt="s", color=cc_color, ecolor=cc_color,
            markersize=2.6, elinewidth=0.6, capsize=1.6, label=label_2,
        )
        ax.errorbar(
            idx - offset, e1, yerr=ci1,
            fmt="o", color="black", ecolor="black",
            markersize=2.6, elinewidth=0.6, capsize=1.6, label=label_1,
        )
        ax.set_xticks(idx)
        ax.set_xticklabels(tick_labels, rotation=60, ha="right", fontsize=6.5)
        ax.set_ylabel(ylabel, fontsize=8.5, labelpad=4)
    elif orientation == "vertical":
        fig, ax = plt.subplots(figsize=(4.5, 7.5))
        if draw_zero:
            ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        else:
            ax.xaxis.grid(True, color="#DDDDDD", linewidth=0.4, zorder=0)
            ax.set_axisbelow(True)
        ax.errorbar(
            e2, idx - offset, xerr=ci2,
            fmt="s", color=cc_color, ecolor=cc_color,
            markersize=3.0, elinewidth=0.7, capsize=2, label=label_2,
        )
        ax.errorbar(
            e1, idx + offset, xerr=ci1,
            fmt="o", color="black", ecolor="black",
            markersize=3.0, elinewidth=0.7, capsize=2, label=label_1,
        )
        ax.set_yticks(idx)
        ax.set_yticklabels(tick_labels, fontsize=8)
        ax.set_xlabel(ylabel, fontsize=9, labelpad=4)
    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'.")

    ax.tick_params(axis="both", labelsize=7.5, length=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    legend_loc = "upper right" if orientation == "horizontal" else "best"
    ax.legend(fontsize=7.5, loc=legend_loc, frameon=False,
              handletextpad=0.4, borderaxespad=0.4)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{var_name}.png")
    fig.savefig(output_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
