"""Per-replicate summaries of the simulation studies.

Each *_summary.py script reads the raw results of one study (one pickle file per replicate) and stores, for every
replicate, the point estimates and standard errors of the analysis-model parameters, together with their true
values, in output/simulation_summaries/<study>.json. The figures of the paper are drawn from these small files by
code/figures/simulation_figures.py, so the raw results are not needed to redraw them.
"""
import json
import os
from pathlib import Path

SUMMARY_DIR = Path(os.environ.get("SUMMARY_DIR", Path(__file__).resolve().parent.parent / "output" / "simulation_summaries"))
ANALYSES = {1: "marginal_means", 2: "conditional_means"}


def save_replicate_summary(study, analysis_index, estimates, standard_errors, true_values, true_values_exact=None):
    """Add one analysis (1 = marginal means, 2 = conditional means) to the summary file of a study.

    estimates, standard_errors: tensors of shape (replicates, parameters); true_values: tensor of length parameters.
    true_values_exact: exact population values, where they are available in closed form (Study IV).
    """
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    path = SUMMARY_DIR / (study + ".json")
    summary = json.loads(path.read_text()) if path.exists() else {"study": study}
    entry = {
        "replicates": int(estimates.shape[0]),
        "est": estimates.tolist(),
        "se": standard_errors.tolist(),
        "truth": true_values.tolist(),
    }
    if true_values_exact is not None:
        entry["truth_exact"] = true_values_exact.tolist()
    summary[ANALYSES[analysis_index]] = entry
    path.write_text(json.dumps(summary))
    print("saved %s of %s (%d replicates) to %s" % (ANALYSES[analysis_index], study, entry["replicates"], path))
