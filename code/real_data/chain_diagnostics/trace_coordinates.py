# Coordinates of Figure S24 (Supplement D.8): weighted agreement with equality (G26) in the two chains of
# Iceland and Italy, in percentage points from the two-chain mean; the first 50 completions and 50 successive
# means of 40 completions. The figure divides each panel by its axis scale (1, 0.2, 0.4, 0.2). Runs on a laptop.
#     python trace_coordinates.py
# Input : output/ess/chain_diagnostics/{IS,IT}_chain{1,2}.csv (chain_check.py).
# Output: output/ess/chain_diagnostics/trace_coordinates.csv.
from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parents[3] / "output/ess/chain_diagnostics"
rows = []
for c in ["IS", "IT"]:
    x = np.array([100 * pd.read_csv(D / f"{c}_chain{k}.csv").G26.to_numpy() for k in (1, 2)])
    x = x - x.mean()
    for k in (0, 1):
        for t in range(50):
            rows.append((c, k + 1, t + 1, x[k, t], x[k, 40 * t:40 * (t + 1)].mean()))
pd.DataFrame(rows, columns=["country", "chain", "index", "draw", "mean_of_40"]).to_csv(D / "trace_coordinates.csv", index=False, float_format="%.4f")
print("wrote", D / "trace_coordinates.csv")
