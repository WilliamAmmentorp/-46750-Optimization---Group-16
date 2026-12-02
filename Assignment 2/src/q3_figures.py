"""Figures and tables of Q3 from the CSV files in results/Q3. Run: python q3_figures.py"""
import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

R = Path("results/Q3")
P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "param_study_N5*.csv")))]).drop_duplicates("model", keep="last")
P = P[P["status"] != "NO SOLUTION"]
cols = ["model", "status", "solve_s", "target_objective", "is_cost_mean", "oos_cost_mean", "optimism_gap",
        "oos_cost_cvar90", "model_viol_freq", "oos_viol_freq", "oos_exceed_mean_kWh",
        "oos_budget_mean", "oos_budget_deficit_cvar90", "oos_IR_viol_freq"]
T = P[[c for c in cols if c in P.columns]].round(2)
T.to_csv(R / "table_param_N5.csv", index=False)
print(T.to_string(index=False))

# Fig 1: trade-off cost vs cap violation frequency (out-of-sample)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(P["oos_viol_freq"], P["oos_cost_mean"])
for _, r in P.iterrows():
    ax.annotate(r["model"], (r["oos_viol_freq"], r["oos_cost_mean"]), fontsize=7)
b = R / "baseline_summary.csv"
if b.exists():
    D = pd.read_csv(b).iloc[0]
    ax.scatter([D["viol_freq"]], [D["cost_mean"]], color="red")
    ax.annotate("D", (D["viol_freq"], D["cost_mean"]), color="red")
ax.set(xlabel="Out-of-sample frequency of cap exceedance", ylabel="Out-of-sample mean cost [DKK]")
fig.tight_layout(); fig.savefig(R / "fig_tradeoff.png", dpi=150)

# Fig 2: distribution of out-of-sample costs
C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "param_oos_costs_N5*.csv")))], axis=1)
C = C.loc[:, ~C.columns.duplicated(keep="last")]
f = R / "baseline_oos_optimistic.csv"
if f.exists():
    C["D"] = pd.read_csv(f)["cost"]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.boxplot([C[c].dropna() for c in C.columns], labels=C.columns)
ax.set(ylabel="Out-of-sample cost [DKK]"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout(); fig.savefig(R / "fig_cost_distribution.png", dpi=150)

# Fig 3: accuracy vs N
g = R / "studyN_pool1.csv"
if g.exists():
    S = pd.read_csv(g); S = S[S["status"] != "NO SOLUTION"] if "status" in S else S
    S.round(2).to_csv(R / "table_studyN.csv", index=False)
    print(S[["N", "solve_s", "n_vars", "n_bin", "n_constr", "is_cost_mean", "oos_cost_mean", "oos_viol_freq"]].round(2).to_string(index=False))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(S["N"], S["is_cost_mean"], "o-", label="in-sample"); a1.plot(S["N"], S["oos_cost_mean"], "s-", label="out-of-sample")
    a1.set(xlabel="N", ylabel="Mean cost [DKK]"); a1.legend()
    a2.plot(S["N"], S["solve_s"], "o-"); a2.set(xlabel="N", ylabel="Solution time [s]")
    fig.tight_layout(); fig.savefig(R / "fig_studyN.png", dpi=150)
print("done")