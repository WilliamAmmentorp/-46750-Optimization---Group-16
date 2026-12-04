"""Figures and tables of Q3. Run from the project root:  python q3_figures.py

Two kinds of inputs:
  results/Q3       CSVs of the earlier single runs (N=5 variants, baseline D, N study)  -> make_base_figures()
  results/Q3_sens  Q3_sensitivity_results.csv from `python main.py --model Q3_sens`     -> make_sweep_figures()

main.py imports plot_sdp_sweep from this file (the sweep is plotted right after it is solved).
"""
import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

R = Path("results/Q3")
R_SENS = Path("results/Q3_sens")

COLORS = {"D": "tab:gray", "RN": "tab:blue", "CC": "tab:green", "CVaR": "tab:orange", "TAIL": "tab:red"}
PANELS = [  # (column suffix, y label)
    ("cost_mean", "Mean cost [DKK]"),
    ("viol_freq", "Cap-violation frequency"),
    ("budget_deficit_cvar90", "Budget-deficit CVaR$_{90}$ [DKK]"),
]


# ======================================================================================================
# 1) SWEEP FIGURES (parameter on the x-axis): used by main.py right after Q3_sens, or from the saved CSV
# ======================================================================================================
def plot_sdp_sweep(table, experiments: dict, out: Path, name: str, tie: str = "optimistic") -> None:
    """One figure per experiment, three panels sharing the x-axis, one line per model.
    Solid = out-of-sample, dashed = in-sample. Red x on the axis = no solution within the time limit.
    The flat lines of D and RN are the references; the swept model moves away from them."""
    for exp, (label, base, _) in experiments.items():
        t = table[table.experiment == exp] if len(table) else table
        if t.empty:
            continue
        fig, axes = plt.subplots(len(PANELS), 1, figsize=(6.5, 8), sharex=True)
        for ax, (suffix, ylabel) in zip(axes, PANELS):
            for model, g in t.groupby("model"):
                g = g.sort_values("parameter_value"); ok = g[g.status != "NO SOLUTION"]
                c = COLORS.get(model)
                ax.plot(ok.parameter_value, ok[f"oos_{tie}_{suffix}"], "o-", color=c, label=f"{model} (out of sample)")
                if f"is_{suffix}" in ok:
                    ax.plot(ok.parameter_value, ok[f"is_{suffix}"], "s--", color=c, alpha=.5, label=f"{model} (in sample)")
                for v in g[g.status == "NO SOLUTION"].parameter_value:
                    ax.plot(v, 0, "x", color="red", ms=9, transform=ax.get_xaxis_transform(), clip_on=False)
            ax.axvline(base, color="k", lw=.6, ls=":")
            ax.set_ylabel(ylabel); ax.grid(alpha=.3)
        axes[0].legend(fontsize=7, ncol=2); axes[-1].set_xlabel(label)
        axes[0].set_title(f"Q3 sensitivity: {label}\n(dotted = base value, red x = no solution)", fontsize=10)
        fig.tight_layout(); fig.savefig(Path(out) / f"{name}_{exp}.png", dpi=150); plt.close(fig)


def plot_sweep_frontier(S, out: Path, tie: str = "optimistic") -> None:
    """Trade-off frontier from the eps / lambda / gamma sweeps: cost against cap-violation frequency,
    one curve per model with the parameter values annotated. The slope is the price of protection."""
    S = S[S["status"] != "NO SOLUTION"]
    sweeps = S[S.experiment.isin(["eps", "lam", "gamma"])]
    if sweeps.empty:
        return
    vf, cm = f"oos_{tie}_viol_freq", f"oos_{tie}_cost_mean"
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in ("D", "RN"):                                    # references: same row repeated at every value
        r = sweeps[sweeps.model == m].iloc[:1]
        if len(r):
            ax.scatter(r[vf], r[cm], color=COLORS[m], zorder=3)
            ax.annotate(m, (r[vf].iloc[0], r[cm].iloc[0]), color=COLORS[m], xytext=(4, 4), textcoords="offset points")
    for m in ("CC", "CVaR", "TAIL"):
        g = sweeps[sweeps.model == m].sort_values("parameter_value")
        if g.empty:
            continue
        ax.plot(g[vf], g[cm], "o-", color=COLORS[m], label=m)
        for _, r in g.iterrows():
            ax.annotate(f"{r.parameter_value:g}", (r[vf], r[cm]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="Out-of-sample frequency of cap exceedance", ylabel="Out-of-sample mean cost [DKK]")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(Path(out) / "fig_tradeoff_sweep.png", dpi=150); plt.close(fig)


def make_sweep_figures() -> None:
    """Re-draw the sweep figures and print the sweep table from results/Q3_sens/Q3_sensitivity_results.csv."""
    f = R_SENS / "Q3_sensitivity_results.csv"
    if not f.exists():
        print(f"[skip] {f} not found: run `python main.py --model Q3_sens` first")
        return
    S = pd.read_csv(f)
    experiments = {e: (e, g.parameter_value.median(), None) for e, g in S.groupby("experiment")}   # base value only for the dotted line
    plot_sdp_sweep(S, experiments, R_SENS, "Q3_sensitivity")
    plot_sweep_frontier(S, R_SENS)
    cols = ["experiment", "parameter_value", "model", "status", "solve_s", "target_objective", "is_cost_mean",
            "oos_optimistic_cost_mean", "oos_optimistic_cost_cvar90", "oos_optimistic_viol_freq",
            "oos_optimistic_budget_deficit_cvar90", "vss_optimistic_DKK"]
    print(S[[c for c in cols if c in S]].round(2).to_string(index=False))


# ======================================================================================================
# 2) BASE FIGURES from the earlier single runs (N=5 variants, baseline D, N study)
# ======================================================================================================
def make_base_figures() -> None:
    files = sorted(glob.glob(str(R / "param_study_N5*.csv")))
    if files:
        P = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("model", keep="last")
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
        fig.tight_layout(); fig.savefig(R / "fig_tradeoff.png", dpi=150); plt.close(fig)

    # Fig 2: distribution of out-of-sample costs
    files = sorted(glob.glob(str(R / "param_oos_costs_N5*.csv")))
    if files:
        C = pd.concat([pd.read_csv(f) for f in files], axis=1)
        C = C.loc[:, ~C.columns.duplicated(keep="last")]
        f = R / "baseline_oos_optimistic.csv"
        if f.exists():
            C["D"] = pd.read_csv(f)["cost"]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot([C[c].dropna() for c in C.columns], labels=C.columns)
        ax.set(ylabel="Out-of-sample cost [DKK]"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout(); fig.savefig(R / "fig_cost_distribution.png", dpi=150); plt.close(fig)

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
        fig.tight_layout(); fig.savefig(R / "fig_studyN.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    make_base_figures()
    make_sweep_figures()
    print("done")



# """Figures and tables of Q3 from the CSV files in results/Q3. Run: python q3_figures.py"""
# import glob
# from pathlib import Path
# import pandas as pd
# import matplotlib.pyplot as plt

# R = Path("results/Q3")
# P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "param_study_N5*.csv")))]).drop_duplicates("model", keep="last")
# P = P[P["status"] != "NO SOLUTION"]
# cols = ["model", "status", "solve_s", "target_objective", "is_cost_mean", "oos_cost_mean", "optimism_gap",
#         "oos_cost_cvar90", "model_viol_freq", "oos_viol_freq", "oos_exceed_mean_kWh",
#         "oos_budget_mean", "oos_budget_deficit_cvar90", "oos_IR_viol_freq"]
# T = P[[c for c in cols if c in P.columns]].round(2)
# T.to_csv(R / "table_param_N5.csv", index=False)
# print(T.to_string(index=False))

# # Fig 1: trade-off cost vs cap violation frequency (out-of-sample)
# fig, ax = plt.subplots(figsize=(6, 4.5))
# ax.scatter(P["oos_viol_freq"], P["oos_cost_mean"])
# for _, r in P.iterrows():
#     ax.annotate(r["model"], (r["oos_viol_freq"], r["oos_cost_mean"]), fontsize=7)
# b = R / "baseline_summary.csv"
# if b.exists():
#     D = pd.read_csv(b).iloc[0]
#     ax.scatter([D["viol_freq"]], [D["cost_mean"]], color="red")
#     ax.annotate("D", (D["viol_freq"], D["cost_mean"]), color="red")
# ax.set(xlabel="Out-of-sample frequency of cap exceedance", ylabel="Out-of-sample mean cost [DKK]")
# fig.tight_layout(); fig.savefig(R / "fig_tradeoff.png", dpi=150)

# # Fig 2: distribution of out-of-sample costs
# C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(R / "param_oos_costs_N5*.csv")))], axis=1)
# C = C.loc[:, ~C.columns.duplicated(keep="last")]
# f = R / "baseline_oos_optimistic.csv"
# if f.exists():
#     C["D"] = pd.read_csv(f)["cost"]
# fig, ax = plt.subplots(figsize=(8, 4.5))
# ax.boxplot([C[c].dropna() for c in C.columns], labels=C.columns)
# ax.set(ylabel="Out-of-sample cost [DKK]"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
# fig.tight_layout(); fig.savefig(R / "fig_cost_distribution.png", dpi=150)

# # Fig 3: accuracy vs N
# g = R / "studyN_pool1.csv"
# if g.exists():
#     S = pd.read_csv(g); S = S[S["status"] != "NO SOLUTION"] if "status" in S else S
#     S.round(2).to_csv(R / "table_studyN.csv", index=False)
#     print(S[["N", "solve_s", "n_vars", "n_bin", "n_constr", "is_cost_mean", "oos_cost_mean", "oos_viol_freq"]].round(2).to_string(index=False))
#     fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
#     a1.plot(S["N"], S["is_cost_mean"], "o-", label="in-sample"); a1.plot(S["N"], S["oos_cost_mean"], "s-", label="out-of-sample")
#     a1.set(xlabel="N", ylabel="Mean cost [DKK]"); a1.legend()
#     a2.plot(S["N"], S["solve_s"], "o-"); a2.set(xlabel="N", ylabel="Solution time [s]")
#     fig.tight_layout(); fig.savefig(R / "fig_studyN.png", dpi=150)
# print("done")



