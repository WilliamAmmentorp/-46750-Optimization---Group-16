"""Entry point of the Assignment 2 starter package: load a community and summarize it.

    python main.py                                   # base case (16 members), day d1
    python main.py --community my_mix                # your own data/params_community_my_mix.json
    python main.py --day d4                          # another day of the week (and that day's cap)
    python main.py --members                         # also print every member's Assignment 1 summary
    python main.py --demo                            # also run the scenario-generation demonstration (Question 3)

No model is provided: build your Assignment 1 model class on the ``InputData`` of each member, then the community
models of the assignment (R, I, C, DP, ...) on top of it, one function per experiment, writing to ``results/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.settlement import settle_Q1
from src import plotting as plot

from src.model import Results, Model, VARIANTS, load_scenarios, reference_costs_all, summarize

from src.data_loader import load_community, list_communities
from src.sensitivity import (sensitivity_rows_Q1, contract_experiments_Q1, sensitivity_rows_Q2, contract_experiments_Q2, feeder_experiments_Q2,
                             sensitivity_rows_Q3, contract_experiments_Q3, reference_models_Q3)
from src.q3_figures import plot_sdp_sweep
RESULTS_DIR = Path(__file__).resolve().parent / "results"

def _plot_and_save_schedule(results, com, out: Path, model_type: str) -> None:
    # inputs of one member with PV (prices, tariffs, PV, reference load)
    plot.plot_inputs(com.member("C1_PV"), out / "inputs.pdf")

    # community level: what the DSO sees, and who shifts
    plot.plot_import_vs_cap(results, out / "aggregate_import_vs_cap.pdf")
    if model_type.startswith("DP"):
        plot.plot_schedule(results, com.members[0], out / "aggregate_schedule.pdf",
                   price_col="posted_price", price_label="DP: posted price x")
        prices = results.meta["prices"]
        is_discriminatory = model_type in ("DP_dis", "DP_disbb", "DP_disbb_softIR")

        # Aggregate schedule
        plot.plot_schedule(
            results, com.members[0],
            out / "aggregate_schedule.png",
            price_col="posted_price",
            price_label="Mean posted price" if is_discriminatory
                        else "Common posted price"
        )

        # Plot all 16 members for discriminatory pricing
        representatives = ("C1", "C1_PVB", "C4", "C4_PVB")
        member_ids = com.member_ids if is_discriminatory else representatives

        for cid in member_ids:
            d = com.member(cid)
            if is_discriminatory:
                r = plot.member_results(results, d, price=results.meta["prices"][cid].to_numpy())
            elif model_type in ("DP_dis", "DP_disbb", "DP_disbb_softIR"):
                r = plot.member_results(results, d, price=results.meta["prices"][cid].to_numpy())
            elif model_type == "DP_bb_softIR":
                r = plot.member_results(results, d, price=results.hourly["posted_price"].to_numpy())
            else:
                r = plot.member_results(results, d, price=results.meta["prices"][cid].to_numpy())
            plot.plot_schedule(r, d, out / f"schedule_{cid}.pdf", price_col="posted_price", price_label="DP: posted price x")
            plot.plot_duals(r, d, out / f"duals_{cid}.pdf")
        
            if cid in representatives:
                plot.plot_duals(
                    r, d, out / f"duals_{cid}.png"
                )

        if is_discriminatory:
            # Plot all 16 price profiles
            plot.plot_all_member_prices(
                prices,
                out / "all_member_price_profiles.png"
            )

            # Heatmap of differences between member prices
            plot.plot_price_discrimination(
                prices,
                out / "price_discrimination.png"
            )

            # CSV with individual prices, mean and spread
            detailed_prices = prices.copy()
            detailed_prices.insert(
                0, "hourly_mean_price",
                prices.mean(axis=1)
            )
            detailed_prices["hourly_price_spread"] = (
                prices.max(axis=1) - prices.min(axis=1)
            )

            detailed_prices.to_csv(
                out / f"{results.question}_price_discrimination.csv",
                index_label="hour"
            )
    else:
        plot.plot_schedule(results, com.members[0], out / "aggregate_schedule.pdf")

        # representative members: schedule and duals, as in Assignment 1
        for cid in ("C1", "C1_PVB", "C4", "C4_PVB"):
            d = com.member(cid)
            if model_type == "DP_bb_softIR":
                r = plot.member_results(results, d, price=results.hourly["posted_price"].to_numpy())
            else:
                r = plot.member_results(results, d)
            plot.plot_schedule(r, d, out / f"schedule_{cid}.pdf")
            plot.plot_duals(r, d, out / f"duals_{cid}.pdf")

    plt.close("all")

# QUESTION 1:

def run_Q1_sensitivity(com, out: Path,) -> None:
    """Sweep discount and penalty; solve R once, I and C at every value."""
    experiments = contract_experiments_Q1(com)
    table = sensitivity_rows_Q1(com, experiments)
    table.to_csv(out / "Q1_sensitivity_results.csv", index=False)
    plot.plot_contract_sweep(table, experiments, out, "Q1_sensitivity", first_model="R")
    print(table.round(2).to_string(index=False))

def run_Q1_settlement(com, out: Path) -> None:
    """Q1, part 2: settle model C with the dual prices; IR member by member vs R and I; manager's budget."""
    res = {k: Model(com, k).build().solve() for k in ("R", "I", "C")}
    members, hourly, summary, by_type = settle_Q1(res["C"], res["R"], res["I"], com)
    members.to_csv(out / "Q1_settlement_members.csv"); hourly.to_csv(out / "Q1_settlement_hourly.csv", index=False)
    by_type.to_csv(out / "Q1_settlement_by_type.csv", index=False)
    with open(out / "Q1_settlement_summary.txt", "w", encoding="utf-8") as f:
        f.writelines(f"{k:<32}: {v}\n" for k, v in summary.items())
    plot.plot_settlement(members, hourly, summary, out / "Q1_settlement.png"); plt.close("all")
    print(members.round(2).to_string(), "\n"); print(by_type.round(2).to_string(index=False), "\n")
    print("\n".join(f"{k:<32}: {v}" for k, v in summary.items()))

def run_Q1_validation(com, out: Path) -> None:
    R  = Model(com, "R").build().solve()
    CR = Model.from_variant(com, "C_R").build().solve()
    print(f"R {R.objective:.6f} | C_R {CR.objective:.6f} | diff {abs(R.objective - CR.objective):.2e}")
    for k in ("peak_import_kW", "exceedance_kWh", "hours_above_cap", "energy_shifted_kWh"):
        print(f"{k:<20} R {R.meta['metrics'][k]:.4f}  C_R {CR.meta['metrics'][k]:.4f}")

# QUESTION 2:

def run_Q2_sensitivity(com, out: Path,) -> None:
    """Sweep different DP models; solve DP, DP_dis, DP_bb, and DP_disbb."""
    # Experiment: price_bound for Model. Penality for the new arrangement.
    experiments = contract_experiments_Q2(com)
    table = sensitivity_rows_Q2(com, experiments)
    table.to_csv(out / "Q2_sensitivity_results.csv", index=False)
    plot.plot_dp_sweep(table, experiments, out, "Q2_sensitivity")
    print(table.round(2).to_string(index=False))

def run_Q2_feeder_sensitivity(com, out: Path) -> None:
    """Sweep feeder capacity for uniform dynamic pricing models."""
    experiments = feeder_experiments_Q2(com)
    table = sensitivity_rows_Q2(com, experiments, models=("DP", "DP_bb", "DP_bb_softIR"), out=out)
    table.to_csv(out / "Q2_feeder_sensitivity_results.csv", index=False)
    plot.plot_dp_sweep(table, experiments, out, "Q2_feeder_sensitivity")
    plot.plot_IR_satisfaction(table, out)
    scales = table.loc[(table["model"] == "DP_bb") & (table["status"].isin(("OPTIMAL", "TIME_LIMIT"))), "parameter_value"].tolist()
    if scales:
        plot.plot_feeder_capacity_profiles(out, model="DP_bb", scales=scales)
    print(table.round(4).to_string(index=False))

def run_Q2_member_comparison(out: Path) -> None:
    """Plot individual gains and community costs across Q1 and Q2 models."""
    model_files = {
        "R": RESULTS_DIR / "Q1_R" / "Q1_R_members.csv",
        "I": RESULTS_DIR / "Q1_I" / "Q1_I_members.csv",
        "C": RESULTS_DIR / "Q1_C" / "Q1_C_members.csv",
        "DP": RESULTS_DIR / "Q2_DP" / "Q2_DP_members.csv",
        "DP_dis": RESULTS_DIR / "Q2_DP_dis" / "Q2_DP_dis_members.csv",
        "DP_bb": RESULTS_DIR / "Q2_DP_bb" / "Q2_DP_bb_members.csv",
        "DP_disbb": RESULTS_DIR / "Q2_DP_disbb" / "Q2_DP_disbb_members.csv",
    }
    summary_files = {
        "R": RESULTS_DIR / "Q1_R" / "Q1_R_summary.txt",
        "I": RESULTS_DIR / "Q1_I" / "Q1_I_summary.txt",
        "C": RESULTS_DIR / "Q1_C" / "Q1_C_summary.txt",
        "DP": RESULTS_DIR / "Q2_DP" / "Q2_DP_summary.txt",
        "DP_dis": RESULTS_DIR / "Q2_DP_dis" / "Q2_DP_dis_summary.txt",
        "DP_bb": RESULTS_DIR / "Q2_DP_bb" / "Q2_DP_bb_summary.txt",
        "DP_disbb": RESULTS_DIR / "Q2_DP_disbb" / "Q2_DP_disbb_summary.txt",
    }
    settlement_files = (
        RESULTS_DIR / "Q1_C" / "Q1_C_hourly.csv",
        RESULTS_DIR / "Q1_C" / "Q1_C_schedules.csv",
    )
    required_files = [*model_files.values(), *summary_files.values(), *settlement_files]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run Q1_R, Q1_I, Q1_C, and all four Q2 DP variants before plotting comparisons. "
            f"Missing files: {', '.join(missing)}"
        )

    members = {
        name: pd.read_csv(path, index_col=0)
        for name, path in model_files.items()
    }

    def read_total_cost(path: Path) -> float:
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() == "total_cost_DKK":
                return float(value.strip().split()[0])
        raise ValueError(f"No total_cost_DKK entry found in {path}.")

    fig = plot.plot_member_gain_comparison(
        members["R"],
        members["DP"],
        members["DP_bb"],
        "Cap-only DP",
        "DP with budget balance",
        "Individual gains under uniform pricing",
        out / "Q2_DP_vs_DP_bb_member_gains.png",
    )
    plt.close(fig)
    fig = plot.plot_member_gain_comparison(
        members["R"],
        members["DP_dis"],
        members["DP_disbb"],
        "Cap-only discriminatory DP",
        "Discriminatory DP with budget balance",
        "Individual gains under discriminatory pricing",
        out / "Q2_DP_dis_vs_DP_disbb_member_gains.png",
    )
    plt.close(fig)
    costs = {
        name: read_total_cost(path)
        for name, path in summary_files.items()
    }
    c_hourly = pd.read_csv(settlement_files[0])
    c_schedules = pd.read_csv(settlement_files[1])
    c_prices = -c_hourly.set_index("hour")["internal_price_dual"]
    c_schedules["settlement_payment"] = (
        c_schedules["hour"].map(c_prices)
        * (c_schedules["import"] - c_schedules["export"])
    )
    c_payments = c_schedules.groupby("member")["settlement_payment"].sum()
    c_consumer_costs = (
        members["C"]["pv"]
        + members["C"]["disutility"]
        + c_payments.reindex(members["C"].index)
    )
    consumer_costs = {
        "R": float(members["R"]["total"].sum()),
        "I": float(members["I"]["total"].sum()),
        "C": float(c_consumer_costs.sum()),
        **{
            name: float(members[name]["settled_total"].sum())
            for name in ("DP", "DP_dis", "DP_bb", "DP_disbb")
        },
    }
    fig = plot.plot_community_cost_comparison(
        costs,
        consumer_costs,
        out / "Q2_community_cost_comparison.png",
    )
    plt.close(fig)
    
# QUESTION 3:

def _evaluate_SDP(model, com, out: Path, tag: str, results: Results) -> None:
    """Prices of a solved SDP model: in-sample and on the 100 unseen scenarios (two tie-break rules)."""
    name = model.variant
    row = dict(model=name, N=len(model.scenarios), **results.meta["metrics"])
    di, ei = model.evaluate(model.scenarios)
    row.update({f"is_{k}": v for k, v in summarize(di, ei).items()})
    oos = load_scenarios("oos")
    ref_oos = reference_costs_all(com, oos)
    for tie in ("optimistic", "plain"):
        do, eo = model.evaluate(oos, ref=ref_oos, tie=tie)
        do.to_csv(out / f"{name}_{tag}_oos_{tie}.csv", index=False)
        row.update({f"oos_{tie}_{k}": v for k, v in summarize(do, eo).items()})
    row["optimism_gap"] = row["oos_optimistic_cost_mean"] - row["is_cost_mean"]
    pd.DataFrame([row]).to_csv(out / f"{name}_{tag}_evaluation.csv", index=False)
    print(pd.Series(row).to_string())
    
def run_Q3_sensitivity(com, out: Path, args) -> None:
    """Q3 sweeps: eps (CC), lambda (CVaR), gamma (TAIL) = required study; penalty, cap = optional contract studies.
        python main.py --model Q3_sens                       # all (hours!)
        python main.py --model Q3_sens --sens eps gamma      # a subset"""
    experiments = contract_experiments_Q3(com)
    table = sensitivity_rows_Q3(com, experiments, refs=reference_models_Q3(com), N=args.N, pool=args.pool,
                                time_limit=args.tl, mip_gap=args.gap, only=args.sens,
                                checkpoint=out / "Q3_sensitivity_partial.csv", verbose=args.verbose)
    table.to_csv(out / "Q3_sensitivity_results.csv", index=False)
    plot_sdp_sweep(table, experiments, out, "Q3_sensitivity"); plt.close("all")
    cols = ["experiment", "parameter_value", "model", "status", "solve_s", "target_objective", "is_cost_mean",
            "oos_optimistic_cost_mean", "oos_optimistic_cost_cvar90", "oos_optimistic_viol_freq",
            "oos_optimistic_budget_deficit_cvar90", "vss_optimistic_DKK"]
    print(table[[c for c in cols if c in table]].round(2).to_string(index=False))


# BUILDING MODEL

def _build_and_run_model(com, out: Path, variant: str, args) -> Results:

    # Extra options coming from the old relaxed-IR branch
    extra_opts = {}

    if variant in ("DP_bb_softIR", "DP_disbb_softIR"):
        extra_opts["ir_mode"] = "soft"

    model = Model.from_variant(
        com,
        variant,
        verbose=args.verbose,
        N=args.N,
        pool=args.pool,
        time_limit=args.tl,
        mip_gap=args.gap,
        lam=args.lam,
        phi=args.phi,
        eps=args.eps,
        gamma=args.gamma,
        phi_b=args.phi_b,
        **extra_opts,
    )

    print(f"Running {variant}: contract={model.contract}")

    model.build()

    if model.contract == "DP" and model.bb == "eq":
        print(model.m.getConstrByName("budget_balance"))

    try:
        results = model.solve()
    except NotImplementedError as e:
        print(f"[skipped] {e}")
        return None

    tag = f"N{len(model.scenarios)}" if model.contract == "SDP" else ""

    results.save(out, tag=tag)

    # Plot the results
    if model.contract in ("R", "I", "C", "DP"):
        _plot_and_save_schedule(results, com, out, variant)

    elif model.contract == "SDP":
        plot.plot_import_vs_cap(
            results,
            out / f"aggregate_import_vs_cap_{tag}.png"
        )
        plt.close("all")

        if not args.no_eval:
            _evaluate_SDP(model, com, out, tag, results)

        if variant == "SDP_D" and args.validate:
            q2 = Model(com, "DP", bb="eq").build().solve().objective
            print(
                f"SDP_D: {results.objective:.4f} DKK | "
                f"DP_bb: {q2:.4f} DKK | "
                f"diff {abs(results.objective - q2):.4g}"
            )

    return results

def main() -> None:
    MODEL = {"Q1_R": "R", 
             "Q1_I": "I", 
             "Q1_C": "C",
             "Q1_settle": run_Q1_settlement,
             "Q1_sens": run_Q1_sensitivity,
             "Q1_validate": run_Q1_validation,
            #  Question 2: DP models
             "Q2_DP": "DP",
             "Q2_DP_dis": "DP_dis",
             "Q2_DP_bb": "DP_bb",
             "Q2_DP_disbb": "DP_disbb",
             "Q2_sens": run_Q2_sensitivity,
             "Q2_member_comparison": "Q2_member_comparison",
             "Q2_DP_bb_softIR": "DP_bb_softIR",
             "Q2_DP_disbb_softIR": "DP_disbb_softIR",
             "Q2_feeder_sens": "run_Q2_feeder_sensitivity",
            #  Question 3: SDP models
             "Q3_D": "SDP_D", 
             "Q3_RN": "SDP_RN", 
             "Q3_CVaR": "SDP_CVaR", 
             "Q3_CC": "SDP_CC",
             "Q3_CAPALL": "SDP_CAPALL", 
             "Q3_TAIL": "SDP_TAIL", 
             "Q3_IR": "SDP_IR", 
             "Q3_IRall": "SDP_IRall",
             "Q3_sens": run_Q3_sensitivity,

             }

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--community", default="base", help=f"base (shipped) or your own params_community_<name>.json; available: {list_communities()}")
    ap.add_argument("--day", default="d1", help="d1 (base case) ... d7")
    ap.add_argument("--members", action="store_true", help="print the Assignment 1 summary of every member")
    ap.add_argument("--demo", action="store_true", help="run the scenario-generation demonstration")
    ap.add_argument("--model", choices=MODEL, help="run a specific model from a specific question (R, I, C, DP, ...)")
    # Q3
    ap.add_argument("--N", type=int, default=5, help="Q3: number of in-sample scenarios")
    ap.add_argument("--pool", type=int, default=1, choices=[1, 2], help="Q3: in-sample draw")
    ap.add_argument("--tl", type=float, default=900, help="Q3: time limit per MIP [s]")
    ap.add_argument("--gap", type=float, default=0.03, help="Q3: MIP gap")
    ap.add_argument("--lam", type=float, default=0.5, help="Q3_CVaR: weight of CVaR")
    ap.add_argument("--phi", type=float, default=0.8, help="Q3_CVaR: CVaR level")
    ap.add_argument("--eps", type=float, default=0.2, help="Q3_CC: allowed probability of cap exceedance")
    ap.add_argument("--gamma", type=float, default=5.0, help="Q3_TAIL: bound on CVaR of the budget deficit [DKK]")
    ap.add_argument("--phi_b", type=float, default=0.8, help="Q3_TAIL: CVaR level of the deficit")
    ap.add_argument("--no_eval", action="store_true", help="Q3: skip in-/out-of-sample evaluation")
    ap.add_argument("--sens", nargs="*", default=None, choices=["eps", "lam", "gamma", "penalty", "cap"], help="Q3_sens: which sweeps to run (default: all)")
    ap.add_argument("--validate", action="store_true", help="Q3_D: also solve DP_bb and compare")
    ap.add_argument("--verbose", action="store_true", help="show Gurobi log")
    args = ap.parse_args()

    com = load_community(args.community, day=args.day)

    # If a specific model is requested, run it and save results to the appropriate directory
    if args.model is not None:
        out = RESULTS_DIR / args.model
        out.mkdir(parents=True, exist_ok=True)
        if args.model == "Q1_sens":
            run_Q1_sensitivity(com, out)
        elif args.model == "Q1_settle":
            run_Q1_settlement(com, out)
        elif args.model == "Q1_validate":
            run_Q1_validation(com, out)
        elif args.model == "Q2_sens":
            run_Q2_sensitivity(com, out)
        elif args.model == "Q2_member_comparison":
            run_Q2_member_comparison(out)
        elif args.model == "Q2_feeder_sens":
            run_Q2_feeder_sensitivity(com, out)
        elif args.model == "Q3_sens":
            run_Q3_sensitivity(com, out, args)
        else:
            _build_and_run_model(com, out, MODEL[args.model], args)
        return
    
    print(com.summary(), "\n")
    if args.members:
        for m in com.members:
            print(m.summary(), "\n")
    print("Cap profile (kW):", " ".join(f"{x:.1f}" for x in com.contract.capacity_limit_kW))
    ic = com.contract.individual_capacity_limit_kW
    print("Individual caps in model I (kW), hour 0 / hour 11:",
          "  ".join(f"{cid} ({com.member(cid).archetype}) {ic[cid][0]:.2f}/{ic[cid][11]:.2f}" for cid in ("C1", "C1_PVB", "C4", "C4_PVB") if cid in com.member_ids))
    (RESULTS_DIR / args.community).mkdir(parents=True, exist_ok=True)
    if args.demo:
        import runpy
        runpy.run_module("src.scenario_generation", run_name="__main__")


if __name__ == "__main__":
    main()