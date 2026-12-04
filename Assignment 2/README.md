# Assignment 2 – Group 16

This repository contains the code and results of **Group 16** for Assignment 2 (energy community contracts:
R, I, C, DP and the stochastic SDP models).

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Project structure

```
main.py                     entry point (run everything from here)
requirements.txt
data/                       community data (params_community_<name>.json, scenarios, ...)
results/                    created automatically, one sub-folder per task
src/
  data_loader.py            loads a community and a day
  model.py                  all models (R, I, C, DP variants, SDP variants)
  settlement.py             Q1 settlement of model C with the dual prices
  variations.py             contract-term variations (discount, penalty, cap)
  sensitivity.py            sensitivity sweeps for Q1, Q2 and Q3
  plotting.py               plots
  q3_figures.py             figures and tables of Q3
  scenario_generation.py    scenario-generation demonstration
```

Run all commands from the project root (the folder containing `main.py`).
Each task writes into its own folder `results/<task_name>/`.

## 3. How to run

General form:

```bash
python main.py --model <TASK>
```

Optional flags that work with every task:

| Flag | Meaning | Default |
|---|---|---|
| `--community NAME` | `base` or your own `data/params_community_NAME.json` | `base` |
| `--day dX` | day of the week, `d1` ... `d7` | `d1` |
| `--verbose` | show the Gurobi log | off |

Without `--model`, `python main.py` just loads the community and prints a summary
(`--members` prints every member's summary, `--demo` runs the scenario-generation demonstration).

### Question 1 – Community contracts (R, I, C)

| Task | Command | What it produces (in `results/<task>/`) |
|---|---|---|
| R: members alone, full tariffs, no cap | `python main.py --model Q1_R` | Result files (`*_hourly.csv`, `*_summary.txt`, per-member tables) and plots: `inputs.pdf`, `aggregate_import_vs_cap.pdf`, `aggregate_schedule.pdf`, `schedule_<member>.pdf` and `duals_<member>.pdf` for C1, C1_PVB, C4, C4_PVB |
| I: individual contracts with individual caps | `python main.py --model Q1_I` | Same set of files as above |
| C: community contract with central dispatch | `python main.py --model Q1_C` | Same set of files as above (including the dual prices of the community balance) |
| Settlement of C with dual prices, IR vs R and I, manager's budget | `python main.py --model Q1_settle` | `Q1_settlement_members.csv`, `Q1_settlement_hourly.csv`, `Q1_settlement_by_type.csv`, `Q1_settlement_summary.txt`, `Q1_settlement.png`; tables also printed in the terminal |
| Sensitivity to discount, penalty and cap scale (R solved once, I and C at every value) | `python main.py --model Q1_sens` | `Q1_sensitivity_results.csv` and sweep plots `Q1_sensitivity_*.pdf` |
| Validation: C with no discount/penalty must reproduce R | `python main.py --model Q1_validate` | Terminal output only (objectives of R and C_R, their difference, and the cap metrics) |

### Question 2 – Dual-price (DP) contracts

| Task | Command | What it produces |
|---|---|---|
| DP: posted price, no budget balance | `python main.py --model Q2_DP` | Result files, `inputs.pdf`, `aggregate_import_vs_cap.pdf`, `aggregate_schedule.png` (with posted price), `schedule_<member>.png`, `duals_<member>.png` |
| DP_dis: one posted price per member | `python main.py --model Q2_DP_dis` | Same as above, including all member schedules, individual price profiles and price discrimination heatmap |
| DP_bb: single posted price with budget balance | `python main.py --model Q2_DP_bb` | Same as DP (the budget-balance constraint is printed) |
| DP_disbb: price per member and budget balance | `python main.py --model Q2_DP_disbb` | Same as DP_dis (the budget-balance constraint is printed) |
| DP_bb_softIR: single posted price with budget balance and relaxed IR | `python main.py --model Q2_DP_bb_softIR` | Result files and plots, including individual benefits, IR slacks and total IR shortfall |
| DP_disbb_softIR: price per member with budget balance and relaxed IR | `python main.py --model Q2_DP_disbb_softIR` | Same as above, including individual price profiles and price discrimination |
| Sensitivity of the four original DP variants (penalty, price bound X, cap scale) | `python main.py --model Q2_sens` | `Q2_sensitivity_results.csv` and sweep plots in PNG and PDF formats |
| Feeder capacity sensitivity (DP, DP_bb, DP_bb_softIR) | `python main.py --model Q2_feeder_sens` | `Q2_feeder_sensitivity_results.csv`, sensitivity plots, IR satisfaction plots and feeder capacity profiles |

**Q2 solver settings**

- Time limit: 600 s for the original DP models and 120 s for relaxed IR and sensitivity experiments.
- MIP gap tolerance: 0.001 (0.1%).
- IR penalty coefficient: rho = 100 (`self.ir_penalty` in `src/model.py`).
- IR benchmark: cheapest outside option (R or I).

**Extra Q2 figures** (from the saved CSVs, no optimisation):

```bash
python -c "from src.plotting import plot_feeder_capacity_profiles_by_model; plot_feeder_capacity_profiles_by_model('results/Q2_feeder_sens')"
```

Produces `Q2_feeder_capacity_profiles_by_model.png` in `results/Q2_feeder_sens/`.

**Q2 IR penalty sensitivity (Appendix A.c)**

The penalty coefficient sweep uses Big-M complementarity, a time limit of 120 seconds and rho = {1, 10, 25, 50, 100}.

Run in PowerShell:

```powershell
foreach ($rho in 1,10,25,50,100) {
    Write-Host "`n--- rho = $rho ---"
    python -c "from src.data_loader import load_community; from src.model import Model; m = Model(load_community('base'), 'DP', bb='eq', ir_mode='soft', compl='bigM'); m.ir_penalty = $rho; r = m.build().solve(); print(r.meta['metrics'])"
}
```

The output includes community cost, IR shortfall, the number of members violating IR and the MIP gap.

### Question 3 – Stochastic dual-price (SDP) models

Common Q3 flags:

| Flag | Meaning | Default |
|---|---|---|
| `--N` | number of in-sample scenarios | 5 |
| `--pool` | in-sample scenario draw (1 or 2) | 1 |
| `--tl` | time limit per MIP [s] | 900 |
| `--gap` | MIP gap | 0.03 |
| `--lam`, `--phi` | CVaR weight and level (SDP_CVaR) | 0.5, 0.8 |
| `--eps` | allowed probability of cap exceedance (SDP_CC) | 0.2 |
| `--gamma`, `--phi_b` | bound and CVaR level of the budget deficit (SDP_TAIL) | 5.0, 0.8 |
| `--no_eval` | skip in-sample / out-of-sample evaluation | off |
| `--validate` | only with `Q3_D`: also solve DP_bb and compare | off |

| Task | Command | Model |
|---|---|---|
| Deterministic baseline | `python main.py --model Q3_D` | SDP_D (N=1, must match DP_bb) |
| Risk-neutral | `python main.py --model Q3_RN` | SDP_RN |
| CVaR objective | `python main.py --model Q3_CVaR` | SDP_CVaR |
| Chance constraint on the cap | `python main.py --model Q3_CC` | SDP_CC |
| No cap exceedance in any scenario | `python main.py --model Q3_CAPALL` | SDP_CAPALL |
| CVaR bound on the budget deficit | `python main.py --model Q3_TAIL` | SDP_TAIL |
| Individual rationality in expectation | `python main.py --model Q3_IR` | SDP_IR |
| Individual rationality in every scenario | `python main.py --model Q3_IRall` | SDP_IRall |

Each of these writes to `results/Q3_<...>/`:

- `SDP_..._N<N>_hourly.csv`, `..._summary.txt` and per-member tables (the solved model)
- `aggregate_import_vs_cap_N<N>.png`
- `<model>_N<N>_evaluation.csv`: in-sample and out-of-sample metrics (cost, cap violations, budget deficit, ...)
- `<model>_N<N>_oos_optimistic.csv` and `..._oos_plain.csv`: out-of-sample results on the 100 unseen scenarios for the two tie-break rules

Example: `python main.py --model Q3_CC --eps 0.4 --N 5`

**Q3 sensitivity** (sweeps of eps for CC, lambda for CVaR, gamma for TAIL, plus the optional penalty and cap studies):

```bash
python main.py --model Q3_sens                      # all sweeps (can take hours)
python main.py --model Q3_sens --sens eps gamma     # only a subset: eps lam gamma penalty cap
```

Produces in `results/Q3_sens/`: `Q3_sensitivity_partial.csv` (updated after every solve, so an interrupted run is not lost),
`Q3_sensitivity_results.csv` and one figure per sweep `Q3_sensitivity_<experiment>.png`.

**Extra Q3 figures and tables** (from the saved CSVs, no optimisation):

```bash
python -m src.q3_figures
```

Re-draws the sweep figures and the cost / cap-violation trade-off frontier (`fig_tradeoff_sweep.png`) from `results/Q3_sens/`,
and builds `table_param_N5.csv`, `fig_tradeoff.png`, `fig_cost_distribution.png`, `table_studyN.csv` and `fig_studyN.png`
in `results/Q3/` if the corresponding earlier run files exist.

## 4. Notes

- Sensitivity runs and all Q3 runs solve many MIPs and can take a long time; use `--tl` and `--gap` to trade accuracy for speed.
- Results are written to `results/`, which is created automatically.
- Q2 solver settings are defined in `src/model.py` and `src/sensitivity.py`.
- Solutions obtained at the computational time limit are not necessarily globally optimal.
- Alternative optimal solutions may yield different posted prices, settlements and IR results despite identical community costs.
