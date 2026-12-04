"""Optimisation model of a single flexible consumer, implemented with gurobipy.

The class below separates the three steps you will repeat for every question:

    model = FlexibleConsumerModel(data)   # 1. hand over the input data
    model.build()                         # 2. declare variables, objective, constraints
    results = model.solve()               # 3. optimise and collect primal AND dual values

``build()`` is the only method you need to complete for Question 1; the other questions
are variations of it (a different objective, an extra constraint). Copy this file or
subclass ``FlexibleConsumerModel`` and override ``build()`` to keep one model per question.

Two conventions make the dual variables easy to read out afterwards:

* Every constraint family is stored in ``self.con`` under a descriptive name, e.g.
  ``self.con["balance"] = self.m.addConstrs(...)``. ``solve()`` then returns the dual value
  (shadow price, Gurobi attribute ``Pi``) of every constraint in ``self.con`` automatically.
* Bounds that you want a dual for must be written as explicit constraints (``addConstr``),
  not as variable bounds (``lb=``/``ub=``). Gurobi reports the sensitivity of a variable
  bound in the reduced cost (``RC``), not in ``Pi``.
* Duals of quadratic constraints (``m.addQConstr``) are read from ``QCPi`` and require ``QCPDual = 1`` (set below).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping
import copy, pickle, time

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .data_loader import InputData
from collections import defaultdict



# From a notebook or your own script** (run from the repository root)

# DATA
# The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
# `InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
# `ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
# member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
# (price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
# member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
# is P_DSO_t (`capacity_limit_kW`).





# from src.data_loader import load_community
# from src import scenario_generation as sg

# com = load_community("base")                       # day d1
# print(com.summary())
# for m in com.members:                              # Assignment 1 InputData objects
#     print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

# cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
# beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
# alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
# cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

# com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
# com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
# for m in com_nb.members:
#     for k in [k for k in vars(m) if k.startswith("battery_")]:
#         setattr(m, k, None)


def add_kkt(m, mm, x, tag, compl="bigM", M=None):
    """Embed member mm's KKT conditions in the joint single-level DP model.

    M contains the bounds used for the dual variables and for member primal
    variables/slacks. The complementarity pairs are linearized either with
    Gurobi SOS1 constraints or with binary Big-M constraints.

    Returns a dictionary containing the member's strong-duality cost.
    """
    if compl not in ("bigM", "sos1"):
        raise ValueError("compl must be 'bigM' or 'sos1'")

    M = M or dict(dual=30.0, primal=10.0)
    dual_bound = M["dual"]
    primal_bound = M["primal"]
    m.update()

    objective = mm.pv_cost + mm.disutility
    objective_coefficients = {
        objective.getVar(i): objective.getCoeff(i)
        for i in range(objective.size())
    }
    posted_price_coefficients = {}
    for t in mm.T:
        posted_price_coefficients[mm.var["import"][t]] = x[t]
        posted_price_coefficients[mm.var["export"][t]] = -x[t]

    # Read every member constraint as (linear row, sense, right-hand side).
    constraint_rows = []
    for name, c in mm.con.items():
        for cc in ([c] if isinstance(c, gp.Constr) else c.values()):
            constraint_rows.append((m.getRow(cc), cc.Sense, cc.RHS, name))

    complementarity_pairs = []
    equality_and_inequality_multipliers = []
    multiplier_contribution = defaultdict(gp.LinExpr)

    # Add equality multipliers and inequality multipliers together with their
    # primal slacks. Inequality multipliers are constrained to be non-negative.
    for constraint_index, (row, sense, rhs, name) in enumerate(constraint_rows):
        if sense == "=":
            multiplier = m.addVar(
                lb=-dual_bound,
                ub=dual_bound,
                name=f"pi_{tag}_{constraint_index}",
            )
        else:
            inequality_multiplier = m.addVar(
                lb=0,
                ub=dual_bound,
                name=f"lambda_{tag}_{constraint_index}",
            )
            slack_bound = primal_bound
            if name == "min_energy":
                slack_bound = max(
                    0.0,
                    float(sum(mm.data.load_upper_kWh) - mm.data.min_daily_energy_kWh)
                )

            primal_slack = m.addVar(
                lb=0,
                ub=slack_bound,
                name=f"slack_{tag}_{constraint_index}",
            )
            if sense == "<":
                m.addConstr(primal_slack == rhs - row)
                multiplier = inequality_multiplier
            else:
                m.addConstr(primal_slack == row - rhs)
                multiplier = -inequality_multiplier

            complementarity_pairs.append(
                (inequality_multiplier, primal_slack, dual_bound, slack_bound)
            )

        equality_and_inequality_multipliers.append(multiplier)
        for i in range(row.size()):
            member_variable = row.getVar(i)
            multiplier_contribution[member_variable] += (
                multiplier * row.getCoeff(i)
            )

    # Add a reduced cost and an explicit stationarity equation for every
    # member variable. The reduced-cost/primal-variable pair is complementary.
    for variable_family_name, variable_family in mm.var.items():
        for variable_index, member_variable in variable_family.items():
            member_variable.UB = primal_bound
            reduced_cost = m.addVar(
                lb=0,
                ub=dual_bound,
                name=f"reduced_cost_{tag}_{variable_family_name}_{variable_index}",
            )
            m.addConstr(
                reduced_cost
                == objective_coefficients.get(member_variable, 0.0)
                + posted_price_coefficients.get(member_variable, 0.0)
                + multiplier_contribution[member_variable]
            )
            complementarity_pairs.append(
                (reduced_cost, member_variable, dual_bound, primal_bound)
            )

    # Linearize each complementarity pair: either a <= 0 or b <= 0.
    for pair_index, (dual_value, primal_value, dual_bound, primal_bound) in enumerate(
        complementarity_pairs
    ):
        if compl == "sos1":
            m.addSOS(GRB.SOS_TYPE1, [dual_value, primal_value])
        else:
            active_dual = m.addVar(
                vtype=GRB.BINARY,
                name=f"complementarity_{tag}_{pair_index}",
            )
            m.addConstr(dual_value <= dual_bound * active_dual)
            m.addConstr(primal_value <= primal_bound * (1 - active_dual))

    strong_duality_cost = -gp.quicksum(
        multiplier * rhs
        for multiplier, (_, _, rhs, _) in zip(
            equality_and_inequality_multipliers,
            constraint_rows,
        )
    )
    return dict(dual_cost=strong_duality_cost)

    #return dict(dual_cost=-gp.quicksum(p * rhs for p, (_, _, rhs) in zip(pi, rows)))

@dataclass
class Results:
    """Primal and dual solution of one model run."""

    question: str
    status: str
    objective: float
    hourly: pd.DataFrame                   # one row per hour: variables, prices, hourly duals
    duals: dict[str, float] = field(default_factory=dict)   # duals of non-hourly constraints
    meta: dict = field(default_factory=dict)                 # anything else worth keeping (scenario name, ...)

    def save(self, folder: Path | str, tag: str = "") -> None:
        """Write hourly profile, scalar summary, and any DataFrames stored in meta to CSV."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{self.question}{'_' + tag if tag else ''}"
        self.hourly.to_csv(folder / f"{stem}_hourly.csv", index_label="hour")
        with open(folder / f"{stem}_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"status    : {self.status}\nobjective : {self.objective:.4f} DKK\n")
            for k, v in self.meta.get("metrics", {}).items():
                f.write(f"{k:<22}: {v:.4f}\n")
            for k, v in self.duals.items():
                f.write(f"dual[{k}] : {v:.4f}\n")
        for key, val in self.meta.items():          # per-member tables etc.
            if isinstance(val, pd.DataFrame):
                val.to_csv(folder / f"{stem}_{key}.csv")



class MemberModel:
    
    def __init__(self, data, beta=0.0, alpha=0.0, cap=None, verbose=False, model=None, grid=True):
        self.data = data
        self.beta = beta
        self.alpha = alpha
        self.cap = cap
        self.grid = grid
        self.T = range(data.n_hours)
        self.own = model is None
        self.m = gp.Model(f"member_{data.consumer_id}") if self.own else model
        if self.own:
            self.m.Params.OutputFlag = 1 if verbose else 0          # only relevant if you add a quadratic constraint (none is needed in Assignment 1)
        self.var: dict[str, gp.tupledict | gp.Var] = {}   # decision variables by name
        self.con: dict[str, gp.tupledict | gp.Constr] = {}  # constraints by name (duals read from here)


    def build(self):
        # Inputs for Gurobi model
        d, m, T = self.data, self.m, self.T
        n = lambda s: f"{s}_{d.consumer_id}"

        # Initialize variables for import, export, load, pv, dev, charge, discharge, soc
        for k in ("load", "import", "export", "pv", "dev"):
            self.var[k] = m.addVars(T, lb=0, name=k)
        if d.has_battery:
            for k in ("charge", "discharge", "soc"):
                self.var[k] = m.addVars(T, lb=0, name=k)

        # Shorter variable names for easier access
        L = self.var["load"]
        imp = self.var["import"]
        exp = self.var["export"]
        PV = self.var["pv"]
        dev = self.var["dev"]
        charge = self.var["charge"] if d.has_battery else None
        discharge = self.var["discharge"] if d.has_battery else None
        soc = self.var["soc"] if d.has_battery else None

        # Constraints load
        self.con["load_max"] = m.addConstrs((L[t] <= d.load_upper_kWh[t] for t in T), name="load_upper")
        self.con["load_min"] = m.addConstrs((L[t] >= d.load_lower_kWh[t] for t in T), name="load_lower")

        # Constraints PV
        self.con["pv_max"] = m.addConstrs((PV[t] <= d.pv_available[t] for t in T), name="pv_max")
        self.con["balance"] = m.addConstrs((PV[t] + imp[t] + (discharge[t] if d.has_battery else 0) 
                                            == L[t] + exp[t] + (charge[t] if d.has_battery else 0) for t in T),
                                            name="balance")

        # Constraints disutility
        self.con["dev_above"] = m.addConstrs((dev[t] >= L[t] - d.reference_load[t] for t in T), name="dev_above")
        self.con["dev_below"] = m.addConstrs((dev[t] >= d.reference_load[t] - L[t] for t in T), name="dev_below")

        # Constraint minimum daily energy 
        self.con["min_energy"] = m.addConstr(gp.quicksum(L[t] for t in T) >= (d.min_daily_energy_kWh),name="min_energy")

        # Constraints battery related (only if the prosumer has a battery)
        if d.has_battery:
            self.con["charge_max"] = m.addConstrs((charge[t] <= d.battery_max_charge_kW for t in T), name="charge_max")
            self.con["discharge_max"] = m.addConstrs((discharge[t] <= d.battery_max_discharge_kW for t in T), name="discharge_max")


            self.con["soc_max"] = m.addConstrs((soc[t] <= d.battery_capacity_kWh for t in T), name="soc_max")

            self.con["soc_balance"] = m.addConstrs(
                (soc[t] == (d.battery_initial_soc_kWh if t == 0 else soc[t - 1])
                 + charge[t] * d.battery_charging_efficiency
                 - discharge[t] * (1 / d.battery_discharging_efficiency) 
                 for t in T), name="soc_balance")

            self.con["soc_final"] = m.addConstr(soc[T[-1]] == 0, name="soc_final") # battery_initial=0

        # Discount factor for tariffs
        discount = 1.0 - self.beta

        # Objective function: grid cost, PV cost, disutility, and penalty for exceeding cap
        self.pv_cost = gp.quicksum(d.pv_marginal_cost * PV[t] for t in T)
        self.disutility = gp.quicksum(d.linear_disutility * dev[t] for t in T)
        self.grid_cost, self.penalty = gp.LinExpr(), gp.LinExpr()

        # If the prosumer is connected to the grid
        if self.grid:
            self.grid_cost = gp.quicksum(
                (d.energy_price[t] + discount * d.import_tariff) * imp[t]
                - (d.energy_price[t] - discount * d.export_tariff) * exp[t] for t in T)
            if self.cap is not None:
                self.var["excess"] = m.addVars(T, lb=0, name=n("excess"))
                self.con["excess"] = m.addConstrs((self.var["excess"][t] >= imp[t] - self.cap[t] for t in T), name=n("excess_def"))
                self.penalty = self.alpha * gp.quicksum(self.var["excess"][t] for t in T)

        # Objective function with linear disutility
        # Minimize electricity procurement cost and disutility from deviating from reference load
        if self.own:
            m.setObjective(self.grid_cost + self.pv_cost + self.disutility + self.penalty, GRB.MINIMIZE)
        return self
    
    def extract(self, duals: bool = True) -> dict:
        T = self.T
        out = {k: np.array([x[t].X for t in T]) for k, x in self.var.items()}
        scalar = {}
        if duals:
            for name, c in self.con.items():
                if isinstance(c, gp.tupledict):
                    out[f"dual_{name}"] = np.array([c[t].Pi for t in T])
                else:
                    scalar[name] = c.Pi
        out["scalar_duals"] = scalar
        g, p, u, pen = (self.grid_cost.getValue(), self.pv_cost.getValue(),
                        self.disutility.getValue(), self.penalty.getValue())
        out["costs"] = dict(grid=g, pv=p, disutility=u, penalty=pen, total=g + p + u + pen)
        return out

    def solve(self) -> dict:
        self.m.optimize()
        if self.m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"{self.data.consumer_id}: status {_status_name(self.m.Status)}")
        return self.extract()

def expected_scenario(com):
    """One scenario with theta = 1 for everybody (expected parameters)."""
    from . import scenario_generation as sg          # local import: avoids any circular import
    rules = sg.load_json("preference_uncertainty_params.json")
    return sg.draw_preference_scenarios(com.raw["appliance_params"], com.raw["params"], rules, n=1, seed=0)

# name -> (contract, switches). One place that defines every model of the assignment.
VARIANTS = {
    # Question 1
    "R": ("R", {}), "I": ("I", {}), "C": ("C", {}), 
    "C_R": ("C", dict(beta=0.0, alpha=0.0, own_flows=True)),
    # Question 2
    "DP":       ("DP", {}),
    "DP_dis":   ("DP", dict(price_per_member=True)),
    "DP_bb":    ("DP", dict(bb="eq")),
    "DP_disbb": ("DP", dict(price_per_member=True, bb="eq")),
    # Question 3 (stochastic DP)
    "SDP_D":      ("SDP", dict(deterministic=True)),                 # N=1, theta=1: must reproduce DP_bb
    "SDP_RN":     ("SDP", {}),                                        # risk-neutral, E[budget] = 0
    "SDP_CVaR":   ("SDP", dict(objective="cvar")),                    # uses lam, phi
    "SDP_CC":     ("SDP", dict(cap_mode="chance")),                   # P(cap exceeded) <= eps
    "SDP_CAPALL": ("SDP", dict(cap_mode="all")),                      # no exceedance in any scenario
    "SDP_TAIL":   ("SDP", dict(budget_mode="tail")),                  # CVaR_phi_b of deficit <= gamma
    "SDP_IR":     ("SDP", dict(ir_mode="expected")),                  # E[gain vs R] >= 0 per member
    "SDP_IRall":  ("SDP", dict(ir_mode="all")),                       # IR in every scenario
}

class Model():

    CONTRACTS = ("R", "I", "C", "DP", "SDP")
    RISK_MODES = ("expected", "cvar", "chance")

<<<<<<< HEAD
    def __init__(self, com, contract="R", verbose=False, compl="bigM", price_bound=None, 
                 price_per_member=False, bb="none",
                 beta=None, alpha=None, cap_scale=1.0, own_flows=False, # Model C
                 scenarios=None, deterministic=False, N=5, pool=1,
                 objective="expected",      # 'expected' | 'cvar'
                 cap_mode="penalty",        # 'penalty' | 'chance' | 'all'
                 budget_mode="expected",    # 'expected' | 'tail'
                 ir_mode="none",            # 'none' | 'expected' | 'all'
                 lam=0.5, phi=0.8, eps=0.2, gamma=5.0, phi_b=0.8,
                 time_limit=None, mip_gap=None, run_name=None):
        
=======
    def __init__(self, com, contract="R", verbose=False, compl="bigM", price_bound=None, price_per_member=False, bb="none",
                 run_name=None,ir_mode="none"):
>>>>>>> Q2_relaxed_IR
        if contract not in self.CONTRACTS:
            raise ValueError(f"contract must be one of {self.CONTRACTS}")

        self.com  = com
        self.contract = contract
        self.verbose = verbose
        self.compl = compl
        self.price_bound = price_bound
        self.run_name = run_name
        self.members: dict[str, MemberModel] = {}
        self.m = None            # joint model (C, DP, SDP)
        self.manager = None      # manager's costs at the connection point (C only)
        self.price_per_member = price_per_member
        self.bb = bb
<<<<<<< HEAD
        # Contract C attributes
        self.beta, self.alpha, self.cap_scale, self.own_flows = beta, alpha, cap_scale, own_flows
        # SDP attributes
        self.scenarios, self.deterministic, self.N, self.pool = scenarios, deterministic, N, pool
        self.objective, self.cap_mode, self.budget_mode, self.ir_mode = objective, cap_mode, budget_mode, ir_mode
        self.lam, self.phi, self.eps, self.gamma, self.phi_b = lam, phi, eps, gamma, phi_b
        self.time_limit, self.mip_gap = time_limit, mip_gap
=======
        self.ir_mode = ir_mode #for relaxed IR mode
        self.ir_penalty = 100.0 #penalty mode used for relaxed IR mode 
>>>>>>> Q2_relaxed_IR

    @classmethod
    def from_variant(cls, com, name, **opts):
        """Model.from_variant(com, 'DP_bb') or ('SDP_CC', eps=0.1, N=10). The variant's own switches win over opts."""
        contract, kw = VARIANTS[name]
        m = cls(com, contract, **{**opts, **kw})
        m.variant = name
        return m
    
    """Build the model according to the specified contract type (R, I, C)."""
    def build(self):
        {"R": self._build_R, 
         "I": self._build_I, 
         "C": self._build_C,
         "DP": self._build_DP,
         "SDP": self._build_SDP,
         }[self.contract]()

        return self
    
    """Model R: every member alone, full tariffs, no cap. 16 independent LPs."""
    def _build_R(self):
        for member in self.com.members:
            self.members[member.consumer_id] = MemberModel(member, verbose=self.verbose).build()

    """Model I: every member alone, full tariffs, individual caps. 16 independent LPs."""
    def _build_I(self):
        """
        Model I (Individual contracts): Each consumer schedules its flexible loads and assets independently
        and is charged by the DSO based on its own flows. It pays: the day-ahead energy price for its energy purchased
        (or sold), the discounted grid tariffs for its imports below their cap and its exports, and the penalty for its
        imports exceeding the hourly cap. Under a community contract
        """
        for member in self.com.members:
            self.members[member.consumer_id] = MemberModel(member, beta=self.com.contract.tariff_discount_ratio, 
                                                           alpha=self.com.contract.penalty_DKK_per_kWh,
                                                           cap=np.asarray(self.com.contract.individual_capacity_limit_kW[member.consumer_id]),
                                                           verbose=self.verbose).build()

    """Model C: members together, full tariffs, collective cap."""
    def _build_C(self):
        """
        Model C (Centralized dispatch): The manager knows every member's preferences
        (utilities and constraints) and dispatches their flexible loads and assets (e.g. PV, battery) in one
        optimization that maximizes the community's social welfare. This benchmark is an upper bound on the
        flexibility the community can provide and on its welfare under a given contract. All members' net hourly
        imports (or exports) are charged at a uniform hourly price, computed as the dual variable of the internal
        balance equation. Inside the community this price replaces every cost a member would face alone.
        """
        com, c = self.com, self.com.contract
        d0, T = com.members[0], range(com.members[0].n_hours)
        beta  = c.tariff_discount_ratio if self.beta  is None else self.beta
        alpha = c.penalty_DKK_per_kWh   if self.alpha is None else self.alpha
        discount = 1.0 - beta
        cap = self.cap_scale * np.asarray(c.capacity_limit_kW)
        m = self.m = gp.Model("Q1_C")
        m.Params.OutputFlag = 1 if self.verbose else 0

        for member in com.members:                                       # members: no grid cost, no own cap
            self.members[member.consumer_id] = MemberModel(member, model=m, beta=beta, grid=self.own_flows).build()

        P_imp = m.addVars(T, lb=0, name="P_imp")                    # metered import / export / excess
        P_exp = m.addVars(T, lb=0, name="P_exp")
        P_exc = m.addVars(T, lb=0, name="P_exc")
        self.P = dict(imp=P_imp, exp=P_exp, exc=P_exc)

        # hourly balance behind the meter: sum_i q_i,t = P_imp,t - P_exp,t   (its dual is the internal price)
        self.balance = m.addConstrs(
            (gp.quicksum(mm.var["import"][t] - mm.var["export"][t] for mm in self.members.values())
            == P_imp[t] - P_exp[t] for t in T), name="community_balance")
        
        m.addConstrs((P_exc[t] >= P_imp[t] - cap[t] for t in T), name="P_exc_def") 

        if self.own_flows:
            grid = gp.LinExpr()
        else:
            grid = gp.quicksum((d0.energy_price[t] + discount * d0.import_tariff) * P_imp[t]
                            - (d0.energy_price[t] - discount * d0.export_tariff) * P_exp[t] for t in T)
        penalty = alpha * gp.quicksum(P_exc[t] for t in T)
        self.manager_expr = dict(
            grid=grid,
            penalty=penalty,
        )
        m.setObjective(gp.quicksum(mm.pv_cost + mm.disutility + mm.grid_cost for mm in self.members.values())
                    + grid + penalty, GRB.MINIMIZE)

    def _build_DP(self):
        """Build the single-level MILP for the dynamic-pricing bilevel model.

        The manager chooses hourly posted prices. Each member remains an
        independent lower-level LP, whose KKT conditions are embedded with
        add_kkt(). Uniform and member-specific prices are selected by the
        price_per_member option. Budget balance is optional.
        """
        com = self.com
        contract = com.contract
        reference_member = com.members[0]
        hours = range(reference_member.n_hours)
        discount = 1.0 - contract.tariff_discount_ratio
        capacity_limit = np.asarray(contract.capacity_limit_kW)

        m = self.m = gp.Model("Q2_DP")
        m.Params.OutputFlag = 1 #if self.verbose else 0
        m.Params.TimeLimit = 600
        m.Params.MIPGap = 1e-3

        # Bound the posted price. The default bound is also usable as a
        # dual-variable bound in the KKT reformulation.
        price_bound = self.price_bound or (
            contract.penalty_DKK_per_kWh
            + reference_member.energy_price.max()
            + reference_member.import_tariff
        )

        if self.price_per_member:
            # One independent 24-hour price vector for each member.
            self.x = {
                member_id: m.addVars(
                    hours,
                    lb=-price_bound,
                    ub=price_bound,
                    name=f"posted_price_{member_id}",
                )
                for member_id in com.member_ids
            }
        else:
            # One shared 24-hour price vector for the whole community.
            shared_prices = m.addVars(
                hours,
                lb=-price_bound,
                ub=price_bound,
                name="posted_price",
            )
            self.x = {
                member_id: shared_prices
                for member_id in com.member_ids
            }

        # Replace each member's LP by its primal, dual, stationarity,
        # and complementarity constraints.
        self.kkt = {}
        kkt_bounds = dict(dual=price_bound + 5, primal=5.0)
        for member in com.members:
            member_model = MemberModel(
                member,
                model=m,
                grid=False,
            ).build()
            member_id = member.consumer_id
            self.members[member_id] = member_model
            self.kkt[member_id] = add_kkt(
                m,
                member_model,
                self.x[member_id],
                member_id,
                self.compl,
                kkt_bounds,
            )

        # Community meter flows and capacity-exceedance variable.
        community_import = m.addVars(hours, lb=0, name="community_import")
        community_export = m.addVars(hours, lb=0, name="community_export")
        community_exceedance = m.addVars(hours, lb=0, name="community_exceedance")
        self.P = dict(
            imp=community_import,
            exp=community_export,
            exc=community_exceedance,
        )

        m.addConstrs(
            (
                gp.quicksum(
                    member_model.var["import"][t]
                    - member_model.var["export"][t]
                    for member_model in self.members.values()
                )
                == community_import[t] - community_export[t]
                for t in hours
            ),
            name="meter_balance",
        )
        m.addConstrs(
            (
                community_exceedance[t]
                >= community_import[t] - capacity_limit[t]
                for t in hours
            ),
            name="community_exceedance",
        )

        grid_cost = gp.quicksum(
            (
                reference_member.energy_price[t]
                + discount * reference_member.import_tariff
            ) * community_import[t]
            - (
                reference_member.energy_price[t]
                - discount * reference_member.export_tariff
            ) * community_export[t]
            for t in hours
        )
        exceedance_cost = contract.penalty_DKK_per_kWh * gp.quicksum(
            community_exceedance[t] for t in hours
        )
        self.manager_expr = dict(
            grid=grid_cost,
            penalty=exceedance_cost,
        )

        # Strong duality gives each member payment as:
        # payment = dual cost - PV cost - disutility.
        self.pay = {
            member_id: (
                self.kkt[member_id]["dual_cost"]
                - member_model.pv_cost
                - member_model.disutility
            )
            for member_id, member_model in self.members.items()
        }
        self.budget = (
            gp.quicksum(self.pay.values())
            - (grid_cost + exceedance_cost)
        )

        if self.ir_mode == "soft":
            
            if self.bb != "eq":
                raise ValueError("Soft IR requires budget balance")

            # Solve both individual outside-option models.
            res_R = Model(com, "R").build().solve()
            res_I = Model(com, "I").build().solve()

                # Lowest outside-option cost for each member.
            self.ir_reference = {
                cid: min(
                    float(res_R.meta["members"].loc[cid, "total"]),
                float(res_I.meta["members"].loc[cid, "total"])
                )
                for cid in com.member_ids
            }

        # One nonnegative slack variable per member.
            self.ir_slack = m.addVars(
                com.member_ids, lb=0,ub=gp.GRB.INFINITY, name="IR_slack"
        )

        # Relaxed individual-rationality constraints.
            m.addConstrs(
                (
                    self.kkt[cid]["dual_cost"]
                    <= self.ir_reference[cid] + self.ir_slack[cid]
                    for cid in com.member_ids
                ),
                name="relaxed_IR"
        )

            self.total_ir_shortfall = gp.quicksum(
                self.ir_slack[cid] for cid in com.member_ids
        )

        community_objective = (
            gp.quicksum(
                member_model.pv_cost + member_model.disutility
                for member_model in self.members.values()
            )
            + grid_cost
            + exceedance_cost
        )

        if self.bb == "eq":
            m.addConstr(
                self.budget == 0,
                name="budget_balance",
            )

        self.community_objective = community_objective
        m.setObjective(community_objective, GRB.MINIMIZE)

        # Model C is a relaxation of DP. Its objective therefore provides a
        # valid lower bound and a useful feasible starting solution.
        centralized_solution = Model(self.com, "C").build().solve()
        m.addConstr(
            community_objective >= centralized_solution.objective - 1e-4,
            name="lower_bound_from_centralized_model",
        )

        central_posted_prices = np.clip(
            -centralized_solution.hourly["internal_price_dual"].to_numpy(),
            -price_bound,
            price_bound,
        )
        for t in hours:
            for member_id in com.member_ids:
                self.x[member_id][t].Start = central_posted_prices[t]
            community_import[t].Start = centralized_solution.hourly["import"].iloc[t]
            community_export[t].Start = centralized_solution.hourly["export"].iloc[t]

        for member_id, member_model in self.members.items():
            centralized_member = centralized_solution.meta["solutions"][member_id]
            for variable_name, variable_family in member_model.var.items():
                for t in hours:
                    variable_family[t].Start = centralized_member[variable_name][t]

    def _build_SDP(self):
        """
        Model SDP (Stochastic Dual Pricing): stochastic pricing. ONE price vector x_t is posted before the scenario is known (first stage).
        In every scenario s the members react to x with their own, scenario-specific LP (second stage, replaced by
        KKT conditions exactly as in DP). Each scenario therefore has its own copy of all members, the meter
        balance, the cap penalty and the budget.
        """
        t0 = time.time()
        com, c = self.com, self.com.contract
        d0, T = com.members[0], range(com.members[0].n_hours)
        disc, cap = 1.0 - c.tariff_discount_ratio, np.asarray(c.capacity_limit_kW)
        if self.scenarios is None:
            self.scenarios = expected_scenario(com) if self.deterministic else load_scenarios("in", self.N, self.pool)
        S = self.S = range(len(self.scenarios))
        pi = np.array([sc["probability"] for sc in self.scenarios], float)
        pi = self.pi = pi / pi.sum()

        m = self.m = gp.Model("Q3_SDP")
        m.Params.OutputFlag = 1 if self.verbose else 0
        m.Params.TimeLimit = self.time_limit or 600
        m.Params.MIPGap = self.mip_gap or 0.03
        m.Params.IntFeasTol = 1e-9

        X = self.price_bound or (c.penalty_DKK_per_kWh + d0.energy_price.max() + d0.import_tariff)
        self.x = m.addVars(T, lb=-X, ub=X, name="x")                      # first stage: ONE price vector
        P_imp, P_exp, P_exc = (m.addVars(S, T, lb=0, name=n) for n in ("P_imp", "P_exp", "P_exc"))
        self.P = dict(imp=P_imp, exp=P_exp, exc=P_exc)
        M_kkt = dict(dual=X + 5, primal=5.0)

        self.members_scen, self.members_data = {}, {}
        self.cost, self.budget_s, self.exc_s, self.delta = {}, {}, {}, {}
        for s in S:
            parts, ms_all = {}, {}
            for member in com.members:
                cid = member.consumer_id
                ms = ms_all[cid] = scenario_member(member, self.scenarios[s])
                mm = MemberModel(ms, model=m, grid=False).build()
                parts[cid] = (mm, add_kkt(m, mm, self.x, f"{cid}_s{s}", self.compl, M_kkt))
            self.members_scen[s] = {cid: mm for cid, (mm, _) in parts.items()}
            self.members_data[s] = ms_all

            m.addConstrs((gp.quicksum(mm.var["import"][t] - mm.var["export"][t] for mm, _ in parts.values())
                          == P_imp[s, t] - P_exp[s, t] for t in T), name=f"meter_s{s}")
            m.addConstrs((P_exc[s, t] >= P_imp[s, t] - cap[t] for t in T), name=f"exc_s{s}")
            grid = gp.quicksum((d0.energy_price[t] + disc * d0.import_tariff) * P_imp[s, t]
                               - (d0.energy_price[t] - disc * d0.export_tariff) * P_exp[s, t] for t in T)
            exc = gp.quicksum(P_exc[s, t] for t in T)
            pen = c.penalty_DKK_per_kWh * exc
            pay = {cid: k["dual_cost"] - mm.pv_cost - mm.disutility for cid, (mm, k) in parts.items()}
            self.cost[s] = gp.quicksum(mm.pv_cost + mm.disutility for mm, _ in parts.values()) + grid + pen
            self.budget_s[s] = gp.quicksum(pay.values()) - (grid + pen)
            self.exc_s[s] = exc
            if self.ir_mode != "none":
                b = reference_costs(ms_all)                                # cost of every member alone (model R)
                self.delta[s] = {cid: b[cid] - k["dual_cost"] for cid, (_, k) in parts.items()}

        # ---- objective
        E = gp.quicksum(pi[s] * self.cost[s] for s in S)
        if self.objective == "expected":
            m.setObjective(E, GRB.MINIMIZE)
        elif self.objective == "cvar":
            eta = m.addVar(lb=-GRB.INFINITY, name="eta")
            u = m.addVars(S, lb=0, name="u")
            m.addConstrs((u[s] >= self.cost[s] - eta for s in S), name="cvar_u")
            cvar = eta + gp.quicksum(pi[s] * u[s] for s in S) / (1 - self.phi)
            m.setObjective((1 - self.lam) * E + self.lam * cvar, GRB.MINIMIZE)
        else:
            raise ValueError(self.objective)

        # ---- budget
        m.addConstr(gp.quicksum(pi[s] * self.budget_s[s] for s in S) == 0, name="budget_expected")
        if self.budget_mode == "tail":
            etaB = m.addVar(lb=-GRB.INFINITY, name="etaB")
            w = m.addVars(S, lb=0, name="w")
            m.addConstrs((w[s] >= -self.budget_s[s] - etaB for s in S), name="deficit_w")
            m.addConstr(etaB + gp.quicksum(pi[s] * w[s] for s in S) / (1 - self.phi_b) <= self.gamma,
                        name="deficit_cvar")

        # ---- individual rationality against model R
        if self.ir_mode == "expected":
            for cid in com.member_ids:
                m.addConstr(gp.quicksum(pi[s] * self.delta[s][cid] for s in S) >= 0, name=f"IR_exp_{cid}")
        elif self.ir_mode == "all":
            for s in S:
                for cid in com.member_ids:
                    m.addConstr(self.delta[s][cid] >= 0, name=f"IR_{cid}_s{s}")

        # ---- cap
        if self.cap_mode == "chance":
            Mexc = 24.0 * sum(mb.max_import_capacity_kW for mb in com.members)
            z = m.addVars(S, vtype=GRB.BINARY, name="z")
            m.addConstrs((self.exc_s[s] <= Mexc * z[s] for s in S), name="cc_link")
            m.addConstr(gp.quicksum(pi[s] * z[s] for s in S) <= self.eps + 1e-9, name="cc_prob")
        elif self.cap_mode == "all":
            m.addConstrs((P_exc[s, t] == 0 for s in S for t in T), name="cap_all")
        self.build_time = time.time() - t0

    def solve(self) -> Results:
<<<<<<< HEAD
        if self.contract == "SDP":
            t0 = time.time()
            self.m.optimize()
            self.solve_time = time.time() - t0
            if self.m.SolCount == 0:
                raise RuntimeError(f"SDP: status {_status_name(self.m.Status)}, no solution")
            return self._package_SDP()
=======
        if self.contract == "DP" and self.ir_mode == "soft" and self.ir_penalty is None:
            # Stage 1: Minimize total IR shortfall.
            self.m.Params.TimeLimit = 120
            self.m.Params.MIPFocus = 1
            self.m.setObjective(
                self.total_ir_shortfall, GRB.MINIMIZE
            )
            self.m.optimize()

            if self.m.SolCount == 0:
                raise RuntimeError(
                    f"IR stage 1: no feasible solution; "
                    f"status {_status_name(self.m.Status)}"
            )
            self.ir_stage1_certified = self.m.Status == GRB.OPTIMAL
            self.ir_stage1_bound = float(self.m.ObjBound)
            self.ir_stage1_shortfall = float(self.m.ObjVal)
            print("\n--- IR STAGE 1 ---")
            print(f"Best feasible IR shortfall: {self.ir_stage1_shortfall:.4f} DKK")
            print(f"Best lower bound: {self.ir_stage1_bound:.4f} DKK")
            print(f"Optimality certified: {self.ir_stage1_certified}")
            minimum_shortfall = self.total_ir_shortfall.getValue()

            # Stage 2: Preserve the minimum shortfall
            # and minimize community cost.
            self.m.Params.TimeLimit = 300
            self.m.Params.MIPFocus = 0
            self.m.addConstr(
                self.total_ir_shortfall <= minimum_shortfall + 1e-4,
                name="minimum_IR_shortfall"
            )

            self.m.setObjective(
                self.community_objective, GRB.MINIMIZE
            )

            # Alternative: Combined welfare and IR objective
        elif self.contract == "DP" and self.ir_mode == "soft":
                self.m.Params.TimeLimit = 120
                self.m.Params.MIPFocus = 1

                self.m.setObjective(
                    self.community_objective
                    + self.ir_penalty * self.total_ir_shortfall,
                    GRB.MINIMIZE
                )

>>>>>>> Q2_relaxed_IR
        if self.contract in ("C", "DP"):
            self.m.optimize()
            if self.m.SolCount == 0:
                raise RuntimeError(f"{self.contract}: status {_status_name(self.m.Status)}, no solution")
            if self.contract == "DP":
                print(f"DP status {_status_name(self.m.Status)}, MIP gap {self.m.MIPGap:.2%}")
            sol = {cid: mm.extract(duals=(self.contract == "C")) for cid, mm in self.members.items()}
            self.manager = {k: e.getValue() for k, e in self.manager_expr.items()}
        else:
            sol = {cid: mm.solve() for cid, mm in self.members.items()}
        return self._package(sol)

    def _package(self, sol: dict) -> Results:
        com = self.com
        cap = np.array(com.contract.capacity_limit_kW)
        T = range(len(cap))
        first = com.members[0]

        # ---- aggregate profile seen by the DSO (metered flows at the connection point)
        hourly = pd.DataFrame({"price": first.energy_price, "cap": cap})
        for k in ("load", "pv"):
            hourly[k] = sum(s[k] for s in sol.values())
        if self.contract in ("C", "DP"):
            hourly["import"] = [self.P["imp"][t].X for t in T]
            hourly["export"] = [self.P["exp"][t].X for t in T]
            hourly["gross_member_import"] = sum(s["import"] for s in sol.values())
        else:
            hourly["import"] = sum(s["import"] for s in sol.values())
            hourly["export"] = sum(s["export"] for s in sol.values())
        hourly["excess"] = np.maximum(hourly["import"] - cap, 0.0)
        hourly["pv_available"] = sum(d.pv_available for d in com.members)
        hourly["reference_load"] = sum(d.reference_load for d in com.members)
        hourly["shifted"] = 0.5 * sum(np.abs(s["load"] - d.reference_load)
                                      for s, d in zip(sol.values(), com.members))
        hourly["charge"] = sum(s.get("charge", 0.0) for s in sol.values())
        hourly["discharge"] = sum(s.get("discharge", 0.0) for s in sol.values())
        if self.contract == "C":
            hourly["internal_price_dual"] = [self.balance[t].Pi for t in T]
        elif self.contract == "DP":
            prices = pd.DataFrame({cid: [self.x[cid][t].X for t in T] for cid in com.member_ids})
            hourly["posted_price"] = prices.mean(axis=1)          # equals the price itself when it is uniform

        # ---- per-member costs (in C: pv + disutility only; grid and penalty sit with the manager)
        rows = {}
        for d in com.members:
            s = sol[d.consumer_id]
            rows[d.consumer_id] = dict(
                archetype=d.archetype, slope=d.linear_disutility, **s["costs"],
                import_kWh=s["import"].sum(), export_kWh=s["export"].sum(),
                shifted_kWh=0.5 * np.abs(s["load"] - d.reference_load).sum(),
                **{f"dual_{k}": v for k, v in s["scalar_duals"].items()})
        members = pd.DataFrame(rows).T
        members = members.astype({c: float for c in members.columns if c != "archetype"})
        if self.contract == "DP":
            members["payment"] = [self.pay[cid].getValue() for cid in members.index]
            members["settled_total"] = members["total"] + members["payment"]

        if self.ir_mode == "soft":

            members["outside_best_DKK"] = [
                self.ir_reference[cid] for cid in members.index
            ]

            members["IR_benefit_DKK"] = (
                members["outside_best_DKK"]
                - members["settled_total"]
            )

            members["IR_slack_DKK"] = [
                self.ir_slack[cid].X for cid in members.index
            ]
        # ---- per-member hourly schedules (long format)
        frames = []
        for d in com.members:
            s = sol[d.consumer_id]
            df = pd.DataFrame({k: v for k, v in s.items() if k not in ("costs", "scalar_duals")})
            df.insert(0, "hour", list(T))
            df.insert(0, "member", d.consumer_id)
            frames.append(df)
        schedules = pd.concat(frames, ignore_index=True)

        # ---- community cost by component, and DSO metrics
        cost = {k: float(members[k].sum()) for k in ("grid", "pv", "disutility", "penalty")}
        if self.manager:
            cost["grid"] += self.manager["grid"]
            cost["penalty"] += self.manager["penalty"]
        metrics = dict(
            total_cost_DKK=sum(cost.values()),
            **{f"cost_{k}_DKK": v for k, v in cost.items()},
            daily_import_kWh=float(hourly["import"].sum()),
            daily_export_kWh=float(hourly["export"].sum()),
            peak_import_kW=float(hourly["import"].max()),
            exceedance_kWh=float(hourly["excess"].sum()),
            hours_above_cap=float((hourly["excess"] > 1e-6).sum()),
            max_exceedance_kW=float(hourly["excess"].max()),
            energy_shifted_kWh=float(hourly["shifted"].sum()),
        )
        if self.contract == "DP":
            metrics["manager_budget_DKK"] = self.budget.getValue()
            metrics["solver_mip_gap"] = float(self.m.MIPGap)
            metrics["solver_runtime_s"] = float(self.m.Runtime)

        if self.ir_mode == "soft":
            metrics["IR_shortfall_DKK"] = float(
                sum(self.ir_slack[cid].X for cid in com.member_ids)
            )

            metrics["IR_blocking_count"] = sum(
                self.ir_slack[cid].X > 1e-5
                for cid in com.member_ids
            )

            if self.ir_penalty is None:
                metrics["IR_stage1_shortfall_DKK"] = self.ir_stage1_shortfall
                metrics["IR_stage1_bound_DKK"] = self.ir_stage1_bound
                metrics["IR_stage1_certified"] = float(self.ir_stage1_certified)
            else:
                metrics["IR_penalty_coefficient"] = self.ir_penalty
                metrics["combined_objective_DKK"] = float(self.m.ObjVal)
                metrics["combined_objective_bound_DKK"] = float(self.m.ObjBound)
        status = (
                _status_name(self.m.Status)
                if self.contract in ("C", "DP")
                else "OPTIMAL"
            )
        if self.contract == "DP" and self.ir_mode == "soft":
            if self.ir_penalty is None:
                if not self.ir_stage1_certified:
                    status = "UNCERTIFIED_IR"
        question_prefix = "Q1" if self.contract in ("R", "I", "C") else "Q2"
        question = self.run_name if self.run_name is not None else f"{question_prefix}_{self.contract}"
        return Results(question=question, status=status,
                       objective=metrics["total_cost_DKK"], hourly=hourly,
                       meta=dict(metrics=metrics, members=members, schedules=schedules, solutions=sol, prices=prices if self.contract == "DP" else None))
    def _package_SDP(self) -> Results:
        com, S, pi = self.com, self.S, self.pi
        cap = np.array(com.contract.capacity_limit_kW)
        T = range(len(cap))
        first = com.members[0]
        sol = {s: {cid: mm.extract(duals=False) for cid, mm in ms.items()} for s, ms in self.members_scen.items()}

        self.x_val = np.array([self.x[t].X for t in T])                      # used by evaluate()
        imp = np.array([[self.P["imp"][s, t].X for t in T] for s in S])
        exp = np.array([[self.P["exp"][s, t].X for t in T] for s in S])
        exc = np.maximum(imp - cap, 0.0)                                      # TRUE exceedance
        exc_var = np.array([self.exc_s[s].getValue() for s in S])
        if np.abs(exc.sum(axis=1) - exc_var).max() > 1e-3:
            print("WARNING: P_exc is inflated in some scenario: the budget is being balanced with the penalty")

        def agg(k):
            return sum(pi[s] * sum(sol[s][cid].get(k, 0.0) for cid in com.member_ids) for s in S)

        hourly = pd.DataFrame({"price": first.energy_price, "cap": cap, "posted_price": self.x_val,
                               "import": pi @ imp, "export": pi @ exp, "excess": pi @ exc})
        for k in ("load", "pv", "charge", "discharge"):
            hourly[k] = agg(k)
        hourly["pv_available"] = sum(d.pv_available for d in com.members)
        hourly["reference_load"] = sum(d.reference_load for d in com.members)
        hourly["shifted"] = sum(pi[s] * 0.5 * sum(np.abs(sol[s][cid]["load"] - self.members_data[s][cid].reference_load)
                                                  for cid in com.member_ids) for s in S)

        cost = np.array([self.cost[s].getValue() for s in S])
        budget = np.array([self.budget_s[s].getValue() for s in S])
        scen = pd.DataFrame(dict(probability=pi, cost=cost, budget=budget, exceed_kWh=exc.sum(axis=1),
                                 exceed_var_kWh=exc_var, import_kWh=imp.sum(axis=1), peak_import_kW=imp.max(axis=1)))
        metrics = dict(expected_cost_DKK=float(pi @ cost), expected_budget_DKK=float(pi @ budget),
                       worst_cost_DKK=float(cost.max()), worst_budget_DKK=float(budget.min()),
                       model_viol_freq=float(pi[exc.sum(axis=1) > 1e-4].sum()),
                       expected_exceedance_kWh=float(pi @ exc.sum(axis=1)),
                       target_objective=float(self.m.ObjVal), mip_gap=float(self.m.MIPGap),
                       solve_s=float(self.solve_time), build_s=float(self.build_time),
                       n_vars=float(self.m.NumVars), n_bin=float(self.m.NumBinVars), n_constr=float(self.m.NumConstrs))
        return Results(question="Q3_SDP", status=_status_name(self.m.Status), objective=float(pi @ cost), hourly=hourly,
                       meta=dict(metrics=metrics, scenarios=scen, prices=pd.DataFrame({"posted_price": self.x_val})))

    def evaluate(self, scenarios, ref=None, tie="optimistic"):
        """Realised outcome of the posted prices of this (solved) SDP model on other scenarios (LPs only)."""
        return evaluate_prices(self.com, self.x_val, scenarios, ref, tie=tie)
    
_STATUS = {
    GRB.OPTIMAL: "OPTIMAL", GRB.INFEASIBLE: "INFEASIBLE", GRB.UNBOUNDED: "UNBOUNDED",
    GRB.INF_OR_UNBD: "INF_OR_UNBD", GRB.TIME_LIMIT: "TIME_LIMIT", GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.NUMERIC: "NUMERIC", GRB.INTERRUPTED: "INTERRUPTED",
}


def _status_name(code: int) -> str:
    return _STATUS.get(code, f"STATUS_{code}")

SCEN_FILE = Path(__file__).resolve().parents[1] / "data" / "q3_scenarios" / "scenarios.pkl"


def load_scenarios(kind="in", N=None, pool=1):
    """kind='in' -> first N scenarios of in-sample pool 1 or 2 (nested); kind='oos' -> the 100 out-of-sample ones.
    Probabilities are reset to 1/len."""
    with open(SCEN_FILE, "rb") as f:
        d = pickle.load(f)
    sc = d["oos"] if kind == "oos" else d[f"in{pool}"]
    sc = sc[:N] if N else sc
    return [dict(x, probability=1.0 / len(sc)) for x in sc]


def scenario_member(member, scen):
    """Copy of one member (InputData) with the scenario's profile, daily minimum, slope and RECOMPUTED hourly bounds."""
    ms = copy.deepcopy(member)
    for app in scen["members"][member.consumer_id].values():
        if app.get("reference_load_capacity_factor") is not None:      # this appliance is the load
            ms.reference_load = app["max_load_KWh_per_hour"] * np.asarray(app["reference_load_capacity_factor"], float)
            ms.min_daily_energy_kWh = float(app["min_total_energy_per_day_kWh"])
            if app.get("linear_disutility_DKK_per_kWh") is not None:
                ms.linear_disutility = float(app["linear_disutility_DKK_per_kWh"])
    D = ms.max_hourly_deviation_kWh
    ms.load_upper_kWh = np.minimum(ms.load_max_kWh, ms.reference_load + D)
    ms.load_lower_kWh = np.maximum(ms.load_min_kWh, ms.reference_load - D)
    return ms


def reference_costs(members_s):
    """Cost of each member WITHOUT contract (model R, full tariffs): the benchmark b_i,s of individual rationality."""
    out = {}
    for cid, ms in members_s.items():
        mm = MemberModel(ms).build()
        out[cid] = mm.solve()["costs"]["total"]
        mm.m.dispose()
    return out


def reference_costs_all(com, scenarios):
    return [reference_costs({m.consumer_id: scenario_member(m, sc) for m in com.members}) for sc in scenarios]

def _respond(com, ms_all, x, tie):
    """Members' response to prices x. tie='plain': any optimal vertex of each member's LP.
    tie='optimistic': among the optimal responses, the one best for the manager (what the bilevel model assumes)."""
    T = range(24)
    opt, sol = {}, {}
    for cid, ms in ms_all.items():
        mm = MemberModel(ms, grid=False).build()
        mm.m.setObjective(mm.pv_cost + mm.disutility
                          + gp.quicksum(x[t] * (mm.var["import"][t] - mm.var["export"][t]) for t in T), GRB.MINIMIZE)
        mm.m.optimize()
        if mm.m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"member {cid}: LP not optimal")
        opt[cid] = mm.m.ObjVal
        e = mm.extract(duals=False)
        sol[cid] = dict(imp=e["import"], exp=e["export"], pv=e["costs"]["pv"], dis=e["costs"]["disutility"])
        mm.m.dispose()
    if tie == "plain":
        return sol
    c, d0 = com.contract, com.members[0]
    disc, cap = 1.0 - c.tariff_discount_ratio, np.asarray(c.capacity_limit_kW)
    m = gp.Model()
    m.Params.OutputFlag = 0
    mms = {cid: MemberModel(ms, model=m, grid=False).build() for cid, ms in ms_all.items()}
    Pi, Pe, Pc = (m.addVars(T, lb=0) for _ in range(3))
    for cid, mm in mms.items():
        pay = gp.quicksum(x[t] * (mm.var["import"][t] - mm.var["export"][t]) for t in T)
        m.addConstr(mm.pv_cost + mm.disutility + pay <= opt[cid] + 1e-6)
    m.addConstrs((gp.quicksum(mm.var["import"][t] - mm.var["export"][t] for mm in mms.values()) == Pi[t] - Pe[t] for t in T))
    m.addConstrs((Pc[t] >= Pi[t] - cap[t] for t in T))
    grid = gp.quicksum((d0.energy_price[t] + disc * d0.import_tariff) * Pi[t]
                       - (d0.energy_price[t] - disc * d0.export_tariff) * Pe[t] for t in T)
    m.setObjective(gp.quicksum(mm.pv_cost + mm.disutility for mm in mms.values()) + grid
                   + c.penalty_DKK_per_kWh * gp.quicksum(Pc[t] for t in T), GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError("optimistic tie-break LP not optimal")
    for cid, mm in mms.items():
        e = mm.extract(duals=False)
        sol[cid] = dict(imp=e["import"], exp=e["export"], pv=e["costs"]["pv"], dis=e["costs"]["disutility"])
    m.dispose()
    return sol


def evaluate_prices(com, x, scenarios, ref=None, tie="optimistic"):
    """Realized cost, cap exceedance, manager's budget and members' gains (vs R) of prices x on each scenario.
    Returns (per-scenario DataFrame, DataFrame of member gains Delta_i,s)."""
    x = np.asarray(x, float)
    c, d0 = com.contract, com.members[0]
    disc, cap, alpha, p = 1.0 - c.tariff_discount_ratio, np.asarray(c.capacity_limit_kW), c.penalty_DKK_per_kWh, d0.energy_price
    ref = ref if ref is not None else reference_costs_all(com, scenarios)
    rows, deltas = [], []
    for s, scen in enumerate(scenarios):
        ms_all = {m.consumer_id: scenario_member(m, scen) for m in com.members}
        sol = _respond(com, ms_all, x, tie)
        net = sum(v["imp"] - v["exp"] for v in sol.values())
        Pi_, Pe_ = np.maximum(net, 0), np.maximum(-net, 0)
        exc = np.maximum(Pi_ - cap, 0)
        grid = float(((p + disc * d0.import_tariff) * Pi_ - (p - disc * d0.export_tariff) * Pe_).sum())
        pen = alpha * float(exc.sum())
        pay = {cid: float((x * (v["imp"] - v["exp"])).sum()) for cid, v in sol.items()}
        mcost = {cid: v["pv"] + v["dis"] + pay[cid] for cid, v in sol.items()}
        delta = {cid: ref[s][cid] - mcost[cid] for cid in sol}
        rows.append(dict(scenario=s, cost=sum(v["pv"] + v["dis"] for v in sol.values()) + grid + pen,
                         grid=grid, penalty=pen, exceed_kWh=float(exc.sum()), exceed_hours=int((exc > 1e-6).sum()),
                         max_exceed_kW=float(exc.max()), peak_import_kW=float(Pi_.max()),
                         budget=sum(pay.values()) - grid - pen,
                         IR_violations=sum(d < -1e-6 for d in delta.values()),
                         IR_shortfall=-sum(min(d, 0) for d in delta.values())))
        deltas.append(delta)
    return pd.DataFrame(rows), pd.DataFrame(deltas)


def _cvar(v, level=0.9):
    v = np.sort(np.asarray(v, float))
    k = max(1, int(np.ceil((1 - level) * len(v))))
    return float(v[-k:].mean())


def summarize(df, delta, tol=1e-4):
    """Distribution metrics of one evaluation (costs in DKK)."""
    c, b = df["cost"].to_numpy(), df["budget"].to_numpy()
    return dict(cost_mean=c.mean(), cost_std=c.std(), cost_q05=np.quantile(c, .05), cost_q95=np.quantile(c, .95),
                cost_cvar90=_cvar(c), viol_freq=float((df.exceed_kWh > tol).mean()),
                exceed_mean_kWh=df.exceed_kWh.mean(), exceed_max_kWh=df.exceed_kWh.max(),
                budget_mean=b.mean(), budget_deficit_cvar90=_cvar(-b), budget_deficit_freq=float((b < -1e-3).mean()),
                IR_viol_freq=float((delta < -1e-6).to_numpy().mean()), IR_shortfall_mean=df.IR_shortfall.mean())