"""
Data center powered by a nuclear facility and a battery, with optional
sales of excess electricity to the grid (Pyomo ConcreteModel).

Goal: meet demand every hour at the lowest net cost
      (nuclear cost + startup cost - grid sales revenue).

Setup:  pip install pyomo highspy pandas openpyxl
Run:    python datacenter_concrete_model.py
Input:  datacenter_concrete_inputs.xlsx (same folder)
        To turn grid sales on or off, set allow_sales to 1 or 0
        in the "Parameters" sheet.
Output: datacenter_concrete_results.xlsx
"""
from pathlib import Path

import pandas as pd
import pyomo.environ as pyo

FOLDER = Path(__file__).resolve().parent
INPUT_FILE = FOLDER / "datacenter_concrete_inputs.xlsx"
OUTPUT_FILE = FOLDER / "datacenter_concrete_results.xlsx"

# =====================================================================
# 1. READ THE DATA FIRST: a concrete model needs its numbers right away
# =====================================================================
hourly = pd.read_excel(INPUT_FILE, sheet_name="Hourly")
if hourly[["Hour", "Demand_MW", "Sell_Price"]].isna().any().any():
    raise ValueError("The Hourly sheet has blank cells.")
if hourly["Hour"].duplicated().any():
    raise ValueError("The Hourly sheet has repeated hours.")
hourly = hourly.set_index("Hour")

# p["nuc_cost"], p["batt_power"], etc. look up values by name
p = pd.read_excel(INPUT_FILE, sheet_name="Parameters")
p = p.set_index("Parameter")["Value"].astype(float).to_dict()

# =====================================================================
# 2. BUILD THE MODEL: each line runs immediately, using the data above
# =====================================================================
model = pyo.ConcreteModel()

# --- Set -------------------------------------------------------------
model.T = pyo.Set(initialize=hourly.index.tolist(), ordered=True)    # hours

# --- Parameters ------------------------------------------------------
model.demand = pyo.Param(model.T, initialize=hourly["Demand_MW"].to_dict(),
                         within=pyo.NonNegativeReals)                # MW
model.sell_price = pyo.Param(model.T, initialize=hourly["Sell_Price"].to_dict(),
                             within=pyo.Reals)                       # $/MWh

model.nuc_output = pyo.Param(initialize=p["nuc_output"])             # MW when on
model.nuc_cost = pyo.Param(initialize=p["nuc_cost"])                 # $/MWh
model.startup_cost = pyo.Param(initialize=p["startup_cost"])         # $/startup
model.nuc_initially_on = pyo.Param(initialize=p["nuc_initially_on"],
                                   within=pyo.Binary)                # 1 = on

model.batt_capacity = pyo.Param(initialize=p["batt_capacity"])       # MWh
model.batt_power = pyo.Param(initialize=p["batt_power"])             # MW
model.charge_eff = pyo.Param(initialize=p["charge_eff"])             # 0 to 1
model.discharge_eff = pyo.Param(initialize=p["discharge_eff"])       # 0 to 1
model.batt_initial = pyo.Param(initialize=p["batt_initial"])         # MWh

model.allow_sales = pyo.Param(initialize=p["allow_sales"],
                              within=pyo.Binary)                     # 1 = yes
model.grid_limit = pyo.Param(initialize=p["grid_limit"])             # MW

# --- Variables (the solver chooses these) ----------------------------
model.on = pyo.Var(model.T, domain=pyo.Binary)                   # nuclear on?
model.start = pyo.Var(model.T, domain=pyo.Binary)                # started up?
model.charge = pyo.Var(model.T, domain=pyo.NonNegativeReals)     # MW
model.discharge = pyo.Var(model.T, domain=pyo.NonNegativeReals)  # MW
model.charging = pyo.Var(model.T, domain=pyo.Binary)             # 1 = charge mode
model.stored = pyo.Var(model.T, domain=pyo.NonNegativeReals)     # MWh, end of hour
model.sell = pyo.Var(model.T, domain=pyo.NonNegativeReals)       # MW sold to grid
model.surplus = pyo.Var(model.T, domain=pyo.NonNegativeReals)    # MW unused


# --- Objective -------------------------------------------------------
# Each period is 1 hour, so MW and MWh per period are the same number.
def net_cost_rule(m):
    nuclear = sum(m.nuc_cost * m.nuc_output * m.on[t]
                  + m.startup_cost * m.start[t] for t in m.T)
    revenue = sum(m.sell_price[t] * m.sell[t] for t in m.T)
    return nuclear - revenue

model.net_cost = pyo.Objective(rule=net_cost_rule, sense=pyo.minimize)


# --- Constraints -----------------------------------------------------
# Supply = use, every hour. Nuclear output is all or nothing.
def power_balance_rule(m, t):
    return (m.nuc_output * m.on[t] + m.discharge[t]
            == m.demand[t] + m.charge[t] + m.sell[t] + m.surplus[t])

model.power_balance = pyo.Constraint(model.T, rule=power_balance_rule)


# Sales are capped by the grid connection, or by zero if allow_sales = 0
def sell_limit_rule(m, t):
    return m.sell[t] <= m.grid_limit * m.allow_sales

model.sell_limit = pyo.Constraint(model.T, rule=sell_limit_rule)


# Energy stored now = energy stored before + charged - discharged
def storage_rule(m, t):
    before = m.batt_initial if t == m.T.first() else m.stored[m.T.prev(t)]
    return m.stored[t] == (before + m.charge_eff * m.charge[t]
                           - m.discharge[t] / m.discharge_eff)

model.storage = pyo.Constraint(model.T, rule=storage_rule)


def capacity_rule(m, t):
    return m.stored[t] <= m.batt_capacity

model.capacity = pyo.Constraint(model.T, rule=capacity_rule)


# Power limits; the battery cannot charge and discharge in the same hour
def charge_limit_rule(m, t):
    return m.charge[t] <= m.batt_power * m.charging[t]

model.charge_limit = pyo.Constraint(model.T, rule=charge_limit_rule)


def discharge_limit_rule(m, t):
    return m.discharge[t] <= m.batt_power * (1 - m.charging[t])

model.discharge_limit = pyo.Constraint(model.T, rule=discharge_limit_rule)


# Finish with at least the starting energy, so the initial charge isn't "free"
def final_storage_rule(m):
    return m.stored[m.T.last()] >= m.batt_initial

model.final_storage = pyo.Constraint(rule=final_storage_rule)


# A startup happens when the plant is on now but was off the hour before
def startup_rule(m, t):
    before = m.nuc_initially_on if t == m.T.first() else m.on[m.T.prev(t)]
    return m.start[t] >= m.on[t] - before

model.startup = pyo.Constraint(model.T, rule=startup_rule)

# =====================================================================
# 3. SOLVE (no create_instance() needed: the model already has its data)
# =====================================================================
solver = pyo.SolverFactory("appsi_highs")
result = solver.solve(model, load_solutions=False)
status = result.solver.termination_condition
if status != pyo.TerminationCondition.optimal:
    raise SystemExit(f"No optimal solution found (status: {status}). If infeasible, "
                     "the plant and battery cannot cover the demand.")
solver.load_vars()              # copy the solution into the model

# =====================================================================
# 4. REPORT
# =====================================================================
v = pyo.value
table = pd.DataFrame([{
    "Hour": t,
    "Demand_MW": v(model.demand[t]),
    "Sell_Price": v(model.sell_price[t]),
    "Nuclear_MW": v(model.nuc_output) * round(v(model.on[t])),
    "Charge_MW": v(model.charge[t]),
    "Discharge_MW": v(model.discharge[t]),
    "Stored_MWh": v(model.stored[t]),
    "Sold_MW": v(model.sell[t]),
    "Surplus_MW": v(model.surplus[t]),
} for t in model.T]).round(2) + 0.0

revenue = sum(v(model.sell_price[t]) * v(model.sell[t]) for t in model.T)
net = v(model.net_cost)
print(table.to_string(index=False))
print(f"\nGrid sales allowed:   {'yes' if v(model.allow_sales) else 'no'}")
print(f"Nuclear cost:         ${net + revenue:,.2f}  (including startups)")
print(f"Grid sales revenue:   ${revenue:,.2f}")
print(f"Net cost:             ${net:,.2f}")
print(f"Hours nuclear is on:  {sum(round(v(model.on[t])) for t in model.T)} of {len(model.T)}")

table.to_excel(OUTPUT_FILE, index=False)
print(f"\nSaved {OUTPUT_FILE.name}")
