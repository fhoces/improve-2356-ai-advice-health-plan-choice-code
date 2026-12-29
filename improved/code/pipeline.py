"""Chain of the main output of study 2356, written from the paper (NBER Working Paper 27038, April 2020).

Records (enrollees, appointments, agents, plan sets with the vendor's predicted out-of-pocket cost) -> filters ->
choice sets -> variables of equation 6 -> conditional logit by year (2015, 2017) -> 2017 choices simulated under the
2015 and the 2017 estimates on the 2017 plan sets -> money left on the table -> gain per person (Table 4).
Our code, never run on the authors' data. Every open choice is read from settings.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

FILES = ["enrollees", "appointments", "agents", "plan_sets"]
MODEL_COLS = {"primary": ["prem", "oop", "ded", "moop", "risk", "av", "net"],
              "simplified": ["prem", "oop", "net"]}
DUMMIES = ["PPO", "Other", "Aetna", "Blue", "Humana", "Kaiser", "United"]


def load_settings(path):
    with open(path) as f:
        s = json.load(f)
    return {k: v["value"] for k, v in s.items() if not k.startswith("_")}


def read_inputs(folder):
    out = {}
    for name in FILES:
        for ext in (".csv.gz", ".csv"):
            p = os.path.join(folder, name + ext)
            if os.path.exists(p):
                out[name] = pd.read_csv(p, dtype={"plan_id": str, "enrolled_plan_id": str, "zip": str})
                break
        else:
            sys.exit(f"STOP: input file {name}.csv(.gz) is missing in {folder}")
    return out


# ---------------------------------------------------------------- filters and choice sets
def filter_enrollees(enr, s):
    """Years, ages and product (page 8, footnote 8)."""
    keep = enr["year"].isin(s["years"]) & enr["age"].between(s["age_min"], s["age_max"]) \
        & (enr["product_type"] == s["product"])
    return enr[keep]


def attach_choices(ps, app, keys=("year", "enrollee_id")):
    """Mark the enrolled plan in each enrollee's own set. Ids are unique within a year only."""
    a = app[list(keys) + ["enrolled_plan_id"]]
    d = ps.merge(a, on=list(keys), how="inner")
    d["chosen"] = (d["plan_id"] == d["enrolled_plan_id"]).astype(int)
    return d.drop(columns="enrolled_plan_id")


def choice_sets(inp, s, attach=attach_choices):
    enr = filter_enrollees(inp["enrollees"], s)
    ps = inp["plan_sets"].merge(enr[["year", "enrollee_id", "age", "product_type"]], on=["year", "enrollee_id"],
                                how="inner")
    d = attach(ps, inp["appointments"])
    d = d.sort_values(["year", "enrollee_id", "plan_id"]).reset_index(drop=True)
    counts = {int(y): {"enrollees_filtered": int((enr["year"] == y).sum())} for y in s["years"]}
    nch = d.groupby(["year", "enrollee_id"])["chosen"].transform("sum")
    integrity = {"duplicate_rows": int(d.duplicated(["year", "enrollee_id", "plan_id"]).sum()),
                 "enrollees_with_several_chosen": int(d.loc[nch > 1, ["year", "enrollee_id"]].drop_duplicates().shape[0])}
    for y in s["years"]:
        g = d[d["year"] == y]
        counts[int(y)]["enrollees_with_set"] = int(g["enrollee_id"].nunique())
        counts[int(y)]["dropped_enrolled_plan_not_in_set"] = int(g.loc[nch[g.index] == 0, "enrollee_id"].nunique())
    d = d[nch >= 1].copy()   # enrollees with no enrolled plan in their own set are dropped and counted; >1 is an error (K1)
    d.attrs["integrity"] = integrity
    return d, counts


# ---------------------------------------------------------------- variables
def cost(d, s):
    """Expected total cost: annual premium + E(OOP) (RealCost, page 12; choice error, page 29)."""
    return s["premium_months"] * d["monthly_premium"] + d["oop_mean"]


def add_variables(d, s):
    u = s["money_unit"]
    d["prem"] = s["premium_months"] * d["monthly_premium"] / u
    d["oop"] = d["oop_mean"] / u
    d["ded"] = d["deductible"] / u
    d["moop"] = d["max_oop"] / u
    if s["risk_penalty"] == "normal_approx":
        d["risk"] = s["gamma"] / 2 * d["oop_var"] / u
    elif s["risk_penalty"] == "vendor_column":
        c = s["risk_penalty_column"]
        if c not in d.columns:
            sys.exit(f"STOP: risk_penalty is vendor_column but column {c} is not in plan_sets")
        d["risk"] = d[c] / u
    else:
        sys.exit("STOP: unknown risk_penalty " + str(s["risk_penalty"]))
    d["av"] = d["actuarial_value"]
    d["net"] = d["network_coverage"]
    t = d["plan_type"].map({"HMO": "HMO", "HMO-POS": s["hmo_pos"], "Local PPO": "PPO", "Regional PPO": "PPO",
                            "PPO": "PPO"}).fillna("Other")
    d["PPO"] = (t == "PPO").astype(float)
    d["Other"] = (t == "Other").astype(float)
    for b in ["Aetna", "Blue", "Humana", "Kaiser", "United"]:
        d[b] = 0.0
    for key, b in s["brand_keys"].items():
        d.loc[d["carrier"].str.contains(key, regex=False), b] = 1.0
    d["cost"] = cost(d, s)
    d["min_cost_full"] = d.groupby(["year", "enrollee_id"])["cost"].transform("min")
    return d


def estimation_rows(d, s):
    """Rows used by the logit of one year (S5)."""
    cols = MODEL_COLS[s["spec"]]
    bad = d[cols].isna().any(axis=1)
    key = ["year", "enrollee_id"]
    if s["missing"] == "drop_enrollee":
        anybad = bad.groupby([d["year"], d["enrollee_id"]]).transform("any")
        e = d[~anybad].copy()
    elif s["missing"] == "casewise_rows":
        e = d[~bad].copy()
    else:
        sys.exit("STOP: unknown missing rule " + str(s["missing"]))
    g = e.groupby(key)["chosen"]
    ok = (g.transform("sum") == 1) & (g.transform("size") >= 2)
    e = e[ok].copy()
    e["min_cost_kept"] = e.groupby(key)["cost"].transform("min")
    return e.reset_index(drop=True)


def choice_error(e, s):
    ref = e["min_cost_full"] if s["cheapest_over"] == "full_set" else e["min_cost_kept"]
    return (e["cost"] - ref).to_numpy()


# ---------------------------------------------------------------- conditional logit
def design(e, s, names=None):
    cols = MODEL_COLS[s["spec"]] + DUMMIES
    if names is None:
        names = [c for c in cols if e[c].std() > 0]     # a dummy that never varies is not identified
    return e[names].to_numpy(dtype=float), names


def group_starts(e):
    key = e["year"].astype(np.int64) * 10_000_000 + e["enrollee_id"].astype(np.int64)
    k = key.to_numpy()
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    gid = np.cumsum(np.r_[True, k[1:] != k[:-1]]) - 1
    return starts, gid


def probs(X, b, starts, gid):
    v = X @ b
    vmax = np.maximum.reduceat(v, starts)
    w = np.exp(v - vmax[gid])
    return w / np.add.reduceat(w, starts)[gid]


def clogit(X, y, starts, gid, tol=1e-6, maxit=100):
    b = np.zeros(X.shape[1])
    ll_old = -np.inf
    for it in range(maxit):
        p = probs(X, b, starts, gid)
        ll = float(np.sum(y * np.log(p)))
        grad = X.T @ (y - p)
        m = np.add.reduceat(p[:, None] * X, starts)
        H = -(X.T @ (p[:, None] * X) - m.T @ m)
        if np.max(np.abs(grad)) < tol:
            break
        step = np.linalg.solve(H, grad)
        lam = 1.0
        while True:
            bn = b - lam * step
            lln = float(np.sum(y * np.log(probs(X, bn, starts, gid))))
            if lln >= ll - 1e-12 or lam < 1e-6:
                break
            lam /= 2
        b = bn
        ll_old = ll
    p = probs(X, b, starts, gid)
    grad = X.T @ (y - p)
    m = np.add.reduceat(p[:, None] * X, starts)
    H = -(X.T @ (p[:, None] * X) - m.T @ m)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return dict(b=b, se=se, ll=float(np.sum(y * np.log(p))), grad_max=float(np.max(np.abs(grad))), iters=it)


# ---------------------------------------------------------------- simulation and Table 4
def simulate(p, err, starts, gid, s, rng):
    """Per-enrollee simulated choice error (S1, S2)."""
    if s["sim_method"] == "expected":
        return np.add.reduceat(p * err, starts)
    if s["sim_method"] == "draws":
        n_g = len(starts)
        cum = np.cumsum(p)
        base = np.r_[0.0, cum][starts]           # cumulative mass before each group
        out = np.zeros(n_g)
        ends = np.r_[starts[1:], len(p)]
        for _ in range(int(s["n_draws"])):
            u = rng.random(n_g)
            target = base + u * (cum[ends - 1] - base)
            idx = np.searchsorted(cum, target, side="left")
            idx = np.clip(idx, starts, ends - 1)
            out += err[idx]
        return out / int(s["n_draws"])
    sys.exit("STOP: unknown sim_method " + str(s["sim_method"]))


def summarize(x, agg="mean"):
    x = np.asarray(x, dtype=float)
    r = {"mean": float(np.mean(x)) if agg == "mean" else float(np.median(x))}
    for q in (10, 25, 50, 75, 90):
        r[f"p{q}"] = float(np.percentile(x, q))
    r["n"] = int(len(x))
    return r


def run(inp, s, agg="mean", attach=attach_choices, swap_estimates=False):
    d, counts = choice_sets(inp, s, attach=attach)
    integ = dict(d.attrs.get("integrity", {}))
    d = add_variables(d, s)
    fits, est = {}, {}
    for y in s["years"]:
        e = estimation_rows(d[d["year"] == y], s)
        X, nm = design(e, s)
        starts, gid = group_starts(e)
        f = clogit(X, e["chosen"].to_numpy(dtype=float), starts, gid)
        fits[int(y)] = dict(f, names=nm)
        est[int(y)] = (e, X, starts, gid)
        counts[int(y)]["enrollees_estimation"] = int(len(starts))
        counts[int(y)]["rows_estimation"] = int(len(e))
    y0, y1 = s["years"]
    if fits[y0]["names"] != fits[y1]["names"]:
        sys.exit("STOP: a plan type or brand is identified in one year and not the other (S11)")
    rng = np.random.default_rng(s["seed"])
    tab = {}
    act = {}
    for y in s["years"]:
        e, X, starts, gid = est[y]
        err = choice_error(e, s)
        if s["mlt_sample"] == "all_filtered":
            dd = d[(d["year"] == y) & (d["chosen"] == 1)]
            ref = dd["min_cost_full"]
            act[y] = (dd["cost"] - ref).to_numpy()
        else:
            act[y] = err[e["chosen"].to_numpy() == 1]
        tab[f"{y} Actual"] = summarize(act[y], agg)
    e, X, starts, gid = est[y1]
    err = choice_error(e, s)
    b_pre = fits[y1]["b"] if swap_estimates else fits[y0]["b"]
    sim_pre = simulate(probs(X, b_pre, starts, gid), err, starts, gid, s, rng)
    sim_own = simulate(probs(X, fits[y1]["b"], starts, gid), err, starts, gid, s, rng)
    sim_own_exp = np.add.reduceat(probs(X, fits[y1]["b"], starts, gid) * err, starts)
    tab[f"{y1} Error w/ {y0} Sim. demand"] = summarize(sim_pre, agg)
    tab[f"{y1} Error w/ {y1} Sim. demand"] = summarize(sim_own, agg)
    act1 = err[e["chosen"].to_numpy() == 1]
    tab[f"{y0} Act. - {y1} Act."] = {"mean": tab[f"{y0} Actual"]["mean"] - tab[f"{y1} Actual"]["mean"]}
    tab[f"{y0} Sim. - {y1} Act."] = dict(summarize(sim_pre - act1, agg),
                                         mean=tab[f"{y1} Error w/ {y0} Sim. demand"]["mean"] - tab[f"{y1} Actual"]["mean"])
    tab[f"{y1} Sim. - {y1} Act."] = dict(summarize(sim_own - act1, agg),
                                         mean=tab[f"{y1} Error w/ {y1} Sim. demand"]["mean"] - tab[f"{y1} Actual"]["mean"])
    checks = make_checks(d, s, fits, float(np.mean(sim_own_exp) - np.mean(act1)), counts, integ)
    return dict(table4=tab, fits=fits, counts=counts, checks=checks,
                main=tab[f"{y0} Sim. - {y1} Act."]["mean"])


def make_checks(d, s, fits, identity_gap, counts, integ):
    c = []
    bad = integ.get("duplicate_rows", 0) + integ.get("enrollees_with_several_chosen", 0)
    c.append(("K1 one chosen row per enrollee and no duplicate rows (duplicates + several chosen)", bad, 0, bad == 0))
    yrs = sorted(int(y) for y in d["year"].unique())
    c.append(("K2 years in analysis", yrs, list(s["years"]), yrs == sorted(s["years"])))
    ages = [int(d["age"].min()), int(d["age"].max())]
    c.append(("K2 age range in analysis", ages, [s["age_min"], s["age_max"]],
              s["age_min"] <= ages[0] and ages[1] <= s["age_max"]))
    prods = sorted(d["product_type"].unique().tolist())
    c.append(("K2 products in analysis", prods, [s["product"]], prods == [s["product"]]))
    for y, f in fits.items():
        c.append((f"K3 logit converged {y} (max gradient)", f["grad_max"], 1e-6, f["grad_max"] < 1e-6))
    c.append(("K4 score identity: 2017 expected sim under 2017 estimates minus actual ($)", identity_gap, 1.0,
              abs(identity_gap) < 1.0))
    return c
