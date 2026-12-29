"""Make made-up files shaped like the records the paper describes (study 2356).

Nothing here comes from the authors' data. Sizes are round numbers of the order the paper describes (about 30,000
enrollees and 800 agents a year, about 12 plans a choice set); no printed count is used. The true choice parameters are
made-up round numbers. They keep only the one pattern the paper states in words (premium weighted above out-of-pocket
cost in 2015, about equal in 2017); signs and sizes of the other weights are our own and do not follow Table 3.
(Second check, 29 December 2026: an earlier version used the printed counts and parameters shaped on Table 3, column 2,
which put the made-up gain near the printed one. Replaced; no test depends on the change.)

The manifest (MANIFEST.json) holds the generator's own truth: parameters, counts after the filters, and mean choice
errors computed here from the generator's arrays with pandas, a code path apart from code/pipeline.py.
The pipeline never reads the manifest; only test/ does.

Usage: python3 test/make_madeup.py <out_folder> [--scale 1.0] [--seed 2356]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

GAMMA = 4.0e-4
ELIGIBLE = {2015: 30000, 2016: 9000, 2017: 28000}   # made-up round sizes; 2016 lower, as the paper says in words
AGENTS = {2015: 800, 2016: 300, 2017: 700}
N_COUNTIES = 150

# made-up true parameters, money in $100, actuarial value and network coverage in percentage points
TRUE = {
    2015: dict(prem=-0.15, oop=-0.05, ded=-0.05, moop=-0.005, risk=-0.02, av=0.01, net=0.01,
               PPO=0.3, Other=-0.6, Aetna=0.2, Blue=-0.1, Humana=0.4, Kaiser=0.8, United=0.1),
    2016: dict(prem=-0.15, oop=-0.10, ded=-0.03, moop=-0.004, risk=-0.025, av=0.008, net=0.015,
               PPO=0.4, Other=-0.5, Aetna=0.05, Blue=0.05, Humana=0.25, Kaiser=1.0, United=0.2),
    2017: dict(prem=-0.15, oop=-0.15, ded=-0.01, moop=-0.002, risk=-0.03, av=0.005, net=0.02,
               PPO=0.5, Other=-0.4, Aetna=-0.1, Blue=0.2, Humana=0.1, Kaiser=1.2, United=0.3),
}
CARRIERS = ["Aetna", "Blue Cross Blue Shield", "Humana", "Kaiser Permanente", "UnitedHealthcare",
            "Valley Health Plan", "Coastal Senior Care", "Summit Medicare Plans", "Prairie Health"]
CARRIER_P = np.array([0.12, 0.15, 0.18, 0.0, 0.21, 0.09, 0.09, 0.08, 0.08])
TYPES = ["HMO", "HMO-POS", "Local PPO", "Regional PPO", "PFFS", "Cost"]
TYPE_P = np.array([0.535, 0.078, 0.23, 0.12, 0.03, 0.007])
BLANK_SHARE = {2015: 0.0015, 2016: 0.01, 2017: 0.025}   # share of (county, plan) with blank network coverage


def brand_of(c):
    for key, b in (("Aetna", "Aetna"), ("Blue", "Blue"), ("Humana", "Humana"), ("Kaiser", "Kaiser"),
                   ("United", "United")):
        if key in c:
            return b
    return "Regional"


def ptype_of(t):
    return {"HMO": "HMO", "HMO-POS": "HMO", "Local PPO": "PPO", "Regional PPO": "PPO"}.get(t, "Other")


def make(out, scale=1.0, seed=2356):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    kaiser_county = rng.random(N_COUNTIES) < 0.25
    menu_size = np.clip(np.round(rng.gamma(4.0, 2.9, N_COUNTIES)) + 2, 3, 30).astype(int)
    enr_all, app_all, ag_all, ps_all = [], [], [], []
    manifest = {"seed": seed, "scale": scale, "gamma": GAMMA, "true": {str(k): v for k, v in TRUE.items()},
                "years": {}}
    for year in (2015, 2016, 2017):
        # ---- plan menus by county
        plans = []
        for c in range(N_COUNTIES):
            m = menu_size[c] + int(rng.integers(-1, 2))
            p = CARRIER_P.copy()
            if kaiser_county[c]:
                p[3] = 0.15
            p = p / p.sum()
            for j in range(max(m, 3)):
                carrier = CARRIERS[rng.choice(len(CARRIERS), p=p)]
                ptype = TYPES[rng.choice(len(TYPES), p=TYPE_P)]
                prem = 0.0 if rng.random() < 0.33 else float(np.round(np.exp(rng.normal(4.0, 0.7)), 0))
                prem = min(prem, 260.0)
                av = float(np.clip(80 + prem / 12 + rng.normal(0, 4), 68, 97))
                ded = 0.0 if rng.random() < 0.5 else float(rng.choice([100, 150, 200, 250, 300, 360, 400]))
                moop = float(rng.choice([3400, 3900, 4500, 5000, 5900, 6700]))
                net = float(np.clip(rng.normal(55 if ptype_of(ptype) == "HMO" else 75, 15), 5, 100))
                blank = rng.random() < BLANK_SHARE[year]
                plans.append(dict(county=c, plan_id=f"H{1000 + c}-{j + 1:03d}", carrier=carrier, plan_type=ptype,
                                  monthly_premium=prem, deductible=ded, max_oop=moop,
                                  actuarial_value=round(av, 1), network_coverage=np.nan if blank else round(net, 1)))
        plans = pd.DataFrame(plans)

        # ---- enrollees: eligible MA-PD 64-90, plus records the filters must remove
        n_el = int(round(ELIGIBLE[year] * scale))
        n_age = int(round(n_el * 0.05))
        n_ma = int(round(n_el * 0.07))
        n_other = int(round(n_el * 0.10))
        n = n_el + n_age + n_ma + n_other
        kind = np.array(["el"] * n_el + ["age"] * n_age + ["ma"] * n_ma + ["other"] * n_other)
        kind = kind[rng.permutation(n)]
        age = np.clip(np.round(rng.gamma(3.0, 2.6, n) + 63.4 + (1.5 if year == 2017 else 0)), 64, 90).astype(int)
        bad_age = kind == "age"
        age[bad_age] = np.where(rng.random(bad_age.sum()) < 0.5, rng.integers(60, 64, bad_age.sum()),
                                rng.integers(91, 97, bad_age.sum()))
        product = np.where(kind == "ma", "MA", "MA-PD")
        product = np.where(kind == "other", np.where(rng.random(n) < 0.5, "Medigap", "Part D"), product)
        county = rng.integers(0, N_COUNTIES, n)
        ndrug = rng.poisson(3.6 if year == 2015 else 3.3, n)
        drugs = [";".join(f"D{int(x):05d}" for x in rng.integers(0, 40000, k)) for k in ndrug]
        sex = np.where(rng.random(n) < 0.55, "F", "M")
        eid = np.arange(1, n + 1)            # ids restart each year: unique within a year only
        spend = np.exp(rng.normal(8.6 + 0.02 * (age - 70) + 0.08 * ndrug, 0.7))
        enr = pd.DataFrame(dict(year=year, enrollee_id=eid, age=age, sex=sex, zip=[f"9{c:03d}{z}" for c, z in
                                zip(county, rng.integers(0, 10, n))], county=county, drugs=drugs,
                                product_type=product))
        enr_all.append(enr)

        # ---- agents and appointments
        n_ag = int(round(AGENTS[year] * scale)) or 1
        ag = pd.DataFrame(dict(year=year, agent_id=[f"A{k:04d}" for k in rng.choice(2000, n_ag, replace=False)],
                               years_experience=np.clip(np.round(rng.gamma(1.5, 2.2, n_ag)), 0, 20).astype(int)))
        ag_all.append(ag)

        # ---- plan sets for MA and MA-PD enrollees: own set = county menu minus a few plans
        has_set = np.isin(product, ["MA", "MA-PD"])
        by_c = {c: g for c, g in plans.groupby("county")}
        rows = []
        for k in np.flatnonzero(has_set):
            g = by_c[county[k]]
            keep = rng.random(len(g)) > 0.08
            if keep.sum() < 2:
                keep[:2] = True
            gg = g[keep]
            base = spend[k]
            share = (1 - gg["actuarial_value"].to_numpy() / 100) * rng.uniform(0.8, 1.2, len(gg))
            oop = np.minimum(gg["deductible"].to_numpy() + share * base, gg["max_oop"].to_numpy())
            var = (0.9 * oop) ** 2 * rng.uniform(0.6, 1.4, len(gg))
            rows.append(pd.DataFrame(dict(year=year, enrollee_id=eid[k], plan_id=gg["plan_id"].to_numpy(),
                                          carrier=gg["carrier"].to_numpy(), plan_type=gg["plan_type"].to_numpy(),
                                          monthly_premium=gg["monthly_premium"].to_numpy(),
                                          deductible=gg["deductible"].to_numpy(), max_oop=gg["max_oop"].to_numpy(),
                                          actuarial_value=gg["actuarial_value"].to_numpy(),
                                          network_coverage=gg["network_coverage"].to_numpy(),
                                          oop_mean=np.round(oop, 2), oop_var=np.round(var, 0))))
        ps = pd.concat(rows, ignore_index=True)

        # ---- true utilities and choices (generator's own construction of the variables)
        t = TRUE[year]
        brand = ps["carrier"].map(brand_of)
        pt = ps["plan_type"].map(ptype_of)
        risk = GAMMA / 2 * ps["oop_var"]
        net = ps["network_coverage"].fillna(ps.groupby("plan_id")["network_coverage"].transform("mean")).fillna(60)
        v = (t["prem"] * 12 * ps["monthly_premium"] / 100 + t["oop"] * ps["oop_mean"] / 100
             + t["ded"] * ps["deductible"] / 100 + t["moop"] * ps["max_oop"] / 100 + t["risk"] * risk / 100
             + t["av"] * ps["actuarial_value"] + t["net"] * net
             + t["PPO"] * (pt == "PPO") + t["Other"] * (pt == "Other")
             + sum(t[b] * (brand == b) for b in ("Aetna", "Blue", "Humana", "Kaiser", "United")))
        u = v + rng.gumbel(size=len(ps))
        ps["_u"] = u.to_numpy()
        ps["_v"] = v.to_numpy()
        chosen = ps.loc[ps.groupby("enrollee_id")["_u"].idxmax(), ["enrollee_id", "plan_id"]]
        chosen_map = dict(zip(chosen["enrollee_id"], chosen["plan_id"]))
        enrolled = []
        n_bad = 0
        for k in range(n):
            if has_set[k]:
                pid = chosen_map[eid[k]]
                if kind[k] == "el" and rng.random() < 0.0015:     # data error: plan not in own set
                    pid = f"H{1000 + (county[k] + 7) % N_COUNTIES}-099"
                    n_bad += 1
                enrolled.append(pid)
            else:
                enrolled.append(("MG-" if product[k] == "Medigap" else "S") + f"{int(rng.integers(1000, 9999))}")
        ncalls = 1 + (rng.random(n) < 0.2) * rng.integers(1, 3, n)
        app = pd.DataFrame(dict(year=year, enrollee_id=eid, agent_id=ag["agent_id"].to_numpy()[rng.integers(0, n_ag, n)],
                                n_calls=ncalls, call_minutes=np.round(rng.gamma(2.0, 27 if year == 2015 else 22, n), 1),
                                enrolled_plan_id=enrolled))
        app_all.append(app)

        # ---- manifest truth with the default switches, by pandas on the generator's arrays
        el_ids = set(eid[kind == "el"])
        m = {"enrollees_eligible": int(n_el), "bad_enrolled_plan": int(n_bad)}
        e = ps[ps["enrollee_id"].isin(el_ids)].copy()
        e["enrolled"] = e["enrollee_id"].map(dict(zip(app["enrollee_id"], app["enrolled_plan_id"])))
        e["is_chosen"] = e["plan_id"] == e["enrolled"]
        e["cost"] = 12 * e["monthly_premium"] + e["oop_mean"]
        e["err"] = e["cost"] - e.groupby("enrollee_id")["cost"].transform("min")      # cheapest over full own set
        kept = e[e["network_coverage"].notna()].copy()
        ok = kept.groupby("enrollee_id").agg(nch=("is_chosen", "sum"), nrow=("is_chosen", "size"))
        ok_ids = set(ok.index[(ok["nch"] == 1) & (ok["nrow"] >= 2)])
        est = kept[kept["enrollee_id"].isin(ok_ids)].copy()
        m["enrollees_estimation"] = len(ok_ids)
        m["rows_estimation"] = int(len(est))
        m["actual_mean_error"] = float(est.loc[est["is_chosen"], "err"].mean())
        manifest["years"][str(year)] = m
        manifest["years"][str(year)]["_est"] = est[["enrollee_id", "plan_id", "err"]]   # used below for the gain
        ps.drop(columns=["_u", "_v"], inplace=True)
        ps_all.append(ps)

    # ---- oracle gain with the TRUE 2015 parameters on the 2017 estimation sample (expected values)
    ps17 = ps_all[2]
    est17 = manifest["years"]["2017"].pop("_est")
    for y in ("2015", "2016"):
        manifest["years"][y].pop("_est")
    d = est17.merge(ps17, on=["enrollee_id", "plan_id"], how="left")
    for yname, t in (("2015", TRUE[2015]), ("2017", TRUE[2017])):
        brand = d["carrier"].map(brand_of)
        pt = d["plan_type"].map(ptype_of)
        v = (t["prem"] * 12 * d["monthly_premium"] / 100 + t["oop"] * d["oop_mean"] / 100
             + t["ded"] * d["deductible"] / 100 + t["moop"] * d["max_oop"] / 100
             + t["risk"] * GAMMA / 2 * d["oop_var"] / 100 + t["av"] * d["actuarial_value"] + t["net"] * d["network_coverage"]
             + t["PPO"] * (pt == "PPO") + t["Other"] * (pt == "Other")
             + sum(t[b] * (brand == b) for b in ("Aetna", "Blue", "Humana", "Kaiser", "United")))
        w = np.exp(v - v.groupby(d["enrollee_id"]).transform("max"))
        p = w / w.groupby(d["enrollee_id"]).transform("sum")
        manifest[f"sim2017_true{yname}_mean_error"] = float((p * d["err"]).groupby(d["enrollee_id"]).sum().mean())
    manifest["gain_true"] = manifest["sim2017_true2015_mean_error"] - manifest["years"]["2017"]["actual_mean_error"]

    # ---- write files, sorted as an export would be (year, enrollee)
    pd.concat(enr_all).to_csv(os.path.join(out, "enrollees.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(app_all).to_csv(os.path.join(out, "appointments.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(ag_all).to_csv(os.path.join(out, "agents.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(ps_all).to_csv(os.path.join(out, "plan_sets.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.2f")
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--scale", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=2356)
    args = a.parse_args()
    man = make(args.out, args.scale, args.seed)
    print(json.dumps({k: v for k, v in man.items() if k != "true"}, indent=1))
