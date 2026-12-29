"""A second code path for the main output, apart from code/pipeline.py (added at the second check, 29 December 2026).

Written by the second checker from the paper and the frozen note, before reading code/pipeline.py. It reads the raw
files, applies the default switches only (years 2015 and 2017, ages 64 to 90 inclusive, MA-PD, own choice set,
primary specification, normal risk penalty, HMO-POS as HMO, blank rows dropped, cheapest over the full own set,
estimation sample), fits its own conditional logit by year and returns the gain with expected values
(mean over 2017 enrollees of the probability-weighted choice error under the 2015 estimates, minus the actual error).
Test T7 asks that it equal the pipeline's gain (sim_method expected) within one cent. It needs no printed value and no
manifest, so it also catches an error in the counterfactual step that leaves counts and actual errors unchanged
(the set not held fixed at 2017, a wrong weight in the mean), which T5's band can let through.
"""
import numpy as np
import pandas as pd

GAMMA = 4e-4
KEY = ["year", "enrollee_id"]
X = ["x_prem", "x_oop", "x_ded", "x_moop", "x_risk", "x_av", "x_net", "x_PPO", "x_Other",
     "x_Aetna", "x_Blue", "x_Humana", "x_Kaiser", "x_United"]
PTYPE = {"HMO": "HMO", "HMO-POS": "HMO", "Local PPO": "PPO", "Regional PPO": "PPO", "PPO": "PPO",
         "PFFS": "Other", "Cost": "Other"}


def _brand(c):
    for k in ["Aetna", "Blue", "Humana", "Kaiser", "United"]:
        if k in c:
            return k
    return "Regional"


def _sets(folder):
    enr = pd.read_csv(f"{folder}/enrollees.csv.gz")
    app = pd.read_csv(f"{folder}/appointments.csv.gz")
    ps = pd.read_csv(f"{folder}/plan_sets.csv.gz")
    enr = enr[enr.year.isin([2015, 2017]) & enr.age.between(64, 90) & (enr.product_type == "MA-PD")]
    e = enr[KEY].merge(app[KEY + ["enrolled_plan_id"]], on=KEY, how="inner")
    ps = ps.merge(e, on=KEY, how="inner")
    ps["chosen"] = (ps.plan_id == ps.enrolled_plan_id).astype(int)
    ps["pt"] = ps.plan_type.map(PTYPE)
    if ps.pt.isna().any():
        raise ValueError("unknown plan type")
    ps["br"] = ps.carrier.map(_brand)
    ps["cost"] = 12 * ps.monthly_premium + ps.oop_mean
    ps["x_prem"] = 12 * ps.monthly_premium / 100
    ps["x_oop"] = ps.oop_mean / 100
    ps["x_ded"] = ps.deductible / 100
    ps["x_moop"] = ps.max_oop / 100
    ps["x_risk"] = GAMMA / 2 * ps.oop_var / 100
    ps["x_av"] = ps.actuarial_value
    ps["x_net"] = ps.network_coverage
    for t in ["PPO", "Other"]:
        ps["x_" + t] = (ps.pt == t).astype(float)
    for b in ["Aetna", "Blue", "Humana", "Kaiser", "United"]:
        ps["x_" + b] = (ps.br == b).astype(float)
    ps["mincost"] = ps.groupby(KEY).cost.transform("min")
    ps = ps[ps.groupby(KEY).chosen.transform("sum") == 1]
    est = ps.dropna(subset=X).copy()
    g = est.groupby(KEY)
    return est[(g.chosen.transform("sum") == 1) & (g.chosen.transform("size") >= 2)]


def _probs(df, b):
    gid = df.groupby(KEY).ngroup().to_numpy()
    v = df[X].to_numpy(float) @ b
    v = v - pd.Series(v).groupby(gid).transform("max").to_numpy()
    ev = np.exp(v)
    return gid, ev / np.bincount(gid, ev)[gid]


def _fit(df):
    Xm = df[X].to_numpy(float)
    y = df.chosen.to_numpy(float)
    b = np.zeros(len(X))
    for _ in range(100):
        gid, p = _probs(df, b)
        xbar = np.stack([np.bincount(gid, p * Xm[:, j]) for j in range(len(X))], 1)[gid]
        d = Xm - xbar
        grad = (d * (y - p)[:, None]).sum(0)
        if np.abs(grad).max() < 1e-7:
            break
        H = -(d * p[:, None]).T @ d
        b = b - np.linalg.solve(H, grad)
    return b


def gain_expected(folder):
    est = _sets(folder).sort_values(KEY + ["plan_id"]).reset_index(drop=True)
    b15 = _fit(est[est.year == 2015].reset_index(drop=True))
    s17 = est[est.year == 2017].reset_index(drop=True)
    gid, p = _probs(s17, b15)
    err = (s17.cost - s17.mincost).to_numpy()
    sim = np.bincount(gid, p * err)
    act = np.bincount(gid, err * s17.chosen.to_numpy())
    return float((sim - act).mean())


if __name__ == "__main__":
    import sys
    print(f"{gain_expected(sys.argv[1]):.2f}")
