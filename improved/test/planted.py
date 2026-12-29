"""Planted errors P1 to P7 of log/frozen.txt, and P8 and P9 added at the second check (29 December 2026; both passed
T1 to T6 and are caught by T7). Each must fail at least one of the tests T1 to T7.

Each plant changes one step of a copy of the pipeline in memory (the files in code/ are not touched), runs the chain on
the small made-up files, and evaluates it with test_build.evaluate.
Usage: python3 test/planted.py <made-up folder> [--tol 120] [--out out/planted.tsv]
"""
import argparse
import contextlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import pipeline as P  # noqa: E402
import test_build as T  # noqa: E402
import inspect  # noqa: E402
import textwrap  # noqa: E402


@contextlib.contextmanager
def patched(name, new):
    old = getattr(P, name)
    setattr(P, name, new)
    try:
        yield
    finally:
        setattr(P, name, old)


def p1_county_menu(folder):
    """Wrong choice set: cheapest plan over the county's whole menu, not the enrollee's own rows."""
    orig_add = P.add_variables
    enr = P.read_inputs(folder)["enrollees"][["year", "enrollee_id", "county"]]

    def add(d, s):
        d = orig_add(d, s)
        d = d.merge(enr, on=["year", "enrollee_id"], how="left")
        menu = d.groupby(["year", "county", "plan_id"])["cost"].mean().groupby(["year", "county"]).min()
        d["min_cost_full"] = d["min_cost_full"].clip(upper=d.set_index(["year", "county"]).index.map(menu).to_numpy())
        return d.sort_values(["year", "enrollee_id", "plan_id"]).reset_index(drop=True)
    return patched("add_variables", add), {}


def p2_merge_key(folder):
    """Wrong merge key: appointments joined on enrollee_id only (ids repeat across years)."""
    return contextlib.nullcontext(), {"attach": lambda ps, app: P.attach_choices(ps, app, keys=("enrollee_id",))}


def p3_swap(folder):
    """Wrong year's estimates: the 2017 estimates used for the counterfactual."""
    return contextlib.nullcontext(), {"swap_estimates": True}


def p4_keep_2016(folder):
    """Wrong year kept: 2016 records pooled into the 2015 sample."""
    orig_read = P.read_inputs

    def read(f):
        inp = orig_read(f)
        for k in ("enrollees", "appointments", "plan_sets"):
            x = inp[k].copy()
            m = x["year"] == 2016
            x.loc[m, "enrollee_id"] = x.loc[m, "enrollee_id"] + 1_000_000
            x.loc[m, "year"] = 2015
            inp[k] = x
        return inp
    return patched("read_inputs", read), {}


def p5_monthly(folder):
    """Wrong cost definition: monthly premium not annualized."""
    return patched("cost", lambda d, s: d["monthly_premium"] + d["oop_mean"]), {}


def p6_risk_in_cost(folder):
    """Wrong cost definition: risk penalty added into the choice error."""
    return patched("cost", lambda d, s: s["premium_months"] * d["monthly_premium"] + d["oop_mean"]
                   + s["gamma"] / 2 * d["oop_var"]), {}


def p7_median(folder):
    """Wrong aggregation: median in place of mean."""
    return contextlib.nullcontext(), {"agg": "median"}


def _run_edited(*pairs):
    """A copy of pipeline.run with pieces of its source replaced (old, new, old, new, ...), compiled in the
    pipeline's own namespace."""
    src = textwrap.dedent(inspect.getsource(P.run))
    for old, new in zip(pairs[::2], pairs[1::2]):
        if old not in src:
            raise RuntimeError("planted edit does not apply: " + old)
        src = src.replace(old, new)
    ns = dict(vars(P))
    exec(compile(src, "planted_run", "exec"), ns)
    return patched("run", ns["run"])


def p8_set_not_fixed(folder):
    """Wrong choice set held fixed: the counterfactual with 2015 estimates run on the 2015 sets, not the 2017 ones."""
    old = "    sim_pre = simulate(probs(X, b_pre, starts, gid), err, starts, gid, s, rng)\n"
    new = ("    e0, X0, st0, gid0 = est[y0]\n"
           "    sim_pre = simulate(probs(X0, b_pre, st0, gid0), choice_error(e0, s), st0, gid0, s, rng)\n")
    old2 = "summarize(sim_pre - act1, agg)"
    new2 = "summarize(sim_pre[:len(act1)] - act1, agg)"
    return _run_edited(old, new, old2, new2), {}


def p9_rows_weight(folder):
    """Wrong weight: the gain averaged over plan rows (enrollees weighted by the size of their set)."""
    old = "    checks = make_checks("
    new = ("    tab[f\"{y0} Sim. - {y1} Act.\"][\"mean\"] = float(np.average(sim_pre - act1, "
           "weights=np.diff(np.r_[starts, len(e)])))\n    checks = make_checks(")
    return _run_edited(old, new), {}


PLANTS = [("P1 wrong choice set (county menu)", p1_county_menu), ("P2 wrong merge key", p2_merge_key),
          ("P3 wrong year's estimates", p3_swap), ("P4 2016 kept in 2015", p4_keep_2016),
          ("P5 monthly premium in cost", p5_monthly), ("P6 risk penalty in cost", p6_risk_in_cost),
          ("P7 median for mean", p7_median), ("P8 2017 sets not held fixed", p8_set_not_fixed),
          ("P9 gain weighted by set size", p9_rows_weight)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--tol", type=float, default=120.0)
    a.add_argument("--out", default=None)
    args = a.parse_args()
    with open(os.path.join(args.folder, "MANIFEST.json")) as f:
        man = json.load(f)
    oracle_gain = T.O.gain_expected(args.folder)
    lines, all_caught = [], True
    for name, make in PLANTS:
        ctx, kw = make(args.folder)
        with ctx:
            try:
                r_exp = T.run_case(args.folder, {"sim_method": "expected"}, **kw)
                r_draw = T.run_case(args.folder, {"sim_method": "draws"}, **kw)
                res = T.evaluate(r_exp, r_draw, man, args.tol, oracle_gain)
                failed = [n for n, ok, _ in res if not ok]
                detail = "; ".join(f"{n}: {d}" for n, ok, d in res if not ok)
            except SystemExit as e:          # a clear stop of the pipeline also counts as caught
                failed, detail = ["pipeline stop"], str(e)
        caught = bool(failed)
        all_caught &= caught
        lines.append(f"{'CAUGHT' if caught else 'MISSED'}\t{name}\t{len(failed)} tests failed\t{detail}")
        print(lines[-1], flush=True)
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main()
