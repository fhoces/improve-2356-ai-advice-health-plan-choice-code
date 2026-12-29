"""Tests T1 to T6 of log/frozen.txt on made-up files, against the generator's own manifest, and T7 (added at the
second check): the gain with expected values equals that of a second code path, test/oracle.py, within one cent.

Usage: python3 test/test_build.py <made-up folder> [--tol 120] [--out out/tests.tsv]
Tolerance in dollars for T5 and T6: 40 at full size, 120 at one tenth (frozen).
No printed value of the paper is used here.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
import pipeline as P  # noqa: E402
import oracle as O  # noqa: E402

SETTINGS = os.path.join(HERE, "..", "code", "settings.json")


def run_case(folder, overrides=None, **kw):
    s = P.load_settings(SETTINGS)
    s.update(overrides or {})
    inp = P.read_inputs(folder)
    return P.run(inp, s, **kw)


def evaluate(r_exp, r_draw, man, tol, oracle_gain=None):
    """Return a list of (test, passed, detail)."""
    out = []
    for y in ("2015", "2017"):
        c = r_exp["counts"].get(int(y), {})
        m = man["years"][y]
        got = (c.get("enrollees_filtered"), c.get("enrollees_estimation"), c.get("rows_estimation"))
        want = (m["enrollees_eligible"], m["enrollees_estimation"], m["rows_estimation"])
        out.append((f"T1 counts {y} (filtered, estimation enrollees, rows)", got == want, f"got {got} want {want}"))
    bad = [n for n, g, w, ok in r_exp["checks"] if not ok]
    out.append(("T2 checks K1-K4 pass", not bad, "failed: " + "; ".join(bad) if bad else "all passed"))
    worst = 0.0
    for y in ("2015", "2017"):
        f = r_exp["fits"].get(int(y))
        if f is None:
            out.append((f"T3 coefficients {y}", False, "no fit"))
            continue
        t = man["true"][y]
        z = [abs(b - t[n]) / se for n, b, se in zip(f["names"], f["b"], f["se"])]
        worst = max(z)
        out.append((f"T3 coefficients {y} within 4 SE of truth", worst < 4, f"largest |z| {worst:.2f}"))
    for y in ("2015", "2017"):
        got = r_exp["table4"].get(f"{y} Actual", {}).get("mean", float("nan"))
        want = man["years"][y]["actual_mean_error"]
        out.append((f"T4 actual mean choice error {y}", abs(got - want) < 0.01, f"got {got:.2f} want {want:.2f}"))
    g = r_exp["main"]
    out.append(("T5 gain (expected) vs generator's true gain", abs(g - man["gain_true"]) < tol,
                f"got {g:.2f} want {man['gain_true']:.2f} tol {tol}"))
    gd = r_draw["main"]
    out.append(("T6 gain (draws) vs gain (expected)", abs(gd - g) < tol, f"draws {gd:.2f} expected {g:.2f} tol {tol}"))
    if oracle_gain is not None:
        out.append(("T7 gain (expected) vs second code path test/oracle.py", abs(g - oracle_gain) < 0.01,
                    f"got {g:.2f} oracle {oracle_gain:.2f}"))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--tol", type=float, default=120.0)
    a.add_argument("--out", default=None)
    args = a.parse_args()
    with open(os.path.join(args.folder, "MANIFEST.json")) as f:
        man = json.load(f)
    r_exp = run_case(args.folder, {"sim_method": "expected"})
    r_draw = run_case(args.folder, {"sim_method": "draws"})
    res = evaluate(r_exp, r_draw, man, args.tol, O.gain_expected(args.folder))
    lines = [f"{'PASSED' if ok else 'FAILED'}\t{n}\t{d}" for n, ok, d in res]
    print("\n".join(lines))
    if args.out:
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit(0 if all(ok for _, ok, _ in res) else 1)


if __name__ == "__main__":
    main()
