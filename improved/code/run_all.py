"""One command for the whole chain of study 2356 (our code, never run on the authors' data).

Usage: python3 code/run_all.py <inputs folder> [--out out] [--settings code/settings.json] [--set key=value ...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("inputs")
    a.add_argument("--out", default="out")
    a.add_argument("--settings", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json"))
    a.add_argument("--set", action="append", default=[], help="override a switch, e.g. sim_method=expected")
    args = a.parse_args(argv)
    if not os.path.isdir(args.inputs):
        sys.exit(f"STOP: inputs folder {args.inputs} not found")
    s = P.load_settings(args.settings)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in s:
            sys.exit(f"STOP: unknown switch {k}")
        s[k] = json.loads(v) if v[:1] in "[{0123456789-" else v
    inp = P.read_inputs(args.inputs)
    r = P.run(inp, s)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "table4.tsv"), "w") as f:
        f.write("row\tmean\tp10\tp25\tp50\tp75\tp90\tn\n")
        for k, v in r["table4"].items():
            f.write(k + "\t" + "\t".join(f"{v[c]:.2f}" if c in v and c != "n" else str(v.get(c, "")) for c in
                                          ("mean", "p10", "p25", "p50", "p75", "p90", "n")) + "\n")
    with open(os.path.join(args.out, "table3.tsv"), "w") as f:
        f.write("year\tvariable\tcoef\tse\n")
        for y, fit in r["fits"].items():
            for n, b, se in zip(fit["names"], fit["b"], fit["se"]):
                f.write(f"{y}\t{n}\t{b:.5f}\t{se:.5f}\n")
            f.write(f"{y}\tlog_likelihood\t{fit['ll']:.3f}\t\n")
    with open(os.path.join(args.out, "checks.txt"), "w") as f:
        for name, got, want, ok in r["checks"]:
            f.write(f"{'PASSED' if ok else 'FAILED'}\t{name}\tgot {got}\twant {want}\n")
    with open(os.path.join(args.out, "counts.json"), "w") as f:
        json.dump(r["counts"], f, indent=1)
    with open(args.settings) as f:
        raw = json.load(f)
    with open(os.path.join(args.out, "choices.tsv"), "w") as f:
        f.write("switch\tvalue_used\toptions\tplace_in_paper\n")
        for k, v in raw.items():
            if k.startswith("_"):
                continue
            f.write(f"{k}\t{json.dumps(s[k])}\t{json.dumps(v.get('options', ''))}\t{v['place']}\n")
    with open(os.path.join(args.out, "main.txt"), "w") as f:
        f.write(f"gain per person (2015 Sim. - 2017 Act., mean, $): {r['main']:.2f}\n"
                "our code, never run on the authors' data\n")
    print(open(os.path.join(args.out, "main.txt")).read().strip())
    print(open(os.path.join(args.out, "checks.txt")).read().strip())
    return r


if __name__ == "__main__":
    main()
