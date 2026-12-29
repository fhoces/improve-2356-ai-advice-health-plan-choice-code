# Improvement of "Managing intelligence: Skilled experts and AI in markets for complex products" (Gruber, Handel, Kina and Kolstad)

NBER working paper 27038, 2020, https://www.nber.org/papers/w27038

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written by the
census project from the paper, that goes from records of the kind the paper describes (enrollees, their calls and agents, the plans each
could choose, premiums and the predicted out-of-pocket costs of the AI tool) through the conditional logit of plan choice estimated for 2015
and for 2017, and the simulation of 2017 choices under the 2015 estimates, to the money left on the table and the gain per person. The
records are private, so the code has run only on made-up files and the paper's 278 dollars is not computed. Choices the paper leaves open are
named switches in `improved/code/settings.json`. Everything is in `improved/`. It holds none of the authors' files.

## Where to get the original materials

- **The paper**: https://www.nber.org/papers/w27038.
- **The data**: provided to the authors by the firm Picwell; not published.

## Running

Python 3 with numpy and pandas. From `improved/`:

    python3 test/make_madeup.py inputs/madeup_full --scale 1.0
    python3 code/run_all.py inputs/madeup_full --out out
    python3 test/test_build.py inputs/madeup_full --tol 40
    python3 test/make_madeup.py inputs/madeup_small --scale 0.1
    python3 test/planted.py inputs/madeup_small --tol 120

The made-up files (about 21 MB) are rebuilt byte for byte from the generator's seed and are not stored here.
