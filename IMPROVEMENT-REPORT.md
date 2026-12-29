# Improvement report: Managing intelligence (AI advice to insurance agents and the $278 gain)

| | |
|---|---|
| Study | Managing Intelligence: Skilled Experts and AI in Markets for Complex Products |
| Authors | Jonathan Gruber, Benjamin R. Handel, Samuel H. Kina and Jonathan T. Kolstad, 2020 |
| Version used | NBER Working Paper 27038, April 2020, https://www.nber.org/papers/w27038 |
| Census score before | 3 of 7: method described in detail from the data to the main number; no code or data published |
| Census score after | 4 of 7: the full chain from the records the paper describes to the main number is written as code and tested on made-up files; the data are not public; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5 (build and second check), under the census project's improvement protocol |
| Cost | 6.24 dollars at API list prices: 3.02 for the searches, the code and its checks and 3.22 for the second check and this repository |

## 1. Summary
The authors published no code and no data, and the data belong to the firm that made the AI tool. This improvement adds code, written from the paper, that runs from the records the paper describes (enrollees, plan sets with the firm's predicted out-of-pocket costs, agents) through the choice model of equation 6 and the counterfactual of section 3.3 to the gain per person of Table 4. The code is tested on made-up files of the same shape, with nine planted errors that the tests catch; it has never been run on the authors' data, so the score rises to 4 and not higher.

## 2. What the authors published
The paper only. No code, data, appendix file or availability statement. Places searched on 29 December 2026: Crossref (two title queries: the NBER report and an SSRN posting, no journal article), GitHub repository search (two queries, nothing), DataCite (nothing), OpenAlex (the working paper only), openICPSR (server error, search not done), Harvard Dataverse (down, not searched), a web search (no replication package; one author's page lists the paper as forthcoming in the RAND Journal of Economics, another as revise and resubmit), and the paper list of one author (a May 2021 manuscript with the same $278, with no data or code beside it). An earlier reading for the census had also found an April 2021 draft on another author's page, with "Data and Code" links beside other papers and none beside this one.

## 3. What was improved
- `code/pipeline.py` and `code/run_all.py`: the chain. Filters (years 2015 and 2017, ages 64 to 90, enrollees in a Medicare Advantage plan with drug cover, page 8); each enrollee's own choice set and enrolled plan, merged on year and enrollee; the variables of equation 6 and Table 3 (annual premium, the firm's predicted out-of-pocket cost, deductible, out-of-pocket maximum, risk penalty with constant absolute risk aversion 0.0004, actuarial value, network coverage, plan type and brand indicators); a conditional logit fitted by maximum likelihood separately for each year; 2017 choices simulated under the 2015 and the 2017 estimates on the 2017 plan sets; money left on the table (expected total cost of the chosen plan minus the lowest in the enrollee's set, page 29); Table 4's means, percentiles and differences. The main output is the row "2015 Sim. - 2017 Act.".
- The firm's cost predictions (a machine learning model of spending and per-plan benefit calculators, section 2.4) are not rebuilt. They enter as named columns of the plan-set file (`oop_mean`, `oop_var`), as the paper says the authors observed them.
- `code/settings.json`: every choice the paper leaves open, as a named switch with its place in the paper (section 6).
- `test/make_madeup.py`: a generator of made-up files with a fixed seed, of round sizes of the order the paper describes (30,000 and 28,000 eligible enrollees; 800 and 700 agents; choice sets of about 12 to 13 plans), with records the filters must remove (2016, ages outside the range, other products), blanks in network coverage (more in 2017), and a few enrolled plans missing from the enrollee's own set. Its true parameters are made-up numbers that keep only the pattern the paper states in words (premium weighted above out-of-pocket cost in 2015, about equal in 2017); no printed count, coefficient or result of the paper is in it. The second check found that the first version used the printed counts and parameters shaped on Table 3, which put the made-up gain ($290) near the printed $278; both were replaced, and no test depended on them.
- `test/oracle.py`: a second code path for the gain, written by the second check apart from the pipeline (test T7).
- `test/test_build.py` and `test/planted.py`: the tests and the planted errors (section 4).

## 4. How it was checked
All on made-up files; the generator's own truth (true parameters, counts, choice errors computed by a separate code path) is the reference. No printed value of the paper is used in any test or in the generator.
- Full size, default switches: counts after the filters and in the estimation equal the generator's (30,000 and 28,000; 29,815 and 27,472 enrollees in the estimation); every coefficient of both years within 4 standard errors of its true value (largest 1.5); mean actual choice error equal to the generator's in both years ($541.75 and $419.83); gain with expected values $118.12 against the true $115.90; gain with draws $115.93; a second code path gives the same $118.12 to the cent. A built-in identity holds: at the maximum likelihood estimate, 2017 choices simulated with the 2017 estimates leave the same mean money on the table as the actual ones (gap below $0.000001 with expected values).
- Planted errors, one tenth size, each caught by at least one test: cheapest plan taken over the county's whole menu (wrong choice set); enrollee records merged without the year (wrong merge key); the 2017 estimates used for the counterfactual (wrong year's estimates); 2016 records kept in the 2015 sample; monthly premium not annualized; risk penalty added into the cost; median in place of mean; the counterfactual run on the 2015 plan sets instead of holding the 2017 sets fixed; the gain averaged over plan rows instead of enrollees. The last two were planted by the second check and passed the first six tests at both sizes, because the band of the test against the generator's true gain ($40 full size, $120 at one tenth) let them through; test T7 (the second code path, one cent) was added and catches them, and also the wrong year's estimates, which on the new made-up files the band no longer catches at one tenth size.
- Run again from a clean copy in a new folder: the made-up files (written with a fixed gzip time stamp) and every output file came out byte for byte identical.
- Second check by a new agent: its own short version of the counterfactual, written from the paper before reading the code, gave the same gain with expected values to the cent on both sizes of made-up files; it planted three errors (two passed the first tests, see above), replaced the printed counts and Table 3-shaped parameters in the generator, and added test T7.

## 5. What it does not do
It does not give the paper's $278: the records are the firm's and are not public, and made-up data never count. The numbers in the output folder are numbers for made-up enrollees. It does not rebuild the firm's cost predictions, plan scores or the algorithm behind them, and it does not rebuild the other results of the paper (agent quality, call time, switching).

## 6. Choices the paper does not state
Defaults first; all in `code/settings.json`; effects measured on the full-size made-up files, as diagnostics.
- How simulated choices are made: one draw per enrollee from the logit probabilities (default; Table 4's simulated rows have percentiles of exactly $0, and Figure 2's text speaks of enrollment shares) or expected values. For the mean the two agree in expectation, and draws add only simulation noise; on made-up data, $115.93 against $118.12. With 20 draws, $116.33.
- Which specification feeds the simulation: the primary one of Table 3 (column 2, default) or the simplified one ($118.06).
- Risk penalty: the certainty-equivalent penalty under a normal approximation from the mean and variance of out-of-pocket cost (default), or a ready column from the firm, which stops with a clear message when the column is absent. The firm used the full cost distribution, which the paper does not describe.
- Blanks in model variables: drop the rows, then enrollees whose chosen plan was dropped (default), or drop the whole enrollee ($109.39). The paper's row counts in Table 3 fall short of enrollees times plans, most in 2017, and no rule is printed.
- Cheapest plan over the whole own set (default) or over the rows kept; this moves the levels of Table 4 but not the gain, since both terms of the difference use the same reference.
- Sample of the actual means: the estimation sample (default) or all enrollees after the filters ($116.20).
- HMO-POS plans counted as HMO (default) or as Other ($117.00). Brands: carrier names containing Aetna, Blue, Humana, Kaiser or United; all others are the base, "Regional carrier".
- Ages 64 and 90 included.
- Fixed in the code, with no switch: an enrollee whose enrolled plan is not in the own plan rows is dropped and counted; simulated choices are made among the rows kept for the estimation.
Full list with places in the paper: `out/choices.tsv`.

## 7. How to get the data
The records came from Picwell, the firm that made the decision-support tool ("We thank Picwell for providing the data for this study"); they cover enrollments through a private Medicare exchange. The paper states no access route. Its first page also states: "All authors hold ownership stakes in Picwell." The improvement obtained no data. A holder of the records would need, for 2015 and 2017: enrollees (year, id, age, sex, zip, county, drugs, product), appointments (year, enrollee, agent, calls, minutes, enrolled plan), agents (year, id, experience), and plan sets (year, enrollee, plan, carrier, plan type, monthly premium, deductible, out-of-pocket maximum, actuarial value, network coverage, the firm's mean and variance of out-of-pocket cost), as described in section 2.2 of the paper. The column names are ours and can be mapped.

## 8. How to run it
Python 3.11 with numpy 1.26, pandas 2.2 (scipy not needed).
- Made-up files: `python3 test/make_madeup.py inputs/madeup_full --scale 1.0` (about 25 seconds; 21 MB, rebuilt byte for byte from the seed).
- The chain: `python3 code/run_all.py inputs/madeup_full --out out` (a few seconds). A switch can be changed with `--set sim_method=expected`.
- Tests: `python3 test/test_build.py inputs/madeup_full --tol 40`; planted errors: `python3 test/make_madeup.py inputs/madeup_small --scale 0.1` then `python3 test/planted.py inputs/madeup_small --tol 120`.

## 9. Files
- `original/`: nothing of the authors (they published no files).
- `improved/code/`: the chain and its settings. `improved/test/`: generator, tests, second code path, planted errors. `improved/out/`: outputs on made-up files (Table 4 and Table 3 layouts, checks, counts, choices, switch diagnostics, test and planted-error results). The made-up files themselves are not kept; the generator rebuilds them.
