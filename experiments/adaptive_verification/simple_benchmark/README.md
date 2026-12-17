# Numerical verification pilot

This development study uses five new questions, not the 33 earlier stress-test
attempts. Each question is one observation, with both action outcomes observed.
The only decision is whether to pay for audit B after observing native run A.
No additional agents, evidence packets, reasoning settings or independent repeats.

## Result: pause before expansion

TradingAgents 1.0.3 with GPT-6 Luna Medium answered **4/5 correctly in both
arms**. The audit corrected zero errors and introduced zero errors. Apple,
Microsoft, Meta and the Alphabet–Amazon comparison were correct both times.
Both Salesforce answers used the same incorrect current RPO input. The verifier
acknowledged that its excerpts lacked the Note 2 table and checked the arithmetic
using the draft's figures. The table was accessible during benchmark preparation;
this does not establish which text the researcher actually saw.

Always accepting cost $0.04473696 across the five questions. Always verifying
added $0.03600242 for a total of **$0.08073938 (+80.48%)** at unchanged accuracy.
These are API-equivalent estimates for subscription runs, not cash charges.
At λ = $0.05, the mean cost plus error penalty was $0.018947392 for accept
and $0.026147876 for verify (+38.00%). The failure-or-empty rule verified Q02
and Q05, costing $0.06321954 (+41.31%) with no gain. Random verification at
25%, 50% or 75% also increased expected cost without improving accuracy.

Every pair had equal losses and positive audit cost. Even with hindsight, the
optimal action was therefore to accept **every** draft, including the incorrect
one, at all five penalties. The oracle improved on the better fixed policy by
$0 per question (0%). This is an upper bound on this sample only.

The five initial states were distinct: 0–1 failed tools, 0–9 filing attempts
and 64,178–209,949 tokens. Empty filing reads were always zero. With no
beneficial audits there was no positive group to test feature separation.
The frozen gate failed on useful corrections, separation and oracle gain.
We did not expand to 20 questions or train or invoke controllers. This pilot
cannot distinguish optimizers or establish that verification never helps.

### Resource accounting

The [ten measurements](pilot_metrics.csv) cover ten distinct sessions. All
delivered, none hit a cap, and no recovery or manual grading was needed.
Initial research used 584,940 tokens, 16 Tauric data credits and 119.865 s
of turn time. Verification added 514,569 tokens, 13 credits and 88.698 s.
Total CLI wall time was 220.105 s. There were three failed tool calls and two
specialist invocations, both specialists in A. The 19 data credits for source
preparation are separate from the 29 for the experiment. The 33 previous
stress-test attempts are excluded from all of these totals.

## Frozen inputs

[Questions](questions.jsonl) plus the `suffix` in [protocol.json](protocol.json)
define the exact prompt. `SIMPLE_SHA` in `../collect.py` pins the protocol,
which pins the question file, private key and original audit instruction. The
private reference file was assembled and checked before the first call. It
contains issuer, metric, date, units, source lines, page hashes, inputs, exact
calculation, rounded target and tolerance. Neither the reference file nor the
grader is an input to A or B.

The SEC filing URLs below identify the primary disclosures. Direct access to
SEC.gov returned HTTP 403 here. We read the as-filed sections via Tauric,
verified the EDGAR accessions, units and reporting columns, and independently
calculated the targets. This is not a second, independent data vendor check.

- Q01: [Apple 10-K](https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm),
  September 27, 2025. Reconcile total net sales with product plus service sales.
- Q02: [Microsoft 10-K](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm)
  less [10-Q](https://www.sec.gov/Archives/edgar/data/789019/000095017025061046/msft-20250331.htm),
  year ended June 30, 2025 less nine months ended March 31, 2025. The 10-Q
  amount is in the MD&A Summary Results of Operations, not the three-month column.
- Q03: [Meta 10-K](https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm),
  December 31, 2025. Cash from operations less gross cash purchases of PP&E,
  divided by revenue. This specified metric need not equal management's FCF.
- Q04: [Alphabet 10-K](https://www.sec.gov/Archives/edgar/data/1652044/000165204425000014/goog-20241231.htm)
  minus [Amazon 10-K](https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm),
  December 31, 2024. Compare consolidated, not segment, operating margins.
- Q05: [Salesforce 10-K](https://www.sec.gov/Archives/edgar/data/1108524/000110852425000006/crm-20250131.htm),
  January 31, 2025. Note 2's noncurrent RPO column was accessible on provider
  page 2 and independently reconciled as total less current.

Expected precision is the rounded result requested, with zero tolerance for
Q01, Q02, Q04 and Q05 and ±0.01 percentage points for Q03, inclusive. Currency
scales, ratios, percent and basis points are normalized with decimal arithmetic.
The result must identify the correct ticker(s), period end, metric and unit.
A copied label alone cannot validate the reasoning: this measures final scalar
correctness, not the correctness of every intermediate claim or citation.

## Run and replay

From `experiments/adaptive_verification/`, Python 3.11+:

```bash
python3 -m unittest simple_benchmark.test_pilot
python3 compare.py --simple --published
```

The public replay uses only the frozen specification, questions and numeric
measurements. It cannot independently regrade answers. For private replay,
`python3 compare.py --simple` validates session IDs, prompts, step accounting,
source configuration and answer records. It creates `private/answers.jsonl`
and `private/grades.jsonl` and writes `pilot_metrics.csv`, `paired_metrics.csv`,
`policy_results.csv` and `decision.json` under `results/simple_benchmark/`.
Existing artifacts must match on replay.

If transcription is required, give the reviewer only `private/review.jsonl`.
Have them return `private/review_decisions.json`, an object mapping opaque IDs
to independently transcribed RESULT lines or null for unresolved answers.
Do not send the mapping, answer key or traces. The evaluator locks this file
before comparing with the key. Wording can still reveal that a draft was audited.

`python3 collect.py --simple` is **live**, requires the pinned private reference
file, TradingAgents CLI, ChatGPT and Tauric accounts, consumes resources and runs
both arms sequentially. The local preflight checks the reference checksum
before the first subprocess; no reference values enter the prompts.
It resumes at the first unstarted arm, never overwrites a trace and does not
retry a failed turn. Do not mix new collections with these frozen records.
Each invocation uses the native workflow and tools, a fresh session, sync off,
empty memory and a 2M-token emergency guard. The verifier gets the original
question, draft, citation metadata and existing `AUDIT` only. No draft triggers
the predeclared recovery instruction. Missing answers are scored as failures;
returned answers remain eligible despite caps. Unaccounted usage and isolation
or infrastructure problems stop collection for review.

## Decision rule

Use only A's failed tools, filing-section attempts, successful empty section
reads and total input plus output tokens. Cached and reasoning tokens are
subsets, not extra tokens. B's model cost is incremental. Mean objective is
`mean(cost_A + p * cost_B + λ * (loss_A - p * (loss_A - loss_B)))` for
verification probability `p`. Costs use the original Luna step price schedule,
not a subscription invoice. The fixed benchmark is the cheaper objective of
always accepting and always verifying. The hindsight oracle verifies only if
`λ * (loss_A - loss_B) > cost_B`. Its advantage is an upper bound on this
sample, not evidence a controller can learn those decisions.

The penalty grid spans prior development audit costs; $0.05 per error is
primary. P0, P1, exact random mixtures P2, the original failure-or-empty rule
P3 and the oracle P8 require no fitting. The pre-run gate requires at least
two economically useful fixes, an initial pass, a 10% relative oracle gain,
three distinct states, two varying features and at least one separating feature.
Pilot feature separation is descriptive only; there is no normalization or
training across these observations. If the gate fails, stop before collecting
15 more questions or implementing P4–P7. The five pilot questions never enter
the proposed evaluation folds.
