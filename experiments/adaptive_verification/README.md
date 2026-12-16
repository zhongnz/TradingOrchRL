# Adaptive verification — pilot protocol

Frozen before the first Q6 run, 2026-12-16. This is a separate experiment from
the Python 0.7.1 frozen-evidence adapter. No trading or optimisation in this pilot.

## Reproduce the published results

Run `python3 experiments/adaptive_verification/compare.py --published`
from the repository root. Python 3.11+ is sufficient; this reads only
[pilot_metrics.csv](pilot_metrics.csv) and makes no network calls. Each of the
five questions has four rows: native research (A), targeted verification (B),
independent repeat (C), and revised verification of the same A draft (B2).
There are five development questions, not 20 independent observations.

`loss` is 1 for an incorrect or incomplete answer. `api_usd` is the model
equivalent for that row alone; add A once to B or B2 for the full policy.
`duration_ms` is turn time, `credits` is the change in the Tauric data pool,
and `tokens` is input plus output. `tool_failures` counts failed calls,
`filing_reads` counts section attempts, and `empty_filing_reads` counts
completed section calls returning zero characters. No question text, model
answers, rubrics, account identifiers or filing payloads are in the CSV.
It reproduces the comparison, not independent regrading. With the private
records, `python3 compare.py --export-csv new.csv` in this directory checks
the traces and generates another copy without overwriting existing files.

## Question selection and grading

[Finance Agent v2.1](https://huggingface.co/datasets/vals-ai/finance_agent/tree/5cb3b88c7fdc51d7320a96dd0ec81ea0cb0ff91c),
one-based data rows in `questions.csv` (27 total). Use fixed-period disclosures,
including historical guidance with specified arithmetic. Exclude market-price
dependencies, unspecified periods, subjective recommendations, speculative
projections and open-ended modelling. The target is **up to** 20, not a quota.

- Development, in order: **6, 4, 11, 17, 22**. Q6 alone was authorised
  initially. After its feasibility check, the other four were approved.
- Evaluation candidates: 1, 5, 15, 16, 19, 20, 21, 23. No substitutions based
  on outputs. Keep 20/21 together. Q1 and Q15 share issuers with development;
  disclose this and report a sensitivity analysis excluding them. No pilot
  observations enter the evaluation folds. No reserve questions.

Only the question is sent to the native agent. After collection, shuffle answers
without configuration labels, check **every** rubric criterion and its stated
rounding/tolerance, and cite the answer text for failed criteria. Otherwise
require correct units, period and values to the precision requested. Any missed
criterion, contradictory final result or incomplete answer fails. Report rubric
disputes separately, never change the key after viewing outputs. This is manual
all-pass scoring adapted from FAB, not its official judge ensemble. No grading
calls or rubric inputs to the research agents. Keep benchmark text, native traces,
evidence and grading materials local; redistribute only where authorised.

## Pilot execution

Run from the repository root with Python 3.11+ and `@tauric/tradingagents@1.0.3`.
Use an existing ChatGPT CLI login and Tauric data access. A fresh process and
session per arm, sync off, verified empty memory, no resume or custom agents.
Use `chatgpt/gpt-6-luna`, medium reasoning, native default step limits and a
2M-token emergency guard per question. A cap is a protocol exception, not
evidence of an analytical error. No automatic reruns by the collector.

1. `python3 experiments/adaptive_verification/collect.py --question 6` — preflight only.
2. Repeat with `--run A` (native), then `--run B` (fresh-context targeted
   audit with A's draft and citation metadata, independently retrieving evidence),
   then `--run C` (same question as A with no draft). Check each summary first.
3. Use `--grade` after all three to prepare an anonymised manual grading queue
   and a separate private assignment key. Keep the mapping from the grader.
4. Repeat steps 1–3 for rows 4, 11, 17, 22, in order, changing `--question`.
   Do not run in parallel. The collector validates the previous summaries
   and session IDs before continuing. Map each shuffled answer ID to a binary
   `loss`, one-based `failed` criterion numbers and `evidence` under `answers`
   in each local `results/Q<number>/grades.json` before unmasking.
   Include the numeric `question_id` at the top level.

The script refuses to overwrite traces. An invalid arm stops progression. Quota,
rate limits, missing capabilities, provider failures, memory contamination,
caps and missing usage are reported separately from analytical errors.
Report end-to-end failures too. Record ordinary retrieval misses as trace
features. A tool summary is not a complete filing. A model identifier is the
route reported by the CLI, not an independently attested backend snapshot.

The $10 ceiling concerns incremental expenditure. Subscription usage and
[Tauric data credits](https://docs.tauric.ai/get-started/limits-and-usage.md)
are separate from the [standard API equivalent](https://developers.openai.com/api/docs/models/gpt-6-luna/):
USD per million input/cache read/cache write/output = 0.10/0.01/0.125/0.50;
above 272,000 input per request multiply input rates by 2 and output by 1.5.
No API-key model fallback. Record data-pool deltas (account-wide, subject to
concurrent use), not one credit per observed tool. Require 100 daily data
credits of headroom before an arm. Reserve $2 for contingencies; reassess
before expansion using observed costs, credits, time and available questions.
For the remaining pilot runs the collector also checks the prior model cost
estimate plus $1.50 (2M tokens at the highest output rate) against $8.
This is a conservative planning check, not a provider-enforced billing cap.

## Decisions locked before observing outcomes

Q6 checks technical compatibility and cost only. In five valid pairs, report
all four correctness transitions, net corrections, and B versus C. Zero fixes:
diagnose and stop; one: feasibility signal only, review before expansion;
at least two: consider expansion if affordable, accounting for harms. These
are development gates, not statistical tests. Do not train before the gate.

Primary analysis: paired loss reduction `d = L(A) - L(B)` and incremental
cost. Verify if `lambda * E[d | x] > E[C_V | x]` for an already-paid controller.
Compare against random allocation at matched expected rates and a privileged
cached oracle `lambda * d > C_V`. Evaluate stochastic policies by exact mixtures
of the two cached costs and losses, not sampled actions. Report controller cost
and latency separately. Group held-out observations by connected issuers/filings,
fit scaling on training folds only, and freeze lambda, bounded parameters
(including intercept), regularisation, budgets and seeds before evaluation.
Gradient, evolutionary and grid search on the same full-information objective
are exploratory. Any frontier or tolerance selected after seeing held-out
results is descriptive, not a validated production guarantee.

## Post-run record — Q6 only (2026-12-16)

Three distinct sessions, identical A/C question hashes, no memory recalls or
caps. All five observed agent starts reported `gpt-6-luna` (lead in all three,
equity specialist in B and C). Step usage reconciled with all three turn totals.

- A, native: **fail (4/8)**. 78,668 input, 816 output, 27.029 s, 6 data
  credits, $0.00827480 equivalent. The calculator evaluated cost / average
  inventory × days instead of average inventory / cost × days. The final DIO
  figures matched neither that tool result nor the correct calculation.
- B, incremental audit: **pass (8/8)**. 233,528 input (49,792 cached), 2,104
  output, 61.948 s, 8 credits, $0.01992352. After a rejected calculation and
  an invalid filing lookup, the agent used the correct inventory endpoints and
  formula. The answer misstated what the draft had used for Lowe's balances;
  that explanation is outside the eight benchmark items. Passing does not
  establish that every claim in the answer is true.
- C, repeat: **fail (4/8)**. 89,815 input (11,136 cached), 1,381 output,
  55.447 s, 6 credits, $0.00866976. It used 365 days in the calculation
  behind Home Depot's DIO while reporting 371, and used the wrong Lowe's
  inventory pair, as did A.

The assistant scored the shuffled texts before opening the mapping, not an
independent human reviewer. The audit refers to the draft, so masking was
imperfect. No precision was specified in the question; correct rounding to
the displayed precision was accepted. Recalculation from the disclosed inputs
gives 77.5964 and 111.8904 days, a 34.2939-day advantage for Home Depot.

Accepting A would cost $0.00827480 equivalent; returning B requires **A+B**,
$0.02819832 and 88.977 s. C is a separate diagnostic. All three consumed
20 data credits and $0.03686808 model equivalent, not a subscription invoice.
No failed calls and no filing-section reads in A means the proposed simple
rule would accept the wrong answer. Retain that rule unchanged. This is one
development observation, not an estimate of the benefit on unseen questions.

## Completed five-question pilot (2026-12-16)

**Decision: pause before expansion.** Only Q6 changed from fail to pass.
The other four pairs remained failures. There were no initially correct
answers, so the risk of damaging a correct answer cannot be assessed.
The frozen one-fix gate calls for review, not training.

All 15 sessions were distinct. Every lead and all 13 equity specialist starts
reported Luna. All traces passed the protocol checks. The assistant scored
each shuffled queue before unmasking it, subject to the same limitations as
Q6. In particular, an abstention is incomplete under this scoring scheme,
not an assertion of false facts.

- **Q4, revenue growth:** A reversed the ranking. B corrected the ranking
  but gave conflicting spreads (712 and 1,716 bp). C failed only on PANW's
  CAGR: 15.66% versus 15.67% in the key. With the quoted endpoints,
  `(9.221 / 6.8927)^0.5 - 1` is 15.662965%, supporting C. The SEC endpoint
  denied the independent lookup; those inputs remain to be verified. Allowing
  this difference would raise C from 0/5 to 1/5, matching B on a different
  question. The original grades stand.
- **Q11, fixed-charge coverage:** A and B omitted depreciation and amortisation
  in EBITDAR; C assumed a missing rent input. All three reversed the ranking.
- **Q17, earnings reconciliation:** all three abstained without the exhibit.
  The audit found a filing index entry but did not retrieve the required table.
- **Q22, acquisition accounting:** all three got the net year-over-year decline.
  B also got one allocation change. All omitted the impairment breakdown.

Five-question totals, using reported turn durations (not wall-clock time):

- Native A: **0/5**, $0.056518 equivalent, 231.306 s, 29 credits.
- Always verify A+B: **1/5**, $0.121942, 558.826 s, 66 credits. B added
  $0.065424 and 327.520 s across the five questions.
- Standalone repeat C: **0/5**, $0.065613, 236.350 s, 31 credits.
- Entire collection: $0.187554 equivalent, 3,079,076 tokens, 97 credits.

The tool-failure signal fired on Q17 and Q22, neither of which was fixed.
It missed Q6. Resolve the Q4 reference discrepancy and review the retrieval
limitations before deciding whether further runs are worthwhile. No held-out
questions were used and no policies were fitted.

To reproduce the summaries locally after grading, run
`python3 experiments/adaptive_verification/compare.py` from the repository
root. It checks prompts, trace metrics, unique sessions, shuffled texts and
grade consistency, then prints per-question outcomes and totals offline.
Raw inputs and grades remain in the git-ignored `results/` directory.

## Phase 1B — offline investigation of the original 15 runs

All 216 tool calls were paired with outcomes. Of 99 section attempts, 9
failed, 25 succeeded without text, 17 returned identical excerpts already
seen for the same filing and section within the run, and 48 returned other
nonempty excerpts, some overlapping. These counts exclude Phase 1C.

The failure-or-empty rule selected Q11, Q17 and Q22. Returning B on those
questions and A otherwise cost $0.097012 equivalent for zero passes. Q6,
the only corrected answer, had neither signal. This is a replay on the
observed runs, not an out-of-sample estimate.

- **Q6:** the audit retrieved the missing opening balance and used the
  correct ratio. The native run had paged the wrong statement.
- **Q4:** native research passed FY2024 rather than FY2023 revenue into a
  two-year growth calculation. The apparent grading dispute is resolved
  below under independent source adjudication.
- **Q11:** the lead omitted D&A in the specialist's instructions before
  retrieval. The cash flows later supplied the values. Correcting D&A alone
  would still leave the wrong ranking because of the assumed rent.
- **Q17:** the correct filing index entry had no readable sections. In the
  independent repeat the delegated brief omitted the issuer and the
  specialist queried Walmart before the lead returned to Kraft Heinz.
- **Q22:** 60 section attempts included 20 empty results. Only one call
  used a cursor to cross the provider page boundary. The agents were
  repeatedly reading early portions, not searching the full set of notes.

## Phase 1C — revised audit on the same drafts

Frozen before the five follow-up calls, 2026-12-16. This is prompt development
on known failure cases, **not** independent validation. Do not change A/B/C.
Use the existing A draft and citations, with exactly the same JSON payload as
B, replacing only the instruction with `REVISED` in `collect.py`. No previous
audit, source check, grade, answer key or case-specific hint is included.
One B2 per question, order 6, 4, 11, 17, 22, same CLI, Luna, reasoning, guard
and memory controls. No retry or selection of best answer. Stop on invalid runs.

- Original 15 JSONL traces, concatenated in pilot order then A/B/C, SHA-256:
  `6eb560a16bcd3c1dee565d2ee0e98822f09f12cf6719d0bbbd6b5f5139312300`.
- Revised instruction UTF-8 SHA-256:
  `ad7cce048c096f1d2c43fa2d7366637f162fb02e057087d3909bb8b2983f22c3`.
- `python3 collect.py --check-sources` is an independent provider check,
  performed once before B2. It follows the data API's cursors, not the
  model's more granular CLI navigation. The 30 data credits are research
  overhead, not policy costs. Full text stays local in `results/phase1c/sources/`.
- Run `python3 collect.py --question 6 --run B2` from this directory, then
  repeat for the other four questions in order. Outputs are exclusive-create
  under `results/phase1c/Q<number>/`. All original summaries and earlier
  B2 sessions count toward budget and session checks.

Keep the original binary all-pass rule and grades; report B2 versus B (gains,
regressions, unchanged), and A+B2 versus A+B total cost and turn time.
Record partial items and evidence access separately. B2 grading is unblinded
because the earlier answers have already been inspected. As before, one full
correction alone warrants review; at least two permit considering expansion,
not a claim of prompt superiority. No held-out runs or optimisation in Phase 1C.

### Independent source adjudication

Retrieved the following as-filed financial-statement sections via the same
[Tauric provider](https://docs.tauric.ai/data/filings/filings-and-financials.md)
on 2026-12-16. Page numbers below are **provider pages**, not 10-K page
numbers. The native tool splits each page further. It renders `next` for
nonempty excerpts, but for an empty part v1.0.3 renders only the no-text
message, even if the archived payload contains `next`. A blank response
therefore does not prove that the model saw and ignored a continuation.

- **Q4 — key confirmed.** [PANW FY2025](https://www.sec.gov/Archives/edgar/data/1327567/000132756725000027/panw-20250731.htm)
  reports $9,221.5m versus $6,892.7m in FY2023. The earlier structured data
  provided $9,221m. The primary figures yield 15.666101% (15.67%).
  [CRWD FY2025](https://www.sec.gov/Archives/edgar/data/1535527/000153552725000009/crwd-20250131.htm)
  gives 32.817068%, a 1,715.0966 bp advantage before rounding. No grade changes.
- **Q11 — inputs accessible.** [Target](https://www.sec.gov/Archives/edgar/data/27419/000002741925000018/tgt-20250201.htm)
  page 2, lease table and footnote: $641m less $132m variable/short-term
  = $509m. [Walmart](https://www.sec.gov/Archives/edgar/data/104169/000010416925000021/wmt-20250131.htm)
  page 1 distinguishes $2,245m net interest (used by key) from $2,249m debt
  interest. The $2,347m lease cost is on page 2.
- **Q17 — source limitation.** [Kraft Heinz 8-K](https://www.sec.gov/Archives/edgar/data/1637459/000163745925000006/khc-20250212.htm)
  has items 2.02 and 9.01 but an empty list of readable sections. This API
  route cannot deliver Exhibit 99.1. This is not a claim about all sources.
- **Q22 — important notes accessible.** [Pfizer FY2024](https://www.sec.gov/Archives/edgar/data/78003/000007800325000054/pfe-20241231.htm)
  page 2 contains the measurement-period adjustments and page 3 the Q4
  impairment detail. The $50m decrease is in the broader identifiable
  intangibles excluding IPR&D row, not a separately quantified technology-only
  line. The rounded narrative alone does not resolve the allocation.

For offline replay, place the unblinded B2 assessment in
`results/phase1c/Q<number>/grade.json` with `question_id`, UTF-8
`answer_sha256`, `loss`, `failed` and `evidence`. Run `python3 compare.py --phase1c`
here. The default command continues to replay only the original pilot.

### Phase 1C results (2026-12-16)

**Do not adopt B2 or train a controller on this sample.** B2 corrected 0/5
native failures. Relative to the original B it lost Q6, gained nothing, and
left four failures unchanged. This is not a correct-to-incorrect transition
from A: none of the original drafts passed. One stochastic audit per prompt
on five development cases cannot separate prompt effects from sampling noise.

Unblinded assistant assessment against the pinned criteria, one point per
item for diagnostics only; passing requires all items:

- Q6 (5/8): evidence e5 included Lowe's $16,894m opening inventory, but B2
  used the $17,409m closing value twice and reported a 35.97-day gap.
- Q4 (3/4): correct winner and spread. Structured revenue lost precision;
  PANW 15.66% missed the verified 15.67%.
- Q11 (1/8): correct ranking, still omitted depreciation and amortisation
  and used unsupported Target rent of $408m. The claimed gap was 0.39×.
- Q17 (0/14): identified the unavailable exhibit but reported conditional
  figures from an unverified specialist report. No bridge items passed.
- Q22 (1/13): correct year-over-year decline only. Thirteen section attempts,
  three empty reads and no cross-page continuation token used.

All ten new agent starts reported Luna. Across 25 section calls, five empty
responses and zero cross-page tokens; no tool call formally failed. Session,
usage, prompt and memory checks passed. The original trace checksum matched.

For five questions, A+B2 cost $0.111714 equivalent and 557.378 s of summed
turn time vs A+B $0.121942 and 558.826 s. B2 alone added $0.055196, 326.072 s,
1,001,723 tokens and 40 data credits. All 20 executions together: $0.242751
equivalent, 4,080,799 tokens, 137 run credits plus 30 source-check credits.
The figures are standardised estimates, not an incremental subscription bill.
