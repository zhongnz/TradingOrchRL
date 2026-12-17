# Adaptive verification

The subsequent [selective escalation study](escalation/README.md) tests
automatic release versus withholding on 30 new questions. It does not credit
a second workflow with correcting the answer. All 43 attempts described below
are excluded from its training folds and out-of-fold scores.

The [numerical A/B pilot](simple_benchmark/README.md) tested five new questions
with Luna Medium. Both arms passed the same four questions. Verification added
80.48% in model-equivalent cost with no corrections, so the predeclared rule
paused expansion and training. Replay with `python3 experiments/adaptive_verification/compare.py --simple --published`
from the repository root.

## Earlier Finance Agent stress test (33 attempts)

Frozen before the first Q6 run, 2026-12-16. This is a separate experiment from
the Python 0.7.1 frozen-evidence adapter. No trading or optimisation in this pilot.

## Reproduce the published results

Run `python3 experiments/adaptive_verification/compare.py --published`
from the repository root. Python 3.11+ is sufficient; this reads only
[pilot_metrics.csv](pilot_metrics.csv) and makes no network calls. Each of the
five questions has five rows: native research (A), targeted verification (B),
independent repeat (C), revised verification of the same A draft (B2), and
standalone research with selected primary disclosures (D).
There are five development questions, not 25 independent observations.

`loss` is 1 for an incorrect or incomplete answer. `api_usd` is the model
equivalent for that row alone; add A once to B or B2 for the full policy.
`duration_ms` is turn time, `credits` is the change in the Tauric data pool,
and `tokens` is input plus output. `tool_failures` counts failed calls,
`filing_reads` counts section attempts, and `empty_filing_reads` counts
completed section calls returning zero characters. `data_calls` counts all
data-tool attempts, not calculator calls or data credits. `passed` and `items`
are the unweighted count of satisfied and total rubric criteria. No question text, model
answers, rubrics, account identifiers or filing payloads are in the CSV.
It reproduces the comparison, not independent regrading. With the private
records, `python3 compare.py --export-csv new.csv` in this directory checks
the traces and generates another copy without overwriting existing files.

For the native follow-ups, add `--phase1e` (Tauric) or `--phase1f` (Luna Max)
to `--published`. These commands also read [native_metrics.csv](native_metrics.csv).
Its eight rows cover **attempts**, not eight additional questions. The four
capped attempts have blank `loss`, `passed` and `items` fields. They count
toward total resource use but not matched scores or matched costs. Q17 and
Q22 were not attempted for Tauric and have no E rows.

`step_caps` and `token_caps` count CLI cap notices; `reasoning_tokens` is the
provider-reported count, not a separate charge. Tauric uses `ai_credits`
instead of `api_usd`; neither is interchangeable with `credits` (data).
The original CSV does not include reasoning-token breakdowns for A or C.
With private records, `python3 compare.py --export-native-csv new.csv`
recreates the follow-up file. Neither public replay requires private inputs.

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

## Phase 1D — privileged evidence

Frozen before D on 2026-12-16. Can Luna answer the same development questions
with selected primary disclosures already in context? One **standalone** D per
question in pilot order, unchanged CLI/model/effort, isolation, guard and
grading. No draft, previous responses, rubric, answer key, researcher-supplied
calculations or retries. The same instruction permits calculation and prohibits
outside research. This is a prompt constraint, not a tool sandbox: report data
calls and pool deltas, and qualify any retrieval. Manual selection after
examining errors can cue the model. This is neither a held-out evaluation nor
a deployable policy; costs exclude evidence preparation.

Primary endpoint: questions passing every criterion. Secondary: unweighted
items passed per question, with the original tolerances. Grading is unblinded.
Decision gates, not significance tests: **4–5** prioritize evidence discovery
and integration; **2–3** investigate mixed failure modes; **0–1** evidence
alone insufficient, investigate accounting and calculation reliability.
No controller training or sample expansion in this phase.

`EXCERPTS` in `collect.py` specifies half-open character spans. Reuse the
Phase 1C 10-K text for Q4, Q11 and Pfizer. For Q6 use the first financial
statements page of each 10-K from the same provider. Two additional primary
documents come from the Alea Institute KL3M EDGAR archives (CC BY 4.0;
zero-based shard/group/row, normalized text decoded with
[KL3M](https://huggingface.co/alea-institute/kl3m-004-128k-cased/tree/363c3cef8c9f09bceb3d090c96ed1f40bcd78b55)):

- [Kraft Heinz Exhibit 99.1](https://www.sec.gov/Archives/edgar/data/1637459/000163745925000006/ex991-erq42024.htm),
  [8-K archive](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-8-k/tree/5ba29a27ca3d894b19abeb2f33726037a33ceb01),
  96/31/808. Decoded text matches the archive's extraction SHA-256.
- [Seagen FY2022](https://www.sec.gov/Archives/edgar/data/1060736/000106073623000009/sgen-20221231.htm),
  [10-K archive](https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-10-k/tree/eccf36c61e4c94f7950ef5797b8b7ad7532ad2cb),
  46/2/614. Pre-acquisition pipeline tables supplement Pfizer. The decoded
  report hash differs from the pre-normalization archive hash; use decoded
  SHA-256 `a428d385a2b25546cc703ea2611f27dfb2e7ef2a9b51459749a0386310708773`.

Keep these four local sources as `results/phase1d/sources/SYMBOL-accession.json`
with `accession`, `text`, `sha256` (UTF-8 decoded text). Running
`python3 collect.py --prepare-evidence` freezes all prompts in `results/phase1d/packets.json`
before any execution. Pinned file SHA-256:
`60dc864393904248d02af6de3894666d94b6b8c25f57e2b5838737d8ac6906c6`.
Run `python3 collect.py --question 6 --run D` and repeat in order for 4,
11, 17, 22. Keep local D grades in the B2 format under `results/phase1d/Q<number>/`.

### Phase 1D results (2026-12-16)

**3/5 all-pass, 40/47 items: mixed bottlenecks.** On the same five questions,
A passed 0/5 (5/47 items), B 1/5 (12/47), C 0/5 (9/47), B2 0/5 (10/47).
These are unweighted criterion counts, not 47 independent observations.

- **Q6, 8/8:** correct opening and closing inventories and actual fiscal days.
  The 34.3-day advantage is correct at the displayed precision.
- **Q4, 4/4:** used both full-precision endpoints; 32.82% vs 15.67%, 1,715 bp.
- **Q11, 4/8:** got both fixed charges and Walmart's numerator and ratio.
  Used Target's $2,529m D&A line excluding depreciation in cost of sales,
  despite the $2,981m total in the supplied cash flows. This reversed the
  ranking: Walmart ahead by 0.38× instead of Target ahead by 0.12×.
- **Q17, 14/14:** with the actual exhibit, the full signed bridge, both
  margins and the 0.4217 percentage point difference (42.17 bp) all passed.
- **Q22, 10/13:** identified all six impairment amounts and types, but marked
  B7H4V as Seagen in the table then omitted it from the subtotal. The pipeline
  uses the name SGN-B7H4V. Used rounded $2,900m instead of summing to $2,946m;
  reported $600m / 20.69% instead of $1,600m / 54.31%. The third missed item
  is disputed: zero change inferred from rounded technology figures versus
  the key's −$50m, which Pfizer establishes only for the broader category.
  This does not affect all-pass status.

All five sessions were distinct from each other and all prior runs. The only
tools observed were 12 successful calculator calls, with no data calls or
run credits. D: 250,176 tokens, 111.418 s summed turn time, $0.01260664
model equivalent. Evidence preparation used eight additional Tauric credits
(167 to 175 used) outside the runs, plus archive access and manual selection.
All 25 executions: 4,330,975 tokens and $0.25535750 model equivalent.

Replay all 25 from private traces with `python3 compare.py --phase1d` from this
directory, or use `--published` for the numeric results only. Keep training paused: test
whether ordinary retrieval can surface the necessary disclosures and whether
answers reconcile competing statement rows and itemized totals. D changes both
evidence and instructions; it cannot isolate a causal retrieval effect.

## Phase 1E — native Tauric versus native Luna

Frozen before Q6 on 2026-12-16. One `tauric/tauric` execution per original
development question, in order 6, 4, 11, 17, 22. Match A's exact question,
TradingAgents 1.0.3, native data tools, fresh session, empty memory, sync off
and 2M-token emergency guard. No draft, evidence packet, audit, answer key,
model fallback or reruns. Omit `--reasoning`: Tauric does not expose effort
control. This compares provider configurations, not isolated model weights.

Run `python3 collect.py --question 6 --run E` from this directory; review
the first run's credit use before continuing. Require at least 1,000 unused
AI credits, no AI reservations and 100 available data credits before starting
each question. This is an admission check, not a guarantee of completion.
Record account-wide AI and data credit deltas separately; never apply Luna
prices to Tauric. Stop on invalid runs; distinguish infrastructure failures
from analytical failures. Keep logs and B2-format grades under `results/phase1e/`.

Compare against A (0/5, 5/47 items) with the same all-pass rubric, rounding
and secondary unweighted item counts. Grading is unblinded. For five valid
answers: 4–5 passes prioritize model selection, 2–3 examine mixed causes,
0–1 examine shared retrieval and orchestration constraints. These are
exploratory development decisions, not statistical or held-out evidence.

### Phase 1E partial results (2026-12-16)

**Stopped at Q11 under the invalid-run rule.** Only Q6 and Q4 are valid
pairs. Both configurations passed 0/2. Tauric passed 5/12 items versus
Luna's 4/12. This does not resolve the model question; the five-question
decision gates do not apply.

- Q6: Tauric 2/8 versus Luna 4/8. Tauric got Lowe's day count and the
  ranking. It mixed fiscal periods and balances, repeatedly called the
  calculator with the inverted ratio and reported a 36.8-day gap.
- Q4: Tauric 3/4 versus Luna 0/4. Correct winner and 1,715 bp gap. The
  calculator used structured PANW revenue of $9,221m, producing 15.66%
  rather than the 15.67% from the filing. Same miss as C and B2.
- Q11 (excluded, no grade): the second equity specialist reached the step
  limit, then the question reached the token guard. The CLI still returned
  text but exited with code 3. It reported 2,240,970 tokens including cached
  inputs, above the guard. Of 56 filing-section attempts, 21 repeated a
  previous argument set and 11 returned zero characters (possible overlap).
  The answer ranked Target first using the specified rent but used Walmart
  debt interest rather than net interest. Neither the cap nor the answer
  counts as an analytical outcome. Q17 and Q22 were not started.

Matched runs: Tauric 445,659 tokens, 92.309 s, 14 data credits, 1,162.73 AI
credits; Luna 162,105 tokens, 56.293 s, 10 data credits, $0.01417354 model
equivalent. The excluded Q11 added 4,363.87 AI and 12 data credits, for
5,526.60 AI and 26 data credits across all three Tauric attempts. No quota
denial occurred. Credit units are not dollar estimates.

`python3 compare.py --phase1e` replays the matched pairs and reports the
exception and its resource use from private records. Add `--published` for
the numeric replay. The original 25-run CSV remains unchanged.

## Phase 1F — Luna native reasoning effort

Frozen before Q6, 2026-12-16. Compare native Luna **max** (F) against native
**medium** (A), using C as a second medium observation. One run per original
development question, order 6, 4, 11, 17, 22. The only requested configuration
change from A is `--reasoning max` on `chatgpt/gpt-6-luna`. Record the CLI
options; the events do not independently attest the backend effort level.
Keep the pinned question, TradingAgents 1.0.3, native tools, separate empty
sessions, sync off, budget checks and 2M emergency guard. No evidence packet,
draft, audit, prompt changes, fallback or retries. Stop on an invalid run
and report it separately. E's prior cap does not block this separate phase.

Run `python3 collect.py --question 6 --run F`, check resource consumption,
then proceed in order. Keep traces and B2-format grades in `results/phase1f/`.
Score each question against the same all-pass rule and unweighted item
criteria, unblinded. Report paired results, tokens, summed turn durations,
API-equivalent estimates and Tauric data use. This is a development comparison,
not a held-out test or an estimate of the effect of every additional token.

### Phase 1F partial results (2026-12-16)

**Stopped at Q11.** On Q6 and Q4, max passed 1/2 questions and 11/12 items.
Medium passed 0/2 in both A (4/12 items) and C (7/12). The single gain was
Q6; two valid pairs do not establish a general benefit from higher effort.

- Q6 (8/8): used the correct fiscal dates, inventory endpoints and formula,
  giving 77.6 vs 111.9 days and Home Depot faster by 34.3 days. Both medium
  answers had passed only four items.
- Q4 (3/4): correct winner and spread, but again 15.66% for PANW from
  structured revenue of $9,221m. Same precision miss as C, B2 and E.
- Q11 (excluded): an equity specialist hit its native step limit. The lead
  finished (CLI exit 0) without hitting the question token guard. There were
  33 filing-section attempts with 24 distinct argument sets. Despite correctly
  extracting Target rent and both fixed-charge denominators, the final answer
  omitted D&A from both numerators and ranked Walmart first. No grade or
  retry. Q17 and Q22 were not started.

Matched F: 142,887 tokens (3,914 reported reasoning), 127.312 s, 10 data
credits, $0.01555638 equivalent. A: 162,105 tokens (124 reasoning), 56.293 s,
10 credits, $0.01417354. C: 179,292 tokens (0 reported reasoning), 85.608 s,
12 credits, $0.01499912. Q11 alone added 1,068,405 tokens, 667.307 s, 12
credits and $0.09332810 equivalent. Total across three F attempts:
$0.10888448 equivalent. Use `python3 compare.py --phase1f` for private replay.

### Phase 1F continuation amendment (2026-12-16)

Approved after inspecting Q11 and before Q17 or Q22. The Q11 F trace has
SHA-256 `e2f2ce285fc5bfc50979814a6e6508b023220f0bb8e1aee81c1f985e6b657b53`.
Retain this capped attempt unchanged, without a grade or retry. Run Q17 then
Q22 once each with the same F settings, prompt checks and budget guard.
After review, allow progression past an F specialist step cap only when the
CLI succeeded, the sole flag is `cap`, and the trace confirms `cap_steps`
without any other cap. Stop on other invalid runs. This does not reopen E.

Exclude capped questions from **all** matched A/C/F scores and costs. Also
report the number of all-pass answers delivered per attempted F question,
counting capped runs as non-deliveries rather than analytical mistakes, and
include all attempts in total F resource use. Grades remain unblinded.

### Phase 1F final results (2026-12-16)

All five native Max questions were attempted once. **One of five attempts
delivered a valid all-pass answer (Q6).** Q4 was a graded miss. Q11, Q17
and Q22 returned final answers but hit specialist step limits, not the 2M
question guard. These three are ungraded, not three known wrong answers.
Q11 was not rerun. All five prompts matched A; no memory recalls or reused
sessions were observed.

The two matched questions therefore remain unchanged: F 1/2 (11/12 items),
A 0/2 (4/12), C 0/2 (7/12). Both matched Max runs used no filing-section
calls; the three excluded runs made 114. The matched result omits the most
retrieval-intensive cases and cannot establish that Max is generally better.

Observations from the excluded answers, not grades:

- **Q17:** one specialist capped. Luna disclosed that it could not verify
  Exhibit 99.1 and reconstructed EBITDA from the 10-K. It missed the $54m
  license-income deduction, giving $6,417m instead of $6,363m. The 42.17 bp
  spread was unaffected because it depends only on equity awards and sales.
- **Q22:** both specialists capped. The lead nevertheless itemized the
  impairments, computed $1,600m / $2,946m ≈ 54.3% and the $9,489m decline,
  and distinguished the $50m non-IPR&D change from the rounded technology
  figures. A specialist cap does not imply that the final answer lacks value.

Q17 and Q22 added $0.20580770 equivalent. Across all five attempts:
4,032,417 tokens (85,943 reported reasoning), 2,549.366 s summed turn time,
52 data credits and **$0.31469218 API equivalent**. The three excluded runs
accounted for $0.29913580 (95.1%) of that estimate. Reproduce both denominators
and total resource use with `python3 compare.py --published --phase1f`.
