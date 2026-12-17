# Risk-aware selective escalation in financial research

Can a controller intercept incorrect numerical answers without sending every
draft for review? **Accept** means automatic release. **Escalate** means
withhold the draft. This is an offline simulation: no analyst reviewed these
escalations and no replacement answers were produced. We measure errors that
escape automatic screening, not the correctness of an eventual human decision.

## Findings

**The fixed operational rule had the lowest objective among deployable policies
at all three thresholds.** Withholding on any failed tool call or empty filing
read sent 10 of 30 drafts to review. That intercepted all eight failures and
withheld two correct answers (AMD and P&G). The remaining 20 passed, reducing
the number of reviews by two thirds relative to reviewing every draft.

The result mostly reflects missing evidence, not detection of false numbers.
All six lookups and twelve calculations passed. Four of twelve footnote tasks
passed. The [failure breakdown](outcomes.csv) shows seven explicit `UNAVAILABLE`
answers and **one incorrect number**, Broadcom raw materials inventory (E28).
Every failure occurred alongside a failed tool or an empty filing read.
There were no silent failures by this definition. The rule's 0/20 observed
release failure rate is not a reliability guarantee.

At the primary threshold **τ = 0.20**, lower mean objective is better:

- **P3 rule:** 20 released, 0 failures released; $0.007926 per question.
  This was 37.7% below the better fixed policy (withhold all, $0.012727)
  and captured 90.9% of its gap to the hindsight oracle ($0.007446).
- **P9 supervised logistic:** 21 released, 1 failure released; $0.008887.
- **P5 gradient, P6 evolution and P7 grid:** each released 20, including
  1 failure; $0.009127. Gradient and evolution made identical decisions
  on all 90 question–threshold combinations. Grid differed at τ = 0.40.
- **P4 Luna:** 19 released, including 2 failures; $0.011096 with inference.
  Both escapes were explicit abstentions, Costco and Coca-Cola. The LLM
  withheld the sole wrong figure, as did the numerical models. Its decisions
  were independent across thresholds and did not vary monotonically.

![P3 withheld all failures at 67% coverage; learned numerical policies reached zero observed failures at 63% coverage for tau 0.10.](risk_coverage.png)

These are discrete observations, not an interpolated curve. The oracle is
shown only as a bound. With 12 issuer groups, 8 failures (3/3/2 by fold), one
run per question and no unflagged failures, the study cannot establish that
trace counts detect subtle financial mistakes or that semantic review adds no
value elsewhere. The tool signals may simply identify difficult footnote
retrievals. A transparent abstention is not equivalent in harm to a false
number, despite both receiving the same predeclared loss. In deployment an
explicit abstention could trigger review directly. We did not retrofit that
override into the benchmark.

### Measured resources

All 30 native turns completed in separate sessions with no caps or manual
grading. They consumed 3,078,990 tokens, 486.518 s of turn time (516.595 s
CLI wall time), 63 Tauric data credits and $0.16578996 model-equivalent.
Source screening and archiving used a separate 68 data credits. There were
111 filing reads (29 empty), three failed tools and one specialist invocation.
The 90 valid P4 calls used 886,902 tokens and 302.456 s of summed CLI wall
time, costing $0.04784660 equivalent. Total collection cost: **$0.21363656**
equivalent, not including assumed reviews. A deployment uses only one threshold:
the primary P4 run added $0.01587232, 295,508 tokens and 101.524 s across
30 drafts. P4 used the ChatGPT-backed Codex CLI 0.172.0; these numbers include
its context overhead. Some P4 calls overlapped later research sessions.

## Study design

Commit `a2b57ad` froze the [questions](questions.jsonl), [protocol](protocol.json),
private key checksum, [12 SEC accessions](sources.jsonl), issuer groups, costs,
optimizer settings and controller prompt before the first research run.
The earlier [verification pilot](../simple_benchmark/README.md) motivated the
change of endpoint. Neither its ten sessions nor the 33 stress-test attempts
are training or evaluation observations here.

The development pilot's second workflow added 80.48% in model cost without
correcting any of its five answers. Applying the existing failure-or-empty
rule retrospectively would have withheld two, including the sole error.
Neither result establishes how well the rule transfers to new issuers.

We used the latest available annual 10-K at the end of 2025 for each selected
issuer, checking that the financial statements section actually contained the
needed disclosures. Some candidate filings only provided pointers to another
section and were excluded before collection. The filed text was retrieved via
Tauric, not independently downloaded from SEC.gov. Source pages, column headings,
input values and calculations remain private. We checked decimal calculations
against rational arithmetic and froze rounded targets before asking the model.
This checks arithmetic, not independent human transcription or vendor accuracy.

Each of the three folds has two statement lookups, four calculations and four
footnote extractions from four issuers. A filing and all questions about its
issuer stay in one fold. The fiscal periods vary by company; the unit and
rounding instructions are in each prompt. Each question receives one fresh
TradingAgents 1.0.3 session with GPT-6 Luna Medium, native tools and delegation,
sync off and a two-million-token emergency guard. No verification arm.
The [pilot format](../simple_benchmark/protocol.json) specifies the RESULT line.
The grader validates ticker, date, metric and normalized unit, allowing ±0.01
percentage points for percentage answers and requiring the rounded target
otherwise. Citations and intermediate calculations receive no separate grade.
Non-delivery is a failure and forces withholding under every policy.

## Decision and cost

For question *i*, `a=1` withholds the draft and `L=1` denotes a wrong or missing
answer. We minimize the following held-out mean:

    J = mean(C_A + C_controller + a c_R + (1 − a) λ L)

`C_A` is incurred once regardless of action. Only the semantic controller pays
an additional model charge, even when it accepts. Model charges are
API-equivalent estimates using the [existing Luna price schedule](../collect.py),
not bills for subscription use. CPU, subscription and data credits are not
priced as dollars. `c_R = $0.007200484` is a **hypothetical** per-review price,
calibrated to the pilot's mean incremental verification cost. It does not
estimate the wages or latency of human review. We set `λ = c_R / τ` for
`τ = 0.40, 0.20 (primary), 0.10`. A smaller ratio makes missed errors more costly.

For a fixed inference cost, escalate when `P(L=1 | observations) > τ`.
Coverage is the released fraction. Selective risk is errors among released
drafts. Recall is the fraction of errors withheld; precision is the fraction of
withheld drafts that were wrong. Zero denominators produce blanks, never zero
risk. All rates use pooled held-out counts. The random baseline uses ratios
of expected counts. Its per-question entries are probabilities, not draws.

## Controllers

- P0 accepts all delivered drafts. P1 withholds all. P2 withholds half in
  expectation. P3 withholds on a failed tool or an empty filing read. P8 uses
  actual errors in hindsight and is not deployable.
- P4 sees the question, draft, four trace counts and threshold. Each decision
  uses a fresh GPT-6 Luna Medium session in an empty directory with web search,
  shell, browser, plugins and delegation disabled. The client is separate from
  TradingAgents. Unexpected tool events invalidate the run; invalid decision
  text triggers withholding without another attempt. No labels or source
  packets enter this prompt. Client token overhead is included.
- P5 (one-step full-information contextual bandit), P6 (evolutionary search)
  and P7 (grid search) optimize the same logistic policy. For delivered training
  rows the action-dependent objective is `mean((τ − L) sigmoid(Xw+b)) + β‖w‖²`.
  P5 uses the exact gradient. P6 mutates retained elites. P7 evaluates 16,807
  parameter vectors. All deploy the same strict threshold of 0.5 on the
  escalation probability. This is direct policy optimization, not sequential RL.
- P9 estimates error probability with regularized logistic regression and
  withholds above τ. The numerical policies see only failed tools, filing
  attempts, empty reads and total tokens. Each training fold supplies its own
  mean and population standard deviation. Constant features map to zero.
  Nothing is tuned against held-out scores.

## Replay

From `experiments/adaptive_verification`, use Python 3.11+ with NumPy and SciPy
(recorded run: NumPy 2.4.2, SciPy 1.17.1). No network or account is needed:

```bash
python3 -m unittest simple_benchmark.test_pilot escalation.test_escalation
python3 compare.py --escalation --published
python3 -m escalation.plot  # optional figure regeneration, requires Matplotlib
```

Replay refits the numerical models from [research measurements](research.csv)
and reuses the [recorded P4 decisions](decisions.csv). It checks the complete
[out-of-fold predictions](predictions.csv) and [policy results](policy_results.csv).
Public inputs do not support independent regrading or fresh semantic inference.
The code uses a fixed random seed; numerical library differences can affect
near-boundary fits. Private fit coefficients are written to `results/escalation/`.

For the original evaluator only: `python3 collect.py --escalation` and
`python3 -m escalation.decide --live` consume resources. Both preserve started
attempts. `python3 compare.py --escalation --export-escalation` validates
private logs and exports only numeric records; without the export flag it
only writes the private replay. Never commit the `private/` or `results/` trees.
