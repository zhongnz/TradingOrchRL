# Risk-aware selective escalation in financial research

Can a policy trained on four execution metrics decide which drafts need
review as effectively as an LLM that can read the question and answer?
We compare three approaches on the same 30 drafts:

- **Reinforcement learning (RL):** gradient-based optimisation of a one-step
  policy using both possible action outcomes.
- **Evolutionary optimisation:** population-based search over the same five
  policy parameters, using the same data and objective.
- **Risk-aware LLM:** semantic judgement by GPT-6 Luna Medium using the
  question, draft, execution metrics and risk setting.

**Accept** releases the draft automatically. **Escalate** withholds it.
We simulated these decisions offline. No analyst reviewed the drafts and
we did not assume that an escalation would correct the answer.

## Findings

**RL and evolutionary optimisation made identical decisions** on all 90
question–threshold combinations. At the primary setting (τ = 0.20), both
released one more draft and intercepted one more failure than the risk-aware
LLM. Their mean objective was 17.7% lower, including the LLM's inference
charge. This is a difference in cost plus penalties, not a cash saving.

Of 30 drafts, 22 passed and eight failed. Each escalation is either an
intercepted failure or a correct draft sent for unnecessary review.

| Approach at τ = 0.20 | Released | Escalated | Failures caught | Correct drafts withheld | Failures released | Mean objective ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reinforcement learning | 20 | 10 | 7 | 3 | 1 | $0.009127 |
| Evolutionary optimisation | 20 | 10 | 7 | 3 | 1 | $0.009127 |
| Risk-aware LLM | 19 | 11 | 6 | 5 | 2 | $0.011096 |

**Reference benchmarks.** Always Accept releases all 30, including eight
failures ($0.015127 per question). Always Escalate withholds all 30, including
22 correct answers ($0.012727). The Oracle knows the grades, withholds only
the eight failures and releases 22 correct drafts ($0.007446). It is a
hindsight bound, not a deployable controller.

![RL and evolutionary optimisation coincide at all three settings. At the primary setting, 1 of their 20 releases failed, versus 2 of 19 for the LLM.](risk_coverage.png)

At τ = 0.40 the LLM released fewer failures than either numerical policy
(one versus two), but also released fewer drafts (20 versus 23). At τ = 0.10
the numerical policies released 19 drafts with no observed failures, while
the LLM released 20 with two failures. The LLM made independent decisions
at each setting, so its decisions need not change monotonically.

This three-way focus is a presentation choice made after collection. The
[supplement](supplement.md) reports the other four comparisons, including
a baseline that scored better than all three approaches. The frozen protocol,
measurements and full replay are unchanged.

### What the failures tell us

All six lookups and twelve calculations passed. Only four of twelve footnote
tasks passed. The [failure breakdown](outcomes.csv) shows seven explicit
`UNAVAILABLE` responses and **one incorrect number**, Broadcom raw materials
inventory (E28). All three approaches withheld E28 at every threshold. At the
primary setting, the numerical policies released Nike's abstention; the LLM
released the Costco and Coca-Cola abstentions.

Every failure coincided with a failed tool or an empty filing read, but two
correct answers also showed those warnings. With 12 issuers, one run per
question and no failures without a warning, this study cannot establish how
well the controllers detect plausible but incorrect figures after clean
executions. The frozen loss treats abstentions and wrong numbers equally,
although their consequences can differ.

### Measured resources

All 30 native turns completed in separate sessions with no caps or manual
grading. They consumed 3,078,990 tokens, 486.518 s of turn time (516.595 s
CLI wall time), 63 Tauric data credits and $0.16578996 model-equivalent.
Source screening and archiving used a separate 68 data credits. There were
111 filing reads (29 empty), three failed tools and one specialist invocation.
The 90 valid LLM decisions used 886,902 tokens and 302.456 s of summed CLI wall
time, costing $0.04784660 equivalent. Total collection cost: **$0.21363656**
equivalent, not including assumed reviews. A deployment uses only one threshold:
the primary LLM run added $0.01587232, 295,508 tokens and 101.524 s across
30 drafts. The LLM used the ChatGPT-backed Codex CLI 0.172.0; these numbers
include its context overhead. Some calls overlapped later research sessions.

## Study design

Commit `a2b57ad` froze the [questions](questions.jsonl), [protocol](protocol.json),
private key checksum, [12 SEC accessions](sources.jsonl), issuer groups, costs,
optimizer settings and controller prompt before the first research run.
The earlier [verification pilot](../simple_benchmark/README.md) motivated the
change of endpoint. Neither its ten sessions nor the 33 stress-test attempts
are training or evaluation observations here.

The development pilot's second workflow added 80.48% in model cost without
correcting any of its five answers. That motivated testing whether to
withhold a draft separately from how to correct it.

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
risk. All rates use pooled held-out counts.

## Controllers

**RL (P5) and evolutionary optimisation (P6)** use failed tool calls, filing
attempts, empty reads and total tokens. Each training fold supplies its own
mean and population standard deviation. Constant features map to zero. Both
methods minimise `mean((τ − L) sigmoid(Xw+b)) + β‖w‖²` over delivered
training drafts and escalate when the policy probability exceeds 0.5.
P5 uses the exact gradient of the full-information contextual bandit
objective. P6 retains the best candidates and mutates their parameters.
This is a single decision per draft, not sequential RL.

**Risk-aware LLM (P4)** sees the question, draft, four trace counts and threshold. Each decision
  uses a fresh GPT-6 Luna Medium session in an empty directory with web search,
  shell, browser, plugins and delegation disabled. The client is separate from
  TradingAgents. Unexpected tool events invalidate the run; invalid decision
  text triggers withholding without another attempt. No labels or source
  packets enter this prompt. Client token overhead is included.

The reference IDs are Always Accept (P0), Always Escalate (P1) and Oracle
(P8). The IDs match the original files. The LLM has extra information and
extra cost, so this is a comparison of complete systems, not equal inputs.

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
