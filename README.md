# TradingOrchRL

## Risk-aware selective escalation

Can four execution metrics guide review decisions as well as an LLM that
reads the draft? We compared **reinforcement learning**, **evolutionary
optimisation** and **risk-aware LLM judgement** on 30 financial questions
across 12 issuers. Always Accept, Always Escalate and Oracle provide reference
points.

At the primary risk setting, RL and evolutionary optimisation each withheld
10 drafts and caught 7 of 8 failures. The LLM withheld 11 and caught 6.
Seven failures were explicit abstentions. All three caught the one wrong
number. This measures screening, not correction.

[Study and limitations](experiments/adaptive_verification/escalation/README.md) ·
[Supplementary comparisons](experiments/adaptive_verification/escalation/supplement.md) ·
[Research site](https://zhongnz.github.io/TradingOrchRL/research/escalation.html)

Replay offline with NumPy and SciPy:
`python3 experiments/adaptive_verification/compare.py --escalation --published`.

## Adaptive verification pilot

On the [five-question numerical benchmark](experiments/adaptive_verification/simple_benchmark/README.md),
TradingAgents with Luna Medium passed **4/5 before and after verification**.
Audits increased model-equivalent cost by 80.48% and corrected no errors.
Even a controller with hindsight could not improve on accepting every draft.
Expansion under the original correction objective stopped at the pilot gate.

### Earlier stress test (33 attempts)

Can an additional audit by the same model correct financial research errors?
Across five Finance Agent v2.1 development questions, native research passed
0/5, the original audit passed 1/5 and a revised audit passed 0/5.
With manually selected primary disclosures, the same model passed **3/5**
(40/47 rubric items) without additional retrieval. This was a diagnostic
on known questions, not a held-out evaluation. No controller was trained on
these attempts. See the [protocol, findings and limitations](experiments/adaptive_verification/README.md)
and [25 original measurements](experiments/adaptive_verification/pilot_metrics.csv).

The [eight native follow-up attempts](experiments/adaptive_verification/native_metrics.csv)
tested Tauric (three attempts) and Luna at maximum reasoning effort (five).
Only Q6 and Q4 were eligible for matched scoring: Luna Max passed 1/2,
Tauric and Luna Medium 0/2. Four attempts reached agent limits and remain
ungraded. They count toward resource use, including 95.1% of Luna Max's
estimated model cost.

Reproduce the published totals offline with Python 3.11+ (no API keys):

```bash
python3 experiments/adaptive_verification/compare.py --simple --published
python3 experiments/adaptive_verification/compare.py --published
python3 experiments/adaptive_verification/compare.py --published --phase1e
python3 experiments/adaptive_verification/compare.py --published --phase1f
```

## Hedge fund demo (v0.6 meeting demonstrator)

For a consolidated four-policy comparison, run `streamlit run apps/meeting.py --server.address 127.0.0.1`. See [final meeting guide](docs/24_final_meeting.md) for offline convergence benchmarking, matched native execution, and rehearsal.

Launch the unified local research terminal with `streamlit run apps/demo.py --server.address 127.0.0.1`. See [demo guide](docs/23_hedge_fund_demo.md) for authentic replay, live resource-aware execution, matched policy comparison and interactive risk simulation.

## Resource-aware completion (v0.4.2)

Opt-in `--policy resource`: structured supervisor schema, resource envelope,
automatic provenance checks, typed synthesis references, partial evidence
and offline archived compiler replay. See [protocol](docs/22_resource_aware_completion.md).

## Reliable planning experiment (v0.4.1)

Opt-in plan-level supervisor with bounded waves, admissible capability view,
deterministic scheduling, report recovery and mechanical completion gates.
Run the existing acceptance CLI with `--policy plan` and a fresh output
directory. See [protocol](docs/21_reliable_planning.md).

## Financial intelligence foundation (v0.4)

Three-mandate native acceptance suite (dry-run first), mapped primary
financial calculations and bounded LangGraph read-only task batches.
See [setup and experimental protocol](docs/20_financial_intelligence.md).

## LangGraph execution backend

Optional local graph runtime, shared independent gate and capabilities,
SQLite checkpoints and explicit terminal approval interrupts. No automatic
paid replay or parallel execution. Install with
`pip install -e ".[test,gym,workbench,graph]"` and select LangGraph in the
intelligent workbench or pass `--runtime langgraph` to the CLI.
See [runtime documentation](docs/19_langgraph_runtime.md).

## Intelligent Orchestration (Milestone A)

Bounded LLM task planning, dynamic dependency graph, native analyst delegation and local verification/stress capabilities. Scripted offline fixture or explicitly budgeted native execution; no empirically trained RL or trading. See [architecture and setup](docs/18_intelligent_orchestration.md).

    pip install -e ".[test,gym,workbench]"
    streamlit run apps/intelligent_workbench.py --server.address 127.0.0.1

## Research platform

**Risk-sensitive allocation of intelligence in agentic financial systems.**

A simulation-first research platform for comparing fixed, heuristic, bandit, Bayesian and learned supervisory policies under a common financial objective. Integrates pinned native [TradingAgents](https://github.com/TauricResearch/TradingAgents) workers through frozen evidence; no upstream code copied. No live trading or brokerage connectivity.

## Agentic Assurance Workbench (v0.2 demonstration)

The local assurance dashboard adds an observable claim registry, targeted
frozen-source verification, fixed/adaptive paths, explicit budgeted native
execution and a separate hypothetical scenario-risk panel. No live trading,
semantic truth labels or empirically trained supervisor. See
[setup and limitations](docs/15_assurance_workbench.md).

    pip install -e ".[test,gym,workbench]"
    streamlit run apps/assurance_workbench.py --server.address 127.0.0.1

## Decision Workbench (research demonstration)

Local dashboard and CLI connect fixed and adaptive heuristic supervisors to frozen-evidence native analysts, with intact archive replay and hypothetical human-assessed scenario VOI. Fixture mode works without an API key. Not empirically trained RL or a trading system. See [setup and limitations](docs/14_decision_workbench.md).

    pip install -e ".[test,gym,workbench]"
    streamlit run apps/decision_workbench.py --server.address 127.0.0.1

## Quick start

    python -m venv .venv
    # Activate the environment for your operating system.
    pip install -e ".[test]"
    pytest -q
    tradingorchrl --episodes 500 --batches 20 --batch-size 256 --output results/smoke.json

Optional Gymnasium/SB3 adapter: pip install -e ".[rl,test]".

The CLI runs a synthetic development/calibration pass, validation, and held-out synthetic evaluation. It reports cost, regret, downside ES, and the objective for each policy, plus exact model-informed planning references. All results are synthetic; they do not demonstrate real-world investment performance. Use multiple independent seeds and larger samples before interpreting tails.

## Architecture

    Public event context + observed evidence
        -> interchangeable supervisor (fixed / heuristic / bandit / VOI / RL / DP)
        -> action mask + independent simulator execution check
        -> synthetic evidence workers / hypothetical human escalation
        -> common missing-data-aware terminal decision
        -> independent payoff, regret, downside and cost evaluator

The primary objective is E[C + D] + lambda ES_alpha(L_down). Delay is represented only through terminal P&L. All values use basis points of a common fund NAV.

## Specifications

- [01 Environment and economic loss](docs/01_environment_and_economic_loss.md)
- [02 Information state and evidence](docs/02_information_state_and_evidence.md)
- [03 Actions and governance](docs/03_actions_and_governance.md)
- [04 Policy and risk optimisation](docs/04_policy_and_risk_optimisation.md)
- [05 Experimental protocol](docs/05_experimental_protocol.md)

## Status

Implemented: finite synthetic simulator, Gymnasium adapter, empirical ES, exact fixed-threshold DP and support search, myopic policies, simple contextual macro-bandit, masked trajectory REINFORCE, synthetic model fitting, reproducible CLI, optional corrupted-news stress test and test suite.

Since the synthetic implementation, native analysts, historical SEC snapshots, governance controls, branching experiments and hypothetical correlated observations have been added. Empirical transition calibration, integrated learned control, full PPO, robust/dynamic risk and held-out financial evaluation remain outstanding. The current synthetic model is deliberately small and is an implementation benchmark, not a validated financial simulator.

No licence for new project code has been selected; upstream licence is not a licence grant for this repository.

## Exact diagnostics and multi-seed experiments

    tradingorchrl --seed 42 --episodes 500 --batches 50 --batch-size 256 --checkpoint-every 10 --stress --trajectories --output results/exact42.json
    tradingorchrl-sweep --seeds 42,44,46 --lambdas 0,0.05,0.1,0.25,0.5,1 --batches 100 --batch-size 512 --output-dir results/phase1b

Every single run now includes independent exact population evaluation of all eleven policies, checks agreement with DP, and reports exact stress ES changes when enabled. Checkpoints use the known simulator only as a diagnostic, not a training signal; do not tune on final reported diagnostics. The sweep exports per-run JSON, exact_points.csv, risk_frontier.csv (across-seed means/SD and sampled nondominated flags), convergence.csv, standalone SVG plots and manifest.json. Optional trajectories preserve paired terminal metrics and action traces. Seed variation includes fitted synthesis variation; exact evaluation eliminates Monte Carlo test noise conditional on each fitted synthesis, not variation across training runs. No confidence intervals or real financial evidence claimed.

Use a fresh or empty output directory for each sweep. Nonempty directories are rejected before any experiment runs; existing results are never deleted or overwritten by the sweep. The manifest is written only after successful completion.

## Diagnose RL optimality gaps

    tradingorchrl-diagnose --seed 42 --lambda 0.5 --updates 100 --batch-size 256 --learning-rate 0.02 --output results/diagnostics42.json

Compares sampled REINFORCE with a privileged exact-gradient control at the same linear architecture, initialization, gradient scaling, learning rate and update count. The latter uses the true simulator likelihoods and exact global VaR and is not a fair model-free competitor. Also reports immediate STOP, oracle initial actions and occupancy-weighted oracle imitation (greedy and stochastic) as capacity probes. Imitation success demonstrates a reachable representation; failure does not prove linear incapacity. Differences between exact and sampled updates can include quantile estimation error. No hyperparameters are tuned on the diagnostic here.

## Phase 2 empirical development pilot

F0 remains unchanged. See [empirical pilot protocol](docs/06_empirical_pilot.md). The new calibration CLI collects five SEC 8-K earnings events into hashed snapshots, then runs isolated native TradingAgents news/fundamental workers with a frozen tool dispatcher. No upstream vendor tools are executed. Sentiment is excluded (upstream prefetches live feeds). Market adapter requires externally supplied archived market snapshots. The SEC pilot assumes availability at acceptance plus 24 hours, explicitly not verified publication. No empirical calibration claim until independent labels and reviewed point-in-time data exist.

Use Python 3.11+ in a separate empirical environment:

    pip install -e ".[test]"
    pip install "tradingagents @ git+https://github.com/TauricResearch/TradingAgents.git@c4544913a14ed3df5f1ed7b9e8483270ce20682a"

Set SEC_USER_AGENT to your real name/organisation and contact email, and OPENAI_API_KEY locally (never commit either). Collect and inspect the snapshots first:

    tradingorchrl-calibrate collect --output-dir results/sec-pilot
    # See the paid pilot safeguards (v2) below for the required budgeted run command.

Second command can incur API charges (30 native worker invocations, up to 3 model turns each at default max-rounds). It does not enforce a hard dollar budget. Use a provider-side spending cap; select a compatible model and record its version. Native integration needs local dependency/provider validation. Output directories must be empty. Manual claim labels are queued, not generated as truth. No live trading.

After independent review, fill a copy of label_queue.json with adjudication (supported/unsupported/contradicted/indeterminate), canonical_claim_id and adjudicator. Create inventory.json mapping each event_id to independently identified canonical claim IDs. Then run:

    tradingorchrl-calibrate summarize --runs results/native-pilot --labels results/reviewed-labels.json --inventory results/inventory.json --output results/calibration-summary.json

The summary reports descriptive discovery and marginal coverage, unsupported/contradicted rates, latency and token counts when available. It rejects missing or unresolved labels and unparsed reports; no inferential results or confusion matrix are asserted.

### Paid pilot safeguards (v2)

The paid run command above now requires explicit budget parameters. First collect the five-event dataset, then select one event and one branch for a provider smoke test. Set MODEL_ID, INPUT_CEILING (full model context/billed input upper bound), INPUT_RATE and OUTPUT_RATE (conservative USD per million token rates for that exact model) and PILOT_BUDGET locally; do not guess prices. Example shell command:

    tradingorchrl-calibrate run --events results/sec-pilot --output-dir results/native-smoke --event AAPL --branch news --model "$MODEL_ID" --input-token-ceiling "$INPUT_CEILING" --input-usd-per-million "$INPUT_RATE" --output-usd-per-million "$OUTPUT_RATE" --output-token-cap 2500 --max-calls 3 --budget-usd "$PILOT_BUDGET" --allow-assumed-availability --dry-run

Replace --dry-run with --execute-paid only after reviewing the plan. A full run uses a fresh directory, omits --event/--branch, and sets an appropriate call cap and budget. Resume with exactly the same scientific settings, intact budget.json and --resume; explicit call/dollar limits may be increased, but token/rate terms may not change. The ledger reserves the stated full-context cost before each native model turn, reconciles reported tokens, and conservatively retains reservations for unknown outcomes. It is an estimated spend gate conditional on correct ceilings/rates, not a guaranteed invoice cap. Provider-side billing controls remain necessary; no automatic retries. If a process crashes with .run.lock present, verify no process is active before manually removing that lock; unresolved reservations are retained. Completed worker checkpoints are validated and reused; interrupted individual workers may need rerunning. Store reviewed labels outside label_queue.json.

Evidence logs now distinguish eligible and actually served source IDs/families, hash exact tool responses and inherited reports. The SEC-only pilot remains a shared-source reasoning experiment; genuinely independent archived news/market sources must be added and validated before studying source complementarity.

## Controlled governance experiment (development only)

Preserve the original Apple smoke report as an exploratory observation. Run a fresh randomized-order A/B/C/D comparison: A = original adapted native reference; B = event-specific mandate; C = B plus available-tool masking and capability registry; D = C plus deterministic primary-retrieval completion gate. The gate can request continuation only within the same turn cap, otherwise marks incomplete. No additional turns or fabricated findings. Reuse the original SEC dataset; see docs/07_governance_experiment.md. The CLI uses the same budget/resume semantics as calibration. Example dry run (use confirmed model/rate settings):

    tradingorchrl-governance --events results/sec-pilot --event AAPL --repetitions 5 --model gpt-4.1-mini-2025-04-14 --input-token-ceiling 1047576 --input-usd-per-million 0.40 --output-usd-per-million 1.60 --output-token-cap 2500 --max-calls 60 --budget-usd 5 --allow-assumed-availability --output-dir results/apple-governance --dry-run

Switch to --execute-paid only when ready. Reports include summary CSV/JSON, full prose and claim review queues, trial/checkpoint JSON and ledger. Model access and current pricing must be confirmed. The dollar gate may stop before all trials; resume with unchanged scientific settings and increased explicit limits as needed. Do not confuse primary retrieval, citation matching or valid JSON with semantic completeness or accuracy.

## Phase 2D: offline financial evaluation

Preserve E01 original run directory. No API key or paid calls required. The evaluator checks original trial checkpoints and snapshot hashes, recovers only unambiguous JSON citation formats, retains original strict metrics, and creates a variant-blinded review queue. The Apple reference is a selected 56-fact inventory (28 metrics with comparators) transcribed independently from the original SEC earnings exhibit, not from agent reports; second-review approval required before research use. Ten accounting reconciliation checks run before export. No economic materiality assigned.

    tradingorchrl-evaluate prepare --runs results/apple-governance --event results/sec-pilot/AAPL.json --inventory benchmarks/corporate_earnings/apple_2025q1_inventory.json --output-dir results/apple-evaluation --allow-assumed-availability

Keep review_key_PRIVATE.json separate from reviewers. Copy blinded_review_queue.json to a new file, label every fact correct/incorrect/omitted/indeterminate with reviewer and report excerpt; optionally add observation {value,unit,period,scope,rounding_increment} for deterministic numerical checks. Review full prose for unsupported assertions separately; these notes are not automatically scored. Then:

    tradingorchrl-evaluate score --prepared results/apple-evaluation --reviewed results/apple-reviewed.json --output-dir results/apple-scored

See docs/08_financial_evaluation.md. This initial evaluator handles one event per run, not a general financial NLP judge. XBRL and multi-event source collection are future work.


## Phase 2E: complementary channels and hypothetical economic replay

Preserve E01. SEC Company Facts covers standard entity-wide tags, not all product/geographic facts. The collector uses exact start/end/unit, accession and acceptance+24h assumed availability. No later restatement, YTD substitution or guessing missing dimensions. The Apple mapping covers 36 of 56 reference facts in principle, not guaranteed availability. Check reconciliation_PRIVATE.json; raw aggregates and reference comparisons are evaluator-only.

    tradingorchrl-channels xbrl --event results/sec-pilot/AAPL.json --inventory benchmarks/corporate_earnings/apple_2025q1_inventory.json --quarter-starts benchmarks/corporate_earnings/apple_2025q1_quarter_starts.json --output-dir results/apple-xbrl --allow-assumed-availability

Requires SEC_USER_AGENT as before, no OpenAI key. Market import requires a licensed/local archive CSV with exact header ticker,session,close_at,available_at,close,volume. Use unadjusted prices and timezone-aware timestamps; the importer does not verify corporate actions or exchange calendars. Do not fabricate rows. No provider subscription is bundled.

    tradingorchrl-channels market --event results/sec-pilot/AAPL.json --csv /path/to/market.csv --provider YOUR_PROVIDER --archive-id YOUR_ARCHIVE_ID --output-dir results/apple-market --allow-assumed-availability

Run a no-API diagnostic (optional --xbrl results/apple-xbrl/xbrl_snapshot.json and --market results/apple-market/market_snapshot.json):

    tradingorchrl-replay --event results/sec-pilot/AAPL.json --terms benchmarks/corporate_earnings/replay_terms_example.json --outcomes benchmarks/corporate_earnings/replay_outcomes_example_PRIVATE.json --output-dir results/apple-replay --allow-assumed-availability

Scenario probabilities, hedge fees, delay, exposure and acquisition costs are hypothetical. The replay is NOT a historical backtest or empirically calibrated RL environment. The policy sees only acquired channels; the outcome distribution is evaluated after terminal hold/hedge. Immediate hold, immediate hedge, a fixed market rule and acquire-all-then-same-rule are diagnostic controls, not validated strategies. No model calls or real trades. See docs/09_complementary_channels.md.


## Phase 2F: evidence-conditioned decisions and value of information

The joint finite model supports dependent observations, explicit acquired-unavailable states, and common terminal optimisation at a single episode-level precommitment CVaR threshold. Four hypothetical scenarios test no information, redundant evidence, complementary information (XOR positive control), and missing verification. Exact DP enumerates all attainable loss atoms for the global threshold. Myopic/fixed/stop policies use a loss-atom candidate sweep, not an exact optimiser over heuristic threshold families.

    tradingorchrl-voi --terms benchmarks/corporate_earnings/replay_terms_example.json --models benchmarks/corporate_earnings/voi_models_example.json --output-dir results/voi-development

Then replay the actual Apple frozen primary and XBRL evidence with hypothetical model and feature rules. Fixed acquisition deliberately exercises both channels even if the optimal planner would stop earlier:

    tradingorchrl-condition --event results/sec-pilot/AAPL.json --xbrl results/apple-xbrl/xbrl_snapshot.json --terms benchmarks/corporate_earnings/replay_terms_example.json --model benchmarks/corporate_earnings/condition_model_example.json --rules benchmarks/corporate_earnings/condition_rules_example.json --mode fixed --lambda 0.5 --output-dir results/apple-conditioned-fixed --allow-assumed-availability

Repeat with --mode exact and a fresh output directory results/apple-conditioned-exact. Neither command needs an API key. The real bridge encodes only acquired observations; Apple-specific extraction is deliberately narrow. It does not read the evaluation inventory or private reconciliation file. Out-of-support evidence results in abstention. Missing market data is marginalised before planning. Actual market data and outcome labels are still needed; hypothetical posterior probabilities are NOT empirical estimates. See docs/10_evidence_conditioned_decisions.md.


## Phase 3A: empirical dataset construction

The fixed purposive ten-issuer universe is in benchmarks/empirical_earnings/universe.json (2025-01-01 through 2026-03-31; roughly 50 quarterly earnings candidates, not guaranteed). E01 is development. No paid LLM calls.

    tradingorchrl-dataset plan --universe benchmarks/empirical_earnings/universe.json --output-dir results/earnings-plan
    tradingorchrl-dataset collect --plan results/earnings-plan/plan.json --output-dir results/earnings-candidates

Set SEC_USER_AGENT as in earlier collection. Review every candidate against its frozen filing: include boolean, reviewer, reason, and for included rows fiscal_period_end and literal supporting source_excerpt. Save reviewed copy outside original directory; no automatic approval. Exclude non-quarterly earnings and duplicate issuer fiscal periods. Then:

    tradingorchrl-dataset seal --collection results/earnings-candidates --reviewed results/earnings-reviewed.json --output-dir results/earnings-sealed

Separate development (before 2025-10-01), validation (2025-Q4) and test (2026-Q1, by event cutoff). Collection staging contains all splits; keep test materials with an independent evaluator. No test outcomes for tuning.

Market archive schema and calendar contract: docs/11_empirical_dataset.md. Import one split at a time, keeping private output separate:

    tradingorchrl-market-labels --split results/earnings-sealed/development --calendar /path/to/calendar.csv --bars /path/to/bars.csv --provider PROVIDER --archive-id ARCHIVE --calendar-id CALENDAR --public-dir results/dev-market --private-dir results/dev-outcomes-private --allow-assumed-availability

Reviewed financial row mappings require literal source anchors and periods; see benchmarks/empirical_earnings/financial_mapping_example.json (replace placeholders; one mapping per sealed event, no automatic review). Use empty metrics for unsupported layouts, not invented data.

    tradingorchrl-financial-features --split results/earnings-sealed/development --mappings /path/to/reviewed-mappings.json --output-dir results/dev-financial --collect-xbrl --allow-assumed-availability

No market provider is bundled. The pipeline does not yet fit outcome/observation laws or run branching LLM trajectories. Price labels are gross open-to-close returns with conservative corporate-action and split-boundary exclusions. Daily data cannot identify minute-scale latency effects; no live execution guarantees.
