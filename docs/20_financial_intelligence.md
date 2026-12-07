# v0.4 foundation — acceptance suite, deterministic finance, bounded local fan-out

## Offline setup

    pip install -e ".[test,gym,workbench,graph]"
    pip check
    pytest -q

The new acceptance runner isolates three mandates for one identical frozen
development event: executive summary, accounting consistency investigation
and position-risk investigation. Order is deterministically shuffled; separate
supervisor/backend instances, task state and checkpoint files per case; same
model and scenario assumptions. The entire suite uses one durable budget
ledger plus a per-case call cap. No case receives previous case outputs. An
exhausted global budget skips remaining cases; an unhandled exception aborts
the suite. No auto-retry, resume, or calls on dry run.

    tradingorchrl-orchestration-acceptance --split results/earnings-sealed/development --event-id AAPL-0000320193-25-000055 --allow-assumed-availability --financial-mappings results/development-financial-mappings-v2.json --model MODEL --input-token-ceiling INPUT_CAP --input-usd-per-million INPUT_RATE --output-usd-per-million OUTPUT_RATE --max-calls 72 --case-calls 24 --budget-usd BUDGET --output-dir results/orchestration-acceptance --dry-run

Replace model/rate/token/budget placeholders with confirmed provider terms.
Dry run validates event, mapping and terms and prints the exact plan without
creating files or contacting the provider. Execute by explicitly changing
--dry-run to --execute-paid, with local OPENAI_API_KEY and pinned native
TradingAgents installed. Case cap 24 and suite cap 72 are upper limits,
not required calls. If dollar cap binds earlier, remaining work may not run.
Use a fresh output directory. Keep the ledger and full case traces.

Review summary.json, run_plan.json, budget.json and each case's
orchestration.json. Assess relevance, stopping, accounting semantics,
provenance, stress assumptions, resource use and governance. Differences
between the mandates are not controlled treatment effects or accuracy scores.
The supervisor may fail or run out of budget; do not filter those cases out.

## Deterministic financial capability

--financial-mappings accepts the existing development source-layout maps,
not reference inventories or private evaluator labels. Literal frozen-row
extraction reuses financial_extraction.extract and computes decimal changes.
Only authorised mapped metrics can be extracted; missing/ambiguous rows stay
unavailable. Negative/zero prior values have null percentage change. Map
semantics and period comparability still require review. The mapping is
not independently validated merely because numbers parse. No XBRL data
fetch or reconciliation has been added here. Precomputed result is only
exposed to the supervisor after it delegates the financial capability.
The runtime hides this capability if no mapping is supplied. The workbench
has an optional mapping path. Final synthesis may reference completed local
task IDs and their result hashes (task_findings), as well as analyst claims.
These interpretations remain unreviewed.

## Bounded concurrent local execution

The execute_batch action accepts two or three ready independent local tasks:
retrieve, financial, stress. The gate validates the aggregate execution and
capability caps, dependencies and unique IDs before dispatch. LangGraph uses
Send, independent read-only workers, an additive result reducer and a
deterministic task-index merge. Workers do not mutate the registry or ledger.
The reference runtime executes the same batch serially. Optional CLI approval
covers the entire batch before any worker starts. Neither native analysts nor
claim verification may be batched. Parallel retrieval/stress/calculation is
a foundation for later native fan-out, not evidence of provider latency gains.

Budget reservations, settlements and summaries are synchronised with a
process-local reentrant lock. The existing exclusive run-directory lock still
prevents multiple writers across processes. This is not distributed accounting
or exactly-once execution. Paid parallel execution remains blocked pending
per-task reservation policy, isolated native workers, deadline semantics and
fault/reconciliation tests. No live market prices, automatic XBRL retrieval,
live dashboard streaming, cross-process recovery, or trained RL in this
increment.
