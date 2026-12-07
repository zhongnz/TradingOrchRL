# Optional LangGraph runtime (migration phase 1)

The original task semantics and financial capabilities are shared by both
runtimes. The Python reference loop and the LangGraph StateGraph call the
same explicit serialisable Runtime.propose, validate and apply transitions.
Graph nodes are separate proposal, gate, approval and execution nodes, not
a single node wrapping the old loop. The gate revalidates before side effects.
Graph routing is deterministic; LLM proposals do not control routing directly.

## Install and run

    pip install -e ".[test,gym,workbench,graph]"
    pip check
    pytest -q
    tradingorchrl-orchestrate --runtime langgraph --objective "Assess earnings disclosure and risk" --output-dir results/graph-fixture

Reference backend remains default for existing CLI scripts. Add
--runtime langgraph to an explicitly authorised native execution command
to use the graph backend. No paid calls are required for the fixture.

Each graph run saves orchestration.json, run_plan.json and
graph-checkpoints.sqlite, plus budget.json for paid mode. SQLite uses a
fresh file and one thread within the locked run directory. These are local
research artefacts; contain full investigation data, are not encrypted and
must be protected. No hosted tracing service or LangSmith integration added.
If the environment has tracing variables configured, disable them before
handling sensitive data; do not use confidential data with this demo.

## Human approval interrupts

    tradingorchrl-orchestrate --runtime langgraph --review-executions --objective "Assess earnings disclosure" --output-dir results/graph-reviewed-fixture

The graph pauses after the independent gate accepts each execute action,
before any worker side effect. The CLI prints the task identity, objective,
dependencies and proposal hash; type approve to resume that task. Any
other response, EOF or keyboard interruption denies and ends the run for
review. The task is revalidated and the deadline checked after approval.
A rejection cannot be bypassed by model-generated approval. Approvals are
in-process only; a checkpoint file is not authority to restart a paid run.

## Scope and safety

LangGraph dependency range is aligned with the existing pinned TradingAgents
release (langgraph >=1.2.12, sqlite >=3.1.1); the extra bounds major versions.
CI includes the graph tests. Local native dependency installation and live
model execution still require acceptance testing.

Checkpointing stores full serialisable state between nodes. The JSON audit
and budget ledger are still authoritative for external calls; a graph
checkpoint is not transactional with an API request. No automatic retry,
checkpoint time travel, cross-process resume, parallel execution, or exactly-
once provider guarantee. A failed paid call may consume budget. Never
manually replay a paid graph node. Future safe resume needs durable
idempotency/attempt reconciliation and a validated resume policy. Parallel
paid scheduling also needs concurrent budget reservations and deterministic
registry merge. Both are deliberately deferred. Interactive CLI approvals
are available; the dashboard runtime selector launches a fresh graph without
approval interrupts. To require approvals, use the documented CLI flag.

The state machine refactor is covered by existing reference tests, graph
equivalence tests, gate rejection, decision limits, approval allow/deny and
SQLite checkpoint inspection. Offline fixtures test execution semantics, not
financial reasoning, native model quality or learned RL.

## Dashboard

    streamlit run apps/intelligent_workbench.py --server.address 127.0.0.1

Select LangGraph (local SQLite) under Execution runtime and run the offline
scripted fixture. Reference remains the default, so existing experiments are
not silently migrated. Every submitted run receives its own directory and
checkpoint file. Rerendering or changing the runtime selector does not
launch or replay an existing run. The dashboard displays the runtime used
for the last submitted result, not merely the currently selected option.
