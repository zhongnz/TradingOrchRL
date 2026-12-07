# Milestone A — Intelligent orchestration engine

Separate bounded execution loop above existing TradingAgents adapter, claim
registry, targeted verifier and budget ledger. Previous experiments and
workbenches remain available. The adapter's optional delegated research
question is only used by this new engine; default experimental prompts
and records are unchanged.

## Offline acceptance

    pip install -e ".[test,gym,workbench]"
    pytest -q
    tradingorchrl-orchestrate --objective "Assess the earnings disclosure and risks" --output-dir results/intelligent-fixture
    streamlit run apps/intelligent_workbench.py --server.address 127.0.0.1

Offline uses invented evidence and a scripted supervisor; it tests the
execution engine, not LLM planning quality. The UI displays the final task
dependency graph, trace, registered claims, verification and final comments.
All tasks, including cancelled/failed ones, remain in the audit trail.

## Paid LLM baseline

Select LLM + native financial analysts (paid) in the dashboard, choose a
sealed development event, enter verified model/pricing/token limits, confirm
and submit once. Or CLI:

    tradingorchrl-orchestrate --objective "Identify reported revenue, earnings and cash-flow changes and assess uncertainties relevant to the position" --split results/earnings-sealed/development --event-id AAPL-0000320193-25-000055 --allow-assumed-availability --model MODEL --input-token-ceiling INPUT_CAP --input-usd-per-million INPUT_RATE --output-usd-per-million OUTPUT_RATE --max-calls 30 --budget-usd BUDGET --execute-paid --output-dir results/intelligent-native

Replace placeholders with confirmed provider terms. Local API key and exact
existing TradingAgents pin required. Supervisor and native workers use the
same model by default, share one durable budget ledger and have no automatic
provider retry. No new requests on widget rerender. This is a baseline to
evaluate, not a trained or validated intelligent investment policy.

## Architecture

A user-authorised mandate fixes one historical event, exposure, risk-aversion
scenario input, capability permissions, task/action/proposal limits and a
soft deadline. The LLM sees this mandate, capability descriptions, earlier
task outputs, registry and remaining resources. It returns exactly one
typed action: create, revise, cancel, execute, finish or escalate. Creation
and revision may reference only earlier tasks, preventing cycles; execution
requires completed dependencies. The gate checks permissions, target IDs,
caps and terminal conditions independently. Three consecutive invalid proposals
end the run. Each failed task can be reconsidered by cancelling/revising
dependent pending tasks. No arbitrary tools, code execution or trade endpoint.

Capabilities: targeted native fundamentals/news (both from frozen company
disclosure, not external news); lexical frozen passage retrieval; local
claim provenance verification; hypothetical deterministic stress comparison.
Native analysts receive only explicitly selected dependency task results
and their delegated question. No evaluator answers, future returns or
private labels. A final synthesis references registered claim IDs and
explicit uncertainties; this does not establish semantic correctness.
Source matching, no external source retrieval and no cross-asset portfolio
reasoning. Free text reasoning/comments may contain errors and must be reviewed.
The gate enforces structural authority, not semantic alignment of free text
with the mandate. Prompt injection remains a research risk.

Sequential execution only, no parallel execution, general-purpose agent
framework dependency or arbitrary tool discovery. Caps are bounded, and
deadline checks occur between actions (provider timeout is per call; no
hard cancellation). No resume after interruption. Use a fresh directory.
Persist orchestration.json after proposals/actions, before delegated
execution, with raw proposals, task results, full native records and
shared budget summary. Budget ledger is authoritative for accounted spend.
The state view is hashed, not separately stored at every decision. UI is
localhost-only and not an authenticated production deployment. Do not
send confidential data to a provider through this demo.

Next: actually execute and audit a few native LLM-supervised investigations,
compare fixed/LLM baselines, expand capability coverage and semantic
verification, then formalise decision points for RL/RSRL. Do not claim
intelligent policy quality solely from scripted offline tests.
