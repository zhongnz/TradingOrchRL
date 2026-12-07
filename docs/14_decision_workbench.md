# Decision Workbench — research demonstration MVP

Connects interchangeable supervisors to bounded native analysts without changing the research experiments. Not empirically trained RL, a trading system or a validated financial risk model. Every investigation requires human review. No orders.

## Install and launch

From the repository root in the empirical environment:

    pip install -e ".[test,gym,workbench]"
    pytest -q
    streamlit run apps/decision_workbench.py --server.address 127.0.0.1

Synthetic fixture works offline, with invented evidence and signals. At low exposure the heuristic can stop after one worker; at high exposure it continues. Historical mode reads the existing completed local development archive: select event and intact trial. A different first report never gets spliced into another trajectory. Comparison is restricted to stopping/prefix decisions on the chosen path. The dashboard never makes API calls.

## CLI (no cost)

    tradingorchrl-workbench --mode fixture --policy heuristic --exposure-bps 100 --output-dir results/workbench-demo-low
    tradingorchrl-workbench --mode fixture --policy heuristic --exposure-bps 800 --output-dir results/workbench-demo-high

Historical replay (select actual event and trial IDs from run_plan.json):

    tradingorchrl-workbench --mode archive --split results/earnings-sealed/development --archive results/branch-expanded --event-id EVENT_ID --trial-id TRIAL_ID --allow-assumed-availability --policy heuristic --output-dir results/workbench-archive

## New native worker execution

Only CLI can incur charges, with explicit opt-in, local API key, pinned TradingAgents and all budget terms. Example rates and ceilings are existing experiment assumptions; confirm current model access and prices independently before execution.

    tradingorchrl-workbench --mode paid --execute-paid --split results/earnings-sealed/development --event-id AAPL-0000320193-25-000055 --allow-assumed-availability --policy heuristic --exposure-bps 100 --model gpt-4.1-mini-2025-04-14 --input-token-ceiling 1047576 --input-usd-per-million 0.40 --output-usd-per-million 1.60 --output-token-cap 2500 --max-rounds 2 --max-calls 6 --budget-usd 2 --output-dir results/workbench-native

Variant C frozen evidence and tool masking; at most two distinct native roles (news/fundamentals). No verification or market worker wired into this demonstration. New locked output directory, durable API budget ledger, completed worker checkpoints; resume not supported for workbench runs. No public hosting, authentication or production sandbox.

## Policy semantics

- fixed: invoke all permitted roles up to cap.
- heuristic: fundamentals first where available, then continue on weak mechanical retrieval/quotation diagnostics or hypothetical stress exposure of at least 100 NAV bps. Thresholds illustrative, not calibrated. Quotations are not financial correctness.
- scenario_voi: compare stop vs one more worker with fixed-threshold Rockafellar–Uryasev transformed cost using existing symmetric hypothetical P&L. Assumptions: prior adverse .25, returns -.20/+ .03, symmetric role accuracies .80/.65, conditional independence, cost .002 NAV bps per worker, half-life four abstract steps, 50% hedge fraction, 12 bps position fee. Config exposes these assumptions; dashboard exposes exposure, lambda, eta, worker cap. Fixed eta is user supplied, not globally optimised. Hypothetical only, no actual trade or financial forecast. Archive/paid CLI requires human assessment of each observed report as adverse, benign or unavailable. Unavailable stops without updating posterior. Fixture supplies invented benign signals. Historical dashboard does not infer financial signals.

No private reference inventory, future outcome or reviewed labels are used by the supervisor. The existing synthetic REINFORCE, DP and correlated-observation models remain separate. Empirical transition estimation, integrated learned policy, semantic verification and prospective validation remain future work.

Completed CLI writes workbench.json with assumptions, decisions, reports, citation diagnostics and known reported token cost and latency. Actual paid ledger is authoritative for application-side cost accounting; reported token totals are descriptive.
