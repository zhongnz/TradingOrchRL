# Phase 3B.2 — Six-branch development protocol

Run with --design six --all-events --repetitions 3 for the proposed 30-event, 540-trajectory, 900-worker study. Same-role reinvestigation is a compute-matched control for role switching (not identical realised tokens or latency). First reports are independently generated across branches, so compare within event/repetition blocks but do not claim a causal effect conditional on identical first reports. Four-branch default and run plan remain compatible with the original smoke test. Use a fresh run directory for a changed design. Each analyst receives the same frozen SEC sources with variant C. No independent news feed, XBRL or market channel is added yet. Do not treat repetitions as additional independent events.

Run a two-event six-branch dry run and check local tests first. After explicit paid execution and preparation, run:

    tradingorchrl-branching assist --prepared results/branch-six-smoke-review --output-dir results/branch-six-smoke-assist

Suggestions are numeric-only triage, not labels; metric, accounting basis, dates, sign, scope and grounding require reviewer confirmation. Unrecognised table formats and missing candidates do not establish omission. Score unchanged review format using branching score. Additional outputs: fact_transitions.json (status transitions, not causal error propagation), numerical_audit.json (reviewer-specified observations), paired_contrasts.json (cross vs same-role incremental discoveries). Prose clarification and inherited erroneous assertions require independent human review; no automatic causal or semantic classification. Keep reviewer reference assets evaluator-only.

## Market acquisition interface

    tradingorchrl-market-import requirements --split results/earnings-sealed/development --calendar results/us-equity-calendar.csv --output-dir results/dev-market-requirements

Export the indicated tickers/dates from a licensed provider, with columns ticker,session,open,close,volume,corporate_action. Prices must be original unadjusted traded prices, not adjusted closes or back-adjusted opens; volume is raw shares, corporate_action is one of none,split,dividend,other,unknown. Only use none after verified complete corporate-action coverage; unknown is never treated as none. If multiple actions occur use other. Retain original provider file and documented mapping, permanent security identifiers where available, archive date and licence. No provider-specific export transformation or data access is assumed.

    tradingorchrl-market-import import --split results/earnings-sealed/development --calendar results/us-equity-calendar.csv --raw /path/to/licensed-normalised-export.csv --provider PROVIDER --archive-id ARCHIVE --lag-minutes 60 --allow-assumed-availability --output-dir results/dev-market-import

The lag is an illustrative assumption, not proof of historical availability. Inspect missing_sessions.csv, corporate-action counts and provenance before invoking existing tradingorchrl-market-labels on bars.csv. Strict outcome windows and split boundary remain unchanged. Daily bars cannot resolve seconds of analyst latency. Corporate-action exclusion may bias the sample. No live data acquired by this tool.
