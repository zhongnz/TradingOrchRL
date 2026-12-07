# v0.4.1 — plan-level reliability increment

The original action-level policy remains the default and its report parser
is unchanged. New policy: --policy plan in the acceptance runner. Model
calls propose bounded waves (1–3 tasks), finish or escalate. A deterministic
compiler validates the entire wave before scheduling; new task IDs are
assigned by the runtime, dependencies use earlier wave keys or completed
task IDs. The same independent gate rechecks each execution. Capabilities,
remaining limits, known eligible claims and finish eligibility are exposed
in the view. Failed dependencies cancel dependent tasks, not independent
tasks; the planner can replan the remaining investigation. Graph nodes
separate proposal, validation, wave registration and scheduling. No paid
parallel execution, replay or approval path in this experimental policy.

Report recovery is opt-in for the new policy: one complete unlabelled JSON
claim block (including the observed three-backtick opening and four-backtick
closing fence) can be recovered; ambiguous blocks are rejected. Original
report, source boundary, citation repairs and quotation status remain
auditable. No automatic claim invention or semantic certification.
Regression tests model the previously observed unlabelled fence,
exact_quote alias, invalid task IDs, empty verification targets, empty
uncertainties, failed dependencies and missing risk deliverable.

Acceptance profiles (not hard-coded workflows) specify mechanical evidence
and deliverable checks. Accounting requires mapped financial calculations
when enabled plus targeted evidence inspection and at least one provenance
check if claims exist. Risk requires hypothetical stress and a provenance
check if claims exist. Summary requires a quoted claim or mapped financial
result. These are deliberately stricter than the previous stopping rule;
they are not independent proof of correctness or materiality. The final
synthesis must reference accounting financial results and risk stress
results. Human review and an explicit semantic caveat remain mandatory.
The planner sees compact analyst excerpts and registry citation statuses;
full original results are retained in the trace. No semantic numerical,
period, accounting scope or unit reconciliation is implemented by this
increment. The earlier unit error and prose coverage gap remain open.
No claim of structured provider schema enforcement: JSON mode plus
independent schema validation and bounded recovery.

## Rerun the original experiment

Use exactly the previous acceptance command with these changes:
    
    --policy plan
    --output-dir results/orchestration-acceptance-plan

Start with --dry-run; switch to --execute-paid only with explicit consent.
Keep model, event, rates, caps, seed and mandate parameters constant. Same
model does not guarantee the same stochastic samples. Different completion
gates and prompt mean this is a compound engineering comparison, not an
isolated causal test of planning granularity. Plan proposal count excludes
deterministic scheduler actions; both are recorded. Compare cost, latency,
completion, invalid proposals and independent financial review. Existing
action-level acceptance mode stays default. No native results until run.

Dashboard remains the existing action-level workbench in this increment.
