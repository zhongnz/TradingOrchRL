# v0.4.2 — Resource-aware completion

New opt-in --policy resource. Action and plan policies remain available.
Resource planner uses a strict OpenAI response JSON schema for the
supervisor, independent semantic/authority validation of action structure,
short claim aliases resolved to canonical audit IDs, and explicit typed
references to completed task results. Analyst report references are labelled
unreviewed; they are not promoted to verified evidence. Provider schema
compatibility is not live-tested; a provider rejection stops the case
without an automatic fallback/retry.

A conservative task-slot envelope checks each wave for capacity needed by
outstanding mechanical deliverables. It reserves a verification slot for
accounting/risk if an analyst is planned and no provenance check has yet
completed. Automatic targeted provenance inspection uses that slot before
the next planning decision, if eligible claims exist. The existing
capability, dependency, task and execution gates remain authoritative.
Feasibility is conditional on successful task outcomes; no guarantee of
data availability, API budget, latency, sufficient semantics or all claims
being checked. The automatic check targets at most five claims, consistent
with the original mechanical completion profile, not all material claims.
If only escalation is admissible, the runtime terminates without another
model call; failed/incomplete states retain deterministic partial evidence,
unresolved gaps and their original status. Partial is never counted as a
finished investigation. No semantic reconciliation or new market data.

## Offline archived compiler replay

    tradingorchrl-orchestration-replay --split results/earnings-sealed/development --event-id AAPL-0000320193-25-000055 --financial-mappings results/development-financial-mappings-v2.json --allow-assumed-availability --archive results/orchestration-acceptance-plan

Reconstructs original states from verified trace/plan fingerprints and
recorded analyst reports, reruns both compiler checks at each proposal,
and requires original accept/reject outcomes and reasons to reproduce.
No backend or supervisor execution. Six final reference rejections should
become admissible; invalid claim targeting and exhausted execution slots
must still be rejected, not silently bypassed. The earlier wave which
would exhaust the reserved verification slot should now be blocked.
This is a compiler counterfactual on historical states, not a full
counterfactual trajectory. Inspect output before any new paid execution.

## Native comparison

Keep the previous event, model, pricing, seed, limits and mandates. Change
the acceptance command to --policy resource and a fresh
--output-dir results/orchestration-acceptance-resource. Start with dry run,
then explicit paid consent. Compare completion (not partial), supervisor
calls, rejections, resource use, task choices and semantic review.
Dashboard and native paid execution remain sequential and unchanged;
provider schema is not yet validated live. Full raw traces and claims
are retained locally. No paid calls required for unit tests/replay.
