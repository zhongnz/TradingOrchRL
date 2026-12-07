# Agentic Assurance Workbench (v0.2 demonstration)

A separate, local Streamlit application extends the earlier Decision Workbench.
It does not replace the original experimental runner, change its data, or
train an RL policy.

## Launch

    pip install -e ".[test,gym,workbench]"
    pytest -q
    streamlit run apps/assurance_workbench.py --server.address 127.0.0.1

Start with Synthetic fixture. Compare fixed and adaptive assurance at
100 and 800 NAV bps. The high-exposure fixture trace should be fundamentals,
verify, news, stop; the low-exposure trace should be fundamentals, stop.
The heuristic is intentionally illustrative, not learned or validated.

Historical replay uses results/earnings-sealed/development and
results/branch-expanded, accepts the explicit historical availability
assumption, and selects one intact trial. It consumes only recorded prefixes,
never synthesises counterfactual reports. Local verification is executed
against frozen sources at replay time, not claimed as a recorded analyst.
Only the native mode makes new API calls.

## Registry and targeted verifier

The registry groups identical whitespace-normalised claim text within the
same event; no semantic canonicalisation or materiality inference. Each
occurrence retains role, report ID, actual served IDs and original citations.
Reports without structured claims are counted and require manual prose review.
The verifier can locate literal claim text and cited quotations (including
misidentified source IDs), and retrieve at most three token-overlap windows
per claim. All excerpts retain original text offsets and source hashes.
Candidate passages do not constitute entailment, financial fact correctness
or proof of omission. Quote locations are bounded and not exhaustive
occurrence counts. Each claim is targeted at most once; verification checks
only occurrences present at that step. Later occurrences remain unreviewed.
The supervisor prioritises unresolved provenance, then numeric claims, not
estimated economic materiality. Maximum two analysts and one local
verification batch of up to five claims. Local verification time is measured
separately, with no new API token cost.

## Native execution

Use New native execution (paid), select a development event and explicitly
enter verified pricing, model ID, token ceiling, call and dollar limits.
The OpenAI key must be in the local environment; the same exact TradingAgents
pin from the empirical environment is required. The form must be confirmed
and submitted. Rerendering widgets does not execute new requests. Fixed or
adaptive heuristic may be run separately; no automatic paid comparison.
The paid worker uses variant C and the existing dispatcher. Evidence is sent
to the configured model; do not use confidential data. This is localhost-only
research software, not an authenticated hosted service.

Each submission creates a fresh results/assurance-native/<uuid> directory.
Run plan, durable budget ledger, completed worker checkpoints, claim registry
and assurance trace are persisted. Trace and registry are updated after
actions, and a pending analyst action is persisted before invocation.
Budget stops and errors require human review. No automatic retry or resume.
The ledger is authoritative for accounted usage; a failed worker may have
incurred cost even without a completed report. The two JSON exports are
individually atomically written, not a transactional database.

## Scenario comparison

A separate time-zero hypothetical hold/hedge comparison uses the existing
symmetric P&L and scenario ES calculations, with declared prior .25, adverse
return -.20, benign return +.03, 50% hedge and 12 bps position fee.
No posterior conditioning on claims, actual returns, investigation cost or
delay in this panel. Lambda affects the scenario objective, not the adaptive
heuristic. Neither the verifier nor this panel produces a trade recommendation.

Outstanding: semantic adjudication, human reviewer calibration, independent
market data, learned empirical transitions and integrated RSRL, independent
verification sources, security review, production persistence and deployment.
