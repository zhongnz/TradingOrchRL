# Phase 4B — Empirical operational kernel / hypothetical economics

This is a separate two-stage finite stochastic simulator. No real report
splicing, financial labels, market returns, learned RL or paid calls.
The previous regression analysis is exploratory; this module deliberately
uses joint donor increments rather than independently sampled conditional
means. It is a new model whose predictive performance must be checked.

## Run

    pip install -e ".[test,gym,workbench]"
    pytest -q
    tradingorchrl-hybrid validate --transitions results/dev-observable-transitions --group event --output-dir results/hybrid-validate-event
    tradingorchrl-hybrid validate --transitions results/dev-observable-transitions --group issuer --output-dir results/hybrid-validate-issuer
    tradingorchrl-hybrid compare --transitions results/dev-observable-transitions --group event --scenario configs/hybrid_scenario.json --output-dir results/hybrid-compare
    tradingorchrl-hybrid compare --transitions results/dev-observable-transitions --group event --scenario configs/hybrid_uninformative.json --output-dir results/hybrid-negative-control

All output directories must be fresh. Input manifest and trajectory continuity
are verified. Validation excludes the whole event or issuer from donors;
scores are stage-specific MAE or failure Brier, against a compatible
stage/previous-role/next-role/source-count donor mean. Unsupported queries
are explicitly counted; scores compare on the supported subset only.

## Operational model

Each sampled donor preserves additional distinct exact-text claims, additional
quoted distinct claims, new served source count, structured report failure,
reported USD and elapsed seconds jointly. Counts are not financial accuracy
or rewards. The donor pool matches investigation stage, last/next role, source
inventory size and already served count. Default 12 nearest neighbours,
maximum three per event, at least three events, no partial neighbour pool.
Distance is fixed absolute log size ratio / .5 plus at stage one log1p claim
and quotation differences, twice failure difference, cost difference /.005
and time difference /15. Stable hash tie-break; no issuer or event IDs as
predictive features. Incompatible increments are excluded, never clipped.
This is a conditional resampling assumption, not causal estimation or exact
counterfactuals. Dataset has two served sources for all calls; retrieval
failure effects are not identified. Max two invocations, repeated roles allowed.
Budget/deadline guards require all supported outcomes to fit; this is finite
simulation support, not a production API spending or latency guarantee.

## Hypothetical finance

Explicit config requires NAV USD (cost conversion to NAV bps), exposure,
binary prior/returns, assumed signal accuracies, hedge fraction/fee, decay
half-life in actual observed seconds, budget/deadline, alpha, lambda and eta.
Mechanical outcomes are independent of latent financial scenario conditional
on state/action. Successful structured output supplies an invented binary
signal with specified symmetric accuracy; failure supplies no signal.
Same-role repetition is uninformative by default. Cross-role signals assume
conditional independence given the latent scenario. No claim count is turned
into financial reward. Signal reliability is not estimated or inferred from
quotation matching; this is a sensitivity model, not a forecast.

Terminal hold/hedge P&L uses symmetric upside/downside reduction and time
decay; regret is measured against the hypothetical full-information time-zero
choice. Reported API cost converted with fixed NAV, no arbitrary rescaling.
No order execution, spread, market impact or other realised cost estimate.

Compare immediate, four fixed two-worker paths, a mechanical heuristic,
risk-neutral and risk-sensitive myopic VOI, risk-neutral and risk-sensitive
two-step DP. All policies use same independent action guard; RN policies
optimise with lambda zero but all evaluated at the configured lambda. The
DP is exact at a FIXED eta for the finite donor model. It does not optimise
eta globally. Evaluate actual model ES by pooling weighted losses across
equally weighted contexts (not averaging per-context ES). Report both
fixed-eta RU and mean cost+regret+lambda ES. DP dominance applies to its
fixed-eta objective, not necessarily the separately evaluated ES. All
policies act on observable mechanical state and hypothetical posterior;
latent realised scenario is never passed to a policy. Context donor pools
exclude the event/issuer, but scenario comparison is still simulated,
not an independent validation of policy effectiveness on historical events.

Negative control sets all signal accuracies to .5; with symmetric hedge
and delay, an immediate decision should be examined rather than assuming
information acquisition is valuable. Delay can alter the feasible hedge
fraction; this is a scenario artefact, not evidence of market predictability.
Further sensitivity over lambda, exposure, signal dependence, neighbour
support and eta is needed. Do not fit RL before auditing these benchmarks,
semantic labels and actual market outcomes.
