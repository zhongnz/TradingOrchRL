# 01 — Environment and economic loss

Status: v0.1 executable synthetic contract; parameters are illustrative, not calibrated.

One episode investigates a binary latent adverse event Z (prior 0.25). Public context: exposure 50 or 800 NAV bps, opportunity half-life 2 or 10 time units, source-reliability tier 0 or 1. Eight contexts equiprobable. Stress magnitude M = 0.2 * exposure. Each worker emits one binary signal; conditional independence given Z and context is a deliberate simplifying assumption. Actions consume integer time; deadline 8. No realised hidden state exposed.

Hypothetical downstream decision d = 0 or 1 (no hedge / hedge). P&L in bps is -M when adverse, +0.15M when benign; add d*M*2^(-elapsed/half_life) when adverse; subtract d*0.12M always. No live execution. The common synthesiser chooses d=1 iff its estimated posterior times the recoverable fraction exceeds 0.12. Its model is frozen for a comparison. Full-information time-zero reference is max feasible P&L over d; diagnostic counterfactual, not a deployable policy.

C = sum direct worker costs; D = reference P&L minus realised P&L (nonnegative in this model); L_down = max(-P&L,0). Delay enters payoff only. No position-specific normalisation. Objective E[C+D]+lambda ES_alpha(L_down); undiscounted.

Acceptance: regret distinct from downside; reproducible seeded paths; mask/prerequisites; blocked actions cannot skip terminal loss; terminal accounting equals sum of rewards; no future observations. See tests.

Before empirical claims: fit worker likelihoods and durations from real development events; vary severity, dependence, false positives/negatives, and continuous or richer materiality; validate payoff assumptions against financial domain experts. Exponential opportunity decay is not an empirical claim.
