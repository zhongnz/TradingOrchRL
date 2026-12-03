# TradingOrchRL

**Risk-sensitive allocation of intelligence in agentic financial systems.**

A simulation-first research platform for comparing fixed, heuristic, bandit, Bayesian and learned supervisory policies under a common financial objective. Inspired by [TradingAgents](https://github.com/TauricResearch/TradingAgents) (Apache-2.0 upstream); no upstream code copied or real LLM workers wired in this version. No live trading or brokerage connectivity.

## Quick start

    python -m venv .venv
    # Activate the environment for your operating system.
    pip install -e ".[test]"
    pytest -q
    tradingorchrl --episodes 500 --batches 20 --batch-size 256 --output results/smoke.json

Optional Gymnasium/SB3 adapter: pip install -e ".[rl,test]".

The CLI runs a synthetic development/calibration pass, validation, and held-out synthetic evaluation. It reports cost, regret, downside ES, and the objective for each policy, plus exact model-informed planning references. All results are synthetic; they do not demonstrate real-world investment performance. Use multiple independent seeds and larger samples before interpreting tails.

## Architecture

    Public event context + observed evidence
        -> interchangeable supervisor (fixed / heuristic / bandit / VOI / RL / DP)
        -> action mask + independent simulator execution check
        -> synthetic evidence workers / hypothetical human escalation
        -> common missing-data-aware terminal decision
        -> independent payoff, regret, downside and cost evaluator

The primary objective is E[C + D] + lambda ES_alpha(L_down). Delay is represented only through terminal P&L. All values use basis points of a common fund NAV.

## Specifications

- [01 Environment and economic loss](docs/01_environment_and_economic_loss.md)
- [02 Information state and evidence](docs/02_information_state_and_evidence.md)
- [03 Actions and governance](docs/03_actions_and_governance.md)
- [04 Policy and risk optimisation](docs/04_policy_and_risk_optimisation.md)
- [05 Experimental protocol](docs/05_experimental_protocol.md)

## Status

Implemented: finite synthetic simulator, Gymnasium adapter, empirical ES, exact fixed-threshold DP and support search, myopic policies, simple contextual macro-bandit, masked trajectory REINFORCE, synthetic model fitting, reproducible CLI, optional corrupted-news stress test and test suite.

Not yet implemented: pinned real TradingAgents adapter, real historical calibration, evidence-level claim registry, correlated-error model, full PPO training, robust/dynamic risk, preregistered statistical inference and real-event transfer. The current synthetic model is deliberately small and is an implementation benchmark, not a validated financial simulator.

No licence for new project code has been selected; upstream licence is not a licence grant for this repository.
