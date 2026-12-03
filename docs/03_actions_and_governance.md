# 03 — Actions and governance

IDs: NEWS=0, PRIMARY=1, VERIFY=2, STRESS=3, STOP=4, ESCALATE=5. Durations [1,2,2,2,0,3], direct costs [0.002,0.004,0.015,0.020,0,0.050] NAV bps. Hypothetical parameters.

Workers are single-use. VERIFY and STRESS require PRIMARY. All non-stop actions must fit remaining deadline. STOP always available. ESCALATE obtains a noisy synthetic human signal and ends episode. Simulator independently checks availability, even if a policy ignores mask. Blocked action incurs 0.005 bps and advances clock one unit, with normal terminal accounting at deadline. No trade or arbitrary external execution action.

Gymnasium adapter returns terminated=True at economic deadline or explicit stop/escalation, truncated=False; unrelated training interruption should bootstrap instead. Terminal financial labels are for reward/evaluation, never next episode observation. Direct costs and regret accrue once.

Real adapter (future): frozen, pinned TradingAgents worker version; explicit missing-data-aware evidence schema; per-action scoped tool credentials and approved historical data; fail closed if unsupported. No untrusted text treated as authority.
