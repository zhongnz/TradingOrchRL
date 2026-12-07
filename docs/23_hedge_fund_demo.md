# Hedge fund meeting demo (v0.5-demo)

The research goal is risk-sensitive orchestration, not a replacement for
TradingAgents. The resource-aware runtime and original experiments remain
unchanged. The meeting application joins existing execution, replay and
mathematical components without claiming trained native RL.

## Launch

From the repository root in the existing empirical environment:

    pip install -e ".[test,gym,workbench,graph]"
    pip check
    pytest -q
    streamlit run apps/demo.py --server.address 127.0.0.1

Use the displayed local URL. Keep the pinned TradingAgents installation
and OpenAI dependency used in the native acceptance experiments. No key
or data needed for the synthetic fixture and fixture risk laboratory.

## Pages

- Recorded investigations: point at extracted original acceptance archives
  under results/orchestration-acceptance[-plan|-resource]. Checks plan,
  execution and planning trace hashes and final task-result references.
  Shows actual dependency graph and recorded event order. Does not invent
  intermediate timestamps or rerun workers. Final snapshot stays visible.
- Research terminal: select an explicit completion profile, mandate,
  exposure, task limit and soft deadline. Run a scripted synthetic fixture
  or actual resource-aware supervisor and native analysts. Paid mode
  requires confirmed provider rates, ceilings, budget, assumed availability
  convention and a local API key. New run directory per explicit launch.
  A local subprocess writes atomic snapshots; a Streamlit fragment polls
  them. Reloading the view does not start another paid run. No auto retry,
  cancellation, cross-session recovery or guaranteed hard deadline.
- Policy arena: compare matched archived versions or two completed single
  runs with identical inputs. Fixed policy uses a predetermined one-wave
  schedule (retrieve, fundamentals, financial if mapped or stress for risk),
  same resource-aware gate and automatic assurance, same final synthesis
  model for native execution, but no discretionary replanning. A fixed
  run may escalate if its schedule cannot satisfy the constraints. Only
  operational outcomes, not adjudicated financial performance.
- Risk lab: recompute fixed, heuristic, myopic and exact finite-model DP
  alternatives for a selected context and hypothetical scenario. Uses
  either invented fixture increments or actual local empirical transition
  archive with target event excluded. Economic signal accuracies, returns
  and probabilities are assumptions. DP optimises fixed eta, not global
  CVaR. Report both fixed-eta objective and separately computed ES. No
  native learned-policy transfer.
- Learned policies: train actual masked REINFORCE and CVaR-sensitive
  REINFORCE in the original synthetic simulator; exact population evaluation
  against untrained, fixed, heuristic and immediate-stop baselines. Inspect
  root probabilities and a sampled trajectory. This is separate from the
  empirical hybrid model; negative outcomes remain visible.

## Offline rehearsal

1. Launch app and run a synthetic position-risk fixture. Inspect graph,
   resource envelope, recorded decisions and evidence. This is a scripted
   smoke test, not an LLM.
2. Select summary with malformed report injection. It should preserve
   partial results and unresolved gaps rather than fabricate verified
   claims. Controlled failure affects only synthetic fixture mode.
3. Open the saved genuine resource acceptance archive, compare summary
   and risk mandates. These are previously executed LLM investigations.
4. Recompute the risk lab with different risk aversion and signal accuracy.
   Do not claim the resulting hypothetical losses are actual P&L.
5. Rehearse a new native execution only with explicit consent; verify all
   local prerequisites and budget. Prepare the recorded archive as fallback.
6. Optionally run fixed and adaptive native policies with identical inputs;
   compare the two fresh run directories under Policy arena.

## Direct offline CLI smoke

    python -m tradingorchrl.demo.service --mode fixture --profile position_risk --output-dir results/demo-fixture
    python -m tradingorchrl.demo.service --mode fixture --profile summary --inject-failure --output-dir results/demo-failure

Fresh directories required. Results contain the original evidence and raw
reports; do not expose private labels or confidential information.
This application binds locally, does not add external tracing, and is not
a production service. Existing library/provider tracing environment
settings should be disabled before the meeting.

## Follow-up

Matched native comparison runs, broader semantic review, and meeting rehearsal
remain separate tasks. A single working trace is not financial validation.
No paid API calls are required to exercise this increment offline.


## Restricted learned native controller

The Research Terminal now offers RL and RSRL in fixture and native modes.
The controller trains locally on the existing joint operational donor model
using the exact same empirical_state.encode / hybrid.Ops representation
for native observations. Target-event donor exclusion; not independent
financial policy validation. Max two analyst invocations. In native mode
the workers receive the pinned variant-C prompt and raw prior reports used
for the historical donor protocol; the user mandate is used in final
synthesis, not to change the learned worker prompt. Summary and position
risk only. No financial mapping for these policies. Position risk requires
deterministic stress and automatic assurance outside the learned action set.
Runtime independently compiles each candidate acquisition, masks unsupported
actions, and fails closed on missing resource observations. STOP means
finish only if completion gates permit, otherwise escalate for review.
Only the final synthesis uses the supervisor LLM, and it cannot acquire
more information. No trade or recommendation.

Training objective (NAV bps): E[C + L_proxy] + lambda ES_alpha(L_proxy).
C combines reported API cost converted at stipulated NAV and explicit
latency price. L_proxy = exposure * assumed shock * (1 - sufficiency);
sufficiency = min(1, matched distinct claims / 3) * served source fraction.
This bounded mechanical proxy is NOT financial accuracy, materiality,
portfolio risk or realised P&L. It may incentivise unnecessary claims;
independent semantic/economic labels are required for a research conclusion.
The model uses independent quantile and gradient batches, global sampled
eta and exact finite donor-model evaluation. Worker budget/time masks
are finite-support model assumptions, stricter runtime gates still apply.
No guarantee of improvement, native generalisation or provider billing.

Offline first, fresh directory:

    python -m tradingorchrl.demo.service --mode fixture --profile position_risk --policy rsrl --max-executions 4 --training-updates 20 --output-dir results/demo-learned-fixture

Then run native only after explicit consent, selecting RL/RSRL in UI
and the local results/dev-observable-transitions directory. Same public
event, model and rates as the earlier acceptance run. Do not set financial
mappings. Inspect learned_model.json, the plan fingerprint, and each
learned_decision's observable state, permitted action probabilities and
sampled choice. Compare RL/RSRL with identical mandates and seeds; neither
single-run results nor simulated proxy metrics establish financial benefit.


## Tail-risk diagnostic and richer operational proxy (v2)

The original constant shock proxy is preserved as legacy. Under the Apple
pilot, VaR at 95% saturated at the maximum possible loss, so RL and RSRL
received identical gradients. A mean-preserving severity mixture is an
explicit alternative, with (probability, multiplier) (.40,.5), (.40,1),
(.19,1.9), (.01,3.9). These are hypothetical independent stress weights,
not market estimates. At a 20% base shock they imply 10%,20%,38%,78% shocks.
The controller integrates severity exactly in the score-function loss,
and calibrates the global eta from exact finite-model loss mass each update.
This is model-informed calibration, not purely model-free RL.

The new oracle enumerates reachable loss support and minimises the global
Rockafellar-Uryasev objective over eta and finite-horizon policies. Compare
one-worker stop, fixed two-worker, untrained, neutral oracle and risk oracle
at the same evaluation risk weight. Report policy disagreements, voluntary
stop probability, mass at/above VaR and exact ES. A nonzero tail gradient
does not imply a different optimum or better learned policy. Native
execution still uses the same independent governance and source encoder.

Run the full 120-cell grid and train the two disclosed severity reference
settings (no API key required):

    python -m tradingorchrl.demo.tail_benchmark --transitions results/dev-observable-transitions --event-id AAPL-0000320193-25-000055 --train-reference --output results/native-tail-sensitivity.json

Grid: two loss models, alpha .80/.90/.95/.99, lambda .1/.5/1, opportunity
cost .02/.1/.2/.5/1 NAV bps per worker-second. All cells reported. Optional
--train-grid trains every cell and is substantially more expensive in CPU.
These latency prices are illustrative opportunity cost, not actual fund
expenses or API pricing. UI Learned policies includes an offline exact
benchmark; Research terminal includes explicit severity/alpha/latency
settings for learned native runs. CLI defaults remain legacy for
reproducibility; opt in using --loss-model severity_mixture --risk-alpha
0.95 --latency-bps-per-second 0.02. Do not present as economic validation.
