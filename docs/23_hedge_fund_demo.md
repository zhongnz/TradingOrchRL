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
