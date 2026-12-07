# v0.6 meeting demonstrator

This is a research demonstrator, not a financial product. Existing demo,
native and synthetic interfaces remain available.

## 1. Offline benchmark

From the existing empirical environment, install and test as usual.

    python -m tradingorchrl.demo.convergence \
      --transitions results/dev-observable-transitions \
      --event-id AAPL-0000320193-25-000055 \
      --output results/demo-convergence.json

Three presets: reference (.95, .5, .02 bps/s), cost pressure (.95, .5, 1),
illustrative separation (.99, 1, 1). The latter was selected after the
earlier sensitivity audit, not an independent positive test.
Compare sampled REINFORCE (seeds 42/44/46), exact policy gradients,
oracle imitation and imitation + exact risk-sensitive fine-tuning.
The deterministic methods run once. Exact gradients use path enumeration,
global eta, backtracking and bounded weights; imitation is equal-stage
counterfactual cross-entropy, not RL. Student linear policy class may
not realise the oracle. Do not select a favourable seed or imply
financial efficacy. All metrics are fitted-model proxy values.

## 2. Offline rehearsal

    python -m tradingorchrl.demo.meeting \
      --mode fixture --output-dir results/demo-meeting-fixture

The adaptive fixture is scripted, not an LLM. The other policies use
the same invented worker outputs and governance. No API calls.

## 3. Native suite (explicit paid consent)

After inspecting the convergence result, confirm provider terms.
Four separate case caps; with default case limits the aggregate authorised
estimate is $8 and 96 calls. Actual invoice may differ; no automatic retry.
Use a fresh directory. Do not set any financial mappings.

    python -m tradingorchrl.demo.meeting \
      --mode native --preset illustrative_separation \
      --training-method imitation_finetune \
      --split results/earnings-sealed/development \
      --event-id AAPL-0000320193-25-000055 \
      --transitions results/dev-observable-transitions \
      --allow-assumed-availability \
      --model gpt-4.1-mini-2025-04-14 \
      --input-token-ceiling 1047576 --output-token-cap 4000 \
      --input-rate 0.40 --output-rate 1.60 \
      --case-calls 24 --case-budget-usd 2 \
      --output-dir results/demo-meeting --execute-paid

Select sampled instead of imitation_finetune to demonstrate purely
sampled experience. Exact and imitation methods are model-informed;
the default is a disclosed demo choice, not established superior.
Four controllers use matched frozen variant-C worker prompts, identical
source access, raw prior report handling, observation encoder, donor
support masks, worker horizon, independent governance, deterministic
stress and assurance, and shared final synthesis. Fixed schedule
fundamentals then news if supported. Adaptive LLM selects a single
action on the common observable state and mask with a separate strict
schema; no unrestricted financial agent planning. Invalid selection
escalates, and one available action is selected deterministically.
RL/RSRL are sampled from trained masked policies. Native results remain
stochastic and completion is not semantic correctness. Worker cost
and time in proxy are not complete native suite expenses.

The suite validates run and artifact fingerprints, common inputs and
training settings. Each terminal case is archived, including escalation.
Uncertain/overrun provider usage stops future cases. If interrupted, use
the original data for review; no resume. Partial suite never represents
a completed comparison.

## 4. Meeting interface

    streamlit run apps/meeting.py --server.address 127.0.0.1

Read-only local view. Point sidebar at the suite, convergence and
sensitivity JSON files. Run the existing tail_benchmark CLI if needed.
The first sidebar section is the executive scorecard: recorded cost/time,
completion, task sequences and inspectable decision evidence. Task sequence
cards are registration order; a separate dependency graph shows real edges.
Raw unreviewed synthesis is collapsed by default. The second section shows
modelled risk, stopping probabilities, convergence and the full precomputed
sensitivity grid. Sampled methods average all recorded seeds; native and
proxy metrics are never combined. The third section opens genuine historical
archives. Timestamped sensitivity filenames are discovered automatically
when no canonical file exists. Export the verified operational comparison.
No automatic paid actions.

For a consistent meeting theme, optionally launch with:

    streamlit run apps/meeting.py --server.address 127.0.0.1 --theme.base light --theme.primaryColor '#007e80'

The visual refresh changes presentation only; no algorithms, ledgers or
archived experiment schemas were changed.

For an actual live custom research investigation keep using apps/demo.py.
No native financial validation, learned-policy superiority, or guarantee
of different sampled paths. Freeze scope after acceptance and rehearsal.
