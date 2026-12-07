# Phase 4A — Provisional semantic adjudication

Freeze v0.2 assurance demonstration at 6b1d00c. This phase is offline evaluation,
not a runtime tool. Existing reports and preliminary reference inventories stay
immutable. Use a distinct reviewer model if possible; model choice must be
recorded and its reliability measured. No candidate hints, branch metadata or
inherited report text are sent to the adjudicator. Full current report and
mapped reference values/excerpts are sent; reference context may be insufficient,
and this is not independent reference validation. Human auditors separately
check the original frozen exhibits. Do not use these labels as runtime features.

One initial JSON-mode request per report, with exact report excerpts, explicit
status, observation and rationale for every mapped scalar. Deterministic checks
reject malformed or numerically inconsistent replies, not semantic errors.
Correct requires explicit numeric mapping; semantic contradictions may use
null observation and a rationale. Indeterminate retains ambiguity. No guessing
from growth rates, no inherited facts unless repeated, no fabricated excerpts.
The prompt is frozen and hashed; raw responses and checkpoint identities are
retained. Reports with reference issues require separate review. USD_thousand
conversion is now supported; original historical candidate files are unchanged.

## Sample first

Place the existing private sampling key under results/ (do not distribute to
human reviewers). The audit sample is 100 reports / 852 facts. Dry run:

    tradingorchrl-adjudicate run --prepared results/branch-expanded-review --sample-key results/branch-expanded-audit-sampling-key_PRIVATE.json --model MODEL --input-token-ceiling INPUT_CAP --input-usd-per-million INPUT_RATE --output-usd-per-million OUTPUT_RATE --output-token-cap 6000 --max-calls 100 --budget-usd BUDGET --output-dir results/adjudication-audit --dry-run

Replace placeholders with verified current model terms. Dry run has no API
calls or output directory. Execute only after explicit consent by replacing
--dry-run with --execute-paid. A single failed response is saved as rejected;
the run stops. Inspect the rejection; use --resume with exactly the same plan
to retry; call and dollar limits may be increased explicitly. Do not delete
the ledger. No automatic retries. Output is provisional, not truth. Full
report labels are exported only when the selected sample is complete.

Human auditors fill the independent sample copy following its README. Compare:

    tradingorchrl-adjudicate compare --prepared results/branch-expanded-review --sample-key results/branch-expanded-audit-sampling-key_PRIVATE.json --ai results/adjudication-audit/reviewed_PROVISIONAL.json --human results/human-audit-reviewed.json --output-dir results/adjudication-agreement

Outputs descriptive confusion matrices, exact agreement, Cohen kappa, per-class
agreement precision/recall, inverse inclusion probability weighted metrics,
report-level agreement and private disagreements. No iid fact-level intervals.
Review provenance and independence manually; code cannot certify human identity
or reference accuracy. If the audit is used to tune the prompt/model, use
separate independent validation before claiming generalisable agreement.
No acceptance threshold is automatically assumed.

After audit and review resolution, full population execution can omit
--sample-key and use a fresh directory, explicit budget and 900-call initial
limit. Do not run the full population before validating the audit. Full labels
are structurally compatible with branching score, but all results remain
provisional unless independently verified. No policy fitting or market returns
are produced by this phase.

## Label-free transition export

    tradingorchrl-observations --split results/earnings-sealed/development --runs results/branch-expanded --output-dir results/dev-observable-transitions --allow-assumed-availability

Produces one observed state/action/next-state record per analyst invocation,
using validated checkpoint histories. Claim counts group exact text only.
No evaluator reference or label file is read. Event and branch identifiers
are metadata, not features. Do not train on them or split repeated reports
randomly across train/test. Recorded path end is a design boundary, not a
learned stopping decision. No economic rewards or fitted transition model.
