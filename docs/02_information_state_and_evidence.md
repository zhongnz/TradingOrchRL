# 02 — Information state and evidence

Synthetic state stores public context, elapsed time and five possible evidence signals (news, primary, verify, stress, human). STOP has no signal. Each signal uses -1 for unqueried, 0 negative, 1 positive. The feature vector is ordered: normalised exposure, half-life, reliability, elapsed, observed fraction, verification-run flag, conflict flag, unresolved stress bound, no-observation flag, then (present,positive) pairs for news/primary/verify/stress/human. Verification-run does not imply all claims true.

The finite simulator's complete public state is a sufficient Bayesian information state under conditional independence and known model. Real-world compressed state is not assumed Markovian. No realised Z, undiscovered claims, realised future price or hidden integrity flag in observations.

Production-facing evidence packet contract (future): claim_id, text, source_id, publication_at, ingested_at, retrieved_at, status (not_queried/unverified/verified/contradicted/unavailable), materiality_bps nullable, verification method, source lineage, reconciliation residual nullable. Require as-of timestamps and explicit unknown materiality. Denominator for coverage = discovered claims only; report raw counts and empty flag. Track max unresolved materiality, critical conflicts, max residual and independent source families. No LLM self-confidence as calibrated probability. Deduplicate claims and overlapping exposures. The initial binary-signal proxy is not a full claim registry.

Acceptance: same public history yields identical feature vector regardless of hidden Z; explicit missingness; bounded features; no zero denominator.
