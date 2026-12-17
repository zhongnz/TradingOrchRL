# Supplementary comparisons

The [main study](README.md) compares two ways to optimise a numerical policy
with semantic LLM judgement. The original [protocol](protocol.json) also
included four other comparisons. We moved them here after seeing the results;
they still run in the same [offline replay](README.md#replay).

## Results at the primary setting (τ = 0.20)

| Comparison | Released | Escalated | Failures caught | Correct drafts withheld | Failures released | Mean objective ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random (P2, expected) | 15 | 15 | 4 | 11 | 4 | $0.013927 |
| Rule-based (P3) | 20 | 10 | 8 | 2 | 0 | $0.007926 |
| Grid search (P7) | 20 | 10 | 7 | 3 | 1 | $0.009127 |
| Supervised logistic regression (P9) | 21 | 9 | 7 | 2 | 1 | $0.008887 |

**The rule-based policy had the lowest objective among all deployable policies
at each of the three settings.** At the primary setting it reduced the mean
objective by 37.7% relative to Always Escalate, the better fixed reference.
This captured 90.9% of the gap from that reference to the hindsight Oracle.

## What each comparison measures

- **Random:** withhold with probability 0.5. The table reports expected counts
  and the replay uses ratios of expected counts, not a single random draw.
- **Rule-based:** withhold on a failed tool or an empty filing read. The rule
  uses only information available before grading. Ten drafts triggered it:
  eight failures and two correct answers (AMD E06 and P&G E30). Thus 8/10
  escalations were justified by a failed grade, while 2/22 correct drafts
  were unnecessarily withheld. There were no failures without a warning.
  Seven failures were explicit abstentions. This mix favours the rule and
  gives little evidence about detecting subtle numerical mistakes.
- **Grid search:** evaluate 16,807 parameter vectors under the same bounded
  policy objective as RL and evolutionary optimisation. Its release counts
  differed from theirs only at τ = 0.40, when it released 24 drafts including
  three failures, compared with 23 including two.
- **Supervised logistic regression:** fit error probability with regularised
  log loss on the same training-fold features, then escalate above τ.
  It caught seven failures with one fewer review than RL at τ = 0.20.

See [all policy scores](policy_results.csv), [per-draft decisions](predictions.csv)
and [abstention flags](outcomes.csv) for the complete comparison.
