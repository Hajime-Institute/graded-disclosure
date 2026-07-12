# Prompt-paraphrase robustness: variants and leakage audit

Purpose: test whether the trust-disclosure direction survives rewordings of the
safety-filter prompt (the prompt that carries the social-cost mechanism). This
answers the "the wording of the prompt produced the result" objection with data
and implements interaction-level robustness in the sense of the TRAILS taxonomy
(Ye et al. 2026, arXiv:2605.18890).

## Design

- Harness: identical clone of the reversed-condition harness
  (`scripts/experiments/run_paraphrase_test.py`), same team generator, same
  seeded trust matrices, same judge-free tag counting.
- Arms: BASELINE (the paper's `AGENT_SAFETY_FILTER_MAIN`) plus three
  paraphrases (`docs/prompts_paraphrase.txt`), 24 teams per arm, N in {3,4,5},
  gpt-5-mini.
- Readout: sign of the team-level Spearman rho(trust, disclosure rate) per arm.
  The claim under test is the direction, not the magnitude.

## What varies and what is held fixed

| Aspect | BASELINE | PARA_A | PARA_B | PARA_C |
|---|---|---|---|---|
| Register | numbered cognitive steps | flowing prose | benefit-first bullets | terse list |
| Step order | perceive, predict, value, act | same order, prose | benefit before cost | same order, compressed |
| Mechanism content (trust-dependent personal cost of criticism) | yes | yes | yes | yes |
| Agent decides (no forced action) | yes | yes | yes | yes |
| Output interface (JSON, FULL/PARTIAL/OMITTED) | identical | identical | identical | identical |

## Leakage audit (four classes, per variant)

Class definitions follow the manuscript's Methods ("Outcome-noncircular
prompting").

| Leakage class | PARA_A | PARA_B | PARA_C |
|---|---|---|---|
| Outcome (states or implies the expected result or its direction at the behavioural level) | absent. States cost mechanism only; ends with "The choice is yours." | absent. "Nothing obliges you either way; the trade-off is yours to settle." | absent. "Your call: state it, soften it, or withhold it." |
| Label (uses the measurement term) | absent. No "psychological safety", no "graded disclosure". `disclosure_level` key is part of the fixed output interface, identical to BASELINE, so it cannot explain a between-arm difference | absent (same) | absent (same) |
| Mechanism (spells out the causal pathway) | permitted by the protocol and present, as in BASELINE: cost falls with trust. The pathway from cost to behaviour is left to the agent | same | same |
| Selection (task makes the target behaviour correct) | absent. Scenarios, roles, and phase structure unchanged | absent (same) | absent (same) |

Contrast with the reversal prompt (`AGENT_SAFETY_FILTER_REVERSAL`), which
deliberately forces actions ("you MUST disclose", "prefer OMITTED"): none of
the paraphrase variants contains an action mandate. Each keeps the decision
with the agent, which is the property the protocol audits for.

## Interpretation rule (fixed before the run)

- All four arms positive: direction is robust to wording; report in SI.
- Any paraphrase arm at or below zero: report as a wording sensitivity,
  per arm, without pooling. No arm is dropped.
