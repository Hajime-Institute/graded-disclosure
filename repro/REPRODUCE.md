# Reproducing the non-circularity result

Two deterministic checks stand in for the (unrepeatable) LLM "reversal
experiment". Both run without any model API call.

## 1. Analytic twin sign-flip — `twin_signflip.py`

Reuses `scripts/experiments/run_mechanistic_twin.py` verbatim (priors, seed 42,
Experiment-1 team design, perception/valuation/action rule) and flips exactly one
thing: the sign of the trust→cost map (being trusted *raises* rather than lowers
the cost of candour).

```
python repro/twin_signflip.py
```

Expected:

```
continuous   NORMAL  team rho = +0.590   bin r = +0.996
             FLIPPED team rho = -0.542   bin r = -0.992     sign flip: YES
categorical  NORMAL  team rho = +0.645   bin r = +0.999
             FLIPPED team rho = +0.038   bin r = +0.564     sign flip: NO
```

The continuous reading flips cleanly; the categorical reading does not, because
its hostile gate `1[T < tau]` has already zeroed the cost for high-trust dyads,
so reversing an already-zero term cannot move them. This asymmetry is the mark of
a categorical perceptual boundary and is reported rather than smoothed.

## 2. Judge-free transcript reversal — `transcript_reversal.py`

A content-token Jaccard overlap between each agent's private (candid) and public
(disclosed) statement — no LLM judge — computed per team and correlated with team
trust.

```
python repro/transcript_reversal.py
```

Expected (Jaccard, primary):

```
NORMAL baseline (Experiment 1, GPT-5-mini)  rho ~ +0.82   n=210
REVERSED framing, pooled                    rho ~ +0.39   n=220
```

The reversed framing attenuates the trust–disclosure association but does not
invert it, consistent with the language model realising the categorical
perception step plus a residual politeness prior. The reproducible sign
*reversal* is therefore claimed from the analytic twin (check 1), with the
transcripts corroborating only the positive baseline.
