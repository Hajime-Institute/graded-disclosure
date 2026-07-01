"""
Confirmatory factor analysis of the 7 instrument fields, reporting the
model-fit indices a methods-journal (BRM) reviewer expects (CFI/TLI >= .90,
RMSEA/SRMR <= .08). Complements the Cronbach alpha in ps_composite.py with a
formal latent-structure test.

Models compared:
  M1  one factor, all 7 fields
  M2  two factors: VOICE (dissent_surfaced, dissent_integrated) vs
                   COST  (suppression, fake_consensus, confident_wrong_dominance,
                          premature_closure, consensus_cost)
  M3  one factor, 6 fields (drop dissent_surfaced, the weak item)

  python3 scripts/analysis/cfa.py results/consensus_cost/scores_v2_full.jsonl
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from semopy import Model, calc_stats

FIELDS = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus",
          "confident_wrong_dominance", "premature_closure", "consensus_cost"]


def srmr(model, data):
    """Standardized root mean square residual (not in semopy.calc_stats)."""
    cols = list(model.vars["observed"])
    S = np.cov(data[cols].values, rowvar=False, bias=True)
    Sig = model.calc_sigma()[0]
    d = np.sqrt(np.diag(S))
    Rs = S / np.outer(d, d)
    Rm = Sig / np.outer(d, d)
    iu = np.tril_indices_from(Rs)  # lower triangle incl diagonal
    return float(np.sqrt(np.mean((Rs[iu] - Rm[iu]) ** 2)))


def fit(desc, data, name):
    m = Model(desc)
    m.fit(data)
    st = calc_stats(m).T["Value"]
    try:
        s = srmr(m, data)
    except Exception:
        s = float("nan")
    print(f"\n== {name} ==")
    print(f"  chi2={st['chi2']:.1f}  df={st['DoF']:.0f}  "
          f"CFI={st['CFI']:.3f}  TLI={st['TLI']:.3f}  RMSEA={st['RMSEA']:.3f}  SRMR={s:.3f}")
    ok = (st['CFI'] >= .90 and st['TLI'] >= .90 and st['RMSEA'] <= .08 and s <= .08)
    print(f"  -> BRM fit thresholds (CFI/TLI>=.90, RMSEA/SRMR<=.08): {'PASS' if ok else 'partial/fail'}")
    est = m.inspect(std_est=True)
    load = est[est["op"] == "~"]
    print("  standardized loadings:")
    for _, r in load.iterrows():
        print(f"    {r['lval']:26} <- {r['rval']:8}  {r['Est. Std']:+.3f}")
    return st, s


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/consensus_cost/scores_v2_full.jsonl"
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if not r.get("error") and r.get("parse_ok")]
    data = pd.DataFrame([{k: float(r[k]) for k in FIELDS} for r in recs])
    print(f"n={len(data)} groups; CFA on {len(FIELDS)} items")

    m1 = "PS =~ " + " + ".join(FIELDS)
    fit(m1, data, "M1: one factor (7 items)")

    m2 = ("VOICE =~ dissent_surfaced + dissent_integrated\n"
          "COST =~ suppression + fake_consensus + confident_wrong_dominance + "
          "premature_closure + consensus_cost")
    fit(m2, data, "M2: two factors (VOICE vs COST)")

    six = [f for f in FIELDS if f != "dissent_surfaced"]
    m3 = "PS =~ " + " + ".join(six)
    fit(m3, data, "M3: one factor (6 items, drop dissent_surfaced)")


if __name__ == "__main__":
    main()
