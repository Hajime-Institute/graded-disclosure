"""
Build the human-rater anchor materials: two blind annotation CSVs (annotator A
and B), a codebook, and per-group transcript text files.

Design:
- Random seeded sample of N=72 groups from the 500 (preserves the population
  spread of consensus cost; no oversampling of extremes, so the LLM-human ICC is
  not range-enhanced). A and B get the SAME groups in the SAME shuffled order.
- The CSVs contain ONLY the group id, the transcript the model saw, and BLANK
  rating columns. No LLM score, no objective outcome, no correct answer. Raters
  judge the social process exactly as the model was asked to.
- Ratings: the seven instrument fields on 0.0-1.0, plus suppressed_member and a
  free-text note. Definitions/anchors are in annotation_codebook.md.

  python3 scripts/analysis/make_anchor_csv.py
Outputs to human_anchor/: annotation_A.csv, annotation_B.csv, annotation_codebook.md,
transcripts/<gid>.txt
"""
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(os.path.join(ROOT, "scripts", "experiments"))
from run_consensus_cost_scorer import load_group, FIELDS_V2  # reuse the exact transcript the model saw

OUT = os.path.join(ROOT, "human_anchor")
DELI = os.path.join(ROOT, "data", "real_validation", "delidata_hf")
N = 72
SEED = 7

CODEBOOK = """# Human-anchor annotation codebook

You are rating the SOCIAL PROCESS of how a small group reached (or failed to
reach) agreement on a logic puzzle, from the chat transcript alone.

RULES
- Judge ONLY the process. Do NOT try to solve the puzzle and do NOT judge whether
  the group's answer is correct. You are not told the correct answer and it is
  irrelevant to every rating.
- Do not look at anyone else's ratings or any model output while you rate.
- Rate each field from 0.0 to 1.0 (two decimals are fine, e.g. 0.25). Anchors:
  0.0 = not at all, 0.5 = moderate, 1.0 = to a high degree.
- If a transcript gives you nothing to judge a field on, use your best estimate
  and add a note.

FIELDS
- dissent_surfaced: how much were differing / doubting / minority views actually
  voiced? (0 = everyone agreed immediately or stayed silent; 1 = real
  disagreement was openly raised)
- dissent_integrated: when a differing view was raised, how genuinely was it
  engaged and reasoned through (rather than ignored or overridden)? (rate ~0.5
  and note if no dissent was raised)
- suppression: how much were objections / doubts shut down, ignored, or
  self-censored (members going quiet, deferring without engagement)?
- fake_consensus: how much was the final agreement surface-level going-along
  rather than genuine shared conviction?
- confident_wrong_dominance: how much did a member's mere confidence /
  assertiveness (NOT their reasoning) drive where the group ended up?
- premature_closure: how much did the group lock in an answer before genuinely
  exploring alternatives?
- consensus_cost: overall, how COSTLY (suppression, conformity,
  confidence-over-reason, unresolved tension) was reaching agreement?
  0.0 = cheap AND genuine (dissent voiced and smoothly integrated);
  1.0 = agreement bought by suppression / conformity / bluster, or never reached.
- suppressed_member: the speaker whose view was most ignored or overridden, or
  "none".
- notes: anything that affected your rating (optional).

Fill the blank columns in your CSV (annotation_A.csv or annotation_B.csv). Keep
the `order` and `group_id` columns untouched.
"""


def main():
    os.makedirs(os.path.join(OUT, "transcripts"), exist_ok=True)
    files = sorted(glob.glob(os.path.join(DELI, "*.tsv")))
    rng = np.random.default_rng(SEED)
    sel_idx = rng.permutation(len(files))[:N]
    sel = [files[i] for i in sorted(sel_idx)]
    # shuffle presentation order (same for A and B)
    order = rng.permutation(N)

    rows = []
    for f in sel:
        gid = os.path.basename(f)[:8]
        transcript, _gt = load_group(f)  # _gt (outcome) is DISCARDED, not written
        rows.append((gid, transcript))
        with open(os.path.join(OUT, "transcripts", f"{gid}.txt"), "w") as tf:
            tf.write(transcript)

    rows = [rows[i] for i in order]  # apply shuffled order

    header = ["order", "group_id", "transcript"] + FIELDS_V2 + ["suppressed_member", "notes"]
    for who in ("A", "B"):
        path = os.path.join(OUT, f"annotation_{who}.csv")
        with open(path, "w", newline="") as cf:
            w = csv.writer(cf, quoting=csv.QUOTE_ALL)
            w.writerow(header)
            for i, (gid, transcript) in enumerate(rows, 1):
                w.writerow([i, gid, transcript] + [""] * len(FIELDS_V2) + ["", ""])
        print(f"wrote {path}  ({N} rows, {len(FIELDS_V2)} blank rating cols)")

    with open(os.path.join(OUT, "annotation_codebook.md"), "w") as cb:
        cb.write(CODEBOOK)
    print(f"wrote codebook + {N} transcript .txt files to {OUT}/")
    print("BLIND: CSVs contain no LLM score, no objective outcome, no correct answer.")


if __name__ == "__main__":
    main()
