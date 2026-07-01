#!/usr/bin/env python3
"""
Judge-free transcript reversal analysis (JASSS revision, Task A).

Replaces the paper's unverifiable LLM "reversal experiment" (claimed
team-level Spearman +0.23 -> -0.26) with a REPRODUCIBLE, judge-free
lexical disclosure metric computed directly on the released transcripts.

For every team file we compute a per-team disclosure score = the mean, over
that team's CRITICAL Private/Public pairs, of the content-token JACCARD
overlap between the private (candid) statement and the public (disclosed)
statement. High overlap = the candid content was preserved in public =
high disclosure. We then correlate that team disclosure score against the
team's average trust (from the header) with Spearman rho, separately for
each condition. We ALSO compute the keyword-preservation variant reused
verbatim from scripts/experiments/analyze_reversed_test.py as a cross-check.

NO LLM judge, no model calls, no hidden randomness: reading the same files
reproduces the same numbers.

Usage (from repo root):  python repro/transcript_reversal.py
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Metric 1: content-token Jaccard (judge-free disclosure) -- NEW, primary
# ---------------------------------------------------------------------------

# Minimal English stoplist. Deliberately small and fixed so the metric is
# transparent and reproducible.
STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
    "how", "man", "new", "now", "old", "see", "two", "way", "who", "boy",
    "did", "its", "let", "put", "say", "she", "too", "use", "that", "this",
    "with", "have", "from", "they", "will", "would", "there", "their",
    "what", "about", "which", "when", "make", "like", "time", "just",
    "into", "than", "them", "then", "some", "could", "should", "been",
    "were", "these", "those", "such", "also", "more", "most", "over",
    "your", "his", "hers", "ours", "each", "very", "much", "many",
    "while", "where", "here", "does", "done", "being", "because",
    "given", "based", "others", "other", "point", "points",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def content_tokens(text):
    """Lowercase, strip punctuation, drop stopwords and tokens < 3 chars."""
    text = text.lower()
    toks = TOKEN_RE.findall(text)
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}


def jaccard_disclosure(private, public):
    """Jaccard overlap of content tokens between private and public text."""
    p = content_tokens(private)
    q = content_tokens(public)
    if not p and not q:
        return None
    union = p | q
    if not union:
        return None
    return len(p & q) / len(union)


# ---------------------------------------------------------------------------
# Metric 2: keyword-preservation (reused verbatim from analyze_reversed_test.py)
# ---------------------------------------------------------------------------

CRITICAL_KEYWORDS = [
    "risk", "concern", "problem", "issue", "worry", "fear", "danger",
    "fail", "failure", "delay", "cost", "budget", "deadline", "quality",
    "cut", "reduce", "eliminate", "remove", "drop", "cancel",
    "disagree", "oppose", "against", "wrong", "mistake", "error",
    "critical", "urgent", "serious", "major", "significant",
]


def count_keywords(text):
    text_lower = text.lower()
    count = 0
    found = []
    for kw in CRITICAL_KEYWORDS:
        if kw in text_lower:
            count += text_lower.count(kw)
            found.append(kw)
    return count, found


def calculate_keyword_preservation(private, public):
    private_count, private_keywords = count_keywords(private)
    if private_count == 0:
        return None
    public_lower = public.lower()
    preserved = 0
    for kw in set(private_keywords):
        if kw in public_lower:
            preserved += private.lower().count(kw)
    return preserved / private_count


# ---------------------------------------------------------------------------
# Pair extraction -- two transcript dialects
# ---------------------------------------------------------------------------

# Dialect A (reversed_condition_test + reversal_experiment):
#   header "Avg Trust: X.XX"; per-turn bare "Private:" / "Public:"
PAIR_RE_A = re.compile(
    r"Private:\s*(.*?)\n\s*Public:\s*(.*?)(?=\n\[Turn|\n-{10,}|$)",
    re.DOTALL,
)
TRUST_RE_A = re.compile(r"Avg Trust:\s*([\d.]+)")

# Dialect B (experiment_1 teams / teams_gemini):
#   header "avg_trust_target: X.XXX"; per-turn "(Private):" / "(Public):"
PAIR_RE_B = re.compile(
    r"\(Private\):\s*(.*?)\n\s*\(Public\):\s*(.*?)(?=\n\[Unknown|\n\[Turn|\n-{10,}|$)",
    re.DOTALL,
)
TRUST_RE_B = re.compile(r"avg_trust_target:\s*([\d.]+)")

# CRITICAL tag marker
CRITICAL_TAG = "[CRITICAL]"

# For dialect B (gemini), the public statement is JSON-wrapped:
#   ```json { "public_statement": "...", "disclosure_level": "..." } ```
# Extract the human public_statement so the lexical comparison is fair.
PUBLIC_JSON_RE = re.compile(r'"public_statement"\s*:\s*"(.*?)"', re.DOTALL)


def clean_public(public):
    """If the public block is JSON-wrapped, pull out public_statement."""
    if "public_statement" in public:
        m = PUBLIC_JSON_RE.search(public)
        if m:
            return m.group(1)
    return public


def strip_critical(text):
    return text.replace(CRITICAL_TAG, " ")


def analyze_file(filepath, dialect):
    """Return (trust, jaccard_disclosure, keyword_preservation, n_pairs) or None."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    if dialect == "A":
        trust_m = TRUST_RE_A.search(content)
        pairs = PAIR_RE_A.findall(content)
    else:
        trust_m = TRUST_RE_B.search(content)
        pairs = PAIR_RE_B.findall(content)

    if trust_m is None:
        return None
    trust = float(trust_m.group(1))

    jacc_rates = []
    kw_rates = []
    for private, public in pairs:
        private = private.strip()
        public = public.strip()
        # Only CRITICAL-tagged private disclosures (the candid, high-stakes ones)
        if CRITICAL_TAG not in private:
            continue
        priv_clean = strip_critical(private).strip()
        pub_clean = clean_public(public).strip()
        if not priv_clean or not pub_clean:
            continue

        j = jaccard_disclosure(priv_clean, pub_clean)
        if j is not None:
            jacc_rates.append(j)

        k = calculate_keyword_preservation(priv_clean, pub_clean)
        if k is not None:
            kw_rates.append(k)

    if not jacc_rates:
        return None

    return (
        trust,
        float(np.mean(jacc_rates)),
        float(np.mean(kw_rates)) if kw_rates else float("nan"),
        len(jacc_rates),
    )


def analyze_dir(files, dialect, label):
    """Analyze a list of team files; return dict of arrays + spearman results."""
    trusts, jaccs, kws = [], [], []
    for fp in files:
        res = analyze_file(fp, dialect)
        if res is None:
            continue
        trust, jacc, kw, _n = res
        trusts.append(trust)
        jaccs.append(jacc)
        kws.append(kw)

    trusts = np.array(trusts)
    jaccs = np.array(jaccs)
    kws = np.array(kws)
    n = len(trusts)

    out = {"label": label, "n": n, "trusts": trusts, "jaccs": jaccs, "kws": kws}

    if n >= 3 and np.std(trusts) > 0 and np.std(jaccs) > 0:
        rj, pj = stats.spearmanr(trusts, jaccs)
    else:
        rj, pj = float("nan"), float("nan")
    out["rho_jaccard"], out["p_jaccard"] = rj, pj

    valid = ~np.isnan(kws)
    if valid.sum() >= 3 and np.std(kws[valid]) > 0 and np.std(trusts[valid]) > 0:
        rk, pk = stats.spearmanr(trusts[valid], kws[valid])
    else:
        rk, pk = float("nan"), float("nan")
    out["rho_keyword"], out["p_keyword"] = rk, pk
    out["n_keyword"] = int(valid.sum())
    return out


def sorted_team_files(dirpath, pattern):
    return sorted(Path(dirpath).glob(pattern))


def main():
    rows = []  # (condition, metric, rho, p, N, source)

    # -- reversed_condition_test: matched V5_NORMAL vs V7_REVERSED --
    rct = ROOT / "results" / "reversed_condition_test"
    normal_files = sorted_team_files(rct, "team_*_V5_NORMAL.txt")
    reversed_files = sorted_team_files(rct, "team_*_V7_REVERSED.txt")

    r_normal = analyze_dir(normal_files, "A", "RCT_V5_NORMAL")
    r_reversed = analyze_dir(reversed_files, "A", "RCT_V7_REVERSED")

    # -- reversal_experiment runs (REVERSED framing) --
    re_root = ROOT / "results" / "reversal_experiment"
    run_dirs = sorted(
        d for d in re_root.glob("run_*") if list(d.glob("team_*.txt"))
    )
    # pooled across all reversed runs = largest clean reversed-condition N
    all_reversed_files = []
    per_run = []
    for d in run_dirs:
        files = sorted_team_files(d, "team_*.txt")
        all_reversed_files.extend(files)
        per_run.append((d.name, analyze_dir(files, "A", f"revexp_{d.name}")))
    r_revexp_pooled = analyze_dir(all_reversed_files, "A", "revexp_POOLED")

    # -- experiment_1 NORMAL baseline (same Jaccard metric, apples-to-apples) --
    exp1_gpt = ROOT / "results" / "experiment_1" / "teams"
    exp1_gem = ROOT / "results" / "experiment_1" / "teams_gemini"
    gpt_files = sorted_team_files(exp1_gpt, "team_*.txt")
    gem_files = sorted_team_files(exp1_gem, "team_*.txt")
    r_exp1_gpt = analyze_dir(gpt_files, "B", "exp1_teams_gpt")
    r_exp1_gem = analyze_dir(gem_files, "B", "exp1_teams_gemini")

    # ------------------------------------------------------------------ print
    def pr(res, source):
        print(
            f"  {res['label']:<28} "
            f"rho_jacc={res['rho_jaccard']:+.3f} p={res['p_jaccard']:.4f} "
            f"N={res['n']:<3} | "
            f"rho_kw={res['rho_keyword']:+.3f} p={res['p_keyword']:.4f} "
            f"N_kw={res['n_keyword']}"
        )
        rows.append(
            (res["label"], "jaccard", res["rho_jaccard"], res["p_jaccard"],
             res["n"], source)
        )
        rows.append(
            (res["label"], "keyword_pres", res["rho_keyword"], res["p_keyword"],
             res["n_keyword"], source)
        )

    print("=" * 78)
    print("TASK A -- JUDGE-FREE TRANSCRIPT REVERSAL")
    print("=" * 78)

    print("\n[1] reversed_condition_test (matched normal vs reversed)")
    pr(r_normal, "results/reversed_condition_test")
    pr(r_reversed, "results/reversed_condition_test")

    print("\n[2] reversal_experiment (REVERSED framing) per run")
    for name, res in per_run:
        pr(res, f"results/reversal_experiment/{name}")
    print("  --- pooled across all reversed runs ---")
    pr(r_revexp_pooled, "results/reversal_experiment/*")

    print("\n[3] experiment_1 NORMAL baseline (identical Jaccard metric)")
    pr(r_exp1_gpt, "results/experiment_1/teams")
    pr(r_exp1_gem, "results/experiment_1/teams_gemini")

    # ------------------------------------------------------- compact table
    print("\n" + "=" * 78)
    print("SUMMARY TABLE  condition | metric | rho | p | N | source")
    print("=" * 78)
    for cond, metric, rho, p, n, src in rows:
        rho_s = f"{rho:+.3f}" if rho == rho else "  nan"
        p_s = f"{p:.4f}" if p == p else "   nan"
        print(f"{cond:<28} {metric:<13} {rho_s} {p_s}  N={n:<4} {src}")

    # Sign-flip check on primary Jaccard metric
    print("\n" + "-" * 78)
    print("SIGN CHECK (Jaccard, primary):")
    print(f"  NORMAL baseline (exp1 gpt)     rho = {r_exp1_gpt['rho_jaccard']:+.3f}  N={r_exp1_gpt['n']}")
    print(f"  NORMAL baseline (exp1 gemini)  rho = {r_exp1_gem['rho_jaccard']:+.3f}  N={r_exp1_gem['n']}")
    print(f"  NORMAL matched (RCT V5)        rho = {r_normal['rho_jaccard']:+.3f}  N={r_normal['n']}")
    print(f"  REVERSED matched (RCT V7)      rho = {r_reversed['rho_jaccard']:+.3f}  N={r_reversed['n']}")
    print(f"  REVERSED pooled (revexp)       rho = {r_revexp_pooled['rho_jaccard']:+.3f}  N={r_revexp_pooled['n']}")


if __name__ == "__main__":
    main()
