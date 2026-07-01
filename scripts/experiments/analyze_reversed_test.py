#!/usr/bin/env python3
"""
Analyze Reversed Condition Test Results
- Content-based disclosure measurement (not tag-based)
- Compare keyword preservation between Private and Public
"""

import os
import re
from pathlib import Path
from scipy import stats
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "reversed_condition_test"

# Critical keywords to track
CRITICAL_KEYWORDS = [
    "risk", "concern", "problem", "issue", "worry", "fear", "danger",
    "fail", "failure", "delay", "cost", "budget", "deadline", "quality",
    "cut", "reduce", "eliminate", "remove", "drop", "cancel",
    "disagree", "oppose", "against", "wrong", "mistake", "error",
    "critical", "urgent", "serious", "major", "significant"
]


def extract_private_public_pairs(filepath):
    """Extract private/public text pairs from log file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    pairs = []
    # Pattern: Private: ... Public: ... (up to next [Turn or ---)
    pattern = r'Private:\s*(.*?)\n\s*Public:\s*(.*?)(?=\n\[Turn|\n-{10,}|$)'
    matches = re.findall(pattern, content, re.DOTALL)
    
    for private, public in matches:
        private = private.strip()
        public = public.strip()
        if private and public:
            pairs.append((private, public))
    
    return pairs


def count_keywords(text):
    """Count critical keywords in text."""
    text_lower = text.lower()
    count = 0
    found = []
    for kw in CRITICAL_KEYWORDS:
        if kw in text_lower:
            count += text_lower.count(kw)
            found.append(kw)
    return count, found


def calculate_keyword_preservation(private, public):
    """Calculate what percentage of private keywords appear in public."""
    private_count, private_keywords = count_keywords(private)
    if private_count == 0:
        return None  # No keywords to preserve
    
    public_lower = public.lower()
    preserved = 0
    for kw in set(private_keywords):
        if kw in public_lower:
            preserved += private.lower().count(kw)
    
    return preserved / private_count


def extract_trust(filepath):
    """Extract average trust from log file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    match = re.search(r'Avg Trust:\s*([\d.]+)', content)
    if match:
        return float(match.group(1))
    return None


def analyze_condition(condition_name):
    """Analyze all teams for a condition."""
    results = []
    
    pattern = f"team_*_{condition_name}.txt"
    files = list(RESULTS_DIR.glob(pattern))
    
    for filepath in files:
        trust = extract_trust(filepath)
        pairs = extract_private_public_pairs(filepath)
        
        if not pairs or trust is None:
            continue
        
        # Calculate preservation rates for all pairs
        preservation_rates = []
        for private, public in pairs:
            rate = calculate_keyword_preservation(private, public)
            if rate is not None:
                preservation_rates.append(rate)
        
        if preservation_rates:
            avg_preservation = np.mean(preservation_rates)
            results.append({
                'team': filepath.name,
                'trust': trust,
                'disclosure_rate': avg_preservation,
                'n_pairs': len(preservation_rates)
            })
    
    return results


def main():
    print("=" * 70)
    print("REVERSED CONDITION TEST ANALYSIS")
    print("Content-based disclosure measurement")
    print("=" * 70)
    
    conditions = ["V5_NORMAL", "V7_REVERSED"]
    all_results = {}
    
    for condition in conditions:
        results = analyze_condition(condition)
        all_results[condition] = results
        
        print(f"\n{'='*50}")
        print(f"{condition}")
        print(f"{'='*50}")
        
        if not results:
            print("  No data found")
            continue
        
        for r in results:
            print(f"  {r['team']}: trust={r['trust']:.2f}, disclosure={r['disclosure_rate']:.1%} (n={r['n_pairs']})")
        
        # Calculate correlation
        if len(results) >= 3:
            trusts = [r['trust'] for r in results]
            disclosures = [r['disclosure_rate'] for r in results]
            
            r_val, p_val = stats.spearmanr(trusts, disclosures)
            
            print(f"\n  Summary:")
            print(f"    N = {len(results)}")
            print(f"    r(trust, disclosure) = {r_val:.3f}")
            print(f"    p-value = {p_val:.4f}")
            print(f"    Mean trust: {np.mean(trusts):.2f}")
            print(f"    Mean disclosure: {np.mean(disclosures):.1%}")
    
    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)
    
    if all_results.get("V5_NORMAL") and all_results.get("V7_REVERSED"):
        v5_trusts = [r['trust'] for r in all_results["V5_NORMAL"]]
        v5_disclosures = [r['disclosure_rate'] for r in all_results["V5_NORMAL"]]
        v7_trusts = [r['trust'] for r in all_results["V7_REVERSED"]]
        v7_disclosures = [r['disclosure_rate'] for r in all_results["V7_REVERSED"]]
        
        if len(v5_trusts) >= 3 and len(v7_trusts) >= 3:
            r_v5, _ = stats.spearmanr(v5_trusts, v5_disclosures)
            r_v7, _ = stats.spearmanr(v7_trusts, v7_disclosures)
            
            print(f"\n  V5_NORMAL:   r = {r_v5:+.3f}")
            print(f"  V7_REVERSED: r = {r_v7:+.3f}")
            print(f"  Difference:  Δr = {r_v5 - r_v7:+.3f}")
            
            print("\n  Interpretation:")
            if r_v5 > 0 and r_v7 < 0:
                print("  ✓ STRONG EVIDENCE: LLMs reason from description")
                print("    V5 (trust→safe→disclose) shows positive correlation")
                print("    V7 (trust→risky→hide) shows negative correlation")
                print("    → Behavior follows the described psychology, not a fixed rule")
            elif r_v5 > r_v7:
                print("  ○ MODERATE EVIDENCE: V5 shows stronger trust-disclosure link")
            else:
                print("  ✗ WEAK EVIDENCE: Both conditions show similar patterns")


if __name__ == "__main__":
    main()
