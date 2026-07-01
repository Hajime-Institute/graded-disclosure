import json
import os
from statistics import mean

from scipy.stats import spearmanr, linregress, f_oneway, kurtosis, wasserstein_distance


def _load_latest_results(results_dir):
    files = [f for f in os.listdir(results_dir) if f.endswith(".json")]
    if not files:
        raise FileNotFoundError(f"No result files found in {results_dir}")
    files.sort()
    return os.path.join(results_dir, files[-1])


def _flatten_agent_safety(results):
    values = []
    group_ids = []
    for team in results:
        team_id = team["team_id"]
        safety_scores = team.get("agent_safety_scores", {})
        for _, score in safety_scores.items():
            values.append(score)
            group_ids.append(team_id)
    return values, group_ids


def _icc_one_way_random(values, group_ids):
    # ICC(1) using one-way random effects ANOVA
    groups = {}
    for v, g in zip(values, group_ids):
        groups.setdefault(g, []).append(v)

    k = len(groups)
    n_total = len(values)
    if k <= 1 or n_total <= k:
        return 0.0

    grand_mean = mean(values)
    ss_between = sum(len(gvals) * (mean(gvals) - grand_mean) ** 2 for gvals in groups.values())
    ss_within = sum(sum((v - mean(gvals)) ** 2 for v in gvals) for gvals in groups.values())

    df_between = k - 1
    df_within = n_total - k
    ms_between = ss_between / df_between if df_between else 0.0
    ms_within = ss_within / df_within if df_within else 0.0

    if ms_between <= 0 or ms_within <= 0:
        return 0.0

    # average group size
    avg_n = n_total / k
    icc = (ms_between - ms_within) / (ms_between + (avg_n - 1) * ms_within)
    return icc


def _dtw_distance(seq_a, seq_b):
    """Basic DTW distance between two sequences."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 or m == 0:
        return 0.0

    dp = [[float("inf")] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(seq_a[i - 1] - seq_b[j - 1])
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def main():
    results_dir = "results/survey_validation"
    path = _load_latest_results(results_dir)

    with open(path, "r") as f:
        results = json.load(f)

    avg_trust = [r["avg_trust"] for r in results]
    reported = [r["reported_critical"] for r in results]
    hidden = [r["hidden_critical"] for r in results]
    learning = [r["lexical_diversity"] for r in results]
    performance = [r["consensus_turn"] if r["consensus_turn"] >= 0 else 999 for r in results]

    r_reported, p_reported = spearmanr(avg_trust, reported)
    r_hidden, p_hidden = spearmanr(avg_trust, hidden)
    r_learning_perf, p_learning_perf = spearmanr(learning, performance)

    # Mediation-like regression checks
    reg_perf_on_safety = linregress(avg_trust, performance)
    reg_learning_on_safety = linregress(avg_trust, learning)
    reg_perf_on_learning = linregress(learning, performance)

    # One-way ANOVA on agent safety scores across teams
    groups = {}
    for team in results:
        team_id = team["team_id"]
        scores = list(team.get("agent_safety_scores", {}).values())
        if scores:
            groups[team_id] = scores
    anova_f, anova_p = f_oneway(*groups.values()) if len(groups) > 1 else (0.0, 1.0)

    # Distributional check for consensus_turns
    consensus_kurtosis = kurtosis(performance, fisher=False) if performance else 0.0

    # Wasserstein distance between low-trust and high-trust groups
    if results:
        sorted_results = sorted(results, key=lambda r: r["avg_trust"])
        q = max(1, len(sorted_results) // 4)
        low_group = sorted_results[:q]
        high_group = sorted_results[-q:]
        low_turns = [r["consensus_turn"] if r["consensus_turn"] >= 0 else 999 for r in low_group]
        high_turns = [r["consensus_turn"] if r["consensus_turn"] >= 0 else 999 for r in high_group]
        w_distance = wasserstein_distance(low_turns, high_turns)
    else:
        w_distance = 0.0

    # DTW distance between reported_critical and linear trend (sorted by trust)
    if results:
        ordered = sorted(results, key=lambda r: r["avg_trust"])
        reported_seq = [r["reported_critical"] for r in ordered]
        if len(reported_seq) > 1:
            start = reported_seq[0]
            end = reported_seq[-1]
            linear_trend = [
                start + (end - start) * (i / (len(reported_seq) - 1))
                for i in range(len(reported_seq))
            ]
            dtw_reported_trend = _dtw_distance(reported_seq, linear_trend)
        else:
            dtw_reported_trend = 0.0
    else:
        dtw_reported_trend = 0.0

    safety_values, group_ids = _flatten_agent_safety(results)
    icc = _icc_one_way_random(safety_values, group_ids)

    print("Survey Validation Analysis")
    print(f"- Data: {path}")
    print(f"- Spearman(avg_trust, reported_critical): r={r_reported:.3f}, p={p_reported:.4f}")
    print(f"- Spearman(avg_trust, hidden_critical): r={r_hidden:.3f}, p={p_hidden:.4f}")
    print(f"- Spearman(learning, performance): r={r_learning_perf:.3f}, p={p_learning_perf:.4f}")
    print(f"- ICC(1) for agent safety (team-level aggregation): {icc:.3f}")
    print(f"- ANOVA(agent safety by team): F={anova_f:.3f}, p={anova_p:.4f}")
    print(f"- Kurtosis(consensus_turns): {consensus_kurtosis:.3f}")
    print(f"- Wasserstein(consensus_turns, low vs high trust): {w_distance:.3f}")
    print(f"- DTW(reported_critical vs linear trend): {dtw_reported_trend:.3f}")
    print(f"- Reg(perf ~ safety): beta={reg_perf_on_safety.slope:.3f}, p={reg_perf_on_safety.pvalue:.4f}")
    print(f"- Reg(learning ~ safety): beta={reg_learning_on_safety.slope:.3f}, p={reg_learning_on_safety.pvalue:.4f}")
    print(f"- Reg(perf ~ learning): beta={reg_perf_on_learning.slope:.3f}, p={reg_perf_on_learning.pvalue:.4f}")


if __name__ == "__main__":
    main()
