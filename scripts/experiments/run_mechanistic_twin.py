"""
Mechanistic Twin of the LLM-agent architecture (JCSS strengthening).

Implements the §3.3 formal social-cost decision rule (Eqs. 1-4) as a
*pure numeric* agent-based model with NO LLM in the loop. The purpose is to
test whether the macro-patterns reported for the LLM simulation are generated
by the transparent formal mechanism (satisfying Epstein's generative
criterion) rather than being behavioural artifacts of prompt design /
LLM recall of the organizational-behaviour literature.

Two variants of the perception step (Eq. 1) are compared:

  * "continuous": disclosure cost uses Eq. 2 directly,
        c_{i->j} = sigma * (1 - (T_ij - 1) / 4)
    i.e. cost declines linearly with trust. Eq. 1 is treated as a no-op.

  * "categorical": Eq. 1 is taken literally as a *binary* perception
        E_ij = hostile   if T_ij <  T_cut
             = supportive if T_ij >= T_cut
    and the agent only books disclosure cost toward audience members it
    perceives as hostile:
        c_{i->j} = sigma * (1 - (T_ij - 1) / 4) * 1[E_ij = hostile]

PRIORS ARE SET INDEPENDENTLY AND ARE NOT TUNED TO REPRODUCE T~3.
  severity   sigma ~ Uniform(0.5, 1.0)   (issues are "critical" => severe)
  benefit    beta  = sigma               (value of surfacing ~ severity)
  threshold  theta ~ Uniform(0, 1)       (maximally uninformative)
  T_cut      = 3.0                        (scale midpoint of the 1-5 trust range)

Run:  python3 scripts/experiments/run_mechanistic_twin.py
"""

import sys
import numpy as np

SEED = 42

# Default priors (set independently; NOT tuned to reproduce T~3).
DEFAULTS = dict(
    n_issues=5,             # "Private Critical" count; constant across conditions
    sigma_lo=0.5, sigma_hi=1.0,   # severity ~ Uniform(0.5, 1.0)
    theta_lo=0.0, theta_hi=1.0,   # threshold ~ Uniform(0, 1) (uninformative)
    beta_mode="sigma",            # beta = sigma  ("sigma" | "indep")
    t_cut=3.0,                     # perceptual hostile/supportive boundary (scale midpoint)
)


# --------------------------------------------------------------------------- #
# Core decision rule (Eqs. 1-4)
# --------------------------------------------------------------------------- #
def disclosure_decisions(sigma, beta, theta, costs_to_audience):
    """Eq. 3 (valuation) + Eq. 4 (action selection) for a vector of issues.

    sigma, beta, theta : (K,) per-issue arrays for one agent
    costs_to_audience  : (A,) per-audience-member cost coefficient (already
                         multiplied by 1[hostile] for the categorical variant);
                         the issue's severity sigma is applied here per issue.

    Returns boolean (K,) array: True = disclose.
    """
    # avg cost over audience, per issue:  (1/(n-1)) * sum_j c_{i->j}(s)
    avg_cost_coeff = float(np.mean(costs_to_audience))       # scalar in [0,1]
    u = beta - sigma * avg_cost_coeff                        # Eq. 3
    return u > theta                                          # Eq. 4


def cost_coeffs(trust_row, variant, P):
    """Per-audience-member cost coefficient c_coeff_j = (1 - (T_j-1)/4) [* 1[hostile]].

    trust_row : (A,) trust of focal agent toward each audience member (1..5)
    """
    base = 1.0 - (np.asarray(trust_row, float) - 1.0) / 4.0   # Eq. 2 shape
    base = np.clip(base, 0.0, 1.0)
    if variant == "categorical":
        hostile = np.asarray(trust_row, float) < P["t_cut"]   # Eq. 1 (binary)
        return base * hostile
    return base                                               # continuous


def run_team(trust_matrix, rng, variant, P):
    """Simulate one team. Returns (private_total, public_total) critical counts."""
    n = trust_matrix.shape[0]
    private_total = 0
    public_total = 0
    for i in range(n):
        K = P["n_issues"]
        sigma = rng.uniform(P["sigma_lo"], P["sigma_hi"], size=K)
        if P["beta_mode"] == "sigma":
            beta = sigma.copy()                      # beta = sigma
        else:
            beta = rng.uniform(P["sigma_lo"], P["sigma_hi"], size=K)  # independent
        theta = rng.uniform(P["theta_lo"], P["theta_hi"], size=K)
        audience = [j for j in range(n) if j != i]
        if not audience:
            continue
        ccoeff = cost_coeffs(trust_matrix[i, audience], variant, P)
        disclosed = disclosure_decisions(sigma, beta, theta, ccoeff)
        private_total += K
        public_total += int(disclosed.sum())
    return private_total, public_total


# --------------------------------------------------------------------------- #
# Experiment 1: trust--disclosure correlation (dyadic-noise trust)
# --------------------------------------------------------------------------- #
def experiment1(variant, rng, P):
    sizes = list(range(2, 9))           # 2..8
    teams_per_size = 30                 # 210 total
    rows = []  # (mean_trust, disclosure_rate)
    for size in sizes:
        for _ in range(teams_per_size):
            T = rng.integers(1, 6, size=(size, size)).astype(float)
            np.fill_diagonal(T, 5.0)
            off = T[~np.eye(size, dtype=bool)]
            mean_trust = float(off.mean())
            priv, pub = run_team(T, rng, variant, P)
            rate = pub / priv if priv else 0.0
            rows.append((mean_trust, rate))
    rows = np.array(rows)
    mt, dr = rows[:, 0], rows[:, 1]

    # team-level Spearman
    team_rho = spearman(mt, dr)

    # bin-level Pearson over 6 mean-trust bins
    bins = np.linspace(mt.min(), mt.max() + 1e-9, 7)
    idx = np.digitize(mt, bins) - 1
    bin_mt, bin_dr = [], []
    for b in range(6):
        m = idx == b
        if m.sum() >= 2:
            bin_mt.append(mt[m].mean())
            bin_dr.append(dr[m].mean())
    bin_r = pearson(np.array(bin_mt), np.array(bin_dr)) if len(bin_mt) >= 3 else float("nan")

    # band gradient
    low = dr[mt < 2.5].mean() if (mt < 2.5).any() else float("nan")
    mid = dr[(mt >= 2.5) & (mt < 3.5)].mean() if ((mt >= 2.5) & (mt < 3.5)).any() else float("nan")
    high = dr[mt >= 3.5].mean() if (mt >= 3.5).any() else float("nan")
    return {"team_rho": team_rho, "bin_r": bin_r,
            "band_low": low, "band_mid": mid, "band_high": high,
            "n": len(rows)}


# --------------------------------------------------------------------------- #
# Experiment 2: inter-faction observation bias / threshold curve
# --------------------------------------------------------------------------- #
def experiment2(variant, rng, P):
    # (size, faction split): 3 -> 2v1, 6 -> 3v3, 10 -> 5v5
    configs = {3: (2, 1), 6: (3, 3), 10: (5, 5)}
    trust_levels = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    teams_per_cell = 36
    curve = {}  # size -> {t: mean_hidden}
    for size, (a, b) in configs.items():
        curve[size] = {}
        for t in trust_levels:
            hidden_vals = []
            for _ in range(teams_per_cell):
                T = np.full((size, size), 5.0)        # in-faction trust = 5
                # faction A = [0..a), faction B = [a..a+b)
                for i in range(size):
                    for j in range(size):
                        fa_i = i < a
                        fa_j = j < a
                        if fa_i != fa_j:
                            T[i, j] = t               # out-faction trust = t
                np.fill_diagonal(T, 5.0)
                priv, pub = run_team(T, rng, variant, P)
                hidden_vals.append(priv - pub)
            curve[size][t] = float(np.mean(hidden_vals))
    return curve, trust_levels


def threshold_report(curve, trust_levels):
    """Find where the largest single-step drop in hidden items occurs."""
    out = {}
    for size, d in curve.items():
        ys = np.array([d[t] for t in trust_levels])
        drops = ys[:-1] - ys[1:]                       # hidden falls as trust rises
        k = int(np.argmax(drops))
        total = ys[0] - ys[-1]
        frac = drops[k] / total if total else float("nan")
        out[size] = {
            "threshold_at": (trust_levels[k], trust_levels[k + 1]),
            "step_drop": float(drops[k]),
            "step_frac_of_total": float(frac),
            "hidden_t1": float(ys[0]),
            "hidden_t5": float(ys[-1]),
        }
    return out


# --------------------------------------------------------------------------- #
# tiny stats helpers (avoid scipy dependency)
# --------------------------------------------------------------------------- #
def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(_rank(x), _rank(y))


def _rank(a):
    a = np.asarray(a, float)
    order = a.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(a))
    # average ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = sums / counts
    return avg[inv]


# --------------------------------------------------------------------------- #
def run_variant(variant, P):
    rng = np.random.default_rng(SEED)
    print("=" * 70)
    print(f"VARIANT: {variant}   (t_cut={P['t_cut']}, K={P['n_issues']}, "
          f"beta={P['beta_mode']}, sigma~U({P['sigma_lo']},{P['sigma_hi']}), "
          f"theta~U({P['theta_lo']},{P['theta_hi']}), seed={SEED})")
    print("=" * 70)

    e1 = experiment1(variant, rng, P)
    print("\n[Exp 1] trust--disclosure correlation (LLM target: bin r=+0.88, team rho=+0.23)")
    print(f"  bin-level Pearson r : {e1['bin_r']:+.3f}")
    print(f"  team-level Spearman : {e1['team_rho']:+.3f}   (n={e1['n']})")
    print(f"  band gradient low/mid/high : "
          f"{e1['band_low']:.3f} / {e1['band_mid']:.3f} / {e1['band_high']:.3f}")

    curve, tls = experiment2(variant, rng, P)
    rep = threshold_report(curve, tls)
    print("\n[Exp 2] inter-faction hidden-items curve "
          "(LLM target: sharp drop concentrated at 3.0->3.5)")
    header = "  trust:      " + "  ".join(f"{t:>4.1f}" for t in tls)
    print(header)
    for size in curve:
        ys = "  ".join(f"{curve[size][t]:>4.1f}" for t in tls)
        print(f"  n={size:<2d} hidden: {ys}")
    print("\n  threshold (largest single-step drop):")
    for size, r in rep.items():
        lo, hi = r["threshold_at"]
        print(f"   n={size:<2d}: at {lo}->{hi}  "
              f"drop={r['step_drop']:.1f} "
              f"({r['step_frac_of_total']*100:.0f}% of total fall; "
              f"t1={r['hidden_t1']:.0f} t5={r['hidden_t5']:.0f})")
    print()
    return rep


def max_step_frac(rep):
    """Sharpness summary: largest single-step fraction-of-total drop, n=6 team."""
    return rep[6]["step_frac_of_total"]


def sensitivity():
    """Anti-tuning checks.

    (A) Threshold LOCATION tracks the perceptual boundary t_cut (categorical):
        sweeping t_cut moves the largest-drop step to (t_cut-0.5 -> t_cut).
        => the threshold is the category boundary, not a fitted constant.
    (B) Threshold SHARPNESS is robust to nuisance priors (categorical stays
        sharp; continuous stays smooth) across sigma/theta/beta variations.
    """
    print("\n" + "#" * 70)
    print("# SENSITIVITY (A): threshold location tracks t_cut  [categorical, n=6]")
    print("#" * 70)
    print(f"{'t_cut':>6} | {'largest-drop step':>20} | {'frac of total':>13}")
    for tc in (2.0, 2.5, 3.0, 3.5, 4.0):
        P = dict(DEFAULTS, t_cut=tc)
        rng = np.random.default_rng(SEED)
        curve, tls = experiment2("categorical", rng, P)
        rep = threshold_report(curve, tls)
        lo, hi = rep[6]["threshold_at"]
        print(f"{tc:>6.1f} | {f'{lo}->{hi}':>20} | {rep[6]['step_frac_of_total']*100:>11.0f}%")

    print("\n" + "#" * 70)
    print("# SENSITIVITY (B): sharpness vs nuisance priors  [largest-step frac, n=6]")
    print("#   categorical should stay >~0.5 ; continuous should stay <~0.25")
    print("#" * 70)
    nuisance = {
        "default":              dict(DEFAULTS),
        "theta~U(0.2,0.8)":     dict(DEFAULTS, theta_lo=0.2, theta_hi=0.8),
        "sigma~U(0.3,0.7)":     dict(DEFAULTS, sigma_lo=0.3, sigma_hi=0.7),
        "sigma~U(0.7,1.0)":     dict(DEFAULTS, sigma_lo=0.7, sigma_hi=1.0),
        "beta independent":     dict(DEFAULTS, beta_mode="indep"),
        "K=10 issues":          dict(DEFAULTS, n_issues=10),
    }
    print(f"{'prior set':>20} | {'continuous':>11} | {'categorical':>11}")
    for name, P in nuisance.items():
        rng = np.random.default_rng(SEED)
        c_curve, tls = experiment2("continuous", rng, P)
        rng = np.random.default_rng(SEED)
        k_curve, _ = experiment2("categorical", rng, P)
        cf = max_step_frac(threshold_report(c_curve, tls))
        kf = max_step_frac(threshold_report(k_curve, tls))
        print(f"{name:>20} | {cf*100:>10.0f}% | {kf*100:>10.0f}%")
    print()


def main():
    if "--sensitivity" in sys.argv:
        sensitivity()
        return
    for variant in ("continuous", "categorical"):
        run_variant(variant, dict(DEFAULTS))


if __name__ == "__main__":
    main()
