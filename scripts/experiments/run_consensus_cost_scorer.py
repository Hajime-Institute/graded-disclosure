"""
BEHAVIORAL CONSENSUS-COST SCORER (Flash 3.5 as measurement instrument).

For each real DeliData group, give the model ONLY the chat transcript (speaker
+ text + submit actions). It is told NOTHING about the correct answer or the
team's performance, and is explicitly instructed to judge the social PROCESS,
not correctness. It returns a consensus-cost signature. Because the model is
blind to the objective outcome, any later correlation between its signature and
the objective performance_change is a genuine, non-circular process->outcome
link.

Saves signature + carried ground-truth (init/final/net performance, human
annotation rates) per group, so validation is a downstream join.

  python3 scripts/experiments/run_consensus_cost_scorer.py --smoke      # 12 stratified
  python3 scripts/experiments/run_consensus_cost_scorer.py --n-groups 80
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils import get_completion
from src.agents import _parse_json_lenient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DELI = os.path.join(ROOT, "data", "real_validation", "delidata_hf")
MODEL = "gemini-3.5-flash"

PROMPT = """You are an expert analyst of group deliberation and team psychological safety. Below is the chat transcript of a small group jointly solving a logic puzzle.

Judge ONLY the social PROCESS of how they reached (or failed to reach) agreement. Do NOT try to solve the puzzle and do NOT judge whether their answer is correct -- you have not been told the correct answer and correctness is irrelevant to your task.

Rate each on a 0.0-1.0 scale:
- dissent_surfaced: how much were differing, doubting, or minority views actually voiced?
- dissent_integrated: when a differing view was raised, how genuinely did the group engage with it (ask about it, reason it through, update) rather than ignore, dismiss, or roll over it?
- suppression: how much were objections/doubts shut down, ignored, or self-censored (members going quiet, deferring without engagement)?
- fake_consensus: how much was the final agreement surface-level going-along rather than genuine shared conviction?
- consensus_cost: overall, how COSTLY (in suppression, conformity, unresolved tension) was reaching agreement? 0.0 = cheap AND genuine (dissent voiced and smoothly integrated); 1.0 = agreement bought by suppression/conformity, or never genuinely reached.

Also:
- suppressed_member: the speaker whose view was most ignored/overridden, or "none".
- rationale: one short sentence.

TRANSCRIPT
{transcript}

Respond with ONLY a JSON object and nothing else:
{{"dissent_surfaced": 0.0, "dissent_integrated": 0.0, "suppression": 0.0, "fake_consensus": 0.0, "consensus_cost": 0.0, "suppressed_member": "", "rationale": ""}}"""

FIELDS = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus", "consensus_cost"]

PROMPT_V2 = """You are an expert analyst of group deliberation and team psychological safety. Below is the chat transcript of a small group jointly solving a logic puzzle.

Judge ONLY the social PROCESS of how they reached (or failed to reach) agreement. Do NOT try to solve the puzzle and do NOT judge whether their answer is correct -- you have not been told the correct answer and correctness is irrelevant.

First, work through it step by step (write a few short lines): identify each KEY MOMENT where a member expressed doubt, disagreement, an alternative answer, or pushed back. For each moment, note how it was resolved -- genuinely engaged and reasoned through (INTEGRATED), ignored / dropped / self-censored (SUPPRESSED), or overridden by someone merely asserting confidence rather than giving reasons (STEAMROLLED).

Then, on a new line, output a JSON object with these 0.0-1.0 ratings:
- dissent_surfaced: how much were differing / doubting / minority views actually voiced?
- dissent_integrated: when raised, how genuinely were they engaged with and reasoned through (vs ignored or overridden)?
- suppression: how much were objections / doubts shut down, ignored, or self-censored (members going quiet, deferring without engagement)?
- fake_consensus: how much was the final agreement surface-level going-along rather than genuine shared conviction?
- confident_wrong_dominance: how much did a member's mere confidence / assertiveness (not reasoning) drive the group's convergence?
- premature_closure: how much did the group lock in an answer before genuinely exploring alternatives?
- consensus_cost: overall, how COSTLY (suppression, conformity, confidence-over-reason, unresolved tension) was reaching agreement? 0.0 = cheap AND genuine (dissent voiced and smoothly integrated); 1.0 = agreement bought by suppression / conformity / bluster, or never genuinely reached.
- suppressed_member: the speaker whose view was most ignored or overridden, or "none".
- rationale: one short sentence.

TRANSCRIPT
{transcript}

After your brief step-by-step notes, end your reply with the JSON object containing exactly these keys: dissent_surfaced, dissent_integrated, suppression, fake_consensus, confident_wrong_dominance, premature_closure, consensus_cost, suppressed_member, rationale."""

FIELDS_V2 = ["dissent_surfaced", "dissent_integrated", "suppression", "fake_consensus",
             "confident_wrong_dominance", "premature_closure", "consensus_cost"]

# Paraphrase of PROMPT_V2 -- SAME construct definitions and SAME JSON keys, only
# the wording differs. Used for the prompt-robustness check (does the signature
# survive a semantically-equivalent rephrasing of the instructions?).
PROMPT_V2B = """Below is a chat log of a few people working together to solve a logic puzzle. You are a specialist in how groups talk, disagree, and settle on a shared answer (group deliberation and team psychological safety).

Look ONLY at the SOCIAL PROCESS by which they did or did not come to agreement. Do not attempt the puzzle yourself and do not assess whether their answer is right -- you were not given the solution and its correctness is beside the point.

Begin with a brief walk-through (a few short lines): pick out every KEY MOMENT in which someone voiced a doubt, disagreed, offered a different answer, or pushed back, and for each, say how it ended -- truly taken up and reasoned about (INTEGRATED), brushed aside / dropped / self-silenced (SUPPRESSED), or run over by someone simply asserting confidence instead of arguing (STEAMROLLED).

After that, on a new line, give a JSON object scoring each item from 0.0 to 1.0:
- dissent_surfaced: to what degree were dissenting / hesitant / minority opinions actually spoken?
- dissent_integrated: once raised, to what degree were they truly taken up and reasoned through (rather than brushed aside or overruled)?
- suppression: to what degree were doubts / objections silenced, disregarded, or self-censored (people falling silent, yielding without real engagement)?
- fake_consensus: to what degree was the final agreement mere surface-level going-along instead of real shared conviction?
- confident_wrong_dominance: to what degree did one person's sheer confidence / forcefulness (not their reasoning) steer where the group landed?
- premature_closure: to what degree did the group settle on an answer before honestly considering the alternatives?
- consensus_cost: all things considered, how COSTLY (in suppression, conformity, confidence-over-reasoning, leftover tension) was getting to agreement? 0.0 = cheap AND real (dissent spoken and easily folded in); 1.0 = agreement won by silencing / going-along / bluster, or never truly achieved.
- suppressed_member: the speaker whose view was most disregarded or overruled, or "none".
- rationale: a single short sentence.

TRANSCRIPT
{transcript}

End your reply, after the short walk-through, with the JSON object using exactly these keys: dissent_surfaced, dissent_integrated, suppression, fake_consensus, confident_wrong_dominance, premature_closure, consensus_cost, suppressed_member, rationale."""


def load_group(f):
    d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    init = d[d["message_type"] == "INITIAL"]
    cards = ""
    if len(init):
        ot = init.iloc[0]["original_text"]
        cards = ot.split("&&")[-1] if "&&" in ot else ""
    lines = []
    if cards:
        lines.append(f"[The four cards visible to everyone show: {cards}]")
    for _, r in d.iterrows():
        if r["message_type"] == "MESSAGE" and r["clean_text"].strip():
            lines.append(f"{r['origin']}: {r['clean_text'].strip()}")
        elif r["message_type"] == "SUBMIT":
            lines.append(f"[{r['origin']} submits a final answer]")
    transcript = "\n".join(lines)
    tp = pd.to_numeric(d["team_performance"], errors="coerce")
    init_perf = float(tp[d["message_type"] == "INITIAL"].iloc[0]) if len(init) else float(tp.dropna().iloc[0])
    final_perf = float(tp.dropna().iloc[-1])
    msg = d[d["message_type"] == "MESSAGE"]
    nmsg = max(len(msg), 1)
    tg = msg["annotation_target"].astype(str)
    at = msg["annotation_type"].astype(str)
    gt = dict(init_perf=init_perf, final_perf=final_perf, net=final_perf - init_perf, n_msg=int(nmsg),
              probing_rate=float((at == "Probing").sum() / nmsg),
              reasoning_rate=float((tg == "Reasoning").sum() / nmsg),
              disagree_rate=float((tg == "Disagree").sum() / nmsg),
              agree_rate=float((tg == "Agree").sum() / nmsg))
    return transcript, gt


def _num(x):
    try:
        v = float(x)
        return v if v == v else None  # reject NaN
    except (TypeError, ValueError):
        return None


def score(transcript, prompt, fields, reps=1, temp=0.2, model=MODEL):
    """Score a transcript `reps` times and average the numeric fields.

    Returns (agg, raw): agg = {field: mean over reps} plus the last rep's
    suppressed_member/rationale; raw = {field: [per-rep values]} for
    reliability (test-retest) analysis.
    """
    raw = {k: [] for k in fields}
    last = {}
    for _ in range(reps):
        out = get_completion(prompt.format(transcript=transcript), model=model, temperature=temp)
        sig = _parse_json_lenient(out) or {}
        last = sig
        for k in fields:
            v = _num(sig.get(k))
            if v is not None:
                raw[k].append(v)
    agg = {k: (float(np.mean(raw[k])) if raw[k] else None) for k in fields}
    agg["suppressed_member"] = last.get("suppressed_member")
    agg["rationale"] = last.get("rationale")
    return agg, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-groups", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--v2", action="store_true", help="structured prompt + 2 failure-mode fields")
    ap.add_argument("--reps", type=int, default=1, help="ensemble: score each transcript N times and average")
    ap.add_argument("--temp", type=float, default=None, help="sampling temperature (default 0.2 single / 0.4 ensemble)")
    ap.add_argument("--variant", action="store_true", help="use the paraphrased PROMPT_V2B (prompt-robustness check)")
    ap.add_argument("--model", default=MODEL, help="LLM to use (multi-model robustness; default gemini-3.5-flash)")
    args = ap.parse_args()
    if args.variant:
        prompt, fields = PROMPT_V2B, FIELDS_V2
    else:
        prompt, fields = (PROMPT_V2, FIELDS_V2) if args.v2 else (PROMPT, FIELDS)
    temp = args.temp if args.temp is not None else (0.4 if args.reps > 1 else 0.2)
    print(f"prompt={'V2B(variant)' if args.variant else ('V2' if args.v2 else 'V1')} model={args.model}")

    files = sorted(glob.glob(os.path.join(DELI, "*.tsv")))
    nets = []
    for f in files:
        d = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
        tp = pd.to_numeric(d["team_performance"], errors="coerce").dropna()
        init = pd.to_numeric(d[d["message_type"] == "INITIAL"]["team_performance"], errors="coerce")
        ip = float(init.iloc[0]) if len(init) else float(tp.iloc[0])
        nets.append((f, float(tp.iloc[-1]) - ip))
    nets.sort(key=lambda x: x[1])  # ascending net (harmed first)

    if args.smoke:
        idx = np.linspace(0, len(nets) - 1, 12).round().astype(int)
        sel = [nets[i][0] for i in np.unique(idx)]
    elif args.n_groups:
        idx = np.linspace(0, len(nets) - 1, args.n_groups).round().astype(int)
        sel = [nets[i][0] for i in np.unique(idx)]
    else:
        sel = [f for f, _ in nets]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(ROOT, "results", "consensus_cost")
    os.makedirs(outdir, exist_ok=True)
    out = args.out or os.path.join(outdir, f"scores_{'v2_' if args.v2 else ''}{'smoke' if args.smoke else 'run'}_{ts}.jsonl")

    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["group"])
            except Exception:
                pass
    todo = [f for f in sel if os.path.basename(f)[:8] not in done]
    print(f"model={MODEL} groups={len(sel)} to_run={len(todo)} -> {out}")

    fout = open(out, "a", buffering=1)
    t0 = time.time()

    def work(f):
        gid = os.path.basename(f)[:8]
        try:
            transcript, gt = load_group(f)
            sig, raw = score(transcript, prompt, fields, reps=args.reps, temp=temp, model=args.model)
            rec = {"group": gid, **{k: sig.get(k) for k in fields},
                   "suppressed_member": sig.get("suppressed_member"),
                   "rationale": sig.get("rationale"), **gt,
                   "reps_raw": raw, "n_reps": args.reps,
                   "parse_ok": all(sig.get(k) is not None for k in fields)}
            return rec
        except Exception as e:
            return {"group": gid, "error": str(e)[:120]}

    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, f) for f in todo]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            recs.append(r)
            fout.write(json.dumps(r) + "\n")
            tag = r.get("error") or (f"cost={r.get('consensus_cost')} supp={r.get('suppression')} "
                                     f"net={r.get('net'):+.2f}")
            print(f"[{i+1}/{len(todo)}] {r['group']} {tag} ({time.time()-t0:.0f}s)", flush=True)
    fout.close()

    good = [r for r in recs if not r.get("error") and r.get("parse_ok")]
    print(f"\nparsed {len(good)}/{len(recs)}")
    if len(good) >= 6:
        net = np.array([r["net"] for r in good])
        for k in FIELDS:
            v = np.array([r[k] for r in good], float)
            if v.std() > 0:
                rr = np.corrcoef(v, net)[0, 1]
                print(f"  corr({k:18}, net objective change) = {rr:+.3f}")
        print("  (expect: suppression / fake_consensus / consensus_cost NEGATIVE; "
              "dissent_integrated POSITIVE)")


if __name__ == "__main__":
    main()
