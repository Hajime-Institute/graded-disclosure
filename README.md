# Growing graded disclosure — companion repository

Code, prompts, and reproducibility artifacts for:

> **Growing graded disclosure: an outcome-noncircular methodology for LLM-agent
> social simulation.** Hajime Hotta and Minh Tien Nguyen (submitted, *Scientific
> Reports*).

The study grows the private-to-public disclosure gap inside a multi-agent
language-model simulation and reads it off a model-internal variable, under an
*outcome-noncircular* prompting protocol. A deterministic **mechanistic twin**
of the formal social-cost rule separates what the transparent rule already
grows from what the language model adds.

## Layout

| Path | Contents |
|---|---|
| `src/` | The simulator: dual-process agents, phased discussion protocol, social-cost rule, observer/judge, disclosure metrics (`prompt_templates.py` holds the agent and judge prompts). |
| `scripts/experiments/` | Per-experiment runners (Experiments 1–4, ablations, cross-model, reversal, mechanistic twin). |
| `scripts/analysis/`, `scripts/verification/` | Analysis and verification of the raw runs. |
| `repro/` | Standalone reproducibility scripts for the non-circularity result (below). |
| `results/` | Analysis outputs behind every figure and table, plus the curated transcripts backing the reproducible checks (see Data availability). |
| `figures/` | Scripts that regenerate Figures 2–3 (`make_fig2.py`, `make_fig3.py`) and the Figure 1 HTML source. |
| `requirements.txt` | Python dependencies. |

## Reproduce the non-circularity result (no LLM calls, deterministic)

The paper's non-circularity argument rests on two artifacts anyone can re-run:

```bash
pip install -r requirements.txt

# 1) Analytic twin sign-flip: reversing ONE sign in the disclosure-cost rule
#    flips the team-level trust–disclosure Spearman.
python repro/twin_signflip.py
#    -> continuous: +0.590 -> -0.542 (bin Pearson +0.996 -> -0.992)
#       categorical: +0.645 -> +0.038 (does not fully invert; reported honestly)

# 2) Judge-free transcript reversal: a content-token Jaccard metric (no model
#    judge) on the released transcripts.
python repro/transcript_reversal.py
#    -> NORMAL baseline rho ~ +0.82 (n=210); REVERSED framing pooled ~ +0.39
#       (n=220): the reversed framing attenuates but does not invert.

# 3) The base mechanistic twin (continuous vs categorical readings).
python scripts/experiments/run_mechanistic_twin.py

# 4) Regenerate the figures from the released data.
python figures/make_fig2.py     # -> figures/fig2_threshold.pdf
python figures/make_fig3.py     # -> figures/fig3_twin.pdf
```

`twin_signflip.py` and `run_mechanistic_twin.py` use only NumPy and a fixed seed
(42); `transcript_reversal.py` reads only the released text files. None calls a
language model, so the same files reproduce the same numbers.

## Re-running the LLM experiments

The simulation itself needs model API keys, read from the environment (never
committed):

```bash
export OPENAI_API_KEY=...      # GPT-5-mini and other OpenAI models
export GEMINI_API_KEY=...      # Gemini-2.5-flash
export ANTHROPIC_API_KEY=...   # Claude-sonnet-4-5
python scripts/experiments/run_experiment_1_main.py    # etc.
```

## Data availability

`results/` contains the analysis outputs behind every figure and table (the
Experiment-1 main and cross-model runs, the faction-threshold `exp3_scenarios`
runs, the ablation runs, and the longitudinal dynamics), together with the
curated transcripts that back the reproducible non-circularity checks (the
mechanistic-twin outputs, the reversal/reversed-condition transcripts, and the
210 Experiment-1 team transcripts used for the judge-free Jaccard proxy). The
bulky raw per-team transcript dumps and execution logs are omitted for size. The
repository is version-controlled, so a specific state can be cited by commit hash
or by the tagged release used for the submission.

## Notes

- This is a single-blind submission; the repository is not anonymised.
- License: MIT (see [`LICENSE`](LICENSE)). Model-generated transcripts and derived
  data may additionally be reused under CC BY 4.0.
