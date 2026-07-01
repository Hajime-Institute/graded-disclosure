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
| `results/` | Curated subset of raw outputs backing the headline **reproducible** claims (see Data availability). |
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

`results/` here contains the curated subset that backs the paper's reproducible
claims: the mechanistic-twin outputs, the reversal/reversed-condition
transcripts, and the 210 Experiment-1 team transcripts used for the judge-free
Jaccard proxy. The full raw datasets (the complete Experiment-1 run, the
Experiment-2/3 faction-threshold runs, and execution logs) are large and will be
deposited as a permanent Zenodo archive on acceptance; a DOI will be added here.

## Notes

- This is a single-blind submission; the repository is not anonymised.
- License: MIT (see [`LICENSE`](LICENSE)). Model-generated transcripts and derived
  data may additionally be reused under CC BY 4.0.
