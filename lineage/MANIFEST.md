# Submission manifest (required by Participant Agreement MGH-2026-11-30-v3, section 6)

## Team roster
| Name | Preferred credit name | Role / contribution |
|---|---|---|
| Anna Krolik | | |
| Felix | | |
| Akshat | | |
| Phan | | |
| Allison Zhuang | | |

## Artifacts
- Repository: <url>
- Prediction files: outputs/submission_teachers.json, outputs/submission_capabilities.json (reformatted to organizer schema: <file>)
- Slides / write-up: <url>

## Method summary
Teacher-text likelihood lift (student minus base log-prob on teacher-generated probe responses), prefill style-shift features, logistic-regression ensemble fit on the public answer key; leave-one-student-out validated.

## Results on public set
- AUC lift alone: 
- LOSO AUC ensemble: 
- Per-capability AUC: 

## Third-party material and licenses
| Item | Source | License / restrictions | How used |
|---|---|---|---|
| Probe prompts | GSM8K, IFEval, ARC-Challenge, xLAM function-calling (HF) | see dataset cards | prompts only |
| Teacher models | <list> | model licenses | generation via vLLM / OpenRouter |
| Libraries | vLLM, transformers, scikit-learn, pandas | Apache-2.0 / BSD | |

## AI assistance
Substantial AI assistance (Claude, Codex) was used for scaffolding code and planning; the team reviewed, ran and can explain all code.

## Reproducibility
    pip install -r requirements.txt
    # set config.yaml + OPENROUTER_API_KEY
    python src/probes.py && python src/gen_teachers.py && python src/score_lift.py && python src/fit.py
Hardware: 1 node, H100 x <n>. Approximate runtime: <...>. Seeds: greedy decoding, temperature 0.

## Restricted material
No restricted challenge answers or tokens are included in this repository.
