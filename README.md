# Redrob India Runs Candidate Ranker

CPU-only, offline candidate ranking system for the released Redrob Senior AI
Engineer challenge bundle.

## What the code reads

The ranker is built around the actual extracted bundle:

- `job_description.docx`
- `candidate_schema.json`
- `redrob_signals_doc.docx`
- `submission_spec.docx`
- `candidates.jsonl`
- `sample_candidates.json`
- `validate_submission.py`

The code loads `candidate_schema.json` and discovers the candidate id, profile,
career history, education, skills, and Redrob signal fields from the schema
shape instead of hard-coding a flat record layout.

## Approach

The final ranking is a streaming structured scorer. It prioritizes career
history evidence for production retrieval, ranking, recommendation systems,
evaluation rigor, Python/ML skills, product-company experience, India/location
fit, and Redrob engagement signals. It explicitly down-ranks likely traps such
as AI keyword stuffing, inconsistent experience totals, services-only
backgrounds without product ML evidence, expert skills with zero duration, and
inactive candidates.

No hosted APIs, GPU inference, model downloads, or network calls are used during
ranking.

## Run

From the repository root:

```bash
python rank.py --out outputs/ranked_candidates.csv
```

The script auto-discovers the extracted challenge files under `challenge_raw/`.
You can also pass explicit paths:

```bash
python rank.py \
  --job-desc path/to/job_description.docx \
  --schema path/to/candidate_schema.json \
  --candidates path/to/candidates.jsonl \
  --out outputs/ranked_candidates.csv
```

Validate the output:

```bash
python challenge_raw/[PUB]\ India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/validate_submission.py outputs/ranked_candidates.csv
```

On Windows PowerShell:

```powershell
python '.\challenge_raw\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\validate_submission.py' '.\outputs\ranked_candidates.csv'
```

## Sample mode

For a small smoke test:

```bash
python rank.py --candidates challenge_raw/[PUB]\ India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/sample_candidates.json --top-n 20 --out outputs/sample_ranked_candidates.csv
```

## Dependencies

Ranking uses the Python standard library only. If `python-docx` is installed,
the ranker will use it for DOCX extraction; otherwise it falls back to a
standard-library DOCX XML reader.
