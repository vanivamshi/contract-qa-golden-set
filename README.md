# Contract Q&A bot with a golden test set

A Q&A bot over 50 public contracts filed as exhibits on SEC EDGAR, and a versioned golden test set
of 150 questions that every bot release is scored against.

```
EDGAR ──fetch──> data/raw ──split──> data/contracts (clauses with ids like C012:s7.3)
                                          │
                                  index (fastembed → pgvector, + Postgres full-text)
                                          │
question + contract ──hybrid retrieval──> Claude (structured output: answer, answerable, citations)
                                          │
golden/versions/vX.Y.Z.jsonl ──score──> runs/vX.Y.Z/<release>/report.md + runs/leaderboard.csv
```

## Current state

- `data/`: 50 contracts (10 types: employment, separation, credit, license, supply, lease, consulting,
  indemnification, services, asset purchase), split into clauses. Source URLs are in `data/manifest.csv`.
- `golden/versions/v0.1.0.jsonl`: 150 items (45 easy / 45 multi_clause / 30 trick / 30 no_answer), **drafted by
  Claude and machine-validated, not yet human-reviewed**. Every item is `status: draft`. To get to 1.0.0:
  1. Review each item against the contract and fix, mark `reviewed`, or retire it.
  2. Have a second person label the 30-item sample that's already exported in `labeling/`.
  3. Run `cqa label agreement`, adjudicate the disagreements, then `cqa golden release 1.0.0`.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"     # or: python -m venv .venv && pip install -e ".[dev]"
cp .env.example .env                        # put your name + email in SEC_USER_AGENT
docker compose up -d                        # (or docker-compose) pgvector on :5433, Label Studio on :8080
ant auth login                              # or set ANTHROPIC_API_KEY in .env
```

## Build the bot (step 1)

```bash
cqa fetch      # finds and downloads 50 contracts: 10 contract types, one per company, no amendments or duplicates
cqa split      # clauses -> data/contracts/C###.json and a readable C###.txt with [[clause ids]] in the margin
cqa index      # embeds clause chunks into pgvector
cqa ask C012 "How much notice is needed to terminate without cause?"
```

Retrieval is hybrid (vector + full-text, fused by reciprocal rank) and scoped to the contract the question is
about. The bot must cite clause ids and may answer "not answerable"; it is told to correct false premises.

## The golden set (steps 2-3)

- `golden/GUIDELINES.md`: how to write an item, and what each category means
- `golden/draft.jsonl`: the working copy
- `golden/versions/`: frozen releases plus a manifest (sha256, counts, diff) for each
- `golden/CHANGELOG.md`: written by `cqa golden release`

Each item has the question, the exact answer, a short key fact for exact matching, and citations; every
citation carries a verbatim quote from the clause. Target mix: 45 easy, 45 multi_clause, 30 trick, 30 no_answer.

```bash
cqa golden validate      # every cited clause exists, every quote is verbatim, no duplicate ids or questions
cqa golden stats
```

## Second labeler (step 4)

```bash
cqa label export --n 30                         # stratified sample: labeling/ls_tasks.json + a CSV template
```

In Label Studio (http://localhost:8080): new project → Labeling Setup → Code → paste `labelstudio/config.xml`
→ import `labeling/ls_tasks.json`. The second person sees the question and the full contract, never the golden
answer. Export as JSON when done (or have them fill `labeling/second_labeler_template.csv`), then:

```bash
cqa label agreement labeling/<export>.json      # -> labeling/agreement_report.md, labeling/disagreements.csv
```

The report gives Cohen's kappa for "is it answerable" and for category, answer agreement (exact key fact,
then a Claude judge), citation overlap (Jaccard), a category confusion matrix, and the list of items to
adjudicate. Fix those in `golden/draft.jsonl`, mark them `adjudicated`, and release a new version.

## Versioning and scoring releases (step 5)

```bash
cqa golden release 1.0.0 -m "Reviewed and adjudicated" --author you
cqa retrieval                                   # retriever-only recall@k: free, no API calls
cqa score --tag baseline                        # scores against the latest golden version
CQA_TOP_K=12 cqa score --tag topk12             # any config change is a new release
cqa leaderboard
cqa golden diff 1.0.0 1.1.0
```

- Released versions are immutable (the release command refuses to overwrite one); fixes go into the next.
  Item ids are never reused. Retire items with `"status": "retired"` instead of deleting them.
- Semver: patch = wording/answer fixes, minor = items added or retired, major = schema or category changes.
  Only compare bot scores within the same golden version.
- Each run records the golden version and its sha256, plus the bot config (model, effort, top_k, prompt
  version, embedding model). Answers are cached in `runs/.../answers.jsonl`, so an interrupted run resumes.
- `report.md` breaks results down by category, separates retrieval failures (`retr_recall`) from reasoning
  failures, and lists regressions against the previous release on the same golden version.

Scoring per item: did the bot correctly answer vs. abstain; is the answer correct / partial / incorrect
(exact key-fact match first, then a Claude judge against the reference); citation recall and precision.
A citation counts if it is the gold clause or contains the gold quote, so re-splitting contracts doesn't
silently invalidate old items.

## Tests

```bash
pytest -q
```
