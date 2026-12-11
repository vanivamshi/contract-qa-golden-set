"""Second-labeler check: have another person answer a sample of golden questions blind,
then measure where the two of you disagree.

  cqa label export --n 30          writes labeling/ls_tasks.json (+ a CSV template) for the second labeler
  (they label in Label Studio, or fill the CSV)
  cqa label agreement <export>     compares their labels to the golden set and writes
                                   labeling/agreement_report.md and labeling/disagreements.csv

The second labeler sees the question and the full contract, never the golden answer or citations.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from . import config, golden
from .clauses import load

SAMPLE_FILE = "sample_ids.json"


def sample(items: list[golden.GoldenItem], n: int, seed: int) -> list[golden.GoldenItem]:
    """Stratified by category, so every category gets an agreement estimate."""
    rng = random.Random(seed)
    live = [i for i in items if i.status != "retired"]
    by_cat = {c: [i for i in live if i.category == c] for c in golden.CATEGORIES}
    picked: list[golden.GoldenItem] = []
    quota = {c: round(n * len(v) / len(live)) for c, v in by_cat.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[min(quota, key=quota.get)] += 1
    for c, pool in by_cat.items():
        picked += rng.sample(pool, min(quota[c], len(pool)))
    rng.shuffle(picked)
    return picked


def export(version: str | None, n: int, seed: int) -> Path:
    version = (version or golden.latest() or "").lstrip("v")
    src = golden.version_path(version) if version else config.DRAFT_FILE
    items = sample(golden.read(src), n, seed)
    config.LABELING_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for it in items:
        txt = (config.CONTRACTS_DIR / f"{it.contract_id}.txt")
        if not txt.exists():
            from .clauses import write_readable
            write_readable(load(it.contract_id))
        tasks.append({"data": {"question_id": it.id, "question": it.question,
                               "contract_id": it.contract_id, "contract_text": txt.read_text()}})
    out = config.LABELING_DIR / "ls_tasks.json"
    out.write_text(json.dumps(tasks))
    (config.LABELING_DIR / SAMPLE_FILE).write_text(json.dumps(
        {"source": str(src.relative_to(config.ROOT)), "seed": seed, "ids": [i.id for i in items]}, indent=1))
    pd.DataFrame([{"id": i.id, "contract_id": i.contract_id, "question": i.question,
                   "answerable": "", "category": "", "answer": "", "answer_short": "", "citations": ""}
                  for i in items]).to_csv(config.LABELING_DIR / "second_labeler_template.csv", index=False)
    return out


def _parse_ls(path: Path) -> pd.DataFrame:
    """Label Studio JSON export -> one row per task (latest annotation)."""
    rows = []
    for task in json.loads(path.read_text()):
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue
        res = {}
        for r in anns[-1]["result"]:
            v = r["value"]
            res[r["from_name"]] = (v.get("choices") or v.get("text") or [""])[0]
        rows.append({"id": task["data"]["question_id"], **res})
    return pd.DataFrame(rows)


def load_labels(path: Path) -> pd.DataFrame:
    df = _parse_ls(path) if path.suffix == ".json" else pd.read_csv(path, dtype=str).fillna("")
    df["answerable"] = df["answerable"].str.strip().str.lower().map({"yes": True, "no": False, "true": True, "false": False})
    df["citations"] = df["citations"].fillna("").map(
        lambda s: sorted({c.strip() for c in str(s).replace(";", ",").split(",") if c.strip()}))
    return df


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def jaccard(a: set, b: set) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def agreement(labels_path: Path, use_judge: bool) -> Path:
    meta = json.loads((config.LABELING_DIR / SAMPLE_FILE).read_text())
    gold = {i.id: i for i in golden.read(config.ROOT / meta["source"])}
    lab = load_labels(labels_path)
    lab = lab[lab.id.isin(gold)]
    if lab.empty:
        raise SystemExit("No labeled items matched the golden ids.")

    judge = None
    if use_judge:
        from .scoring import Judge
        judge = Judge()
    from .scoring import _key_fact_match

    rows = []
    for r in lab.itertuples():
        g = gold[r.id]
        row = {"id": r.id, "contract_id": g.contract_id, "question": g.question,
               "gold_category": g.category, "b_category": r.category,
               "gold_answerable": g.answerable, "b_answerable": r.answerable,
               "gold_answer": g.answer, "b_answer": r.answer,
               "gold_citations": " ".join(sorted({c.clause_id for c in g.citations})),
               "b_citations": " ".join(r.citations),
               "cite_jaccard": jaccard({c.clause_id for c in g.citations}, set(r.citations))}
        if not g.answerable or r.answerable is False:
            row["answer_agree"] = "agree" if g.answerable == r.answerable else "disagree"
        elif golden.norm_ws(g.answer) == golden.norm_ws(r.answer) or _key_fact_match(g.answer_short, r.answer) or (
                g.answer_short and golden.norm_ws(g.answer_short) == golden.norm_ws(getattr(r, "answer_short", "") or "")):
            row["answer_agree"] = "agree"
        elif judge:
            j = judge(g, r.answer)
            row["answer_agree"] = {"correct": "agree", "partial": "partial", "incorrect": "disagree"}[j.verdict]
            row["judge_reason"] = j.reason
        else:
            row["answer_agree"] = "review"
        rows.append(row)
    df = pd.DataFrame(rows)

    def is_disagreement(x) -> bool:
        return (x.answer_agree != "agree" or x.gold_category != x.b_category
                or x.gold_answerable != x.b_answerable or x.cite_jaccard < 1)

    df["needs_adjudication"] = df.apply(is_disagreement, axis=1)
    df.to_csv(config.LABELING_DIR / "disagreements.csv", index=False)
    out = config.LABELING_DIR / "agreement_report.md"
    out.write_text(_report(df, meta, labels_path))
    print(out.read_text())
    return out


def _report(df: pd.DataFrame, meta: dict, labels_path: Path) -> str:
    n = len(df)
    ans_k = cohen_kappa(df.gold_answerable.tolist(), df.b_answerable.tolist())
    cat_k = cohen_kappa(df.gold_category.tolist(), df.b_category.tolist())
    agree = Counter(df.answer_agree)
    lines = [
        "# Second-labeler agreement", "",
        f"{n} items labeled independently, sampled (seed {meta['seed']}) from `{meta['source']}`; labels from `{labels_path.name}`.", "",
        "| measure | value |", "|---|---|",
        f"| answerable? raw agreement | {(df.gold_answerable == df.b_answerable).mean():.0%} |",
        f"| answerable? Cohen's kappa | {ans_k:.2f} |",
        f"| category raw agreement | {(df.gold_category == df.b_category).mean():.0%} |",
        f"| category Cohen's kappa | {cat_k:.2f} |",
        f"| same answer | {agree['agree']}/{n} ({agree['agree']/n:.0%}); partial {agree['partial']}, different {agree['disagree']}, unreviewed {agree['review']} |",
        f"| citations: mean Jaccard | {df.cite_jaccard.mean():.2f} |",
        f"| citations: exact same set | {(df.cite_jaccard == 1).mean():.0%} |",
        "", "Kappa reading guide: below 0.4 poor, 0.4-0.6 moderate, 0.6-0.8 substantial, above 0.8 near-perfect.", "",
        "## Category confusion (rows: golden, columns: second labeler)", "",
    ]
    cm = pd.crosstab(df.gold_category, df.b_category)
    lines.append("| | " + " | ".join(cm.columns) + " |")
    lines.append("|---" * (len(cm.columns) + 1) + "|")
    lines += [f"| {idx} | " + " | ".join(str(v) for v in row) + " |" for idx, row in cm.iterrows()]
    lines += ["", "## Agreement by golden category", "", "| category | n | same answer | same category | citation Jaccard |",
              "|---|---|---|---|---|"]
    for cat, d in df.groupby("gold_category"):
        lines.append(f"| {cat} | {len(d)} | {(d.answer_agree == 'agree').mean():.0%} | "
                     f"{(d.gold_category == d.b_category).mean():.0%} | {d.cite_jaccard.mean():.2f} |")
    dis = df[df.needs_adjudication]
    lines += ["", f"## To adjudicate ({len(dis)})", "",
              "Decide each one, edit `golden/draft.jsonl` (fix the answer, add the missing clause, re-categorize, "
              "or retire an ambiguous question), set status to `adjudicated`, and release a new version.", ""]
    for x in dis.itertuples():
        bits = []
        if x.gold_answerable != x.b_answerable:
            bits.append(f"answerable {x.gold_answerable} vs {x.b_answerable}")
        if x.gold_category != x.b_category:
            bits.append(f"category {x.gold_category} vs {x.b_category}")
        if x.answer_agree != "agree":
            bits.append(f"answer {x.answer_agree}")
        if x.cite_jaccard < 1:
            bits.append(f"citations [{x.gold_citations}] vs [{x.b_citations}]")
        lines.append(f"- **{x.id}** {x.question}  \n  " + "; ".join(bits))
    return "\n".join(lines) + "\n"
