"""Score a bot release against a frozen golden version.

Per item:
  decision_ok   the bot answered when it should and abstained when it should
  verdict       correct / partial / incorrect (exact key-fact match first, Claude judge otherwise)
  cite_recall   share of gold clauses the bot cited
  cite_prec     share of the bot's citations that are gold clauses
  retr_recall   share of gold clauses the retriever surfaced (separates retrieval from reasoning failures)

A citation counts as gold if it is the gold clause id OR its text contains the gold quote,
so re-splitting a contract does not silently break old golden items.

Results go to runs/<golden version>/<release tag>/ and a row is appended to runs/leaderboard.csv.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Literal

import anthropic
import pandas as pd
from pydantic import BaseModel

from . import config, golden
from .clauses import load_all

Verdict = Literal["correct", "partial", "incorrect"]
VERDICT_POINTS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

JUDGE_SYSTEM = """You grade a contract Q&A bot against an expert's reference answer.

correct   - states the same key facts as the reference (numbers, dates, parties, conditions, yes/no).
            Extra accurate detail is fine. Different wording is fine.
partial   - gets the main fact right but omits a condition, exception or second element the
            reference treats as essential, or hedges between a right and a wrong answer.
incorrect - wrong or missing key fact, contradicts the reference, or (for a question with a false
            premise) goes along with the premise instead of correcting it.

Judge only against the reference answer; do not use your own reading of the contract."""


class Judgement(BaseModel):
    verdict: Verdict
    reason: str


_NUM = re.compile(r"[$€£]?\d[\d,]*(?:\.\d+)?%?")


def _key_fact_match(short: str | None, answer: str) -> bool:
    """Cheap exact check: every number in the key fact appears in the answer, or the whole phrase does."""
    if not short:
        return False
    a = golden.norm_ws(answer)
    s = golden.norm_ws(short)
    nums = [n.replace(",", "").replace("$", "") for n in _NUM.findall(s)]
    if nums:
        a_nums = {n.replace(",", "").replace("$", "") for n in _NUM.findall(a)}
        return all(n in a_nums for n in nums) and len(s.split()) <= 4
    return s in a


class Judge:
    def __init__(self):
        self.client = anthropic.Anthropic()

    def __call__(self, item: golden.GoldenItem, answer: str) -> Judgement:
        prompt = (f"Question: {item.question}\n\nReference answer: {item.answer}\n"
                  + (f"(Why: {item.rationale})\n" if item.category == "trick" and item.rationale else "")
                  + f"\nBot answer: {answer}")
        r = self.client.messages.parse(
            model=config.JUDGE_MODEL, max_tokens=4000, system=JUDGE_SYSTEM,
            output_config={"effort": "low"}, output_format=Judgement,
            messages=[{"role": "user", "content": prompt}],
        )
        return r.parsed_output or Judgement(verdict="incorrect", reason=f"judge stop_reason={r.stop_reason}")


def _gold_hits(item: golden.GoldenItem, cited: list[str], clause_text: dict[str, str]) -> tuple[set, set]:
    """Which gold clauses were hit, and which of the cited ids were 'gold-equivalent'."""
    hit_gold, good_cites = set(), set()
    for g in item.citations:
        q = golden.norm_ws(g.quote)
        for c in cited:
            if c == g.clause_id or (q and q in golden.norm_ws(clause_text.get(c, ""))):
                hit_gold.add(g.clause_id)
                good_cites.add(c)
    return hit_gold, good_cites


def grade(item: golden.GoldenItem, out: dict, clause_text: dict[str, str], judge: Judge | None) -> dict:
    gold_ids = {c.clause_id for c in item.citations}
    row = {"id": item.id, "category": item.category, "contract_id": item.contract_id,
           "question": item.question, "gold_answer": item.answer, "bot_answer": out.get("answer", ""),
           "bot_answerable": out.get("answerable"), "bot_citations": " ".join(out.get("citations", []))}
    abstained = not out.get("answerable", False)
    row["decision_ok"] = abstained == (not item.answerable)

    if not item.answerable:
        row["verdict"], row["how"] = ("correct" if abstained else "incorrect"), "abstention"
    elif abstained:
        row["verdict"], row["how"] = "incorrect", "abstained"
    elif item.category != "trick" and _key_fact_match(item.answer_short, out["answer"]):
        row["verdict"], row["how"] = "correct", "exact"
    elif judge is None:
        row["verdict"], row["how"] = "incorrect", "no-judge"
    else:
        j = judge(item, out["answer"])
        row["verdict"], row["how"], row["judge_reason"] = j.verdict, "judge", j.reason

    if gold_ids:
        hit, good = _gold_hits(item, out.get("citations", []), clause_text)
        row["cite_recall"] = len(hit) / len(gold_ids)
        row["cite_prec"] = len(good) / len(out["citations"]) if out.get("citations") else 0.0
        rhit, _ = _gold_hits(item, out.get("retrieved", []), clause_text)
        row["retr_recall"] = len(rhit) / len(gold_ids)
    row["points"] = VERDICT_POINTS[row["verdict"]]
    return row


def run(version: str | None, tag: str | None, limit: int | None = None, use_judge: bool = True) -> Path:
    from .bot import Bot, release_id

    version = (version or golden.latest() or "").lstrip("v")
    if not version:
        raise SystemExit("No released golden version. Run `cqa golden release 1.0.0 -m ...` first.")
    gpath = golden.version_path(version)
    items = [i for i in golden.read(gpath) if i.status != "retired"][:limit]
    rel = release_id(tag)
    out_dir = config.RUNS_DIR / f"v{version}" / rel["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # answers are cached so an interrupted run resumes instead of re-paying for finished items
    ans_path = out_dir / "answers.jsonl"
    done = {}
    if ans_path.exists():
        for line in ans_path.read_text().splitlines():
            d = json.loads(line)
            done[d["id"]] = d
    bot = Bot()
    with open(ans_path, "a") as f:
        for n, it in enumerate(items, 1):
            if it.id in done:
                continue
            try:
                out = bot.ask(it.question, it.contract_id)
            except anthropic.APIStatusError as e:
                out = {"answerable": False, "answer": "", "citations": [], "retrieved": [],
                       "error": f"{e.status_code}: {e.message}"}
            out["id"] = it.id
            done[it.id] = out
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"  [{n}/{len(items)}] {it.id} answered", flush=True)

    clause_text = {c.clause_id: c.text for con in load_all().values() for c in con.clauses}
    judge = Judge() if use_judge else None
    rows = [grade(it, done[it.id], clause_text, judge) for it in items]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "graded.csv", index=False)

    meta = {"golden_version": version, "golden_sha256": golden._sha(gpath), "release": rel,
            "scored_at": dt.datetime.now().isoformat(timespec="seconds"), "n": len(df),
            "judge_model": config.JUDGE_MODEL if use_judge else None}
    report = _report(df, meta, _previous(version, rel["tag"]))
    (out_dir / "report.md").write_text(report)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _leaderboard(df, meta)
    print(report)
    return out_dir


def retrieval_eval(version: str | None, ks: tuple[int, ...] = (1, 3, 5, 8, 12, 20)) -> pd.DataFrame:
    """Recall@k of gold clauses for the retriever alone. No API calls, so it's free to iterate on."""
    from .store import connect, retrieve

    version = (version or golden.latest() or "").lstrip("v")
    items = [i for i in golden.read(golden.version_path(version)) if i.status != "retired" and i.answerable]
    clause_text = {c.clause_id: c.text for con in load_all().values() for c in con.clauses}
    conn = connect()
    rows = []
    for it in items:
        got = [c["clause_id"] for c in retrieve(conn, it.question, it.contract_id, max(ks))]
        row = {"id": it.id, "category": it.category}
        for k in ks:
            hit, _ = _gold_hits(it, got[:k], clause_text)
            row[f"R@{k}"] = len(hit) / len({c.clause_id for c in it.citations})
        rows.append(row)
    df = pd.DataFrame(rows)
    table = df.groupby("category")[[f"R@{k}" for k in ks]].mean()
    table.loc["all"] = df[[f"R@{k}" for k in ks]].mean()
    return table.round(3)


def _metrics(df: pd.DataFrame) -> dict:
    return {
        "score": round(df["points"].mean(), 3),
        "correct": round((df["verdict"] == "correct").mean(), 3),
        "decision_acc": round(df["decision_ok"].mean(), 3),
        "cite_recall": round(df["cite_recall"].mean(), 3) if "cite_recall" in df else None,
        "cite_prec": round(df["cite_prec"].mean(), 3) if "cite_prec" in df else None,
        "retr_recall": round(df["retr_recall"].mean(), 3) if "retr_recall" in df else None,
    }


def _previous(version: str, tag: str) -> pd.DataFrame | None:
    lb = config.RUNS_DIR / "leaderboard.csv"
    if not lb.exists():
        return None
    board = pd.read_csv(lb)
    prev = board[(board.golden_version == version) & (board.tag != tag)]
    if prev.empty:
        return None
    last = prev.iloc[-1]
    p = config.RUNS_DIR / f"v{version}" / last.tag / "graded.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d.attrs["tag"] = last.tag
    return d


def _report(df: pd.DataFrame, meta: dict, prev: pd.DataFrame | None) -> str:
    m = _metrics(df)
    r = meta["release"]
    lines = [f"# Bot release `{r['tag']}` on golden v{meta['golden_version']}", "",
             f"model `{r['model']}` · effort `{r['effort']}` · top_k {r['top_k']} · prompt `{r['prompt_version']}` · "
             f"{meta['n']} items · {meta['scored_at']}", "",
             "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in m.items()]
    lines += ["", "## By category", "", "| category | n | score | correct | decision acc | cite recall | retrieval recall |",
              "|---|---|---|---|---|---|---|"]
    for cat in golden.CATEGORIES:
        d = df[df.category == cat]
        if d.empty:
            continue
        cm = _metrics(d)
        lines.append(f"| {cat} | {len(d)} | {cm['score']} | {cm['correct']} | {cm['decision_acc']} | "
                     f"{cm['cite_recall'] if cm['cite_recall']==cm['cite_recall'] else '-'} | "
                     f"{cm['retr_recall'] if cm['retr_recall']==cm['retr_recall'] else '-'} |")
    if prev is not None:
        pm = _metrics(prev)
        merged = df.merge(prev[["id", "points"]], on="id", suffixes=("", "_prev"))
        worse = merged[merged.points < merged.points_prev]
        better = merged[merged.points > merged.points_prev]
        lines += ["", f"## Against `{prev.attrs['tag']}`", "",
                  f"score {pm['score']} -> {m['score']} ({m['score'] - pm['score']:+.3f}); "
                  f"{len(better)} items improved, {len(worse)} regressed", ""]
        if len(worse):
            lines += ["### Regressions", ""] + [f"- {x.id} ({x.category}): {x.question}" for x in worse.itertuples()]
    fails = df[df.verdict != "correct"]
    if len(fails):
        lines += ["", "## Not fully correct", ""]
        for x in fails.itertuples():
            why = getattr(x, "judge_reason", "") or x.how
            lines.append(f"- **{x.id}** ({x.category}, {x.verdict}) {x.question}  \n  _{why}_")
    return "\n".join(lines) + "\n"


def _leaderboard(df: pd.DataFrame, meta: dict) -> None:
    lb = config.RUNS_DIR / "leaderboard.csv"
    row = {"scored_at": meta["scored_at"], "golden_version": meta["golden_version"],
           "tag": meta["release"]["tag"], "model": meta["release"]["model"], "n": meta["n"], **_metrics(df)}
    for cat in golden.CATEGORIES:
        d = df[df.category == cat]
        row[f"score_{cat}"] = round(d["points"].mean(), 3) if len(d) else None
    board = pd.read_csv(lb) if lb.exists() else pd.DataFrame()
    board = board[~((board.get("golden_version") == meta["golden_version"]) & (board.get("tag") == row["tag"]))] \
        if not board.empty else board
    pd.concat([board, pd.DataFrame([row])]).to_csv(lb, index=False)
