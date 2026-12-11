"""Golden test set: schema, validation, and versioning.

Workflow:
  golden/draft.jsonl          the working copy people edit
  cqa golden validate         every citation must exist and its quote must appear verbatim in the clause
  cqa golden release 1.1.0 -m "..."   freezes draft into golden/versions/v1.1.0.jsonl,
                                       writes a manifest (sha256, counts) and a CHANGELOG entry
                                       listing every added / removed / changed item
Released versions are never edited; fixes go into the next version.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from . import config
from .clauses import load_all

Category = Literal["easy", "multi_clause", "trick", "no_answer"]
CATEGORIES: tuple[str, ...] = ("easy", "multi_clause", "trick", "no_answer")
TARGET_MIX = {"easy": 45, "multi_clause": 45, "trick": 30, "no_answer": 30}  # of 150


class Citation(BaseModel):
    clause_id: str
    quote: str = Field(description="Verbatim span from the clause that supports the answer")


class GoldenItem(BaseModel):
    id: str                                  # stable forever, e.g. Q0042; never reused
    contract_id: str
    question: str
    category: Category
    answer: str                              # the exact expected answer
    answer_short: str | None = None          # normalized key fact for exact match: "90 days", "$450,000", "Delaware"
    citations: list[Citation] = []
    rationale: str = ""                      # why this is the answer / what makes it tricky
    author: str = ""
    status: Literal["draft", "reviewed", "adjudicated", "retired"] = "draft"
    added_in: str = ""                       # golden version the item first appeared in

    @model_validator(mode="after")
    def _check(self):
        if self.category == "no_answer" and self.citations:
            raise ValueError(f"{self.id}: no_answer items must not cite clauses")
        if self.category != "no_answer" and not self.citations:
            raise ValueError(f"{self.id}: answerable items need at least one citation")
        if self.category == "multi_clause" and len({c.clause_id for c in self.citations}) < 2:
            raise ValueError(f"{self.id}: multi_clause items need citations to 2+ distinct clauses")
        if not re.fullmatch(r"Q\d{4}", self.id):
            raise ValueError(f"{self.id}: ids look like Q0001")
        return self

    @property
    def answerable(self) -> bool:
        return self.category != "no_answer"


def norm_ws(s: str) -> str:
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def read(path: Path) -> list[GoldenItem]:
    items = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                items.append(GoldenItem.model_validate_json(line))
            except Exception as e:
                raise SystemExit(f"{path}:{n}: {e}")
    return items


def write(path: Path, items: list[GoldenItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(i.model_dump_json(exclude_none=True) + "\n" for i in sorted(items, key=lambda x: x.id)))


def validate(items: list[GoldenItem]) -> list[str]:
    """Problems that would make an item an unfair test. Empty list means the set is clean."""
    problems = []
    contracts = load_all()
    ids = Counter(i.id for i in items)
    problems += [f"{k}: duplicate id" for k, v in ids.items() if v > 1]
    qs = Counter((i.contract_id, norm_ws(i.question)) for i in items)
    problems += [f"duplicate question on {k[0]}: {k[1][:60]}" for k, v in qs.items() if v > 1]
    for it in items:
        if it.status == "retired":
            continue
        c = contracts.get(it.contract_id)
        if c is None:
            problems.append(f"{it.id}: unknown contract {it.contract_id}")
            continue
        for cit in it.citations:
            if not cit.clause_id.startswith(it.contract_id + ":"):
                problems.append(f"{it.id}: cites {cit.clause_id} from another contract")
                continue
            cl = c.clause(cit.clause_id)
            if cl is None:
                problems.append(f"{it.id}: clause {cit.clause_id} does not exist")
            elif norm_ws(cit.quote) not in norm_ws(cl.text):
                problems.append(f"{it.id}: quote not found verbatim in {cit.clause_id}: \"{cit.quote[:60]}\"")
    return problems


def summary(items: list[GoldenItem]) -> dict:
    live = [i for i in items if i.status != "retired"]
    return {
        "items": len(live),
        "contracts": len({i.contract_id for i in live}),
        "by_category": dict(Counter(i.category for i in live)),
        "by_status": dict(Counter(i.status for i in live)),
    }


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions() -> list[str]:
    def key(v: str):
        return tuple(int(x) for x in v.split("."))
    return sorted((p.stem[1:] for p in config.VERSIONS_DIR.glob("v*.jsonl")), key=key)


def version_path(v: str) -> Path:
    return config.VERSIONS_DIR / f"v{v.lstrip('v')}.jsonl"


def latest() -> str | None:
    v = versions()
    return v[-1] if v else None


def diff(old: list[GoldenItem], new: list[GoldenItem]) -> dict[str, list[str]]:
    o = {i.id: i for i in old}
    n = {i.id: i for i in new}
    changed = []
    for k in sorted(o.keys() & n.keys()):
        a, b = o[k].model_dump(exclude={"status", "added_in"}), n[k].model_dump(exclude={"status", "added_in"})
        fields = [f for f in a if a[f] != b[f]]
        if n[k].status == "retired" and o[k].status != "retired":
            changed.append(f"{k}: retired")
        elif fields:
            changed.append(f"{k}: {', '.join(fields)} changed")
        elif o[k].status != n[k].status:
            changed.append(f"{k}: status {o[k].status} -> {n[k].status}")
    return {
        "added": [f"{k} ({n[k].category}, {n[k].contract_id})" for k in sorted(n.keys() - o.keys())],
        "removed": sorted(o.keys() - n.keys()),
        "changed": changed,
    }


def release(version: str, message: str, author: str) -> Path:
    version = version.lstrip("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit("Version must look like 1.2.0")
    out = version_path(version)
    if out.exists():
        raise SystemExit(f"{out.name} already exists; released versions are immutable.")
    prev = latest()
    if prev and tuple(map(int, version.split("."))) <= tuple(map(int, prev.split("."))):
        raise SystemExit(f"{version} must be greater than the latest release {prev}")

    items = read(config.DRAFT_FILE)
    problems = validate(items)
    if problems:
        raise SystemExit("Fix these before releasing:\n  " + "\n  ".join(problems))
    old = read(version_path(prev)) if prev else []
    if prev and o_ids_reused(old, items):
        raise SystemExit("An id from an earlier version was reused for a different question.")
    for it in items:
        if not it.added_in:
            it.added_in = version
    d = diff(old, items)
    if prev and not any(d.values()):
        raise SystemExit("Nothing changed since the last release.")
    write(out, items)
    write(config.DRAFT_FILE, items)  # keep added_in stamped in the working copy

    s = summary(items)
    manifest = {
        "version": version, "released": dt.date.today().isoformat(), "author": author,
        "message": message, "sha256": _sha(out), "previous": prev, **s, "diff": d,
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    _changelog(manifest)
    return out


def o_ids_reused(old: list[GoldenItem], new: list[GoldenItem]) -> bool:
    o = {i.id: (i.contract_id, i.question) for i in old}
    return any(i.id in o and o[i.id][0] != i.contract_id for i in new)


def _changelog(m: dict) -> None:
    lines = [f"## v{m['version']} - {m['released']}", "", m["message"], "",
             f"- Items: {m['items']} across {m['contracts']} contracts",
             f"- By category: " + ", ".join(f"{k} {v}" for k, v in sorted(m["by_category"].items())),
             f"- sha256: `{m['sha256'][:16]}`", ""]
    d = m["diff"]
    if m["previous"]:
        for label, key in (("Added", "added"), ("Removed", "removed"), ("Changed", "changed")):
            if d[key]:
                lines.append(f"### {label} ({len(d[key])})")
                lines += [f"- {x}" for x in d[key]]
                lines.append("")
    head = "# Golden set changelog\n\nNewest first. Each release is frozen in `golden/versions/`.\n\n"
    old = config.CHANGELOG.read_text() if config.CHANGELOG.exists() else ""
    body = old[old.find("## v"):] if "## v" in old else ""
    config.CHANGELOG.write_text(head + "\n".join(lines) + "\n" + body)
