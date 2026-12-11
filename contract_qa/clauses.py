"""Split contract text into clauses with stable, human-readable ids.

A clause id looks like ``C012:s7.3`` (contract C012, section 7.3). Golden-set
citations point at these ids, and every citation also carries a verbatim quote,
so a citation can be re-anchored if the splitter changes and ids shift.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict, field

from . import config

ARTICLE_RE = re.compile(r"^\s*ARTICLE\s+([IVXLC]+|\d+)\b[.:\s-]*(.*)$", re.I)
# "Section 7.3 Authority.", "7.3 Authority", "1.Term.", "1)Certain Definitions"
SECTION_RE = re.compile(
    r"^\s*(?:Section|SECTION|Sec\.)?\s*(\d{1,2}(?:\.\d{1,2}){0,3})"
    r"(?:[.)]\s*|\s+|(?=[\"“])|(?<=\.\d)(?=[A-Z])|(?<=\.\d\d)(?=[A-Z]))(?=[A-Z\"“(])(.*)$"
)
# "1." or "1.2" alone on a line, heading on the next line (a bare "2" is a page number)
BARE_NUM_RE = re.compile(r"^\s*(?:Section\s+)?(\d{1,2}(?:\.\d{1,2}){1,3}\.?|\d{1,2}[.)])\s*$")
PAGE_NUM_RE = re.compile(r"^\s*(?:-\s*)?\d{1,3}(?:\s*-)?\s*$|^\s*\S+\.htm\s*$|^\s*Page \d+ of \d+\s*$", re.I)
# "EXHIBIT A", "Schedule 2", "Annex B-1"; not the filing banner "EXHIBIT 10.5"
ANNEX_RE = re.compile(r"^\s*(EXHIBIT|SCHEDULE|ANNEX|APPENDIX)\s+([A-Z]{1,2}(?:-\d+)?|\d{1,2})\s*$", re.I)
MIN_BODY = 40          # shorter "clauses" are TOC entries or orphan headings
CHUNK_CHARS = 1_800    # embedding window inside long clauses


@dataclass
class Clause:
    clause_id: str
    label: str            # "s7.3", "preamble", "exA.s2"
    heading: str          # "ARTICLE VII REPRESENTATIONS > 7.3 Authority"
    text: str
    start_char: int


@dataclass
class Contract:
    contract_id: str
    meta: dict
    clauses: list[Clause] = field(default_factory=list)

    def clause(self, clause_id: str) -> Clause | None:
        return next((c for c in self.clauses if c.clause_id == clause_id), None)


def _title(rest: str) -> str:
    # "Termination. Either party may..." -> "Termination"
    m = re.match(r"([^.:;]{1,80})[.:]", rest)
    return (m.group(1) if m else rest[:80]).strip()


def split_clauses(contract_id: str, text: str) -> list[Clause]:
    # join "1." on its own line with the heading text on the following line
    raw_lines = text.split("\n")
    lines: list[str] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if BARE_NUM_RE.match(ln):
            j = i + 1
            while j < len(raw_lines) and not raw_lines[j].strip():
                j += 1
            if j < len(raw_lines):
                lines.append(ln.strip() + " " + raw_lines[j].strip())
                i = j + 1
                continue
        if not PAGE_NUM_RE.match(ln):
            lines.append(ln)
        i += 1
    pos = 0
    article = ""
    prefix = ""          # set inside exhibits/schedules
    cur_label, cur_head, cur_start, buf = "preamble", "Preamble", 0, []
    raw: list[Clause] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            raw.append(Clause(f"{contract_id}:{cur_label}", cur_label, cur_head, body, cur_start))

    for line in lines:
        line_start = pos
        pos += len(line) + 1
        if m := ANNEX_RE.match(line):
            flush()
            prefix = f"ex{m.group(2).upper().rstrip('.')}."
            article = f"{m.group(1).title()} {m.group(2)}"
            cur_label, cur_head, cur_start, buf = prefix.rstrip("."), article, line_start, [line]
            continue
        if m := ARTICLE_RE.match(line):
            article = f"Article {m.group(1)} {m.group(2).strip()}".strip()
            buf.append(line)
            continue
        if m := SECTION_RE.match(line):
            flush()
            num, rest = m.group(1), m.group(2)
            cur_label = f"{prefix}s{num}"
            cur_head = " > ".join(x for x in (article, f"{num} {_title(rest)}") if x)
            cur_start, buf = line_start, [line]
            continue
        buf.append(line)
    flush()
    out = _clean(raw)
    if len(out) < 5:  # letter agreements and the like: no numbered sections
        out = _paragraphs(contract_id, "\n".join(lines))
    return out


def _paragraphs(contract_id: str, text: str, target: int = 1200) -> list[Clause]:
    """Fallback: group paragraphs into ~target-char clauses labeled p1, p2, ..."""
    out, buf, start, pos = [], [], 0, 0
    for para in re.split(r"\n\s*\n", text):
        if not buf:
            start = pos
        buf.append(para.strip())
        pos += len(para) + 2
        if sum(map(len, buf)) >= target:
            n = len(out) + 1
            out.append(Clause(f"{contract_id}:p{n}", f"p{n}", f"Paragraph group {n}", "\n\n".join(buf), start))
            buf = []
    if buf:
        n = len(out) + 1
        out.append(Clause(f"{contract_id}:p{n}", f"p{n}", f"Paragraph group {n}", "\n\n".join(buf), start))
    return out


TOC_MAX = 150  # a table-of-contents entry is a heading plus maybe a page number


def _clean(raw: list[Clause]) -> list[Clause]:
    longest: dict[str, int] = {}
    for c in raw:
        longest[c.label] = max(longest.get(c.label, 0), len(c.text))
    out: list[Clause] = []
    seen: dict[str, int] = {}
    for c in raw:
        # table of contents: a short entry whose label reappears later with the real text
        if len(c.text) < TOC_MAX and longest[c.label] > len(c.text) and out:
            continue
        if len(c.text) < MIN_BODY and out:
            # orphan heading: fold into the previous clause instead of losing the words
            out[-1].text += "\n" + c.text
            continue
        # numbering restarted (exhibit without a heading, numbered list): keep both, suffix the id
        seen[c.label] = seen.get(c.label, 0) + 1
        if seen[c.label] > 1:
            c.label = f"{c.label}~{seen[c.label]}"
            c.clause_id = f"{c.clause_id.split(':')[0]}:{c.label}"
        out.append(c)
    return out


def chunks(clause: Clause) -> list[str]:
    """Embedding windows for one clause; long clauses get overlapping windows."""
    t = f"{clause.heading}\n{clause.text}"
    if len(t) <= CHUNK_CHARS:
        return [t]
    step = CHUNK_CHARS - 300
    return [f"{clause.heading}\n{t[i:i + CHUNK_CHARS]}" for i in range(0, len(t), step)]


def save(contract: Contract) -> None:
    config.CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CONTRACTS_DIR / f"{contract.contract_id}.json"
    path.write_text(json.dumps({
        "contract_id": contract.contract_id,
        "meta": contract.meta,
        "clauses": [asdict(c) for c in contract.clauses],
    }, indent=1))


def load(contract_id: str) -> Contract:
    d = json.loads((config.CONTRACTS_DIR / f"{contract_id}.json").read_text())
    return Contract(d["contract_id"], d["meta"], [Clause(**c) for c in d["clauses"]])


def load_all() -> dict[str, Contract]:
    return {p.stem: load(p.stem) for p in sorted(config.CONTRACTS_DIR.glob("C*.json"))}


def write_readable(contract: Contract) -> None:
    """Plain-text copy with clause ids in the margin: what a human labeler reads."""
    out = [f"# {contract.contract_id} | {contract.meta.get('company')} | {contract.meta.get('contract_type')}",
           f"# {contract.meta.get('url')}", ""]
    for c in contract.clauses:
        out.append(f"[[{c.clause_id}]]  {c.heading}")
        out.append(c.text)
        out.append("")
    (config.CONTRACTS_DIR / f"{contract.contract_id}.txt").write_text("\n".join(out))
