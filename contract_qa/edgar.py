"""Collect a diverse corpus of public contracts filed as exhibits (EX-10.x) on SEC EDGAR.

Uses EDGAR full-text search to find exhibits by contract type, downloads them,
and keeps ones of a size a human can actually read when writing golden questions.
"""
from __future__ import annotations

import csv
import hashlib
import re
import time
from dataclasses import dataclass, asdict

import requests
from bs4 import BeautifulSoup

from . import config

SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{adsh}/{filename}"

# (contract type, full-text query, how many to keep). Totals 50.
# A mix of types gives the golden set different clause structures to test against.
TARGETS: list[tuple[str, str, int]] = [
    ("employment", '"employment agreement" "base salary" "good reason"', 9),
    ("separation", '"separation agreement" "general release"', 5),
    ("credit", '"credit agreement" "event of default" "applicable margin"', 5),
    ("license", '"license agreement" "royalty" "licensed patents"', 6),
    ("supply", '"supply agreement" "purchase order" "forecast"', 5),
    ("lease", '"lease agreement" "base rent" "premises"', 5),
    ("consulting", '"consulting agreement" "independent contractor"', 5),
    ("indemnification", '"indemnification agreement" "expenses" "indemnitee"', 3),
    ("services", '"services agreement" "statement of work" "service levels"', 4),
    ("asset_purchase", '"asset purchase agreement" "purchased assets" "assumed liabilities"', 3),
]

MIN_CHARS, MAX_CHARS = 8_000, 120_000
AMENDMENT_RE = re.compile(
    r"\bamendment\s+(no\.?|number|to)\b|\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+amendment\b",
    re.I,
)


@dataclass
class ContractMeta:
    contract_id: str
    contract_type: str
    company: str
    cik: str
    accession: str
    filename: str
    exhibit: str
    form: str
    filed: str
    url: str
    chars: int


def _session() -> requests.Session:
    ua = config.env("SEC_USER_AGENT")
    s = requests.Session()
    s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
    return s


def _get(s: requests.Session, url: str, **kw) -> requests.Response:
    # SEC fair-access limit is 10 req/s; stay well under it.
    for attempt in range(3):
        time.sleep(0.15 + attempt * 2)
        r = s.get(url, timeout=60, **kw)
        if r.status_code < 500 and r.status_code != 429:
            break
    r.raise_for_status()
    return r


def search(s: requests.Session, query: str, start: int = 0) -> list[dict]:
    params = {
        "q": query,
        "forms": "8-K,10-K,10-Q,S-1",  # (EFTS's dateRange filter returns 500s for long spans; not used)
        "from": start,
    }
    try:
        hits = _get(s, SEARCH_URL, params=params).json()["hits"]["hits"]
    except requests.HTTPError as e:
        print(f"  ! search failed ({e.response.status_code}) for {query!r} from={start}")
        return []
    out = []
    for h in hits:
        src = h["_source"]
        ftype = (src.get("file_type") or "").upper()
        if not ftype.startswith("EX-10"):
            continue
        adsh, filename = h["_id"].split(":", 1)
        out.append({
            "cik": str(int(src["ciks"][0])),
            "adsh": adsh,
            "filename": filename,
            "company": re.sub(r"\s+\(CIK.*$", "", src["display_names"][0]).strip(),
            "exhibit": ftype,
            "form": (src.get("root_forms") or [src.get("form", "")])[0],
            "filed": src.get("file_date", ""),
        })
    return out


def html_to_text(raw: bytes, filename: str) -> str:
    if filename.lower().endswith((".htm", ".html")):
        soup = BeautifulSoup(raw, "lxml")
        for t in soup(["script", "style"]):
            t.decompose()
        # Block-level tags become line breaks so section headings stay on their own line.
        for t in soup.find_all(["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
            t.insert_after("\n")
        text = soup.get_text()
    else:
        text = raw.decode("utf-8", errors="replace")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def collect(total_override: int | None = None) -> list[ContractMeta]:
    """Find, download and keep contracts until each type's quota is met."""
    s = _session()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    kept: list[ContractMeta] = []
    seen_companies: set[str] = set()
    seen_texts: set[str] = set()
    n = 0
    for ctype, query, quota in TARGETS:
        got, start = 0, 0
        while got < quota and start < 400:
            hits = search(s, query, start)  # may be empty when a page holds no EX-10 hits; keep paging
            start += 100
            for h in hits:
                if got >= quota:
                    break
                # one contract per company keeps the corpus diverse
                if h["cik"] in seen_companies:
                    continue
                url = ARCHIVE_URL.format(cik=h["cik"], adsh=h["adsh"].replace("-", ""), filename=h["filename"])
                try:
                    raw = _get(s, url).content
                except requests.HTTPError:
                    continue
                text = html_to_text(raw, h["filename"])
                if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                    continue
                # amendments can't be answered without the base agreement, which isn't in the corpus
                # titles are usually upper case: "AMENDMENT OF APRIL 16, 2008 ... TO THAT CERTAIN ..."
                if (AMENDMENT_RE.search(text[:800]) or re.search(r"\bAMEND(MENT|ING)\b", text[:1500])
                        or "waiver" in text[:800].lower()):
                    continue
                # the same agreement is often filed by both counterparties; ignore the filing header
                body = re.sub(r"\W+", "", text.lower())
                fp = hashlib.sha1(body[len(body) // 10: -len(body) // 10].encode()).hexdigest()
                if fp in seen_texts:
                    continue
                seen_texts.add(fp)
                n += 1
                cid = f"C{n:03d}"
                (config.RAW_DIR / f"{cid}.txt").write_text(text)
                kept.append(ContractMeta(
                    contract_id=cid, contract_type=ctype, company=h["company"], cik=h["cik"],
                    accession=h["adsh"], filename=h["filename"], exhibit=h["exhibit"],
                    form=h["form"], filed=h["filed"], url=url, chars=len(text),
                ))
                seen_companies.add(h["cik"])
                got += 1
                print(f"  {cid} {ctype:15s} {h['company'][:45]:45s} {len(text):>7,} chars")
        if got < quota:
            print(f"  ! only found {got}/{quota} {ctype} contracts")
    write_manifest(kept)
    return kept


def write_manifest(rows: list[ContractMeta]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ContractMeta.__dataclass_fields__))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def read_manifest() -> list[dict]:
    with open(config.MANIFEST) as f:
        return list(csv.DictReader(f))
