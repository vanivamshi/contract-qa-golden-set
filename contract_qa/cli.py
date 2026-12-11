"""cqa: command line for the contract Q&A bot and its golden set.

  cqa fetch                       download 50 contracts from SEC EDGAR -> data/raw, data/manifest.csv
  cqa split                       split into clauses -> data/contracts/C###.json + readable .txt
  cqa index                       embed clauses into pgvector
  cqa ask C012 "When does the term end?"

  cqa golden validate             check citations/quotes in golden/draft.jsonl
  cqa golden stats [--version V]
  cqa golden release 1.0.0 -m "first release" --author you
  cqa golden diff 1.0.0 1.1.0

  cqa label export --n 30         sample for the second labeler
  cqa label agreement labeling/export.json

  cqa score [--version 1.0.0] [--tag my-release]   score the current bot against a golden version
  cqa leaderboard
"""
from __future__ import annotations

import argparse
import getpass
import json
from pathlib import Path

from . import config


def cmd_fetch(a):
    from .edgar import collect
    rows = collect()
    print(f"Kept {len(rows)} contracts -> {config.MANIFEST}")


def cmd_split(a):
    from .clauses import Contract, save, split_clauses, write_readable
    from .edgar import read_manifest
    for m in read_manifest():
        text = (config.RAW_DIR / f"{m['contract_id']}.txt").read_text()
        c = Contract(m["contract_id"], m, split_clauses(m["contract_id"], text))
        save(c)
        write_readable(c)
        print(f"  {c.contract_id}: {len(c.clauses)} clauses")


def cmd_index(a):
    from .clauses import load_all
    from .store import connect, index_contract, init_db
    conn = connect()
    init_db(conn)
    for cid, c in load_all().items():
        print(f"  {cid}: {index_contract(conn, c)} chunks", flush=True)


def cmd_ask(a):
    from .bot import Bot
    print(json.dumps(Bot().ask(a.question, a.contract_id), indent=2))


def cmd_golden(a):
    from . import golden
    if a.action == "validate":
        items = golden.read(Path(a.file) if a.file else config.DRAFT_FILE)
        problems = golden.validate(items)
        print(json.dumps(golden.summary(items), indent=1))
        print("\n".join(problems) if problems else "OK: every citation exists and every quote is verbatim.")
        raise SystemExit(1 if problems else 0)
    if a.action == "stats":
        path = golden.version_path(a.version) if a.version else config.DRAFT_FILE
        print(json.dumps(golden.summary(golden.read(path)), indent=1))
    if a.action == "release":
        out = golden.release(a.version, a.message, a.author or getpass.getuser())
        print(f"Released {out.relative_to(config.ROOT)}; see {config.CHANGELOG.relative_to(config.ROOT)}")
    if a.action == "diff":
        d = golden.diff(golden.read(golden.version_path(a.old)), golden.read(golden.version_path(a.new)))
        print(json.dumps(d, indent=1))


def cmd_label(a):
    from . import agreement
    if a.action == "export":
        out = agreement.export(a.version, a.n, a.seed)
        print(f"Import {out.relative_to(config.ROOT)} into a Label Studio project using labelstudio/config.xml,\n"
              f"or hand {config.LABELING_DIR.relative_to(config.ROOT)}/second_labeler_template.csv to the labeler.")
    if a.action == "agreement":
        agreement.agreement(Path(a.labels), use_judge=not a.no_judge)


def cmd_score(a):
    from .scoring import run
    out = run(a.version, a.tag, a.limit, use_judge=not a.no_judge)
    print(f"Results in {out.relative_to(config.ROOT)}")


def cmd_retrieval(a):
    from .scoring import retrieval_eval
    print(f"Gold-clause recall@k, golden {a.version or 'latest'} (answerable items only)\n")
    print(retrieval_eval(a.version).to_string())


def cmd_leaderboard(a):
    import pandas as pd
    lb = config.RUNS_DIR / "leaderboard.csv"
    print(pd.read_csv(lb).to_string(index=False) if lb.exists() else "No runs yet.")


def main():
    p = argparse.ArgumentParser(prog="cqa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(f=cmd_fetch)
    sub.add_parser("split").set_defaults(f=cmd_split)
    sub.add_parser("index").set_defaults(f=cmd_index)
    s = sub.add_parser("ask")
    s.add_argument("contract_id")
    s.add_argument("question")
    s.set_defaults(f=cmd_ask)

    g = sub.add_parser("golden").add_subparsers(dest="action", required=True)
    s = g.add_parser("validate")
    s.add_argument("--file", help="validate another JSONL file instead of golden/draft.jsonl")
    s = g.add_parser("stats")
    s.add_argument("--version")
    s = g.add_parser("release")
    s.add_argument("version")
    s.add_argument("-m", "--message", required=True)
    s.add_argument("--author")
    s = g.add_parser("diff")
    s.add_argument("old")
    s.add_argument("new")
    for sp in g.choices.values():
        sp.set_defaults(f=cmd_golden)

    lab = sub.add_parser("label").add_subparsers(dest="action", required=True)
    s = lab.add_parser("export")
    s.add_argument("--version")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--seed", type=int, default=7)
    s = lab.add_parser("agreement")
    s.add_argument("labels", help="Label Studio JSON export or filled CSV template")
    s.add_argument("--no-judge", action="store_true")
    for sp in lab.choices.values():
        sp.set_defaults(f=cmd_label)

    s = sub.add_parser("score")
    s.add_argument("--version")
    s.add_argument("--tag")
    s.add_argument("--limit", type=int)
    s.add_argument("--no-judge", action="store_true")
    s.set_defaults(f=cmd_score)
    s = sub.add_parser("retrieval", help="retriever-only recall@k against the golden set (no API calls)")
    s.add_argument("--version")
    s.set_defaults(f=cmd_retrieval)
    sub.add_parser("leaderboard").set_defaults(f=cmd_leaderboard)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
