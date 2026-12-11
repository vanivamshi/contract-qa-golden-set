import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # original exhibit HTML/TXT from EDGAR
CONTRACTS_DIR = DATA_DIR / "contracts"  # one JSON per contract: metadata + clauses
MANIFEST = DATA_DIR / "manifest.csv"   # the 50-contract corpus

GOLDEN_DIR = ROOT / "golden"
VERSIONS_DIR = GOLDEN_DIR / "versions"
DRAFT_FILE = GOLDEN_DIR / "draft.jsonl"  # working copy; frozen into versions/ on release
CHANGELOG = GOLDEN_DIR / "CHANGELOG.md"

RUNS_DIR = ROOT / "runs"
LABELING_DIR = ROOT / "labeling"


def env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if val is None:
        raise SystemExit(f"Missing required setting {name}. Copy .env.example to .env and fill it in.")
    return val


DATABASE_URL = env("DATABASE_URL", "postgresql://cqa:cqa@localhost:5433/contracts")
MODEL = env("CQA_MODEL", "claude-opus-5-5")
EFFORT = env("CQA_EFFORT", "medium")
TOP_K = int(env("CQA_TOP_K", "8"))
JUDGE_MODEL = env("CQA_JUDGE_MODEL", "claude-opus-5-5")
EMBED_MODEL = env("CQA_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
