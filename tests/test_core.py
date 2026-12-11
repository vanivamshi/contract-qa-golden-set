import json

import pytest

from contract_qa import agreement, clauses, config, golden, scoring
from contract_qa.clauses import Clause, Contract, split_clauses

SAMPLE = """EMPLOYMENT AGREEMENT
This Employment Agreement is made between Acme Corp. and Jane Roe.

TABLE OF CONTENTS
1. Term 1
2. Compensation 2

ARTICLE I TERM
1.Term. The term of employment begins on January 1, 2024 and ends on December 31, 2026.
3
2. Compensation. The Company shall pay Executive a base salary of $450,000 per year.
2.1“Bonus” means the annual cash bonus described in Section 2.2.
2.2
Annual Bonus. Executive is eligible for a target bonus of 50% of base salary.
EXHIBIT A
1. Release. Executive releases all claims against the Company.
"""


def test_split_headings_toc_pages_and_exhibits():
    cl = split_clauses("C999", SAMPLE)
    ids = [c.clause_id for c in cl]
    # a bare "EXHIBIT A" heading is too short to stand alone and folds into the clause before it
    assert ids == ["C999:preamble", "C999:s1", "C999:s2", "C999:s2.1", "C999:s2.2", "C999:exA.s1"]
    by = {c.label: c for c in cl}
    assert "December 31, 2026" in by["s1"].text
    assert "\n3\n" not in by["s1"].text            # page number dropped
    assert "Article I TERM" in by["s1"].heading
    assert "target bonus of 50%" in by["s2.2"].text  # bare "2.2" joined with its heading line
    assert "releases all claims" in by["exA.s1"].text


def test_restarted_numbering_keeps_both():
    text = "1. Alpha. " + "a" * 200 + "\n2. Beta. " + "b" * 200 + "\n1. Gamma. " + "c" * 200 + \
           "\n2. Delta. " + "d" * 200 + "\n3. Eps. " + "e" * 200
    labels = [c.label for c in split_clauses("C1", text)]
    assert labels == ["s1", "s2", "s1~2", "s2~2", "s3"]


def test_letter_fallback_to_paragraphs():
    text = "\n\n".join(f"Paragraph {i} " + "x" * 500 for i in range(10))
    cl = split_clauses("C2", text)
    assert cl[0].label == "p1" and all(c.label.startswith("p") for c in cl)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONTRACTS_DIR", tmp_path / "contracts")
    monkeypatch.setattr(config, "VERSIONS_DIR", tmp_path / "golden" / "versions")
    monkeypatch.setattr(config, "DRAFT_FILE", tmp_path / "golden" / "draft.jsonl")
    monkeypatch.setattr(config, "CHANGELOG", tmp_path / "golden" / "CHANGELOG.md")
    c = Contract("C999", {"company": "Acme"}, split_clauses("C999", SAMPLE))
    clauses.save(c)
    return c


def item(**kw):
    base = dict(id="Q0001", contract_id="C999", question="What is the base salary?", category="easy",
                answer="$450,000 per year.", answer_short="$450,000",
                citations=[{"clause_id": "C999:s2", "quote": "base salary of $450,000 per year"}])
    base.update(kw)
    return golden.GoldenItem(**base)


def test_schema_rules():
    with pytest.raises(ValueError):
        item(category="no_answer")                                    # no_answer must not cite
    with pytest.raises(ValueError):
        item(category="multi_clause")                                 # needs 2+ clauses
    with pytest.raises(ValueError):
        item(citations=[])                                            # answerable needs a citation


def test_validate_catches_bad_quotes_and_ids(corpus):
    good = item()
    bad_quote = item(id="Q0002", question="q2", citations=[{"clause_id": "C999:s2", "quote": "salary of $500,000"}])
    bad_clause = item(id="Q0003", question="q3", citations=[{"clause_id": "C999:s9", "quote": "x"}])
    probs = golden.validate([good, bad_quote, bad_clause])
    assert len(probs) == 2
    assert any("Q0002" in p and "verbatim" in p for p in probs)
    assert any("Q0003" in p and "does not exist" in p for p in probs)


def test_release_is_immutable_and_logs_diff(corpus):
    golden.write(config.DRAFT_FILE, [item()])
    golden.release("1.0.0", "first", "tester")
    with pytest.raises(SystemExit):
        golden.release("1.0.0", "again", "tester")
    items = golden.read(config.DRAFT_FILE)
    assert items[0].added_in == "1.0.0"
    items[0].answer = "$450,000 annually."
    items.append(item(id="Q0002", question="When does the term end?", answer="December 31, 2026",
                      answer_short="December 31, 2026",
                      citations=[{"clause_id": "C999:s1", "quote": "ends on December 31, 2026"}]))
    golden.write(config.DRAFT_FILE, items)
    golden.release("1.1.0", "second", "tester")
    log = config.CHANGELOG.read_text()
    assert log.index("## v1.1.0") < log.index("## v1.0.0")
    assert "Q0001: answer changed" in log and "Q0002" in log
    m = json.loads((config.VERSIONS_DIR / "v1.1.0.manifest.json").read_text())
    assert m["previous"] == "1.0.0" and m["items"] == 2


def test_key_fact_match():
    assert scoring._key_fact_match("$450,000", "Base salary is $450,000 annually.")
    assert not scoring._key_fact_match("$450,000", "Base salary is $45,000.")
    assert scoring._key_fact_match("Delaware", "Delaware law governs.")
    assert not scoring._key_fact_match(None, "anything")


def test_grade_citations_by_id_or_quote(corpus):
    it = item()
    text = {c.clause_id: c.text for c in corpus.clauses}
    # cites a different id whose text contains the gold quote (e.g. after re-splitting) -> still counts
    text["C999:s2-new"] = text["C999:s2"]
    out = {"answerable": True, "answer": "$450,000 per year", "citations": ["C999:s2-new", "C999:s1"],
           "retrieved": ["C999:s1", "C999:s2"]}
    row = scoring.grade(it, out, text, judge=None)
    assert row["verdict"] == "correct" and row["how"] == "exact"
    assert row["cite_recall"] == 1.0 and row["cite_prec"] == 0.5 and row["retr_recall"] == 1.0


def test_grade_no_answer_and_wrong_abstention(corpus):
    na = item(id="Q0005", category="no_answer", citations=[], answer="The contract does not say.", answer_short=None)
    assert scoring.grade(na, {"answerable": False, "answer": "", "citations": []}, {}, None)["verdict"] == "correct"
    assert scoring.grade(na, {"answerable": True, "answer": "Yes", "citations": []}, {}, None)["verdict"] == "incorrect"
    assert scoring.grade(item(), {"answerable": False, "answer": "", "citations": []}, {}, None)["verdict"] == "incorrect"


def test_kappa_and_jaccard():
    assert agreement.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert agreement.cohen_kappa(list("abab"), list("abba")) == pytest.approx(0.0)
    assert agreement.jaccard({"a", "b"}, {"b"}) == 0.5
    assert agreement.jaccard(set(), set()) == 1.0


def test_stratified_sample():
    items = [item(id=f"Q{i:04d}", question=f"q{i}", category="easy") for i in range(1, 46)] + \
            [item(id=f"Q{i:04d}", question=f"q{i}", category="no_answer", citations=[], answer_short=None)
             for i in range(46, 76)]
    s = agreement.sample(items, 30, seed=1)
    assert len(s) == 30
    cats = [i.category for i in s]
    assert cats.count("easy") == 18 and cats.count("no_answer") == 12
