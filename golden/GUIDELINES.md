# Writing golden questions

The golden set is the yardstick every bot release is measured against. A bad item is worse than no item:
it punishes a correct bot or rewards a wrong one. Every item must be answerable by a careful person who
reads only the contract, and that person must arrive at exactly one answer.

## One item

```json
{"id": "Q0042", "contract_id": "C012", "category": "multi_clause",
 "question": "If the executive resigns for Good Reason, how many months of base salary does she receive?",
 "answer": "12 months of base salary, paid in installments, conditioned on signing a release.",
 "answer_short": "12 months",
 "citations": [
   {"clause_id": "C012:s1.14", "quote": "\"Good Reason\" means"},
   {"clause_id": "C012:s5.3", "quote": "an amount equal to twelve (12) months of Executive's Base Salary"}],
 "rationale": "Severance amount is in 5.3; 5.3 only applies to Good Reason as defined in 1.14.",
 "author": "vm", "status": "draft"}
```

- **id**: `Q` + 4 digits. Never reused, even after an item is retired.
- **question**: how a real user would ask it: a business person, not a lawyer. Do not echo the clause wording
  ("What does Section 5.3 provide?" tests nothing).
- **answer**: the exact expected answer, complete enough that a grader could mark a bot answer right or wrong.
  Include conditions that change the answer; leave out ones that don't.
- **answer_short**: the key fact alone, for cheap exact matching (`90 days`, `$450,000`, `Delaware`, `Yes`).
  Omit it for no_answer and when the answer has no single key fact.
- **citations**: every clause the answer depends on, each with a **verbatim** quote from that clause
  (`cqa golden validate` checks this). The quote is what keeps the item valid if clause ids ever shift.
- **rationale**: one or two sentences: why this is the answer, and for trick items, what the trap is.
- **status**: `draft` → `reviewed` (a second person checked it) → `adjudicated` (a disagreement was resolved).
  `retired` removes an item from scoring without deleting its history.

Read the contract in `data/contracts/C###.txt`: clause ids are in the `[[...]]` margin markers.

## Categories (target mix for 150: 45 / 45 / 30 / 30)

**easy**: one clause states the answer directly. "What state's law governs this agreement?"
Still worth having: they catch retrieval and formatting regressions.

**multi_clause**: the answer needs two or more clauses read together: a defined term plus the
operative clause, a rule plus its exception, a payment amount plus its timing condition, a cross-reference.
If either clause alone gives the full answer, it is easy, not multi_clause.

**trick**: the contract does answer it, but a careless reader gets it wrong. Kinds:
- false premise: "Why can the consultant assign this agreement without consent?" (they can't)
- the tempting wrong number: the obvious clause says 30 days, a later clause overrides it to 60
- an exception that flips the default ("Is the non-compete enforceable after a termination without cause?")
- similar-looking terms that differ ("Cause" vs "Good Reason"; "Effective Date" vs "Commencement Date")
The answer must correct the premise or name the right clause; the rationale must name the trap.

**no_answer**: a plausible question about *this* contract that the contract does not answer.
"What is the executive's annual vacation allowance?" when vacation is never mentioned. Check the whole
contract, including exhibits, before writing one; it is the category most often mislabeled. Prefer
questions a user would really expect the contract to cover; they test whether the bot invents typical terms.
The expected answer says the contract does not address it; no citations.

## Rules
- One question per item; no "and also..." questions.
- Make each answer unambiguous. If two careful readers could disagree, rewrite or drop it.
- Answers come from the contract only: no outside law, no "usually in such agreements".
- Spread items across each contract; don't take all three from the definitions section.
- Redacted text (`**`, `[***]`) can't be the answer to an easy question; it can make a good no_answer item.
