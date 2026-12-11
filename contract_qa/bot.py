"""The Q&A bot: retrieve clauses from one contract, ask Claude, return an answer with clause citations."""
from __future__ import annotations

import hashlib
import json

import anthropic
from pydantic import BaseModel, Field

from . import config
from .store import connect, retrieve

PROMPT_VERSION = "p1"

SYSTEM = """You answer questions about one legal contract using only the clauses provided.

Rules:
- Use only the provided clauses. Do not rely on general legal knowledge or typical market terms.
- Cite every clause your answer depends on, by its exact id (e.g. C012:s7.3). If the answer needs
  several clauses (a definition plus the operative clause, a rule plus its exception), cite all of them.
- If the clauses do not contain the answer, set answerable to false, say briefly what is missing,
  and cite nothing. Do not guess.
- If the question assumes something the contract does not say or contradicts, say so plainly in the
  answer and give what the contract actually provides, with citations.
- Give the answer itself first: the number, date, party, duration or yes/no, then at most two
  sentences of qualification. Quote short decisive phrases where wording matters."""


class BotAnswer(BaseModel):
    answerable: bool = Field(description="False if the provided clauses do not answer the question")
    answer: str
    citations: list[str] = Field(description="Clause ids the answer relies on")


def release_id(tag: str | None = None) -> dict:
    """Everything that defines a bot release; scored runs are keyed by this."""
    cfg = {"model": config.MODEL, "effort": config.EFFORT, "top_k": config.TOP_K,
           "embed_model": config.EMBED_MODEL, "prompt_version": PROMPT_VERSION}
    digest = hashlib.sha256((SYSTEM + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:10]
    return {"tag": tag or f"{PROMPT_VERSION}-{digest}", "config_hash": digest, **cfg}


class Bot:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.conn = connect()

    def ask(self, question: str, contract_id: str) -> dict:
        clauses = retrieve(self.conn, question, contract_id, config.TOP_K)
        context = "\n\n".join(
            f'<clause id="{c["clause_id"]}" heading="{c["heading"]}">\n{c["text"][:25000]}\n</clause>'
            for c in clauses
        )
        resp = self.client.messages.parse(
            model=config.MODEL,
            max_tokens=16000,
            system=SYSTEM,
            output_config={"effort": config.EFFORT},
            output_format=BotAnswer,
            messages=[{"role": "user", "content": f"<clauses>\n{context}\n</clauses>\n\nQuestion: {question}"}],
        )
        retrieved = [c["clause_id"] for c in clauses]
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return {"answerable": False, "answer": "", "citations": [], "retrieved": retrieved,
                    "error": f"stop_reason={resp.stop_reason}"}
        out = resp.parsed_output.model_dump()
        out["retrieved"] = retrieved
        out["usage"] = {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens}
        return out
