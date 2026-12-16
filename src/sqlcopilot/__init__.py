"""Guardrails for generated SQL.

    from sqlcopilot import Copilot, GuardPolicy

    bot = Copilot("shop.db", policy=GuardPolicy(max_limit=200))
    prompt = bot.schema_prompt("revenue by country last month", budget=1500)
    outcome = bot.ask(model_output)
    outcome.report()
"""

from .analyse import (
    Statement,
    aliases,
    cte_names,
    references,
    split_statements,
    statement_kind,
)
from .catalog import Catalog, Column, ForeignKey, Table, edit_distance
from .copilot import Copilot, Outcome, repair_hint
from .guard import GuardPolicy, Reason, Verdict, check
from .plan import Estimate, PlanStep, estimate, explain
from .runner import Limits, QueryTimeout, Result, open_read_only, restrict, run
from .tokens import Token, strip_noise, tokenize, unquote

__version__ = "0.5.0"

__all__ = [
    "Catalog",
    "Column",
    "Copilot",
    "Estimate",
    "ForeignKey",
    "GuardPolicy",
    "Limits",
    "Outcome",
    "PlanStep",
    "QueryTimeout",
    "Reason",
    "Result",
    "Statement",
    "Table",
    "Token",
    "Verdict",
    "aliases",
    "check",
    "cte_names",
    "edit_distance",
    "estimate",
    "explain",
    "open_read_only",
    "references",
    "repair_hint",
    "restrict",
    "run",
    "split_statements",
    "statement_kind",
    "strip_noise",
    "tokenize",
    "unquote",
    "__version__",
]
