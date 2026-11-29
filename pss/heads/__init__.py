"""Multi-readout heads (Phase 8).

Exports are lazy (PEP 562): importing the package needs no optional stack, while
the historical ``from pss.heads import ActionHead, TextHead, ValueHead`` forms
keep working.  The learned heads live in submodules that import torch and are
loaded on first access.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "ActionHead": ".action",
    "ActionProposal": ".action",
    "CallableAdapter": ".text",
    "LLMLanguageHead": ".text",
    "PSSState": ".text",
    "TemplateAdapter": ".text",
    "TextHead": ".text",
    "ToolAgent": ".text",
    "ToolRegistry": ".text",
    "ValueHead": ".value",
    "parse_tool_call": ".text",
    "verify_answer_entities": ".text",
    "verify_citations": ".text",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_path, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
