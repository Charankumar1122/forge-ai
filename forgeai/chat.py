"""Requirement 8 - Runnable product: a minimal, GENERIC chat runner.

It knows nothing about any particular agent: it loads `<bundle>/definition.json` (+ `<bundle>/docs/`) and talks to it.

    python -m forgeai chat runs/hr_policy/agent
    python -m forgeai chat runs/ship_spares/agent --debug
"""
from __future__ import annotations

import sys
from pathlib import Path

from .llm import LLM, DEFAULT_WORKER
from .runtime import Agent, load_definition


def load_agent(bundle: str | Path, model: str | None = None) -> Agent:
    return Agent(load_definition(bundle), bundle, LLM(model or DEFAULT_WORKER, "worker"))


def repl(bundle: str, debug: bool = False, model: str | None = None) -> None:
    agent = load_agent(bundle, model)
    d = agent.d
    print(f"\n{d['name']} (definition v{d['version']}, prompt={d['prompt_variant']}, "
          f"tools={agent.tool_names or 'none'}, {len(agent.chunks)} chunks from {len(agent.docs)} documents)")
    print("Ask a question. Empty line or Ctrl-D to quit.\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            q = input("you> ").strip()
        except EOFError:
            break
        if not q:
            break
        r = agent.respond(q, history)
        history.append((q, r["answer"]))
        tag = "  [declined]" if r["refused"] else ""
        print(f"\n{d['name']}> {r['answer']}{tag}")
        if r["sources"]:
            print("  sources:", ", ".join(r["sources"]))
        if debug:
            print(f"  debug: query={r['query']!r} coverage={r['coverage']} retrieved={r['retrieved']} tools={r['tool_calls']}")
        print()


if __name__ == "__main__":
    repl(sys.argv[1], "--debug" in sys.argv)
