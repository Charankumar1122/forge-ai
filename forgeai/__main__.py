"""ForgeAI command line.

  python -m forgeai build   --brief brief.txt --docs ./docs --out runs/my_run [options]
  python -m forgeai chat    runs/my_run/agent [--debug]
  python -m forgeai regress --run runs/my_run --docs ./changed_docs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="forgeai", description="The agent that builds agents.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="brief + documents -> tested agent + quality report (unattended)")
    b.add_argument("--brief", required=True, help="text file or literal one-paragraph brief")
    b.add_argument("--docs", required=True, help="folder with PDF/TXT/MD/CSV/DOCX files")
    b.add_argument("--out", required=True)
    b.add_argument("--interactive", action="store_true", help="a human answers the (max 5) clarifying questions at the CLI")
    b.add_argument("--requester-profile", help="notes file; a simulated requester answers ONLY from it (reproducible unattended runs)")
    b.add_argument("--checkpoint", choices=["off", "auto", "interactive"], default="auto",
                   help="human approval/edit of requirements.md before generation (stretch)")
    b.add_argument("--no-tournament", action="store_true", help="skip the prompt tournament (stretch)")
    b.add_argument("--max-iter", type=int, default=3)
    b.add_argument("--target", type=float, default=0.9, help="stop when the dev pass rate reaches this")
    b.add_argument("--max-tokens", type=int, help="token budget for the whole run (stretch)")
    b.add_argument("--max-seconds", type=float, help="wall-clock budget for the whole run (stretch)")
    b.add_argument("--worker-model", help="GGUF path or openai:<base_url>|<model>")
    b.add_argument("--judge-model", help="GGUF path or openai:<base_url>|<model> (use a different family)")

    c = sub.add_parser("chat", help="chat with any produced agent bundle")
    c.add_argument("bundle")
    c.add_argument("--debug", action="store_true")
    c.add_argument("--model")

    r = sub.add_parser("regress", help="documents changed: re-run the old eval set against the regenerated agent")
    r.add_argument("--run", required=True)
    r.add_argument("--docs", required=True)
    r.add_argument("--out")

    a = ap.parse_args(argv)
    if a.cmd == "build":
        from .factory import build
        p = Path(a.brief)
        brief = p.read_text() if p.exists() else a.brief
        requester = "interactive" if a.interactive else ("simulated" if a.requester_profile else "none")
        build(brief.strip(), a.docs, a.out, requester, a.requester_profile, a.worker_model, a.judge_model, a.max_iter, a.target,
              not a.no_tournament, a.checkpoint, a.max_tokens, a.max_seconds, log=lambda s: print(s, flush=True))
    elif a.cmd == "chat":
        from .chat import repl
        repl(a.bundle, a.debug, a.model)
    elif a.cmd == "regress":
        from .factory import regress
        regress(a.run, a.docs, a.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main(sys.argv[1:])
