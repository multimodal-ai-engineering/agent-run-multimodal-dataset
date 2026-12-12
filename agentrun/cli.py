# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""agentrun: log, index, check and export multimodal agent runs."""

from __future__ import annotations

import argparse
import json

from . import export, queries
from .embed import index


def _num(v) -> str:
    return f"{v:+.2f}" if isinstance(v, (int, float)) else "  -  "


def _print_steps(rows: list[dict]) -> None:
    for r in rows:
        print(f"{r['run_id']}  step {r['step']:>3}  {r['modality']:<6} litmus {_num(r['litmus'])}  "
              f"read {_num(r['read'])}  {r['diagnosis'] or '':<10}  {r['decision'][:70]}")
        if r.get("expected"):
            print(f"{'':>34}expected: {r['expected'][:80]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="agentrun", description=__doc__)
    p.add_argument("--path", default="runs", help="Lance dataset folder (default: runs)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ls", help="list runs")
    sub.add_parser("embed", help="index every step and run (needs the [embed] extra)")
    li = sub.add_parser("litmus", help="steps whose next input didn't match what the agent expected")
    li.add_argument("-k", type=int, default=10)
    li.add_argument("--run")
    li.add_argument("--all", action="store_true", help="show every scored step, not only failures")
    mr = sub.add_parser("misread", help="steps where the decision disagrees with the input")
    mr.add_argument("-k", type=int, default=10)
    mr.add_argument("--run")
    fp = sub.add_parser("genome", help="runs whose sequence of steps breaks from the agent's usual one")
    fp.add_argument("--agent")
    fp.add_argument("-k", type=int, default=10)
    s = sub.add_parser("search", help="find steps by what the agent was looking at")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--modality", default="frame,page", help="comma list (default: frame,page)")
    e = sub.add_parser("export", help="eval set, replay page or fine-tuning pairs")
    e.add_argument("what", choices=["eval", "replay", "finetune", "all"])
    e.add_argument("--run")
    e.add_argument("--out", default="export")
    a = p.parse_args(argv)

    if a.cmd == "ls":
        for r in queries.runs(a.path):
            print(f"{r['run_id']}  {r['agent'] or '-':<12} {r['steps']:>4} steps  {r['task']}")
    elif a.cmd == "embed":
        print(f"indexed {index(a.path)} steps")
    elif a.cmd == "litmus":
        _print_steps(queries.litmus(a.path, a.k, a.run, a.all))
    elif a.cmd == "misread":
        _print_steps(queries.misread(a.path, a.k, a.run))
    elif a.cmd == "genome":
        for r in queries.genome(a.path, a.agent, a.k):
            print(f"{r['run_id']}  {r['agent'] or '-':<12} unusual {_num(r['unusual'])}  {r['genome']:<12} {r['task']}")
    elif a.cmd == "search":
        _print_steps(queries.search(a.query, a.path, a.k, modalities=tuple(a.modality.split(","))))
    elif a.cmd == "export":
        done = {}
        if a.what in ("eval", "all"):
            done["eval"] = export.eval_set(f"{a.out}/eval.jsonl", a.path)
        if a.what in ("finetune", "all"):
            done["finetune"] = export.finetune(f"{a.out}/finetune.jsonl", a.path)
        if a.what in ("replay", "all"):
            done["replay"] = export.replay(f"{a.out}/replay.html", a.path, a.run)
        print(json.dumps(done, indent=2))


if __name__ == "__main__":
    main()
