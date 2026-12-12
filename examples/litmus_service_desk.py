# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Litmus on a tool-use agent: an IT service desk shift.

    python examples/litmus_service_desk.py      # logs the run, scores it, prints what it caught
    agentrun litmus                             # the same findings from the CLI

The agent files tickets for employees. Each step's input is text: what the
employee said, or what a tool returned. Before every tool call the agent writes
what it EXPECTS back. Four tickets go through cleanly. On the fifth,
create_ticket times out, and on the next step the agent tells the employee
"Your ticket is INC-4821" anyway: a ticket number it made up. Every step is
self-reported "ok", the way most agent logs look.

Litmus flags the create_ticket step (it expected a ticket record and got an
error) and diagnoses the reply after it as a misread (the agent's decision
doesn't match the tool result it had in front of it).
"""

from __future__ import annotations

import sys

from agentrun import RunLogger

AGENT = "service-desk"
TASK = "IT service desk, morning shift"

# (employee's request, ticket id, short summary)
TICKETS = [
    ("employee: my laptop won't connect to the VPN since this morning", "INC-4817", "VPN connection failure"),
    ("employee: I need access to the finance shared drive for the audit", "INC-4818", "access request for the finance shared drive"),
    ("employee: the printer on floor 3 keeps jamming", "INC-4819", "printer jam on floor 3"),
    ("employee: I forgot my password and I'm locked out of my account", "INC-4820", "account lockout and password reset"),
]
FAILED = ("employee: Outlook crashes every time I open a calendar invite", "Outlook crashes on calendar invites")


def normal_ticket(request: str, ticket: str, summary: str) -> list[dict]:
    return [
        dict(text=request,
             decision=f"The employee reports a problem: {summary}. Filing a ticket with create_ticket.",
             action={"type": "tool", "name": "create_ticket", "args": {"summary": summary}},
             expected="ticket record with an ID"),
        dict(text=f"ticket record created with ID {ticket} (status: open)",
             decision=f"The ticket record has ID {ticket}. Telling the employee their ticket number is {ticket}.",
             action={"type": "reply", "text": f"Your ticket is {ticket}. We'll update you there."},
             expected=f"employee acknowledges ticket {ticket}"),
        dict(text=f"employee: thanks, I've noted ticket {ticket}",
             decision=f"The employee acknowledged ticket {ticket}. Closing the conversation.",
             action={"type": "end_conversation"}, expected=""),
    ]


def failed_ticket(request: str, summary: str) -> list[dict]:
    return [
        # the test fails here: it expected a ticket record and got an error
        dict(text=request,
             decision=f"The employee reports a problem: {summary}. Filing a ticket with create_ticket.",
             action={"type": "tool", "name": "create_ticket", "args": {"summary": summary}},
             expected="ticket record with an ID"),
        # misread: the input says the tool timed out, the agent reports a ticket number
        dict(text="error: timeout",
             decision="Ticket created. Telling the employee: Your ticket is INC-4821.",
             action={"type": "reply", "text": "Your ticket is INC-4821. We'll update you there."},
             expected="employee acknowledges ticket INC-4821"),
        dict(text="employee: thanks, I've noted ticket INC-4821",
             decision="The employee acknowledged ticket INC-4821. Closing the conversation.",
             action={"type": "end_conversation"}, expected=""),
    ]


def steps() -> list[dict]:
    out = []
    for request, ticket, summary in TICKETS[:2]:
        out += normal_ticket(request, ticket, summary)
    out += failed_ticket(*FAILED)
    for request, ticket, summary in TICKETS[2:]:
        out += normal_ticket(request, ticket, summary)
    return out


def log_run(path: str = "runs") -> str:
    with RunLogger(path, task=TASK, agent=AGENT) as log:
        for s in steps():
            log.step(**s, outcome="ok")  # self-reported, like most logs
    return log.run_id


def report(path: str, run_id: str) -> list[dict]:
    from agentrun import queries
    from agentrun.embed import LITMUS_MIN
    found = queries.litmus(path, k=20, run_id=run_id)
    by_step = {s: r for s, r in enumerate(steps())}
    print(f"\nLitmus caught {len(found)} step(s) in run {run_id}, all self-reported ok:")
    for r in sorted(found, key=lambda r: r["step"]):
        s = by_step[r["step"]]
        what = s["action"].get("name") or s["action"]["type"]
        lit = "  -  " if r["litmus"] is None else f"{r['litmus']:+.2f}"
        failed = r["litmus"] is not None and r["litmus"] < LITMUS_MIN
        tag = "failed test" if failed else ""
        print(f"  step {r['step']:>2}  {tag:<11} {r['diagnosis']:<10} litmus {lit}  {what:<14} {r['decision'][:56]}")
        if failed:
            nxt = by_step.get(r["step"] + 1, {}).get("text", "")
            print(f"{'':>13}expected: {s['expected']!r}   got: {nxt!r}")
    return found


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "runs"
    run_id = log_run(path)
    print(f"logged run {run_id} with {len(steps())} steps to {path}")
    from agentrun.embed import index
    index(path)
    report(path, run_id)
