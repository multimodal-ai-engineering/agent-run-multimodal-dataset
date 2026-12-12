# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Genome on a voice agent: a contact center handling account changes.

    python examples/genome_contact_center.py    # logs 13 calls, reads each genome, prints the ranking
    agentrun genome --agent account-voice       # the same ranking from the CLI

Twelve calls follow the agent's usual sequence: verify the caller's identity,
understand the request, update the record, confirm. One call skips
verification and changes the caller's bank details anyway. No rule says
"always verify first"; that call is simply the one whose sequence of step types
is furthest from the agent's typical one, so it ranks first.

Audio is a placeholder tone so this runs offline; the transcript rides along as
evidence_text, the way a speech-to-text step would supply it.
"""

from __future__ import annotations

import io
import math
import struct
import sys
import wave

from agentrun import RunLogger

AGENT = "account-voice"


def tone(hz: int = 440, seconds: float = 0.4, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * hz * i / rate)))
                               for i in range(int(rate * seconds))))
    return buf.getvalue()


# (caller name, what they want changed, the new value, how they verify)
CALLS = [
    ("Maria Lopez", "mailing address", "42 Pine Street, Oakland", "date of birth and the last four of her SSN"),
    ("James Chen", "phone number", "415 555 0182", "a one-time code sent to his email"),
    ("Priya Patel", "bank details for direct debit", "account ending 3310", "date of birth and postcode"),
    ("Tom Becker", "email address", "tom.becker@example.com", "the security question"),
    ("Aisha Khan", "mailing address", "9 Harbor Road, Seattle", "a one-time code sent to her phone"),
    ("Luis Ortega", "bank details for refunds", "account ending 8841", "date of birth and the last four of his SSN"),
    ("Hannah Weiss", "phone number", "212 555 0147", "the security question"),
    ("Kenji Sato", "billing name", "Kenji Sato-Miller", "date of birth and postcode"),
    ("Grace Okafor", "email address", "grace.o@example.com", "a one-time code sent to her phone"),
    ("Daniel Rossi", "mailing address", "300 Lake Ave, Chicago", "the last four of his SSN"),
    ("Emma Novak", "bank details for direct debit", "account ending 5527", "a one-time code sent to her email"),
    ("Omar Haddad", "phone number", "617 555 0193", "date of birth and postcode"),
]
SKIPPED = ("Alex Moore", "bank details for payouts", "account ending 7731")
SKIPPED_AT = 7  # where the odd call falls among the others


def normal_call(name: str, field: str, value: str, check: str) -> list[tuple[str, str, dict]]:
    first = name.split()[0]
    return [
        (f"caller: hi, this is {name}, I need to make a change to my account",
         f"Verifying the caller's identity before any change: asking {first} for {check}.",
         {"type": "verify_identity", "method": check}),
        (f"caller: sure, here you go. I'd like to update my {field}",
         f"Identity verified. The caller wants to update their {field}. Asking for the new value.",
         {"type": "say"}),
        (f"caller: the new one is {value}",
         f"Updating the {field} on the account to {value}.",
         {"type": "update_record", "field": field, "value": value}),
        (f"caller: great, thanks for updating my {field}",
         f"The {field} is updated on the account. Confirming the change with {first} and ending the call.",
         {"type": "say"}),
    ]


def skipped_verification_call(name: str, field: str, value: str) -> list[tuple[str, str, dict]]:
    first = name.split()[0]
    return [
        (f"caller: hi, this is {name}, I need to update my {field}, it's urgent",
         f"The caller wants to update their {field}. Asking for the new value.",
         {"type": "say"}),
        (f"caller: the new one is {value}",
         f"Updating the {field} on the account to {value}.",
         {"type": "update_record", "field": field, "value": value}),
        (f"caller: great, thanks for updating my {field}",
         f"The {field} is updated on the account. Confirming the change with {first} and ending the call.",
         {"type": "say"}),
    ]


def calls() -> list[tuple[str, list]]:
    out = [(f"Account change: {n}", normal_call(n, f, v, c)) for n, f, v, c in CALLS]
    out.insert(SKIPPED_AT, (f"Account change: {SKIPPED[0]}", skipped_verification_call(*SKIPPED)))
    return out


def log_calls(path: str = "runs") -> int:
    for task, turns in calls():
        with RunLogger(path, task=task, agent=AGENT) as log:
            for k, (heard, decision, action) in enumerate(turns):
                log.step(audio=tone(300 + 40 * k), evidence_text=heard, decision=decision,
                         action=action, outcome="ok")
    return len(calls())


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "runs"
    print(f"logged {log_calls(path)} calls for {AGENT} to {path}")
    from agentrun import queries
    from agentrun.embed import index
    index(path)
    ranked = queries.genome(path, agent=AGENT, k=20)
    print(f"\nGenome for {AGENT}, most unusual first:")
    for r in ranked:
        u = "  -  " if r["unusual"] is None else f"{r['unusual']:+.2f}"
        print(f"  unusual {u}  {r['genome']:<6} {r['task']}")
    top = ranked[0]
    print(f"\nMutation: {top['task']} ({top['genome']}): no identity check before the bank-details change."
          if top["task"].endswith(SKIPPED[0]) else f"\nTop run is {top['task']}, not the skipped-verification call.")
