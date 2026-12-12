# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Genome on a voice agent: nine phone orders, one call that isn't like the others.

    python examples/genome_voice.py
    agentrun embed
    agentrun genome --agent voice-elf

Each call is logged turn by turn (audio plus transcript, and the agent's decision).
`embed` turns each call into a sequence of step types (ask, ship, confirm). The call
that loops on one question is a mutation, found without
anyone writing a rule for it. Audio here is a placeholder tone so it runs offline.
"""

import io
import math
import struct
import wave

from agentrun import RunLogger


def tone(hz=440, seconds=0.5, rate=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * hz * i / rate)))
                               for i in range(int(rate * seconds))))
    return buf.getvalue()


ORDERS = [
    ("two wool scarves", "Toronto"), ("a coffee grinder", "Seattle"), ("three candles", "Austin"),
    ("a puzzle for my niece", "Denver"), ("a cookbook", "Boston"), ("a scarf and gloves", "Chicago"),
    ("a board game", "Portland"), ("a tea sampler", "Miami"), ("a cashmere wrap", "Atlanta"),
]


def order_call(item, city):
    return [
        (f"caller: hi, I'd like to order {item} as a gift", "Caller wants to order a gift. Asking where to ship it."),
        (f"caller: please ship it to {city} by Friday", f"Shipping to {city} by Friday. Creating the order."),
        ("caller: yes, that's right, thank you", "Caller confirmed. Reading back the order number."),
    ]


ODD_CALL = [  # a different kind of call: the agent is out of its depth and loops
    ("caller: my last package arrived crushed and I want a refund", "Caller wants to order a gift. Asking what to order."),
    ("caller: no, I want my money back for the broken one", "Asking what gift the caller would like."),
    ("caller: can I speak to a person please", "Asking what gift the caller would like."),
    ("caller: this is useless", "Asking what gift the caller would like."),
]


if __name__ == "__main__":
    calls = [order_call(i, c) for i, c in ORDERS[:5]] + [ODD_CALL] + [order_call(i, c) for i, c in ORDERS[5:]]
    for n, turns in enumerate(calls):
        with RunLogger("runs", task=f"Phone order {n + 1}", agent="voice-elf") as log:
            for k, (heard, decision) in enumerate(turns):
                log.step(audio=tone(300 + 40 * k), evidence_text=heard, decision=decision,
                         action={"type": "say"}, outcome="ok")
    print(f"logged {len(calls)} calls for voice-elf to ./runs")
