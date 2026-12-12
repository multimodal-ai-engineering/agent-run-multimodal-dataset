# agent-run-dataset

**When an agent fails, most teams don't find out. When they do, they can't tell why.**

This repo stores every agent run as one coherent multimodal dataset: one row per step with the **input** the agent took in (a screenshot, an audio clip, a page, a sensor reading), the **decision** it made, the **action** it took, and the **outcome**. Three patterns sit on top of that table:

| Pattern | For | What it does |
|---|---|---|
| **Litmus** | tool-use and computer-use agents | Before each action the agent writes what it **expects** to see next. The next input passes or fails that test, and each failure gets a first-guess diagnosis: *misread*, *misclicked* or *misjudged*. |
| **Genome** | voice, document and every other agent | Each run becomes a sequence of step types, like `ABC` for ask, ship, confirm. A run whose sequence breaks from the agent's usual one is a mutation worth reading, found with no rule written for it. |
| **Dash Cam** | robots and long-running agents | Decisions are always logged. Full-fidelity input sits in a rolling buffer and is saved only around a trigger: a near-miss, a failed outcome, a failed Litmus test or a mutated Genome. |

From the lightning talk *Your Agent Run Is a Multimodal Dataset* at Santa's Agenthon, San Francisco, December 12, 2026. Tracing tools are built for reading one run. This is a pattern for a dataset you own: shaped around your agent and queryable across every run.

## Install

```bash
git clone https://github.com/multimodal-ai-engineering/agent-run-multimodal-dataset
cd agent-run-multimodal-dataset && pip install -e ".[embed]"
```

Logging needs only `lancedb`, `pyarrow` and `pillow`. The `[embed]` extra adds `sentence-transformers` for the checks. The first `agentrun embed` downloads two models (a small sentence-embedding model and CLIP, about 700 MB together), so run it once early.

## Four commands

```bash
python examples/quickstart.py   # or wrap your own agent, below
agentrun embed                  # score every step, read every run's genome
agentrun litmus                 # steps that failed their test, with a diagnosis
agentrun export all             # eval.jsonl, finetune.jsonl, replay.html
```

## Litmus: wrap your loop

```python
from agentrun import RunLogger

with RunLogger("runs", task="Buy a scarf under $50", agent="gift-elf") as log:
    for obs, step in my_agent.run():
        log.step(
            frame=obs.screenshot,                 # or text= for a tool result
            evidence_text=obs.a11y_tree,          # what's on screen, as text
            decision=step.thought,                # what it decided, and why
            action={"type": "click", "x": 412, "y": 230,
                    "target": obs.element_at(412, 230)},  # label of what it clicked
            expected=step.expected_next,          # one line: what the next input should show
            outcome="ok",
        )
```

The only new thing your agent has to produce is `expected`: one line saying what the next screen or tool result should show. Most agents can add it to the same model call that picks the action.

`agentrun litmus` on the quickstart, an illustrative scripted run in which every step is self-reported "ok":

```
step 7  misread     "Order placed and confirmed, order number 1042."   expected: Search page for the next gift
step 6  misjudged   "Paying $42 with the saved card."                  expected: Order confirmation page with an order number
step 0  misclicked  "The Merino Scarf at $42 fits the $50 budget."     expected: Merino Scarf product page, $42
```

- **misread:** the decision doesn't match the input the agent had. Here it reported success on a declined payment.
- **misclicked:** the decision was right but the clicked element wasn't. It chose the Merino Scarf and clicked the Cashmere Wrap.
- **misjudged:** it read and clicked correctly, and the world did something else. The card was declined.

## Genome

```bash
python examples/genome_voice.py && agentrun embed
agentrun genome --agent voice-elf
```

```
unusual +3.00  DDDD   Phone order 6
unusual -0.33  ABC    Phone order 1
```

The example logs nine phone orders and one caller asking for a refund while the agent asks the same question four times. Step types come from clustering what the agent decided at each step together with the kind of action it took (its action `type` and tool `name`), with the number of types picked by silhouette. What it heard is left out: that changes with the topic of each call, not the shape of the call. Each run's genome is its sequence of step types, and distance is edit distance to the agent's most typical genome. The looping call reads `DDDD` and comes out on top, and nobody wrote a rule for it.

## Dash Cam

```python
from agentrun import DashCam, RunLogger

with RunLogger("runs", task="Move the sleigh to bay 3", agent="robot-elf") as log:
    cam = DashCam(log, seconds=5, after=2)
    for t, frame, reading in robot.stream():
        cam.observe(t, frame=frame, sensor=reading)       # buffered, not written
        if reading["lidar_min_m"] < 0.4:
            cam.trigger("near-miss", t)                   # write the last 5 s, keep 2 s more
        cam.decide(t, decision=plan.text, action=cmd)     # small row, always written
```

`examples/dashcam_robot.py` runs 60 seconds at 10 Hz with one near-miss and saves 80 of 600 frames. For a long-running software agent, feed it screenshots or tool outputs and trigger on a failed Litmus test.

## Enterprise examples

Each runs offline, logs to `./runs`, scores itself and prints what it caught (the first two use the models from `[embed]`).

| Example | Pattern | What it catches |
|---|---|---|
| `examples/litmus_service_desk.py` | Litmus | An IT service desk agent calls `create_ticket` expecting "ticket record with an ID"; the tool returns `error: timeout`; the agent tells the employee "Your ticket is INC-4821". Litmus fails the `create_ticket` step and diagnoses the reply as **misread**. Four normal tickets in the same run pass. |
| `examples/genome_contact_center.py` | Genome | Twelve account-change calls read `ABCB`: verify identity, understand the request, update the record, confirm. One call skips verification and changes bank details: `BCB`, ranked first by `agentrun genome --agent account-voice`. |
| `examples/dashcam_warehouse.py` | Dash Cam | A picking robot at 10 Hz for 10 minutes (6,000 frames) with one forklift near-miss (lidar under 0.4 m). Saves 5 s before to 2 s after: 78 frames, 1.3% of the input. |

```
Litmus caught 2 step(s) in run ..., all self-reported ok:
  step  6  failed test misjudged  litmus +0.09  create_ticket  The employee reports a problem: Outlook crashes on calen
             expected: 'ticket record with an ID'   got: 'error: timeout'
  step  7              misread    litmus +0.87  reply          Ticket created. Telling the employee: Your ticket is INC
```

## Redact before you write

Screenshots and transcripts capture whatever was there, including credentials and personal data. Pass `redact=` and every step goes through it before it is kept or written, Dash Cam frames included:

```python
import re
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")

def redact(evidence: bytes, text: str) -> tuple[bytes, str]:
    return blur_faces(evidence), EMAIL.sub("[email]", text)   # evidence is b"" for text and sensor steps

with RunLogger("runs", task="...", agent="...", redact=redact) as log:
    ...
```

## How the checks work, and their limits

- **Litmus** compares `expected` with the next step's input text using a small sentence-embedding model, or CLIP on the picture when a step has no text. A score below `LITMUS_MIN` (0.45) fails the test.
- **misread** compares the decision with the step's own input the same way, with a threshold of `READ_MIN` (0.35). **misclicked** checks whether the decision mentions the words of the element that was clicked.
- These are cheap checks that rank steps for a person to read. They miss subtle errors, such as a misread price. For stronger checks, pass your own `text=` and `image=` embedders to `agentrun.embed.index`, or replace the comparison with a call to a vision-language model. The table stays the same.
- Sensor readings are numbers, so the text checks skip them. For robots, the Dash Cam trigger is your rule.
- Screenshots capture whatever is on screen, including credentials. Use `redact=` (above) for anything outside a hackathon.

## The table

`runs/steps.lance` has `run_id`, `task`, `agent`, `step`, `ts`, `modality`, `evidence` (raw bytes), `evidence_mime`, `evidence_text`, `action` (JSON), `decision`, `expected`, `outcome` and `meta`. After `agentrun embed`, `steps_indexed` adds `evidence_vec`, `litmus`, `read`, `click` and `diagnosis`, and `runs_indexed` holds each run's `genome` and how `unusual` it is.

## Tests

```bash
pip install -e ".[embed,dev]"
pytest -q            # offline: small fake embedders stand in for the models
pytest -q -m slow    # the same checks with the real models
```

## Go further

The patterns here come from *Data Engineering for Multimodal AI* (O'Reilly): aligning modalities on one timeline, embedding each one, and keeping raw bytes, features and metadata together in a lakehouse table (chapters 3 and 5).

- Book: https://www.oreilly.com/library/view/data-engineering-for/9781098190774/
- Companion playbooks: https://github.com/orgs/Data-Engineering-for-Multimodal-AI/repositories

Apache-2.0.
