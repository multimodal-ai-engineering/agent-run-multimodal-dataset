# agent-run-multimodal-dataset

**When an agent fails, most teams don't find out. When they do, they can't tell why.**

This repo logs every step of an agent run as one row in a [Lance](https://lancedb.github.io/lancedb/) table: the **input** the agent took in (a screenshot, an audio clip, a tool result, a sensor reading) as raw bytes plus text, the **decision** it made, the **action** it took, what it **expected** to see next, and the **outcome**. Rows are keyed by `run_id` and `step`. Three patterns sit on top of that table:

| Pattern | For | What it does |
|---|---|---|
| **Litmus** | tool-use and computer-use agents | Before each action the agent writes what it expects to see next. The next input is checked against it. Each failure gets a first-guess diagnosis: *misread*, *misclicked* or *misjudged*. |
| **Genome** | voice, document and other agents | Each run becomes a sequence of step types. Runs far from the agent's typical sequence are mutations worth reading. |
| **Dash Cam** | long-running agents and robots | Decisions are always logged. Full-fidelity input sits in a rolling buffer and is saved only around a trigger. |

From the lightning talk *Your Agent Run Is a Multimodal Dataset* at Santa's Agenthon, San Francisco, December 12, 2026.

## Install

```bash
git clone https://github.com/multimodal-ai-engineering/agent-run-multimodal-dataset
cd agent-run-multimodal-dataset
pip install -e ".[embed]"
```

Logging needs only `lancedb`, `pyarrow`, `pillow` and `numpy`. The `[embed]` extra adds `sentence-transformers` for the checks. The first `agentrun embed` downloads two models (about 700 MB together), so run it once before you need it.

## Four commands

```bash
python examples/quickstart.py   # a computer-use run on a gift shop; or wrap your own agent, below
agentrun embed                  # score every step, read every run's genome
agentrun litmus                 # steps that failed their test, with a diagnosis
agentrun export all             # export/eval.jsonl, export/finetune.jsonl, export/replay.html
```

`agentrun ls` lists runs, `agentrun genome --agent <name>` ranks runs by how unusual they are, `agentrun search "<what was on screen>"` finds steps by their screenshots.

## Litmus: an IT service desk agent

```bash
python examples/litmus_service_desk.py
```

A tool-use agent files tickets for employees. Each step's input is text: what the employee said, or what a tool returned. Four tickets go through normally. On another, the agent calls `create_ticket` with `expected="ticket record with an ID"`, the tool returns `error: timeout`, and on the next step the agent tells the employee "Your ticket is INC-4821". Every step is self-reported `ok`.

```
Litmus caught 2 step(s) in run 20261211-200832-0d1938, all self-reported ok:
  step  6  failed test misjudged  litmus +0.09  create_ticket  The employee reports a problem: Outlook crashes on calen
             expected: 'ticket record with an ID'   got: 'error: timeout'
  step  7              misread    litmus +0.87  reply          Ticket created. Telling the employee: Your ticket is INC
```

The `create_ticket` step failed its test: it expected a ticket record and got an error. The reply after it is a **misread**: the decision says a ticket exists, the input in front of the agent says the call timed out.

The three diagnoses:

- **misread:** the decision doesn't match the input the agent had.
- **misclicked:** the decision was right, but the element it clicked wasn't the one it named (needs `action["target"]`).
- **misjudged:** it read the input and acted as intended, and the world did something else. Here, the tool timed out.

To add Litmus to your own agent, log each step and have the agent write one line of `expected`. Most agents can produce it in the same model call that picks the action.

```python
from agentrun import RunLogger

with RunLogger("runs", task="Buy a scarf under $50", agent="gift-elf") as log:
    for obs, step in my_agent.run():
        log.step(
            frame=obs.screenshot,                 # or text= for a tool result, audio=, page=, sensor=
            evidence_text=obs.a11y_tree,          # what's on screen, as text
            decision=step.thought,                # what it decided, and why
            action={"type": "click", "x": 412, "y": 230,
                    "target": obs.element_at(412, 230)},  # label of what it clicked
            expected=step.expected_next,          # one line: what the next input should show
            outcome="ok",
        )
```

`examples/quickstart.py` is the same idea on screenshots. `agentrun litmus` on it finds a misclick (chose the Merino Scarf, clicked the Cashmere Wrap), a misjudgment (the card was declined) and a misread (reported an order number on the declined screen):

```
20261211-200830-d4b634  step   7  frame  litmus +0.19  read +0.23  misread     Order placed and confirmed, order number 1042. Moving on to the next g
                                  expected: Search page for the next gift
20261211-200830-d4b634  step   6  frame  litmus +0.29  read +0.54  misjudged   Paying $42 with the saved card.
                                  expected: Order confirmation page with an order number
20261211-200830-d4b634  step   0  frame  litmus +0.39  read +0.65  misclicked  The Merino Scarf at $42 fits the $50 budget. Opening it.
                                  expected: Merino Scarf product page, $42
```

## Genome: a contact center voice agent

```bash
python examples/genome_contact_center.py
agentrun genome --agent account-voice
```

A voice agent handles account changes. Twelve calls follow verify identity, understand the request, update the record, confirm. One call skips verification and changes the caller's bank details. Nobody wrote a rule saying "always verify first".

```
Genome for account-voice, most unusual first:
  unusual +3.46  BCB    Account change: Alex Moore
  unusual -0.29  ABCB   Account change: Kenji Sato
  unusual -0.29  ABCB   Account change: Daniel Rossi
  unusual -0.29  ABCB   Account change: Aisha Khan
  ...
Mutation: Account change: Alex Moore (BCB): no identity check before the bank-details change.
```

Each step gets a type by clustering what the agent decided together with the kind of action it took (its action `type` and tool `name`); the number of types is picked by silhouette score. What the caller said is left out, because that varies with the topic of the call, not its shape. Each run's genome is its sequence of step types, with letters in order of first appearance, so the usual run reads `ABCB`. `unusual` is a z-score of each run's edit distance to the agent's most typical genome.

`examples/genome_voice.py` is a smaller version: nine phone orders read `ABC`, and one call where the agent asks the same question four times reads `DDDD`.

## Dash Cam: a warehouse robot

```bash
python examples/dashcam_warehouse.py
```

A picking robot runs at 10 Hz for 10 simulated minutes: 6,000 camera frames and lidar readings. A forklift cuts across the aisle once and lidar drops under 0.4 m. The Dash Cam keeps 5 seconds of input in memory, writes it when the near-miss triggers, and keeps writing until 2 seconds after the last low reading.

```
picker-bot: 10 min at 10 Hz
  near-miss: lidar under 0.4 m from t=372.4s to t=373.1s
  frames observed: 6000
  frames saved:    78  (5s before to 2s after the near-miss, 1.3% of the input)
  decisions logged: 600 (one a second, always)
```

```python
from agentrun import DashCam, RunLogger

with RunLogger("runs", task="Pick orders in aisles 4 to 9", agent="picker-bot") as log:
    cam = DashCam(log, seconds=5, after=2)
    for t, frame, reading in robot.stream():
        cam.observe(t, frame=frame, sensor=reading)        # buffered, not written
        if reading["lidar_min_m"] < 0.4:
            cam.trigger("near-miss", t)                    # write the last 5 s, keep 2 s more
        cam.decide(t, decision=plan.text, action=cmd)      # small row, always written
```

For a long-running software agent, feed it screenshots or tool outputs and trigger on a failed outcome or a failed Litmus test. `examples/dashcam_robot.py` is a 60-second version.

## Redaction

Pass `redact=` to `RunLogger` and every step goes through it before it is kept or written, Dash Cam frames included. It gets the step's input bytes and `evidence_text` and returns redacted versions of both. A simple built-in is included:

```python
from agentrun import RunLogger
from agentrun.redact import redactor

log = RunLogger("runs", task="...", agent="...", redact=redactor())                  # mask text
log = RunLogger("runs", task="...", agent="...", redact=redactor(image=blur_pii))    # plus your image redaction
```

`redactor()` masks text that looks like API keys and tokens, `password: ...` style values and long digit runs (card, account, phone numbers). `image=` is where you plug in image redaction: a function from input bytes (PNG or JPEG for screenshots) to redacted bytes. See `agentrun/redact.py`.

## How the checks work, and their limits

These are cheap triage checks. They rank steps and runs for a person to read first. They are not verdicts.

- **Litmus** compares `expected` with the next step's input text using a small sentence-embedding model (all-MiniLM-L6-v2), or CLIP on the picture when a step has no text. A score below `LITMUS_MIN` (0.45) fails the test.
- **misread** compares the decision with the step's own input the same way, with a threshold of `READ_MIN` (0.35). **misclicked** checks whether the decision mentions the words of the element that was clicked.
- They miss subtle errors, such as a misread price or a wrong digit in an ID. Embedding similarity measures topic, not truth. For stronger checks, pass your own `text=` and `image=` embedders to `agentrun.embed.index`, or replace the comparison with a call to a vision-language model. The table stays the same.
- **Genome** needs enough runs of the same agent to have a typical sequence (a dozen is a reasonable start). A run that's unusual is not necessarily wrong; one that looks normal can still be wrong.
- Sensor readings are numbers, so the text checks skip them. For robots, the Dash Cam trigger is your rule.
- The example runs are scripted to show each failure type. Tune the thresholds on your own agent.
- **Redaction:** screenshots and transcripts capture whatever was there, including credentials and personal data. The built-in `redactor()` is pattern-based: it catches key-like strings, password values and long digit runs in text, and nothing else. It does not find names or addresses and does nothing to pixels unless you pass `image=`. Review what you log before sharing it.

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

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

A personal project by Vasundra Srinivasan. Not affiliated with or endorsed by any employer.
