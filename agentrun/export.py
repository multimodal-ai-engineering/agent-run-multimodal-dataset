# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Vasundra Srinivasan
"""Turn logged runs into the three things you need on demo day."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import lancedb
from PIL import Image

from .embed import INDEXED
from .logger import TABLE, has_table

EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
       "audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/flac": ".flac"}


def _rows(path: str, run_id: str | None = None) -> list[dict]:
    db = lancedb.connect(path)
    name = INDEXED if has_table(db, INDEXED) else TABLE
    cols = [c for c in db.open_table(name).schema.names if not c.endswith("_vec")]
    rows = db.open_table(name).to_arrow().select(cols).to_pylist()
    if run_id:
        rows = [r for r in rows if r["run_id"] == run_id]
    return sorted(rows, key=lambda r: (r["run_id"], r["step"]))


def _save_evidence(r: dict, media: Path) -> str:
    if not r["evidence"]:
        return ""
    media.mkdir(parents=True, exist_ok=True)
    f = media / f"{r['run_id']}_{r['step']:04d}{EXT.get(r['evidence_mime'], '.bin')}"
    f.write_bytes(r["evidence"])
    return str(f)


def eval_set(out: str = "export/eval.jsonl", path: str = "runs") -> int:
    """Every step marked failed or diagnosed by Litmus, ready to label and re-run."""
    rows = _rows(path)
    flagged = {(r["run_id"], r["step"]) for r in rows if r["outcome"] != "ok" or r.get("diagnosis")}
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_p.open("w") as fh:
        for r in rows:
            if (r["run_id"], r["step"]) not in flagged:
                continue
            fh.write(json.dumps({
                "run_id": r["run_id"], "step": r["step"], "task": r["task"],
                "modality": r["modality"], "input": _save_evidence(r, out_p.parent / "media"),
                "input_text": r["evidence_text"], "agent_action": json.loads(r["action"] or "{}"),
                "agent_decision": r["decision"], "agent_expected": r["expected"], "outcome": r["outcome"],
                "litmus": r.get("litmus"), "diagnosis": r.get("diagnosis"),
                "expected_action": None,  # fill in when you label
            }) + "\n")
            n += 1
    return n


def finetune(out: str = "export/finetune.jsonl", path: str = "runs") -> int:
    """(input, action) pairs from steps that worked, in chat format."""
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_p.open("w") as fh:
        for r in _rows(path):
            if r["outcome"] != "ok" or r.get("diagnosis"):
                continue
            user = [{"type": "text", "text": f"Task: {r['task']}"}]
            if r["modality"] in ("frame", "page") and r["evidence"]:
                user.insert(0, {"type": "image", "path": _save_evidence(r, out_p.parent / "media")})
            elif r["modality"] == "audio" and r["evidence"]:
                user.insert(0, {"type": "audio", "path": _save_evidence(r, out_p.parent / "media")})
            if r["evidence_text"]:
                user.append({"type": "text", "text": r["evidence_text"]})
            fh.write(json.dumps({"messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": r["action"]},
            ]}) + "\n")
            n += 1
    return n


def _thumb(blob: bytes, width: int = 1100) -> str:
    im = Image.open(io.BytesIO(blob)).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def replay(out: str = "export/replay.html", path: str = "runs", run_id: str | None = None) -> str:
    """One self-contained HTML file you can scrub through on stage."""
    rows = _rows(path, run_id)
    if not rows:
        raise SystemExit("No steps found.")
    run_id = run_id or rows[-1]["run_id"]
    rows = [r for r in rows if r["run_id"] == run_id]
    steps = []
    for r in rows:
        a = json.loads(r["action"] or "{}")
        img = _thumb(r["evidence"]) if r["modality"] in ("frame", "page") and r["evidence"] else ""
        w = h = None
        if img:
            w, h = Image.open(io.BytesIO(r["evidence"])).size
        steps.append(dict(step=r["step"], modality=r["modality"], img=img, w=w, h=h,
                          x=a.get("x"), y=a.get("y"), action=html.escape(json.dumps(a)),
                          decision=html.escape(r["decision"]), expected=html.escape(r["expected"]),
                          text=html.escape(r["evidence_text"][:600]), outcome=html.escape(r["outcome"]),
                          flag=html.escape(r.get("diagnosis") or ""),
                          litmus=None if r.get("litmus") is None else round(r["litmus"], 2)))
    page = _REPLAY.replace("__TITLE__", html.escape(rows[0]["task"] or run_id)) \
                  .replace("__DATA__", json.dumps(steps))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(page)
    return out


_REPLAY = """<!doctype html><html><head><meta charset="utf-8"><title>Replay: __TITLE__</title>
<style>
body{margin:0;background:#0f1115;color:#e8e8e8;font:15px/1.45 system-ui,sans-serif}
header{padding:14px 22px;display:flex;gap:16px;align-items:center;border-bottom:1px solid #262a33}
header h1{font-size:16px;margin:0;font-weight:600;flex:1}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:20px;padding:20px 22px}
.stage{position:relative;background:#000;border-radius:8px;overflow:hidden;align-self:start}
.stage img{display:block;width:100%}
.dot{position:absolute;width:26px;height:26px;margin:-13px 0 0 -13px;border-radius:50%;
 border:3px solid #ffcf3f;box-shadow:0 0 0 4px rgba(255,207,63,.25)}
.notext{padding:40px;color:#9aa;white-space:pre-wrap;font-family:ui-monospace,monospace}
aside div{margin-bottom:14px}aside b{display:block;color:#8b93a1;font-size:12px;letter-spacing:.06em;text-transform:uppercase}
.flag{color:#ff6b6b}.ok{color:#5ad18a}.fail{color:#ff6b6b}
input[type=range]{width:100%}footer{padding:0 22px 22px}
.ticks{display:flex;gap:3px;margin-top:6px}.ticks span{flex:1;height:6px;border-radius:3px;background:#2c313b;cursor:pointer}
.ticks span.f{background:#ff6b6b}.ticks span.x{background:#9b6bff}.ticks span.on{outline:2px solid #fff}
</style></head><body>
<header><h1>__TITLE__</h1><span id="pos"></span></header>
<main><div class="stage" id="stage"></div><aside id="side"></aside></main>
<footer><input type="range" id="r" min="0" value="0"><div class="ticks" id="ticks"></div>
<p style="color:#8b93a1;font-size:13px">&larr; &rarr; to step &middot; red = marked failed &middot; purple = failed its Litmus test</p></footer>
<script>
const S=__DATA__, r=document.getElementById('r'); r.max=S.length-1;
const ticks=document.getElementById('ticks');
S.forEach((s,i)=>{const t=document.createElement('span');
 if(s.outcome!=='ok')t.className='f';else if(s.flag)t.className='x';
 t.onclick=()=>show(i);ticks.appendChild(t)});
function show(i){i=Math.max(0,Math.min(S.length-1,i));r.value=i;const s=S[i];
 const st=document.getElementById('stage');
 st.innerHTML=s.img?`<img src="${s.img}">`+(s.x!=null?`<div class="dot" style="left:${100*s.x/s.w}%;top:${100*s.y/s.h}%"></div>`:''):`<div class="notext">[${s.modality}]\\n${s.text}</div>`;
 document.getElementById('side').innerHTML=
  `<div><b>Step</b>${s.step} &middot; ${s.modality}</div>`+
  `<div><b>Decision</b>${s.decision||'&mdash;'}</div>`+
  (s.expected?`<div><b>Expected next</b>${s.expected}</div>`:'')+
  `<div><b>Action</b><code>${s.action}</code></div>`+
  `<div><b>Outcome</b><span class="${s.outcome==='ok'?'ok':'fail'}">${s.outcome}</span></div>`+
  (s.litmus!=null?`<div><b>Litmus</b><span class="${s.flag?'flag':''}">${s.litmus}${s.flag?' &middot; '+s.flag:' &middot; passed'}</span></div>`:'')+
  (s.text&&s.img?`<div><b>Input text</b><span style="color:#aab">${s.text}</span></div>`:'');
 document.getElementById('pos').textContent=`${i+1} / ${S.length}`;
 [...ticks.children].forEach((t,j)=>t.classList.toggle('on',j===i));}
r.oninput=()=>show(+r.value);
addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(+r.value+1);if(e.key==='ArrowLeft')show(+r.value-1)});
show(0);
</script></body></html>"""
