"""Original transcript rendering, speaker handling, and verifier model loader."""
import json, re, os
from s2.paths import SUBTITLES, VIDEO2DUR
_LLM = {}
SPK_RE = re.compile(r"^\s*([A-Z][\w\.\'\- ]{0,30}?)\s*:\s+(.*)$")
NOT_NAMES = {"Man", "Woman", "Girl", "Boy", "Guy", "Doctor", "Nurse", "Voice", "All", "Both", "Everyone",
             "Officer", "Waiter", "Waitress", "Lady", "Kid", "Patient", "Reporter", "Announcer", "Narrator",
             "Operator", "Receptionist", "Mom", "Dad", "Mother", "Father", "Detective", "Agent", "Captain",
             "Lieutenant", "Doctors", "Mr", "Mrs", "Ms", "Dr", "The", "Old", "Young", "Female", "Male"}

def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def canon_name(raw):
    """'Greg House' -> 'House'? Keep last token for 'Greg House', first token otherwise; normalise case."""
    raw = raw.strip().replace("Mrs ", "Mrs. ").replace("Mr ", "Mr. ")
    toks = raw.split()
    if not toks:
        return None
    if toks[0] in ("Mr.", "Mrs.", "Dr.", "Ms."):
        return " ".join(t.capitalize() if t.isupper() else t for t in toks[:2])
    t = toks[0]
    return t.capitalize() if t.isupper() else t


def load_subtitles():
    """vid -> list of dict(start,end,text,speaker or None,line)."""
    out = {}
    for x in load_jsonl(SUBTITLES):
        utts = []
        for u in x["sub"]:
            m = SPK_RE.match(u["text"])
            spk, line = (canon_name(m.group(1)), m.group(2).strip()) if m else (None, u["text"].strip())
            if spk in NOT_NAMES:
                spk = None
            utts.append(dict(start=float(u["start"]), end=float(u["end"]), text=u["text"].strip(), speaker=spk, line=line))
        out[x["vid_name"]] = utts
    return out


def load_durations():
    j = json.load(open(VIDEO2DUR))
    d = {}
    for split, m in j.items():
        for vid, (dur, idx) in m.items():
            d[vid] = float(dur)
    return d


def render_script(U, dur, min_gap=2.0):
    lines = []
    t = 0.0
    for u in U:
        if u["start"] - t >= min_gap:
            lines.append(f"[{t:.1f}-{u['start']:.1f}] (no dialogue)")
        spk = u["speaker"] or "?"
        lines.append(f"[{u['start']:.1f}-{u['end']:.1f}] {spk}: {u['line']}")
        t = max(t, u["end"])
    if dur - t >= min_gap:
        lines.append(f"[{t:.1f}-{dur:.1f}] (no dialogue)")
    return "\n".join(lines)


def get_llm(model, mem=0.80):
    if model not in _LLM:
        from vllm import LLM
        kw = dict(limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=128) if "3.5" in model else dict(max_num_seqs=256)
        _LLM[model] = LLM(model=model, revision='fc05daec18b0a78c049392ed2e771dde82bdf654', max_model_len=4096, gpu_memory_utilization=mem, enable_prefix_caching=True, **kw)
    return _LLM[model]
