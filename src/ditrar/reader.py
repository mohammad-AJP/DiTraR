"""Grouped frozen-LLM clip reader: one transcript, several query descriptions per prompt (G per group).

Same judgement as llm_reader (yes/no + best-matching span) but the clip transcript is read once per
group, which cuts prefill cost ~G-fold. Each answer line is regex-constrained: "<i>: yes|no <start> <end>".
"""
import re, math, json, os, hashlib, collections
from s2.paths import CACHE
from .transcript import get_llm

OUT = str(CACHE / "llm_reader")
os.makedirs(OUT, exist_ok=True)
HEAD = ("You are given the timed transcript of a short TV-show clip ({dur:.1f} seconds long). Each line is "
        "[start-end seconds] Speaker: words. '?' means the speaker is unknown.\n\n{script}\n")
TAIL = ("\nBelow are {n} independent descriptions of moments, each from some TV show. For EACH description, "
        "decide whether the described moment happens in this clip (characters can be on screen without "
        "speaking; a moment may be purely visual). Answer one line per description: \"<number>: yes\" or "
        "\"<number>: no\", followed by the start and end (in seconds) of the part of the clip that best matches "
        "it (give your best guess even when you answer no).\n\n{items}")
NUM = r"[0-9]{1,3}(\.[0-9]{1,2})?"


def read_grouped(pairs, scripts, durs, queries, model="Qwen/Qwen3.5-27B", tag="x", G=8, extra=None):
    key = hashlib.md5((json.dumps(pairs) + model + tag + HEAD + TAIL + str(G)).encode()).hexdigest()[:12]
    p = f"{OUT}/{tag}_G{G}_{key}.json"
    if os.path.exists(p):
        return json.load(open(p))
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    llm = get_llm(model)
    by_v = collections.defaultdict(list)
    for k, (qi, vi) in enumerate(pairs):
        by_v[vi].append(k)
    groups = []
    for vi in sorted(by_v):
        ks = by_v[vi]
        for b in range(0, len(ks), G):
            groups.append((vi, ks[b:b + G]))
    res = [None] * len(pairs)
    part = p + ".partial.jsonl"; done_g = 0
    if os.path.exists(part):
        for l in open(part):
            g, rs = json.loads(l)
            for k, r in zip(groups[g][1], rs):
                res[k] = r
            done_g = g + 1
    CH = 3000
    for b in range(done_g, len(groups), CH):
        batch = groups[b:b + CH]
        msgs, sps = [], []
        for vi, ks in batch:
            items = "\n".join(f"{i + 1}. \"{queries[pairs[k][0]]}\"" for i, k in enumerate(ks))
            body = HEAD.format(dur=durs[vi], script=scripts[vi])
            if extra is not None:
                body += extra(vi, [pairs[k][0] for k in ks])
            msgs.append([{"role": "user", "content": body + TAIL.format(n=len(ks), items=items)}])
            rx = "\n".join(f"{i + 1}: (yes|no) {NUM} {NUM}" for i in range(len(ks)))
            sps.append(SamplingParams(temperature=0.0, max_tokens=16 * len(ks) + 8, logprobs=20,
                                      structured_outputs=StructuredOutputsParams(regex=rx)))
        outs = llm.chat(msgs, sps, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        with open(part, "a") as f:
            for gi, ((vi, ks), o) in enumerate(zip(batch, outs)):
                out = o.outputs[0]
                lines = out.text.strip().split("\n")
                # locate yes/no decision tokens in order
                dec = []
                for tid, lp in zip(out.token_ids, out.logprobs or []):
                    chosen = lp.get(tid)
                    s_ = (chosen.decoded_token if chosen else "").strip().lower()
                    if s_ in ("yes", "no"):
                        py = pn = -1e9
                        for t2, l2 in lp.items():
                            d = (l2.decoded_token or "").strip().lower()
                            if d == "yes":
                                py = max(py, l2.logprob)
                            elif d == "no":
                                pn = max(pn, l2.logprob)
                        dec.append(1 / (1 + math.exp(min(50, max(-50, pn - py)))))
                rs = []
                for i, k in enumerate(ks):
                    m = re.match(r"\s*\d+: (?:yes|no) ([0-9.]+) ([0-9.]+)", lines[i]) if i < len(lines) else None
                    st, ed = (float(m.group(1)), float(m.group(2))) if m else (-1.0, -1.0)
                    pyes = dec[i] if i < len(dec) else 0.5
                    rs.append((pyes, st, ed)); res[k] = rs[-1]
                f.write(json.dumps([b + gi, rs]) + "\n")
        print(f"[greader] {tag}: groups {min(b + CH, len(groups))}/{len(groups)}", flush=True)
    json.dump(res, open(p, "w"))
    if os.path.exists(part):
        os.remove(part)
    return res
