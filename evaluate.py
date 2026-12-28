"""Check the word accuracy: 4 agents in one batch, 40 sentences each, first takes only.

    python evaluate.py plain indian arabic spanish

A sentence passes with at most 1 wrong word, heard by whisper-base.en. Writes out/words.json.
The published run is results/words.json.
"""
import argparse
import json
import re
from pathlib import Path

import librosa
import torch
from transformers import pipeline

from speak import HERE, MODEL, Desk, load_model


def words(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("-", " ")).split()


def wrong(a, b):
    """word edit distance"""
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            q, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, q + (x != y))
    return d[-1]


if __name__ == "__main__":
    assert wrong("a b c".split(), "a x c d".split()) == 2
    a = argparse.ArgumentParser(description="Word accuracy of the voices.")
    a.add_argument("voices", nargs="+")
    a.add_argument("--limit", type=int, default=40)
    a.add_argument("--model", default=MODEL)
    a.add_argument("--ear", default="openai/whisper-base.en")
    a.add_argument("--out", type=Path, default=Path("out/words.json"))
    args = a.parse_args()
    lines = (HERE / "results" / "sentences.txt").read_text(encoding="utf-8").splitlines()
    desk, clips, n = Desk(load_model(args.model)), [], len(args.voices)
    for i in range(args.limit):  # every agent says a different sentence at the same moment
        jobs = [(v, lines[(i + 10 * k) % len(lines)]) for k, v in enumerate(args.voices)]
        wavs, sr = desk.say(jobs, seed=7002 + i, max_new_tokens=110)
        clips += [(v, l, librosa.resample(x, orig_sr=sr, target_sr=16000)) for (v, l), x in zip(jobs, wavs)]
    del desk
    torch.cuda.empty_cache()
    ear = pipeline("automatic-speech-recognition", args.ear, device=0, dtype=torch.float16)
    out = [{"voice": v, "line": l, "heard": (h := ear(x)["text"].strip()), "wrong": wrong(words(l), words(h))} for v, l, x in clips]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for v in dict.fromkeys(args.voices):
        c = [r["wrong"] <= 1 for r in out if r["voice"] == v]
        print(f"{v:10} {sum(c)} of {len(c)} sentences with at most 1 wrong word")
