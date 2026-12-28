"""Speed: the original Qwen library against this repo, each with 1 and with 4 callers in a batch.

    python benchmark.py
"""
import argparse
import statistics
import time

import torch

from fast import speed_up
from speak import HERE, MODEL, Desk, load_model

VOICES = ["plain", "indian", "arabic", "spanish"]

if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Speed of the voices.")
    a.add_argument("--callers", type=int, nargs="+", default=[1, 4])
    a.add_argument("--model", default=MODEL)
    args = a.parse_args()
    lines = (HERE / "results" / "sentences.txt").read_text(encoding="utf-8").splitlines()
    desk = Desk(load_model(args.model, fast=False))

    def timed(f):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = f()
        torch.cuda.synchronize()
        return time.perf_counter() - t, out

    def speed(callers, sentences):
        desk.say([(VOICES[i % 4], lines[i]) for i in range(callers)], max_new_tokens=110)  # warm-up
        work = speech = longest = 0
        for i in range(0, sentences, callers):
            jobs = [(VOICES[j % 4], lines[j]) for j in range(i, i + callers)]
            s, (wavs, sr) = timed(lambda: desk.say(jobs, seed=i, max_new_tokens=110))
            work, speech = work + s, speech + sum(len(x) for x in wavs) / sr
            longest += max(len(x) for x in wavs) / sr
        return work / speech, longest / work

    change = [timed(lambda: desk.seat(1, VOICES[1 + i % 3]))[0] * 1000 for i in range(60)]
    print(f"change one voice, file to GPU: {statistics.median(change):.2f} ms", flush=True)
    base = {}
    for n in args.callers:
        base[n], live = speed(n, max(4, 2 * n))
        print(f"original library, {n} callers: {base[n]:.2f} s of work for 1 s of speech, each caller at {live:.1f} x live speed",
              flush=True)
    speed_up(desk.model)
    for n in args.callers:
        c, live = speed(n, max(16, 2 * n))
        print(f"this repo, {n} callers: {c:.2f} s of work for 1 s of speech, {base[n] / c:.1f} times faster "
              f"than the original with {n}, each caller at {live:.1f} x live speed", flush=True)
    print(f"GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
