"""Train a new voice patch (4 KB) from recordings. The model stays frozen; only 2,048 numbers change.

    python train.py my_voice recordings/

recordings/metadata.csv has one line for each clip:  file.wav|The exact words that are spoken.
Use only recordings that you have permission for.
"""
import argparse
import random
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from speak import BASE, HERE, MODEL, load_model

RATE = 24000


class Captured(Exception):
    pass


class Trainer:
    def __init__(self, model):
        self.model = model
        model.model.requires_grad_(False)
        self.talker = model.model.talker
        self.first = self.talker.get_input_embeddings()               # table of sound code 0, text and speakers
        self.rest = self.talker.code_predictor.get_input_embeddings()  # tables of sound codes 1-15
        self.eos = model.model.config.talker_config.codec_eos_token_id
        a, b = self.prefix("Hello.", BASE)[0][0], self.prefix("Hello.", "aiden")[0][0]
        where = (a != b).any(-1).nonzero().flatten().tolist()
        assert len(where) == 1, f"expected one speaker position in the prompt, found {where}"
        self.row_at = torch.tensor(where, device=a.device)

    def prefix(self, text, speaker=BASE):
        """The prompt that the model builds for a text. Stops before any audio is made."""
        seen = {}

        def grab(_, args, kwargs):
            seen.update(kwargs)
            raise Captured

        hook = self.talker.register_forward_pre_hook(grab, with_kwargs=True)
        try:
            self.model.generate_custom_voice(text=text, language="English", speaker=speaker, max_new_tokens=2)
        except Captured:
            pass
        finally:
            hook.remove()
        return seen["inputs_embeds"].detach().clone(), seen["tts_pad_embed"].detach().clone()

    @torch.no_grad()
    def clip(self, path, text):
        x, _ = librosa.load(path, sr=RATE)
        x, _ = librosa.effects.trim(x, top_db=35)
        x = x * 0.06 / max(np.sqrt((x ** 2).mean()), 1e-4)  # same loudness for every clip
        codes = self.model.model.speech_tokenizer.encode(x.astype(np.float32), sr=RATE).audio_codes[0]
        codes = codes.to(self.talker.device).long().clone()
        start, pad = self.prefix(text)
        sound = self.first(codes[:, 0]) + sum(self.rest[j](codes[:, j + 1]) for j in range(codes.shape[1] - 1))
        return torch.cat([start, sound[None] + pad], 1).to(start.dtype), codes

    def loss(self, clip, shift):
        """How badly the model predicts the real recording, given the right text."""
        x, codes = clip
        x = x + torch.zeros_like(x).index_add(1, self.row_at, shift.to(x.dtype)[None, None])
        h = self.talker.model(inputs_embeds=x, use_cache=False).last_hidden_state[0, -len(codes) - 1:]
        target = torch.cat([codes[:, 0], codes.new_tensor([self.eos])])
        content = F.cross_entropy(self.talker.codec_head(h).float(), target)
        detail = self.talker.forward_sub_talker_finetune(codes, h[:-1])[0].float()
        return content + F.cross_entropy(detail.flatten(0, 1), codes[:, 1:].flatten())


def read(folder):
    lines = (folder / "metadata.csv").read_text(encoding="utf-8").splitlines()
    clips = [tuple(p.strip() for p in l.split("|", 1)) for l in lines if "|" in l]
    missing = [f for f, _ in clips if not (folder / f).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} files are missing, for example {missing[0]}")
    if len(clips) < 20:
        raise SystemExit("at least 20 clips are needed; the included voices used 320")
    return clips


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Train a new voice patch (4 KB) from recordings.")
    a.add_argument("name")
    a.add_argument("recordings", type=Path)
    a.add_argument("--steps", type=int, default=156)
    a.add_argument("--batch", type=int, default=4)
    a.add_argument("--lr", type=float, default=0.005)
    a.add_argument("--model", default=MODEL)
    a.add_argument("--overwrite", action="store_true", help="replace a patch that has the same name")
    args = a.parse_args()
    path = HERE / "patches" / f"{args.name}.safetensors"
    if path.exists() and not args.overwrite:
        a.error(f"{path} exists. Use another name, or --overwrite")
    rows = read(args.recordings)
    random.Random(1).shuffle(rows)
    t = Trainer(load_model(args.model, fast=False))
    clips = [t.clip(args.recordings / f, text) for f, text in rows]
    held = max(4, len(clips) // 16)  # never trained on
    test, train = clips[:held], clips[held:]

    def check(shift):
        with torch.no_grad():
            return sum(float(t.loss(c, shift)) for c in test) / len(test)

    shift = torch.zeros(2048, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([shift], lr=args.lr)
    print(f"{len(train)} clips to train, {len(test)} held out. Held-out error before: {check(shift):.3f}", flush=True)
    start, order = time.time(), []
    for step in range(1, args.steps + 1):
        opt.param_groups[0]["lr"] = args.lr * min(1, step / 10) * (1 - 0.9 * step / args.steps)
        for _ in range(args.batch):
            if not order:
                order = random.Random(step).sample(range(len(train)), len(train))
            (t.loss(train[order.pop()], shift) / args.batch).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 39 == 0 or step == args.steps:
            print(f"step {step}: held-out error {check(shift):.3f}, {time.time() - start:.0f} s", flush=True)
    save_file({"voice_row.shift": shift.detach().half().cpu()}, str(path), metadata={"model": MODEL, "base": BASE})
    print(f"{path}  {path.stat().st_size} bytes")
