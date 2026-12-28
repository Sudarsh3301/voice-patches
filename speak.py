"""Speak as one or many specialists with one loaded model.

    python speak.py indian="Your refund is approved." spanish="How can I help you?"

All agents speak in one batch. Each one writes out/<number>_<voice>.wav. "plain" is the base voice without a patch.
"""
import argparse
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from safetensors.torch import load_file

from fast import speed_up

HERE = Path(__file__).parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
BASE = "ryan"  # every patch is a shift from this preset voice


def load_model(name=MODEL, fast=True):
    model = Qwen3TTSModel.from_pretrained(name, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    return speed_up(model) if fast else model


def load_patch(voice):
    """2,048 numbers from patches/<voice>.safetensors, or from a path. The name of the key says where they go."""
    if voice == "plain":
        return {}
    path = Path(voice) if str(voice).endswith(".safetensors") else HERE / "patches" / f"{voice}.safetensors"
    return load_file(str(path))


class Desk:
    """Write a different specialist into the model for each caller in the batch.

    voice_row.shift  changes who speaks: the model has one row of numbers for each preset speaker, a caller borrows one.
    layer_15.bias    changes how they speak: numbers added to the output of layer 15 of 28, for that caller only.
    """

    def __init__(self, model):
        self.model = model
        self.rows = model.model.talker.get_input_embeddings().weight
        config = model.model.config.talker_config
        self.ids = dict(config.spk_id)
        self.base = self.rows[self.ids[BASE]].float().clone()
        self.slots = [s for s in self.ids if not config.spk_is_dialect[s]]  # with Auto, a dialect speaker changes the language
        self.mood = torch.zeros(len(self.slots), 1, self.rows.shape[1], dtype=self.rows.dtype, device=self.rows.device)
        model.model.talker.model.layers[15].mlp.down_proj.register_forward_hook(lambda _, x, y: y + self.mood[:len(y)])

    @torch.no_grad()
    def seat(self, slot, voice="plain"):
        """Put an agent on a slot. The other slots do not change."""
        patch = load_patch(voice)
        if unknown := patch.keys() - {"voice_row.shift", "layer_15.bias"}:
            raise ValueError(f"{voice}: unknown patch keys {unknown}")
        self.rows[self.ids[self.slots[slot]]] = self.base + patch.get("voice_row.shift", torch.zeros(1)).to(self.base)
        self.mood[slot] = patch.get("layer_15.bias", torch.zeros(1)).to(self.mood)

    def say(self, jobs, seed=0, max_new_tokens=300, language="English", instruct=None):
        """jobs = [(voice, text), ...] in one batch. instruct = one prompt for each job. Returns (list of audio arrays, sample rate)."""
        if len(jobs) > len(self.slots):
            raise ValueError(f"at most {len(self.slots)} agents in one batch")
        for slot, (voice, _) in enumerate(jobs):
            self.seat(slot, voice)
        torch.manual_seed(seed)
        return self.model.generate_custom_voice(text=[t for _, t in jobs], language=language,
                                                speaker=self.slots[:len(jobs)], instruct=instruct, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Speak as one or many agents with one loaded model.")
    a.add_argument("jobs", nargs="+", metavar='voice="text"')
    a.add_argument("--model", default=MODEL)
    a.add_argument("--out", type=Path, default=Path("out"))
    a.add_argument("--language", default="English", help="Auto for text in another language, such as Hindi")
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()
    jobs = [tuple(j.split("=", 1)) for j in args.jobs]
    if any(len(j) != 2 for j in jobs):
        a.error('write each job as voice="text"')
    desk = Desk(load_model(args.model))
    t = time.time()
    wavs, sr = desk.say(jobs, args.seed, language=args.language)
    args.out.mkdir(parents=True, exist_ok=True)
    for i, ((voice, _), x) in enumerate(zip(jobs, wavs)):
        path = args.out / f"{i}_{Path(voice).stem}.wav"
        sf.write(path, x, sr)
        print(f"{path}  {len(x) / sr:.1f} s")
    print(f"{len(jobs)} agents in one batch, {time.time() - t:.1f} s")
