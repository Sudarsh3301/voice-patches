"""Is the character there? The edit against a prompt for whisper and anger, and the accent against the original voice.

    pip install funasr speechbrain
    python score.py --limit 8

Writes out/characters.json. The published run is results/characters.json.
whisper  at most 35% of the sound is voiced
angry    the emotion model emotion2vec_plus_base answers "angry"
indian   the accent model commonaccent_ecapa answers "indian"
"""
import argparse
import json
from pathlib import Path

import librosa
import torch
from huggingface_hub import snapshot_download
from transformers import pipeline

from evaluate import words, wrong
from speak import HERE, MODEL, Desk, load_model

PROMPTS = {"whisper": "Whisper very quietly, as if telling a secret.",
           "angry": "Shout with extreme rage, very loud and furious."}


def voiced_share(x):
    x, _ = librosa.effects.trim(x, top_db=35)
    return float(librosa.pyin(x, fmin=60, fmax=500, sr=16000)[1].mean())


def emotion_judge(folder):
    from funasr import AutoModel
    model = AutoModel(model=folder, disable_update=True, device="cuda:0", disable_pbar=True)

    def judge(x):
        r = model.generate(x, granularity="utterance", extract_embedding=False)[0]
        return max(zip(r["scores"], r["labels"]))[1].split("/")[-1]
    return judge


def accent_judge(folder):
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN, Classifier
    folder = Path(folder)
    names = [s.split("'")[1] for s in (folder / "accent_encoder.txt").read_text().splitlines() if "=>" in s][:16]
    ear = ECAPA_TDNN(80, channels=[1024] * 4 + [3072], kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                     attention_channels=128, lin_neurons=192, activation=torch.nn.LeakyReLU)
    head = Classifier(192, out_neurons=16)
    for part, file in ((ear, "embedding_model.ckpt"), (head, "classifier.ckpt")):
        part.load_state_dict(torch.load(folder / file, weights_only=True, map_location="cpu"))
        part.eval()
    bank = Fbank(n_mels=80)

    @torch.no_grad()
    def judge(x):
        f = bank(torch.tensor(x)[None])
        return names[int(head(ear(f - f.mean(1, keepdim=True)))[0, 0].argmax())]
    return judge


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Is the character there?")
    a.add_argument("--limit", type=int, default=40)
    a.add_argument("--model", default=MODEL)
    a.add_argument("--ear", default="openai/whisper-base.en")
    a.add_argument("--emotion", default="emotion2vec/emotion2vec_plus_base", help="model name or folder")
    a.add_argument("--accent", default="Jzuluaga/accent-id-commonaccent_ecapa", help="model name or folder")
    a.add_argument("--out", type=Path, default=Path("out/characters.json"))
    args = a.parse_args()
    folder = lambda m: m if Path(m).exists() else snapshot_download(m, ignore_patterns=["data/*", "example/*"])
    lines = (HERE / "results" / "sentences.txt").read_text(encoding="utf-8").splitlines()[:args.limit]
    desk, clips = Desk(load_model(args.model)), []
    edits, plain = ["whisper", "angry", "indian", "plain"], ["plain", "plain"]
    for i, line in enumerate(lines):
        wavs, sr = desk.say([(v, line) for v in edits], seed=7002 + i, max_new_tokens=110)
        clips += zip(["whisper", "angry", "indian", "indian"], ["weights"] * 3 + ["original model"], [line] * 4, wavs)
        wavs, sr = desk.say([(v, line) for v in plain], seed=7002 + i, max_new_tokens=110, instruct=list(PROMPTS.values()))
        clips += zip(PROMPTS, ["prompt"] * 2, [line] * 2, wavs)
    del desk
    torch.cuda.empty_cache()
    hear = pipeline("automatic-speech-recognition", args.ear, device=0, dtype=torch.float16)
    emotion, accent = emotion_judge(folder(args.emotion)), accent_judge(folder(args.accent))
    out = []
    for who, how, line, x in clips:
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        r = {"specialist": who, "made_by": how, "line": line, "emotion": emotion(x), "voiced_share": round(voiced_share(x), 2),
             "accent": accent(x), "heard": hear(x.copy())["text"].strip()}
        r["character"] = {"whisper": r["voiced_share"] <= 0.35, "angry": r["emotion"] == "angry", "indian": r["accent"] == "indian"}[who]
        r["words_ok"] = wrong(words(line), words(r["heard"])) <= 1
        out.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for who, how in dict.fromkeys((r["specialist"], r["made_by"]) for r in out):
        c = [r for r in out if (r["specialist"], r["made_by"]) == (who, how)]
        print(f"{who:8} {how:15} character {sum(r['character'] for r in c)}, character and words "
              f"{sum(r['character'] and r['words_ok'] for r in c)}, of {len(c)}")
