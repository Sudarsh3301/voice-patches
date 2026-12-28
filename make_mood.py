"""Read a mood out of the model and save it as a patch (4 KB). No training and no recordings.

    python make_mood.py my_whisper "Whisper very quietly, as if telling a secret."

The model says 10 lines with the prompt and 20 without it. The patch is the difference between the two averages of
layer 15. This is how patches/whisper was made. For angry and sarcastic the same difference was read from replayed plain
speech and then made larger, to a size of about 11. --size does that last step.
"""
import argparse

import torch
from safetensors.torch import save_file

from speak import BASE, HERE, MODEL, load_model

LINES = """The keys are on the table next to the door.
We can walk to the station if it stops raining.
She called this morning and left a message.
There is some bread in the kitchen.
I will send you the address in a minute.
The train to the city leaves every hour.
He put the old photographs back in the box.
You can sit here until they open the gate.
My brother lives on the second floor.
The shop closes early on Sundays.""".splitlines()


@torch.no_grad()
def listen(model, text, prompt, seed):
    """Average output of layer 15 while the model says a text. The clip is made fast, then read once more in one pass."""
    talker, seen = model.model.talker, {}
    fast = talker.generate

    def grab(**inputs):
        out = fast(**inputs)
        seen.update(inputs, codes=torch.stack([c for _, c in out.hidden_states if c is not None], 1)[0])
        return out

    talker.generate = grab
    try:
        torch.manual_seed(seed)
        model.generate_custom_voice(text=text, language="English", speaker=BASE, instruct=prompt, max_new_tokens=160)
    finally:
        talker.generate = fast
    codes = seen["codes"]
    codes = codes[codes[:, 0] != seen["eos_token_id"]]
    rest = talker.code_predictor.get_input_embeddings()
    sound = talker.get_input_embeddings()(codes[:, 0]) + sum(rest[j](codes[:, j + 1]) for j in range(codes.shape[1] - 1))
    x = torch.cat([seen["inputs_embeds"], sound[None] + seen["tts_pad_embed"]], 1)
    hook = talker.model.layers[15].register_forward_hook(lambda _, a, y: seen.update(y=y[0] if isinstance(y, tuple) else y))
    try:
        talker.model(inputs_embeds=x, use_cache=False)
    finally:
        hook.remove()
    return seen["y"][0, -len(codes):].float().mean(0)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Read a mood out of the model and save it as a patch (4 KB).")
    a.add_argument("name")
    a.add_argument("prompt")
    a.add_argument("--size", type=float, help="length of the patch; the default keeps the length that was read")
    a.add_argument("--model", default=MODEL)
    a.add_argument("--overwrite", action="store_true", help="replace a patch that has the same name")
    args = a.parse_args()
    path = HERE / "patches" / f"{args.name}.safetensors"
    if path.exists() and not args.overwrite:
        a.error(f"{path} exists. Use another name, or --overwrite")
    model, shift = load_model(args.model), 0
    for i, line in enumerate(LINES):
        plain = (listen(model, line, None, 100 + i) + listen(model, line, None, 900 + i)) / 2
        shift = shift + (listen(model, line, args.prompt, 100 + i) - plain) / len(LINES)
    if args.size:
        shift = shift * args.size / shift.norm()
    save_file({"layer_15.bias": shift.half().cpu()}, str(path), metadata={"model": MODEL, "base": BASE})
    print(f"{path}  {path.stat().st_size} bytes, size {shift.norm():.1f}")
