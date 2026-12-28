<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/specialists.mp4"><img src="assets/hero.svg" width="100%" alt="Carving specialists out of one millionth of a voice model. The sound waves show the same support line from the original model and from six edited versions: whisper, angry, sarcastic, an Indian man, an Arabic man and a Spanish woman."></a>
</p>

**Hear it:** [▶ all seven, 30 seconds](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/specialists.mp4) · [original](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/plain.wav) · [whisper](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/whisper.wav) · [angry](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/angry.wav) · [sarcastic](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/sarcastic.wav) · [Indian man](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/indian.wav) · [Arabic man](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/arabic.wav) · [Spanish woman](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/spanish.wav)

**One voice model. A library of specialists.** I do not ask the model to act like someone. I write the character into its weights: 2,048 numbers in a model of 1.7 billion. This is **weight-space programming**.

In known terms: a mood is activation steering, stored as a bias in one layer. A person is a tuned speaker embedding. Both are 2,048 numbers at one address in the weights.

**I'm Sudarsh. I turn foundation models into specialists. Tell me the voice your agent needs: [let's talk](https://www.linkedin.com/in/sudarsh-chaturvedi/).**

## A behaviour has an address. I write to it.

<img src="assets/where_to_write.svg" width="100%" alt="The voice model as a row of 28 layers. The voice ID at the start sets who speaks. Layer 15 in the middle sets how they speak. All other layers stay the same.">

**A new mood needs no training.** [`make_mood.py`](make_mood.py) reads it out of the model itself: the average with a prompt, minus the average without. **A new person needs 3 minutes of training** on under 20 minutes of speech.

## The model can whisper. A prompt rarely gets it out.

<img src="assets/weights_beat_prompt.svg" width="100%" alt="Two grids of 40 squares, one square for each sentence. With a prompt, 4 of 40 sentences are whispered with the right words. Written into the weights, 27 of 40.">

Same 40 sentences, first try only. Anger: **28 with the edit, 20 with the prompt.** In the [first run](https://gedanken.tech/blog/voice-built-by-hand/), with other settings, it was 32 against 19, and a random patch of the same size gave 0 of 40.

## It learned from English. The accent carries into Hindi.

Hindi is not on the model's language list. The Indian patch was trained on **English speech only**, from two Hindi speakers. Then I gave it Hindi text:

**Hear it:** [original model](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/hindi_original.wav) · [with the 4 KB patch](https://cdn.jsdelivr.net/gh/Sudarsh3301/voice-patches@main/demo/hindi_indian.wav)

I rated 12 clips blind. The patch sounded like native Hindi in **4 of 4** clips. The original model did in **1 of 4**. A small test with one listener.

## 7× faster on the same GPU

| Work for 1 second of speech, 6 GB RTX 3050 | Original library | This repo | |
|---|---|---|---|
| 1 voice | 5.7 s | 0.7 s | **8× faster** |
| **4 voices at once** | 2.1 s | **0.3 s** | **7× faster** |

The GPU was only 36% busy, because it waited for Python. [`fast.py`](fast.py) records the whole step once, and the GPU replays it alone. With four voices, each one runs at 1.2× real time. [`faster-qwen3-tts`](https://github.com/andimarafioti/faster-qwen3-tts) uses the same CUDA graph idea. This version puts a different specialist in each seat of the batch.

There is no streaming yet: a caller hears a sentence when all of it is ready.

## What this means for a voice agent

- **Every customer, region and brand gets its own voice.** Each one is a 4 KB file, and one gigabyte holds over 200,000 of them.
- **One loaded model serves them all.** Four different specialists talk at the same time. To change a voice takes about 1 ms.
- **It runs on small hardware.** Four agents talk faster than real time on a gaming GPU, not on a server.

## The library

| Specialist | File | Character heard | Sentences said right |
|---|---|---|---|
| Whisper | [`whisper`](patches/whisper.safetensors) | 27 of 40 | 39 of 40 |
| Angry | [`angry`](patches/angry.safetensors) | 29 of 40 | 37 of 40 |
| Sarcastic | [`sarcastic`](patches/sarcastic.safetensors) | by ear only | 38 of 40 |
| Indian man | [`indian`](patches/indian.safetensors) | 29 of 40 | 38 of 40 |
| Arabic man | [`arabic`](patches/arabic.safetensors) | not scored | 36 of 40 |
| Spanish woman | [`spanish`](patches/spanish.safetensors) | not scored | 35 of 40 |
| *The original model* | | | *38 of 40* |

Software judges score the character, first takes only. A sentence passes with at most 1 wrong word. The accent model heard the original voice as Indian in **0 of 40** clips. It has no answer for Arabic or Spanish.

## Run four specialists at once

You need an NVIDIA GPU with 6 GB. The first run downloads the model, about 4.5 GB.

```bash
pip install -r requirements.txt
python speak.py whisper="I can keep a secret." angry="Where is my order?" \
  indian="I can see your order now." spanish="How can I help you today?"
python speak.py --language Auto indian="आपका रिफंड मंज़ूर हो गया है।"
```

## Make your own specialist

**A mood,** from a prompt:

```bash
python make_mood.py my_whisper "Whisper very quietly, as if telling a secret."
python speak.py my_whisper="I can keep a secret."
```

**A person,** from recordings. Put clips in a folder with a `metadata.csv`, one `file.wav|The exact words` line for each clip. I used 320 short clips for each person.

```bash
python train.py my_voice recordings/
python speak.py my_voice="This is my new agent."
```

Use only recordings that you have permission for.

## The story

I started with one question: can I open a voice model and write a character into it by hand? Whisper and anger worked. Accents fell apart: 0 of 8 sentences were clear. So I kept the edit at 2,048 numbers, and let the model learn them. **Accents went from 0 of 8 clear sentences to 8 of 8.**

The first half is here: [A voice built by hand](https://gedanken.tech/blog/voice-built-by-hand/).

**Next:** a complete agent personality in one file, and streaming.

Proof of concept · [How I tested](results/README.md)

## License

Code and the three moods: Apache 2.0. The three people and their clips are made from [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) recordings and are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for demos only. Each one blends two speakers and is not a copy of either. Train on your own recordings for your product.

L2-ARCTIC: G. Zhao, S. Sonsaat, A. Silpachai, I. Lucic, E. Chukharev-Hudilainen, J. Levis, R. Gutierrez-Osuna, "L2-ARCTIC: A Non-native English Speech Corpus", Interspeech 2018.
