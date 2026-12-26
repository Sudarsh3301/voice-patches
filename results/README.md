# How I tested

Every number comes from first takes on one RTX 3050 with 6 GB. The 40 sentences are in [`sentences.txt`](sentences.txt).

| File | What it holds |
|---|---|
| [`words.json`](words.json) | What a speech-to-text model (`whisper-base.en`) heard in 280 clips, 40 for each of the seven voices. A sentence passes with at most 1 wrong word. |
| [`characters.json`](characters.json) | 240 clips. Whisper and anger: the edit against the prompt. Accent: the edit against the original voice. |

- **Whisper** counts when at most 35% of the sound is voiced. A real whisper has almost no voiced sound.
- **Anger** counts when an emotion model (`emotion2vec_plus_base`) answers "angry".
- **Accent** counts when an accent model (`commonaccent_ecapa`) answers "indian". It has no answer for Arabic or Spanish accents.
- **Prompts:** "Whisper very quietly, as if telling a secret." and "Shout with extreme rage, very loud and furious."
- **The original voice in the accent test** ran on the original generation loop. All other clips ran on `fast.py`.
- The two files are separate runs, so the Indian voice has 38 clear sentences in one and 37 in the other.

Run it yourself:

```bash
python evaluate.py whisper angry indian spanish   # words, writes words.json again
python benchmark.py                               # speed
```
