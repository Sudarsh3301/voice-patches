# How I tested

Every number comes from first takes on one RTX 3050 with 6 GB. The 40 sentences are in [`sentences.txt`](sentences.txt).

| File | What it holds |
|---|---|
| [`words.json`](words.json) | What a speech-to-text model (`whisper-base.en`) heard in 280 clips, 40 for each of the seven voices. A sentence passes with at most 1 wrong word. |
| [`hindi.json`](hindi.json) | 40 Hindi clips: 10 sentences, 4 voices. What `whisper-small` heard, and my blind rating of 12 of them. |
| [`characters.json`](characters.json) | 240 clips. Whisper and anger: the edit against the prompt. Accent: the edit against the original voice. |

- **Whisper** counts when at most 35% of the sound is voiced. A real whisper has almost no voiced sound.
- **Anger** counts when an emotion model (`emotion2vec_plus_base`) answers "angry".
- **Accent** counts when an accent model (`commonaccent_ecapa`) answers "indian". It has no answer for Arabic or Spanish accents.
- **Hindi:** I rated 12 clips in a hidden order as native, foreign or broken. Native: Indian patch 4 of 4, Arabic patch 2 of 4, original model 1 of 4. The words themselves are about equally clear: 17% wrong letters with the Indian patch, 19% for the original.
- **Prompts:** "Whisper very quietly, as if telling a secret." and "Shout with extreme rage, very loud and furious."
- **Whisper limit:** the detector is not perfect. It also accepts 9 of the 40 angry clips. With a limit of 20%, the edit still wins 15 to 2.
- **Two runs:** the article reports the first run, on the original library: whisper 25 against 0, anger 32 against 19. These files are the second run, on `fast.py` with other seeds: 27 against 4, and 28 against 20.
- **Training time:** 156 steps took between 2.8 and 3.2 minutes for each of the three people.
- **Accents, 8 sentences each:** averaged from recordings, the patch gave 0 of 8 clear sentences at the strength where the accent was heard. Trained, it gave 8 of 8.
- **Speed** ([`speed.txt`](speed.txt)): the original library ran on only 8 sentences with 4 voices. An earlier run gave 1.4 s and not 2.1 s, so the gain with 4 voices is between 5× and 7×.
- **The original voice in the accent test** ran on the original generation loop. All other clips ran on `fast.py`.
- The two files are separate runs, so the Indian voice has 38 clear sentences in one and 37 in the other.

Run it yourself:

```bash
python evaluate.py whisper angry indian spanish   # words, writes out/words.json
python score.py                                   # characters, writes out/characters.json (needs funasr and speechbrain)
python benchmark.py                               # speed
```
