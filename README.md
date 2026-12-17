# Indic Ultravox

A speech front end for the **Krutrim-1-instruct** 7B chat model. Speak to it in one of nine
Indian languages and it answers, follows the instruction, or transcribes what you said.

```
16 kHz audio ─► IndicConformer-600M (frozen) ─► bridge (80M params, trained) ─► Krutrim-1-instruct 7B (frozen)
```

Only the bridge is trained. It learns to turn speech into vectors that Krutrim reads as if they
were the typed text, following the [Ultravox](https://github.com/fixie-ai/ultravox) recipe.

**Built with Krutrim.** This project builds on
[Krutrim-1-instruct](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct) by Krutrim, used
under the Krutrim Community License 1.0. Any released bridge weights follow that licence
(research and non-commercial use). See [MODEL_CARD.md](MODEL_CARD.md#licences-and-attribution)
for every component's licence.

**Licence:** the code in this repository is MIT ([LICENSE](LICENSE)). The MIT licence does not
cover Krutrim-1-instruct, any trained bridge weights (a Krutrim derivative, under the Krutrim
Community License 1.0), or the third-party models and datasets the code downloads.

**Status:** research in progress. A paper has been written and is not yet published. The
bridge weights are not released yet.

## Results (Phase 2d bridge)

| | hi | bn | gu | mr | pa | kn | te | ml | ta |
|---|---|---|---|---|---|---|---|---|---|
| Transcription WER, language named in the prompt | 7.0 | 13.7 | 11.5 | 11.0 | 13.3 | 19.4 | 19.2 | 26.0 | 26.6 |
| Transcription WER, language not named | 6.5 | 13.0 | 14.4 | 10.0 | 14.0 | 17.4 | 19.6 | 23.8 | 24.6 |
| Transcription WER, language not named, unseen phrasing | 7.5 | 13.8 | 11.2 | 12.4 | 13.3 | 18.7 | 19.0 | 24.5 | 27.0 |

| Spoken questions (309, nine languages) | Phase 1 | Phase 2c | Phase 2d |
|---|---|---|---|
| Answer judged acceptable (Krutrim reading the text: 94%) | 67% | 93% | 93% |
| Repeats the question instead of answering | 78% | 14% | 18% |
| Asked to transcribe it (no language named): answers it instead | n/a | 12% | 2% |

Stuttered speech (synthetic) is answered as well as fluent speech, and part-word and word
repetitions are kept in 48–60% of transcripts.

A plain-language walkthrough of the whole project, with common questions, is in
[docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md). Full numbers, the training recipe and the limitations are in [MODEL_CARD.md](MODEL_CARD.md).
The raw eval summaries are in [results/](results/).

## Training stages

| Stage | What the bridge learns | Code |
|---|---|---|
| Phase 1 | audio → its transcript (cross-entropy) | `notebooks/phase1_alignment.ipynb` |
| Phase 2 | match Krutrim's next-token distribution when Krutrim reads the transcript (KL, temperature 2) | `train/phase2_train.py`, `train/phase2_train.pbs` |
| Phase 2b | as Phase 2, but cross-entropy on the exact transcript for transcription prompts (`--hard-tasks transcribe`) | same script |
| Phase 2c | adds transcription prompts that do not name the language (`data/make_blind.py`) | `train/phase2c_train.pbs` |
| Phase 2d | adds transcription of the spoken questions, so they are written out rather than answered (`data/make_qtrans.py`) | `train/phase2d_train.pbs` |

The Phase 1 notebook also contains an earlier Phase 2 attempt (LoRA on human-written
responses). That approach was dropped; [docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md) explains why.

## Quick start: talk to it

```bash
pip install -r requirements.txt
python infer.py --bridge best_bridge.pt question.wav                          # answer
python infer.py --bridge best_bridge.pt --task transcribe clip.wav            # transcribe
python infer.py --bridge best_bridge.pt --task transcribe --lang Hindi clip.wav
```

Run `python infer.py --help` for every option: local model folders, `--offline`, `--json`
output, and custom text before or after the audio.

## Repository layout

```
infer.py    inference: audio in, Krutrim's reply out
data/       make the Phase 2 training set: select clips, generate Krutrim's replies, filter, merge
tts/        IndicF5 voice cloning for the spoken questions and the stutter test set
train/      Phase 2 / 2b / 2c / 2d bridge training (PBS job scripts included)
eval/       Phase 1 and Phase 2 evaluation, the stutter scoring, re-scoring helpers
notebooks/  Phase 1 alignment training (outputs cleared)
results/    eval summaries for every stage
docs/       plain-language walkthrough of the project
```

## Running it

The code was written for a PBS Pro cluster whose GPU nodes have no internet:

- Models and datasets are downloaded first on a login node.
- Jobs then run with `HF_HUB_OFFLINE=1`.
- Paths default to `~/indic_ultravox`. Set `UVX_HOME` to use another base folder.
- Submit jobs from the repository root so that the relative log paths in the `.pbs` files
  resolve correctly.

```bash
pip install -r requirements.txt

# 1. Phase 2 data: select clips, generate Krutrim replies, merge
qsub -v SELECT_ARGS="--per-lang 8000 --no-mms" data/phase2_generate.pbs
#    then the 2c and 2d variants (phase2_v1 -> v2 -> v3)
python data/make_blind.py --src data/phase2_v1 --dst data/phase2_v2
python data/make_qtrans.py --src data/phase2_v2 --dst data/phase2_v3

# 2. Train (Phase 2, then 2b / 2c / 2d, each starting from the previous bridge)
qsub train/phase2_train.pbs
qsub train/phase2c_train.pbs
qsub train/phase2d_train.pbs

# 3. Evaluate one or more bridges (space-separated) with a single Krutrim load
qsub -v BRIDGES="runs/p2d/best_bridge.pt" eval/eval_phase2.pbs
```

`qsub -v` splits its list on commas, so any option whose value contains a comma (such as
`--hard-tasks=transcribe,transcribe_blind`) belongs inside the `.pbs` file, as in
`train/phase2c_train.pbs`.

The `.pbs` scripts activate a conda environment named `my_ultravox`. Change that line for your
setup.

## Notes

- **Turn the cache on.** Krutrim's `generation_config.json` sets `use_cache=false`, so every
  `generate()` call here passes `use_cache=True`. The outputs are identical and about 10× faster.
- **No BOS token.** The Krutrim tokenizer does not add one.
- **IndicF5 under transformers 4.44** renames `gamma`/`beta` weights when loading, and the
  model then silently runs with random weights. `tts/tts_indicf5.py` re-loads the safetensors
  file to fix this.
