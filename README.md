# Indic Ultravox

**Talk to an Indian LLM in nine Indian languages.** Indic Ultravox gives the Krutrim-1-instruct
7B chat model ears: speak a question in Hindi, Tamil, Bengali or six other languages and it
answers. Ask it to transcribe instead, and it writes out what you said.

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-indic--ultravox--bridge-yellow)](https://huggingface.co/Nikhil-kumar22/indic-ultravox-bridge)
[![Code licence: MIT](https://img.shields.io/badge/code-MIT-blue)](LICENSE)
[![Weights: Krutrim Community License](https://img.shields.io/badge/weights-Krutrim%20Community%20License-orange)](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct/blob/main/LICENSE.md)

```
16 kHz audio ─► IndicConformer-600M (frozen) ─► bridge (80M params, trained) ─► Krutrim-1-instruct 7B (frozen)
```

Both large models stay frozen. Only a small 80M-parameter **bridge** is trained, so that Krutrim
reads speech as if it were the typed text. The design follows
[Ultravox](https://github.com/fixie-ai/ultravox).

**Built with Krutrim.** This project builds on
[Krutrim-1-instruct](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct) by Krutrim, used
under the Krutrim Community License 1.0.

## What it does

| You say (audio) | Prompt | It replies |
|---|---|---|
| "भारत की राजधानी क्या है?" | none, the audio is the whole prompt | भारत की राजधानी नई दिल्ली है। |
| "महात्मा गांधी का जन्म कब हुआ था?" | none | महात्मा गांधी का जन्म 2 अक्टूबर, 1869 को हुआ था। |
| "के- के- केस दर्ज कर पुलिस मामले की जांच कर रही है" (stuttered) | "Repeat the following text, which is written in Hindi, as it is without any explanation:" | के के केस दर्ज कर पुलिस मामले की जांच कर रही है |

These are real outputs of the released bridge from the evaluation runs (greedy decoding; the
questions were spoken by a TTS voice).

- **Languages:** Hindi, Bengali, Gujarati, Marathi, Punjabi, Kannada, Telugu, Malayalam, Tamil.
- **Tasks:** answer a spoken question, follow a spoken instruction, or transcribe, with or without
  naming the language in the prompt.

## Quick start

You need one GPU with about 20 GB free.

```bash
git clone https://github.com/Nikhil22-03/indic-ultravox && cd indic-ultravox
pip install -r requirements.txt
huggingface-cli login     # IndicConformer is gated: accept its terms on the hub first

python infer.py question.wav                                  # answer a spoken question
python infer.py --task transcribe clip.wav                    # transcribe; language detected from the audio
python infer.py --task transcribe --lang Tamil clip.wav       # transcribe, naming the language
python infer.py --prefix "Summarise this in one line: " clip.wav
```

The bridge weights download from
[Nikhil-kumar22/indic-ultravox-bridge](https://huggingface.co/Nikhil-kumar22/indic-ultravox-bridge)
on the first run, together with Krutrim and IndicConformer. Run `python infer.py --help` for local
model folders, `--offline`, `--json` output and more.

## Results

Every score uses audio the model never saw in training.

**Transcription** (word error rate, %; lower is better; 30-50 Kathbath test clips per language):

| | hi | bn | gu | mr | pa | kn | te | ml | ta |
|---|---|---|---|---|---|---|---|---|---|
| Language named in the prompt | 7.0 | 13.7 | 11.5 | 11.0 | 13.3 | 19.4 | 19.2 | 26.0 | 26.6 |
| Language not named | 6.5 | 13.0 | 14.4 | 10.0 | 14.0 | 17.4 | 19.6 | 23.8 | 24.6 |
| Not named, a prompt wording never seen in training | 7.5 | 13.8 | 11.2 | 12.4 | 13.3 | 18.7 | 19.0 | 24.5 | 27.0 |

Tamil and Malayalam pack many parts into one long word, so one wrong suffix costs a whole word.
Their character error rate is 4-5%.

**Spoken questions** (309 questions in nine languages):

| | Phase 1 | Final (Phase 2d) |
|---|---|---|
| Answer judged acceptable (Krutrim as judge; Krutrim reading the text scores 94%) | 67% | 93% |
| Repeats the question instead of answering | 78% | 18% |
| Asked to transcribe a question, answers it instead | n/a | 2% |

**Stuttered speech** (457 synthetic pairs): stuttered questions are answered about as well as
fluent ones, and transcripts keep 48-60% of part-word and word repetitions.

Full tables are in [MODEL_CARD.md](MODEL_CARD.md), and the raw eval outputs are in
[results/](results/).

## How it was built

Each stage starts from the previous bridge and fixes a problem the previous stage's tests found.

| Stage | Problem it fixed | What changed | Code |
|---|---|---|---|
| Phase 1 | Krutrim cannot read audio at all | train a fresh bridge to make Krutrim write the transcript (cross-entropy) | `notebooks/phase1_alignment.ipynb` |
| Phase 2 | Phase 1 only transcribes: it repeats 78% of questions instead of answering | **knowledge distillation**: Krutrim reading the text is the teacher, Krutrim hearing the audio is the student (KL, temperature 2) | `train/phase2_train.py` |
| Phase 2b | distillation copied Krutrim's habit of adding translations, so Hindi WER went to 117% | exact-transcript cross-entropy for transcription items, KL for the rest | `--hard-tasks transcribe` |
| Phase 2c | transcription failed when the prompt did not name the language | add prompts with no language named | `data/make_blind.py` |
| Phase 2d | a spoken question with a transcription prompt got answered 12% of the time | add transcription items made from the spoken questions | `data/make_qtrans.py` |

An earlier attempt to fine-tune Krutrim itself with LoRA was dropped.
[docs/PROJECT_EXPLAINED.md](docs/PROJECT_EXPLAINED.md) explains why, and walks through the whole
project in plain language with common questions and answers.

Training ran on a shared college GPU cluster (PBS Pro, 2 × NVIDIA L40). The five stages took about
22 hours of training in total.

## Repository layout

```
infer.py    inference: audio in, Krutrim's reply out
data/       build the training set: select clips, generate Krutrim's replies, filter, merge
tts/        IndicF5 voice cloning for the spoken questions and the stutter test set
train/      bridge training for Phase 2 / 2b / 2c / 2d (PBS job scripts included)
eval/       evaluation: transcription, answering with an LLM judge, stutter scoring
notebooks/  Phase 1 alignment training (outputs cleared)
results/    eval summaries for every stage
docs/       plain-language walkthrough of the project
```

## Reproducing the training

The code was written for a PBS Pro cluster whose GPU nodes have no internet:

- Models and datasets are downloaded first on a login node, and jobs run with `HF_HUB_OFFLINE=1`.
- Paths default to `~/indic_ultravox`. Set `UVX_HOME` to use another base folder.
- Submit jobs from the repository root so the relative log paths in the `.pbs` files resolve.
- The `.pbs` scripts activate a conda environment named `my_ultravox`. Change that line for your
  setup.

```bash
# 1. Data: select clips, generate Krutrim's replies, merge; then the 2c and 2d variants
qsub -v SELECT_ARGS="--per-lang 8000 --no-mms" data/phase2_generate.pbs
python data/make_blind.py  --src data/phase2_v1 --dst data/phase2_v2
python data/make_qtrans.py --src data/phase2_v2 --dst data/phase2_v3

# 2. Train, each stage starting from the previous bridge
qsub train/phase2_train.pbs
qsub train/phase2c_train.pbs
qsub train/phase2d_train.pbs

# 3. Evaluate one or more bridges (space-separated) with a single Krutrim load
qsub -v BRIDGES="runs/p2d/best_bridge.pt" eval/eval_phase2.pbs
```

`qsub -v` splits its list on commas, so an option whose value contains a comma (such as
`--hard-tasks=transcribe,transcribe_blind`) has to go inside the `.pbs` file, as in
`train/phase2c_train.pbs`.

## Limitations

- English audio is not supported (about 25% WER; the encoder was not trained on English).
- Short or unusual words can be misheard, and the answer then follows the wrong word.
- Bare audio of a statement (not a question) is repeated back about 42% of the time.
- The answer judge is an LLM, and the spoken questions and stutter set are synthetic speech.
- Answers inherit Krutrim's knowledge and mistakes. No separate safety evaluation was done.

## Licence and attribution

- **Code:** MIT ([LICENSE](LICENSE)).
- **Bridge weights:** a derivative of Krutrim-1-instruct, distributed under the
  [Krutrim Community License Agreement 1.0](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct/blob/main/LICENSE.md):
  research, academic and personal use, with attribution to Krutrim. Commercial use needs
  Krutrim's written permission.
- **Other models and data** keep their own licences: IndicConformer and Kathbath (CC-BY-4.0),
  LibriSpeech (CC-BY-4.0), Aya (Apache-2.0), IndicF5 (MIT plus a voice-cloning term). See
  [MODEL_CARD.md](MODEL_CARD.md#licences-and-attribution) for the full table.
- The synthetic training audio is not distributed, because its voices were cloned from Kathbath
  speakers.

## Acknowledgements

- [Krutrim](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct) for the LLM.
- [AI4Bharat](https://github.com/AI4Bharat) for IndicConformer, Kathbath and IndicF5.
- [Fixie.ai](https://github.com/fixie-ai/ultravox) for the Ultravox design and training recipe.
- Cohere For AI for the Aya dataset.
- BIT Mesra for the "Rachel" GPU cluster. This was a college research project.

## Implementation notes

- **Turn the cache on.** Krutrim's `generation_config.json` sets `use_cache=false`, so every
  `generate()` call here passes `use_cache=True`. The outputs are identical and about 10× faster.
- **No BOS token.** The Krutrim tokenizer does not add one.
- **IndicF5 under transformers 4.44** renames `gamma`/`beta` weights when loading, and the model
  then silently runs with random weights. `tts/tts_indicf5.py` re-loads the safetensors file to
  fix this.
