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

## Why this project

This started as a B.Tech summer research project at BIT Mesra (Department of CSE), supervised by
Dr. Md Shah Fahad. The aim was an
*early-fusion* speech LLM for Indian languages: instead of writing the speech down first and
handing the LLM a transcript, give the LLM the audio itself.

The longer-term goal is **speech pathology**: tools that help assess stuttering and support therapy
in Indian languages, where such tools are scarce. A transcript cannot record a silent block, and
it may tidy up repetitions or fillers. Here the LLM receives one vector for every 160 ms of audio,
so that information can reach it. The probe results below show that it does. The model does
**not** diagnose anything yet: it was never trained to report disfluencies (see
[Future work](#future-work)).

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

**These clips are read speech. On everyday speech the model does much worse:** its word error rate
is 44.9% averaged over the nine languages, against 35.2% for IndicConformer's own transcript (360
unscripted IndicVoices clips, 40 per language, language named in the prompt). Its transcription
training used only read and synthetic speech.

**Spoken questions** (309 questions in nine languages):

| | Phase 1 | Final (Phase 2d) |
|---|---|---|
| Answer judged acceptable (Krutrim as judge; Krutrim reading the text scores 94%) | 67% | 93% |
| Repeats the question instead of answering | 78% | 18% |
| Asked to transcribe a question, answers it instead | n/a | 2% |

**Stuttered speech** (454 synthetic pairs): stuttered questions are answered about as well as
fluent ones, and transcripts keep 48-60% of part-word and word repetitions. IndicConformer's own
transcripts keep more; see the comparison below.

Full tables are in [MODEL_CARD.md](MODEL_CARD.md), and the raw eval outputs are in
[results/](results/).

## Compared with a cascaded pipeline

The usual way to let an LLM handle speech is a cascade: a speech recogniser writes a transcript, and
the LLM reads that text. Here the LLM reads audio vectors from the bridge instead, so no
transcript is ever written in between.

```
Cascade:  audio ─► IndicConformer (encoder + its own decoder) ─► TEXT ─► Krutrim ─► reply
Ours:     audio ─► IndicConformer encoder ─► bridge ─► audio vectors ─► Krutrim ─► reply
```

To test what this buys, the same items were run through both. The cascade used the strongest
version available: IndicConformer's own CTC decoder, told the correct language, with its transcript
fed to the same Krutrim. English items were left out, because IndicConformer has no English
decoder.

**Words and answers: the cascade matches or beats this model.**

| | Ours (Phase 2d) | Cascade |
|---|---|---|
| Transcription WER, mean of 9 languages (Kathbath, 450 clips) | 16.4% | 14.8% |
| Transcription WER, everyday speech (IndicVoices, 360 clips) | 44.9% | 35.2% |
| Transcribing the 309 spoken questions, WER | 15.7% | 15.1% |
| Spoken questions: answer judged acceptable | 93% | 93% |
| Real-speech instructions: answer judged acceptable | 94% | 93% |
| Repeats a spoken question instead of answering | 17% | 12% |
| Stuttered repetitions written out (part-word / whole word) | 48% / 60% | 83% / 78% |
| Fillers ("अं") written out | 12% | 21% |

The 309 spoken questions here are a slightly different draw from the held-out set than in the results
above, which is why this model repeats 17% of them here and 18% there.

**The audio route also carries information that a plain transcript leaves out.** A linear probe (a
simple classifier) was trained on each stage's output to tell stuttered clips from fluent ones. It
used 908 synthetic clips: each stuttered clip has a fluent version with the same sentence and voice.
Each probe was scored with 5-fold cross-validation, and a sentence never appeared in both training
and test.

| What the probe sees | Stuttered vs fluent (chance 50%) | Stutter type (chance 25%) | Silent blocks caught |
|---|---|---|---|
| Clip length only | 56% | 24% | 54% |
| Cascade transcript (repeated-word / fragment / filler rule) | ~68% | n/a | ~5% |
| Cascade transcript, a slightly better rule | 72% | n/a | 5% |
| The same rule + a pause timer (any silence over about 0.7 s) | 84% | n/a | **99%** |
| IndicConformer encoder output | 78% | 69% | 87% |
| Bridge output = what Krutrim reads | 79% | 72% | 89% |
| Inside Krutrim, layer 16 of 32 | **84%** | **79%** | 75% |
| Inside Krutrim, last layer | 78% | 62% | 71% |

**What this shows:**
- For words and answers, a good cascade is at least as strong, and on everyday speech it is clearly
  better. This project does not claim to beat it.
- The bridge passes the stutter information on, and overall accuracy is **higher** in Krutrim's
  middle layers than in the encoder (for blocks alone it is lower, 75% against 87%). A silent block,
  which a plain transcript cannot show, is caught 71-89% of the time from the vectors, against
  about 5% from the cascade's text.
- **Catching these silent blocks does not need this model, though.** In this synthetic set they are
  plain silence, so a simple pause timer catches 99% of them. Added to a transcript rule, it lifts
  stuttered vs fluent from 72% to 84%, about the same as the best probe.
- Krutrim represents more than it writes out. Training only ever asked it to match a clean text
  transcript, so it was never taught to say "the speaker repeated this word". That is the next
  step for the speech-pathology goal.

Caveats: the stutters are synthetic (TTS), the probes are linear classifiers on time-averaged
vectors, and each number comes from a single run. Raw outputs are in
[results/cascade_vs_bridge.txt](results/cascade_vs_bridge.txt) and
[results/stutter_probe.txt](results/stutter_probe.txt). The code is `eval/eval_phase2.py --cascade`
and `eval/stutter_probe.py`.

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
eval/       evaluation: transcription, answering with an LLM judge, stutter scoring,
            the cascade baseline and the stutter probes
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

## Future work

- **Report disfluencies, not just keep them.** Train the bridge on verbatim targets that mark
  repetitions, fillers, prolongations and blocks, so the model can say what it already represents
  internally.
- **Real clinical speech.** Move from synthetic stutters to real, annotated stuttered speech in
  Indian languages, built with speech-language pathologists. Then measure detection, severity
  scoring and feedback that supports therapy.
- **Combine both routes.** Give Krutrim the recogniser's transcript *and* the audio vectors: the
  cascade's word accuracy plus the information a plain transcript leaves out.
- **Real recordings and human evaluation.** The spoken questions are synthetic and the judge is an
  LLM. A test set of real speakers, graded by people, is the next evaluation.
- **More languages.** IndicConformer covers 22 Indian languages. Adding the other 13 needs training
  data only, no new architecture. English needs an encoder that knows English.
- **Streaming and latency.** Speed has not been measured. Streaming audio in chunks would allow
  live conversation.
- **Tone and emotion.** Whether the audio vectors carry emotion or emphasis has not been tested.

## Limitations

- A cascade using IndicConformer's own transcript matches or beats this model on transcription
  and answering (see [Compared with a cascaded pipeline](#compared-with-a-cascaded-pipeline)).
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
- Dr. Md Shah Fahad (Department of CSE, BIT Mesra) for supervising the research project.
- BIT Mesra for the "Rachel" GPU cluster.

## Implementation notes

- **Turn the cache on.** Krutrim's `generation_config.json` sets `use_cache=false`, so every
  `generate()` call here passes `use_cache=True`. The outputs are identical and about 10× faster.
- **No BOS token.** The Krutrim tokenizer does not add one.
- **IndicF5 under transformers 4.44** renames `gamma`/`beta` weights when loading, and the model
  then silently runs with random weights. `tts/tts_indicf5.py` re-loads the safetensors file to
  fix this.
