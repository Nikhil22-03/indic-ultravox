---
language: [hi, bn, gu, mr, pa, kn, te, ml, ta]
tags: [speech, audio-language-model, ultravox, indic, asr, spoken-question-answering]
base_model:
  - krutrim-ai-labs/Krutrim-1-instruct
  - ai4bharat/IndicConformer
datasets:
  - ai4bharat/kathbath
  - openslr/librispeech_asr
  - CohereForAI/aya_dataset
  - ai4bharat/indic-instruct-data-v0.1
# The bridge weights are a derivative of Krutrim-1-instruct (trained to match its outputs), so they
# follow the Krutrim Community License: research, academic and personal use only.
pipeline_tag: audio-text-to-text
license: other
license_name: krutrim-community-license-agreement-version-1.0
license_link: https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct/blob/main/LICENSE.md
---

# Indic Ultravox: a speech bridge for Krutrim-1-instruct

Indic Ultravox lets the Krutrim-1-instruct 7B chat model take **spoken audio in nine Indian
languages** as its prompt. It can answer a spoken question, follow a spoken instruction, or
transcribe the audio when asked to.

- **Weights:** [huggingface.co/Nikhil-kumar22/indic-ultravox-bridge](https://huggingface.co/Nikhil-kumar22/indic-ultravox-bridge)
- **Code, training and evaluation:** [github.com/Nikhil22-03/indic-ultravox](https://github.com/Nikhil22-03/indic-ultravox)
- **Built with Krutrim:** the bridge is a derivative of Krutrim-1-instruct and follows the
  Krutrim Community License 1.0 (research and non-commercial use; see the end of this card).

The model uses the [Ultravox](https://github.com/fixie-ai/ultravox) design:

```
16 kHz audio ─► IndicConformer-600M encoder (frozen)
            ─► bridge (this repo, 80M parameters, the only trained part)
            ─► Krutrim-1-instruct 7B (frozen, unchanged)
```

The bridge turns encoder frames into vectors that Krutrim reads as if they were text tokens.
Neither the encoder nor the LLM is modified, so Krutrim's own text behaviour is untouched.

This began as a B.Tech summer research project at BIT Mesra (Department of CSE), supervised by
Dr. Md Shah Fahad. The longer-term aim is stuttering assessment and therapy support in Indian
languages; the model does not diagnose anything.

## What it can do

| Use | How to prompt | Quality (details below) |
|---|---|---|
| Answer a spoken question | `<|USER|> [audio]\n<|RESPONSE|>\n` | Krutrim-as-judge rates 93% of answers acceptable (Krutrim reading the text: 94%) |
| Transcribe, language named | `Repeat the following text, which is written in Hindi, as it is without any explanation: [audio]` | Read speech: WER 7.0% (Hindi) to 26.6% (Tamil). Everyday speech: 44.9% on average |
| Transcribe, language not named | `Repeat the following text, without any explanation: [audio]`, or a new phrasing | WER 6.5-7.7% (Hindi) to 24.6-27.2% (Tamil); output in the right script 100% of the time |
| Transcribe a spoken question | either transcription prompt | the question is written out, not answered, 98-99% of the time; WER 15.5% (language named), 19.7% (not named) |
| Stuttered speech | as above | answers as well as for fluent speech; transcripts keep 48-60% of sound and word repetitions |

## Languages

Hindi, Bengali, Gujarati, Marathi, Punjabi, Kannada, Telugu, Malayalam, Tamil.

English audio is **out of scope**. The encoder was not trained on English, and English
transcription WER is about 25%.

## Training

Only the bridge is trained. It took three main stages on a shared node with two NVIDIA L40s.
Phase 1 used both GPUs, and the later stages used one:

1. **Phase 1, alignment.** A freshly initialised bridge was trained so that Krutrim, given only
   the audio, writes out its transcript followed by the stop token:
   - Prompt layout: `[audio] transcript </s>`, with no instruction text.
   - Loss: next-token cross-entropy on the transcript tokens.
   - Data: Kathbath train in the 9 languages plus LibriSpeech clean train-100, sampled with
     equal probability per dataset (954k clips available).
   - Optimiser: 8-bit AdamW (bitsandbytes), constant lr 1e-4, gradient clipping at 1.0, fp16
     autocast.
   - Batching: micro-batch 8 × gradient accumulation 4 = 32 clips per update. Transcripts were
     capped at 128 tokens.
   - Validation: cross-entropy every 400 micro-batches on 100 validation batches; early
     stopping with patience 5.
   - Result: the best validation CE was 0.140 at micro-batch 6,000, which is 1,500 updates or
     about 48k clips (5% of the pool). Training stopped at 8,000 micro-batches, about 1 h 38 min
     on 2 × L40 (the encoder and the bridge on one GPU, Krutrim on the other).
   - Validation CE fell slowly, from 1.18 to 1.14, until about micro-batch 2,000, then dropped
     sharply to 0.38 at 2,400 and 0.20 at 3,200.
2. **Phase 2, knowledge distillation (the Ultravox recipe).** The frozen Krutrim is both
   teacher and student:
   - The teacher reads the **text** transcript in the prompt.
   - The student hears the **audio** in the same place.
   - The bridge is trained so that the student's next-token distribution matches the
     teacher's (KL divergence, temperature 2).
   - The model therefore learns that audio should mean the same thing as the text, instead of
     learning fixed answers.
   - Run length: 4,756 steps, 14.5 h.
3. **Phase 2b/2c/2d, exact transcription.** On transcription prompts Krutrim itself (reading the
   text) often adds "The text reads: …" or a translation, and KL copies that habit. For
   transcription items only, the loss was changed to cross-entropy on the exact transcript and
   stop token; all other items kept KL.
   - 2b: 1,500 steps, 3.5 h.
   - 2c: 600 steps, 1.8 h. This stage added prompts that do not name the language.
   - 2d: 600 steps, 0.9 h, starting from the 2c bridge. This stage added transcription of the
     spoken questions (`data/make_qtrans.py`), because the 2c bridge often answered a spoken
     question when it was asked to transcribe it.

### Data

The training set is 84,599 items with 2,149 for validation, roughly balanced across the
languages.

| Task | Train items | Audio | Target |
|---|---|---|---|
| transcribe | 23,809 (half with no language named) | Kathbath train | exact transcript |
| continue | 26,750 | Kathbath train | Krutrim's continuation of the transcript |
| direct (bare audio as the prompt) | 16,911 | Kathbath train | Krutrim's reply to the transcript |
| question | 8,605 | spoken questions synthesised with IndicF5 from Aya / Anudesh prompts | Krutrim's answer |
| transcribe a question | 8,524 (70% with no language named) | the same spoken questions | the question's exact text |

Krutrim's replies were generated offline (temperature 0.7, top-p 0.9, up to 96 tokens). Replies
that only repeated the prompt (10.3k) or were in the wrong script (3.5k) were dropped.

The training set also contains English (LibriSpeech) items. They are not part of the
supported languages.

## Evaluation

Every score below uses greedy decoding with repetition penalty 1.1. The test audio was never
used in training.

**Transcription:** WER on 50 Kathbath clips per language for the language-named prompt, and on
30 per language for the prompt with no language.

| | hi | bn | gu | mr | pa | kn | te | ml | ta |
|---|---|---|---|---|---|---|---|---|---|
| Language named | 7.0 | 13.7 | 11.5 | 11.0 | 13.3 | 19.4 | 19.2 | 26.0 | 26.6 |
| Language not named | 6.5 | 13.0 | 14.4 | 10.0 | 14.0 | 17.4 | 19.6 | 23.8 | 24.6 |
| Not named, unseen phrasing A | 7.5 | 13.8 | 11.2 | 12.4 | 13.3 | 18.7 | 19.0 | 24.5 | 27.0 |
| Not named, unseen phrasing B | 7.7 | 13.8 | 11.2 | 11.5 | 13.5 | 19.3 | 18.4 | 24.2 | 27.2 |

The second row uses one of the three no-language phrasings seen in training (30 clips per
language). Rows A and B use phrasings the model never saw (50 clips per language):

- A: "Transcribe this audio exactly as spoken, without any explanation:"
- B: "What does the speaker say? Write it down word for word:"

Both unseen phrasings score close to the seen one, with 100% of outputs in the right script,
so the model works out the language from the audio rather than relying on one memorised
prompt. None of the 900 outputs added a wrapper such as "The speaker says: …" or a translation.
Compared with Phase 2c, the unseen phrasings are better in Marathi and, for phrasing B, in Hindi
and Gujarati, and worse in Tamil (about 23-24% in Phase 2c, 27% now) and Telugu (17-18%, now 18-19%).

**Everyday speech is much harder.** Kathbath is read speech, and this model's transcription
training used only read and synthetic speech. On 360 unscripted IndicVoices clips (40 per language, language named), WER averages 44.9%,
against 35.2% for IndicConformer's own transcript.

**Answering:** 309 spoken questions (IndicF5 voices) and 150 real recordings used directly as
the prompt.

| | Krutrim reading the text | This model, hearing the audio |
|---|---|---|
| Spoken questions: judged acceptable (Krutrim as judge) | 94% | 93% |
| Spoken questions: just repeats the question | n/a | 18% |
| Spoken questions: answer in the language of the question | n/a | 99% |
| Similarity to the teacher's answer (chrF, 0-100) | n/a | 46.5 |

**Transcribing spoken questions:** the same 309 spoken questions, with a transcription prompt.
"Answered" means the output was not the question (chrF to the question below 50).

| | Phase 2c | Phase 2d (this release) |
|---|---|---|
| Language not named: answered instead of transcribed | 12% | 2% |
| Language not named: WER | 87.8% | 19.7% |
| Language named: answered instead of transcribed | 3% | 1% |
| Language named: WER | 26.8% | 15.5% |

**Stuttered speech:** 454 synthetic pairs of a stuttered clip and the same sentence spoken
fluently in the same voice.

| Stutter type | WER (vs the fluent text) | WER on the fluent version | Stutter written out |
|---|---|---|---|
| part-word ("फि- फि- फिलहाल") | 27.8% | 19.6% | 48% |
| repeated word | 24.7% | 15.5% | 60% |
| filler ("अं") | 19.7% | 15.3% | 12% (mostly dropped) |
| pause | 19.2% | 18.5% | n/a |

Stuttered questions are answered about as well as their fluent versions (chrF 41-47 vs
45-47). Compared with Phase 2c, WER on stuttered speech is 3-4 points lower, but part-word and
word repetitions are written out less often (48% and 60%, down from 58% and 67%).

### Compared with a cascaded pipeline

A cascade lets a speech recogniser write a transcript and gives the LLM that text. It was run on the
same items (English excluded), using IndicConformer's own CTC decoder told the correct language,
with its transcript fed to the same Krutrim.

| | This model | Cascade |
|---|---|---|
| Transcription WER, read speech, mean of 9 languages | 16.4% | 14.8% |
| Transcription WER, everyday speech, mean of 9 languages | 44.9% | 35.2% |
| Spoken questions: answer judged acceptable | 93% | 93% |
| Repeats a spoken question instead of answering | 17% | 12% |
| Stuttered repetitions written out (part-word / whole word) | 48% / 60% | 83% / 78% |

The 309 spoken questions here are a slightly different draw from the held-out set than in the tables
above, so this model's numbers differ a little: it repeats 17% of the questions instead of 18%, and
its WER on transcribing them is 15.7% instead of 15.5%.

**On words and answers, the cascade matches or beats this model**, and on everyday speech it is
clearly better. The audio route does carry information that a plain transcript leaves out. Linear
probes, trained on 908 synthetic stuttered and fluent clips and cross-validated by sentence, told stuttered from fluent speech with these accuracies:

| What the probe sees | Stuttered vs fluent (chance 50%) | Silent blocks caught |
|---|---|---|
| The cascade's transcript (rule-based) | ~68% | ~5% |
| The cascade's transcript, a slightly better rule | 72% | 5% |
| That rule plus a pause timer (any silence over about 0.7 s) | 84% | 99% |
| The bridge's output (what Krutrim reads) | 79% | 89% |
| Krutrim's layer 16 of 32 | 84% | 75% |

The blocks in this synthetic set are plain silence, so a simple pause timer catches nearly all of them.
They are therefore not evidence that the audio route beats a cascade.

Krutrim represents stuttering better than it writes it out, because training only asked it to
match a clean transcript. Details and caveats are in the
[GitHub README](https://github.com/Nikhil22-03/indic-ultravox#compared-with-a-cascaded-pipeline).

### Progress across stages

| | Phase 1 | Phase 2 | Phase 2c | Phase 2d (this release) |
|---|---|---|---|---|
| Spoken questions judged acceptable | 67% | 93% | 93% | 93% |
| Repeats the question instead of answering | 78% | 15% | 14% | 18% |
| Hindi transcription WER, language named | 12.6%* | 117% (adds translations) | 7.2% | 7.0% |
| Spoken question transcribed, language not named: answered instead | n/a | n/a | 12% | 2% |

\* Phase 1 was scored on a different sample of the same Kathbath test set.

## Limitations

- **A cascade using IndicConformer's own transcript matches or beats this model** on
  transcription and answering (see "Compared with a cascaded pipeline").
- **Everyday speech is transcribed poorly:** 44.9% WER, against 35.2% for IndicConformer's own transcript.
- **English is not supported** (about 25% WER).
- **A spoken question is occasionally answered instead of transcribed** (2% with no language
  named, 1% with it). Phase 2c did this 12% of the time; Phase 2d added training for it. The
  side effect is that, with bare audio as the prompt, spoken questions are repeated back a little
  more often (18%, up from 14%), mostly in Tamil and Malayalam.
- **Short or unusual words can be misheard**, and the answer then follows the wrong word. For
  example, चाय ("tea") heard as शाय produced a milkshake recipe.
- **Bare audio of a statement** (no question or instruction) is repeated back about 42% of the
  time instead of being answered.
- **Answers follow Krutrim's knowledge and safety behaviour**, including its mistakes. No
  separate safety evaluation has been done.
- **The stutter results come from synthetic speech only.** A recorded stuttered-speech test set
  for Indian languages is still needed.
- **Long answers are cut off in training.** Teacher replies were capped at 96 tokens, so only
  15% of training replies were complete.

## How to use

The inference script is in the code repository,
[github.com/Nikhil22-03/indic-ultravox](https://github.com/Nikhil22-03/indic-ultravox). It downloads
this bridge, IndicConformer and Krutrim, and needs one GPU with about 20 GB free.

```bash
git clone https://github.com/Nikhil22-03/indic-ultravox && cd indic-ultravox
pip install -r requirements.txt
huggingface-cli login   # IndicConformer is gated: accept its terms on the hub first

# answer a spoken question or instruction (the audio is the whole prompt)
python infer.py question.wav

# transcribe; the model works out the language from the audio
python infer.py --task transcribe clip.wav

# transcribe with the language named (slightly more accurate)
python infer.py --task transcribe --lang Tamil clip.wav
```

- **Bridge:** `--bridge` defaults to this repository (`Nikhil-kumar22/indic-ultravox-bridge`). It
  also takes a local `.safetensors` file or a training checkpoint.
- **Other models:** use `--krutrim` and `--conformer` for local copies, and `--offline` to stay off
  the network.
- **Decoding:** generation is greedy with repetition penalty 1.1, the settings the evaluation
  used.
- **Cache setting:** Krutrim's `generation_config.json` turns the KV cache off; the script turns
  it back on.

### Files

| File | Contents |
|---|---|
| `model.safetensors` | the bridge weights (80.2M parameters, fp32, 321 MB) |
| `config.json` | bridge shape: encoder dim 1024, stack factor 2, hidden 18432, LLM dim 4608 |
| `LICENSE.md` | the Krutrim Community License Agreement 1.0, which these weights follow |

## Licences and attribution

**This model is built with Krutrim.** The bridge is a derivative work of
[Krutrim-1-instruct](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct) by Krutrim
(Ola). It is trained to make Krutrim's own outputs reappear when Krutrim hears speech instead of
reading text.

- **What was changed:** Krutrim's weights were not changed. A new 80M-parameter bridge module
  was trained in front of Krutrim's input embeddings.
- **When and by whom:** trained between July and December 2026 by Nikhil22-03. The training
  stages are described above.
- **Licence:** the weights are distributed under the
  [Krutrim Community License Agreement 1.0](https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct/blob/main/LICENSE.md).
- **What that licence allows:** research, academic and personal use, with attribution to
  Krutrim.
- **What needs Krutrim's written permission:** commercial use, deployment as a commercial
  service, and use to compete with Krutrim's offerings.
- **Acceptable use:** the licence's prohibited-use list applies to this model too.

| Component | Hub ID | Role here | Licence |
|---|---|---|---|
| Krutrim-1-instruct | `krutrim-ai-labs/Krutrim-1-instruct` | frozen LLM, and the teacher | Krutrim Community License 1.0 |
| IndicConformer | `ai4bharat/IndicConformer` | frozen speech encoder (gated: accept the terms on the hub) | CC-BY-4.0 |
| Kathbath | `ai4bharat/kathbath` | training and test speech (gated) | CC-BY-4.0 tag; the card text says CC0 for the packaging |
| LibriSpeech | `openslr/librispeech_asr` | English training speech (not a supported language) | CC-BY-4.0 |
| Aya dataset | `CohereForAI/aya_dataset` | text of the spoken questions | Apache-2.0 |
| indic-instruct-data v0.1 (Anudesh) | `ai4bharat/indic-instruct-data-v0.1` | Hindi question prompts only (not its Llama-2 responses) | none stated on the card; it points to the Airavata report |
| IndicF5 | `ai4bharat/IndicF5` | synthesised the spoken questions and the stutter test set (gated) | MIT, plus a voice-cloning term of use (see below) |
| Vocos | `charactr/vocos-mel-24khz` | IndicF5's vocoder | MIT |
| MMS-TTS hin / eng | `facebook/mms-tts-hin`, `facebook/mms-tts-eng` | a few evaluation clips only | CC-BY-NC-4.0 |

**Synthetic voices.** The IndicF5 terms ask users to "only clone voices for which you have
explicit permission". The question audio and the stutter test set were made by cloning
reference voices taken from Kathbath recordings. Kathbath speakers consented to their
recordings being published as an open dataset, not specifically to voice cloning. For that
reason the synthetic audio is not distributed. Only the trained bridge is.

### Citations

- **Krutrim:** Krutrim-1-instruct, https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct
- **Kathbath / IndicSUPERB:** *IndicSUPERB: A Speech Processing Universal Performance Benchmark
  for Indian Languages*, arXiv:2208.11761 (2022).
- **Aya:** *Aya Dataset: An Open-Access Collection for Multilingual Instruction Tuning*,
  arXiv:2402.06619 (2024).
- **Anudesh / indic-instruct:** *Airavata: Introducing Hindi Instruction-tuned LLM*,
  arXiv:2401.15006 (2024).
- **IndicF5:** *IndicF5: High-Quality Text-to-Speech for Indian Languages*, AI4Bharat (2025).
- **LibriSpeech:** *Librispeech: an ASR corpus based on public domain audio books*, ICASSP 2015.
- **Ultravox:** Fixie.ai, https://github.com/fixie-ai/ultravox

**Compute:** trained on the BIT Mesra "Rachel" HPC.
