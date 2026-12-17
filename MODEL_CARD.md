---
# DRAFT model card. Code licence: MIT (LICENSE); weights: Krutrim Community License 1.0.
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
license: other
license_name: krutrim-community-license-agreement-version-1.0
license_link: https://huggingface.co/krutrim-ai-labs/Krutrim-1-instruct/blob/main/LICENSE.md
---

# Indic Ultravox: a speech bridge for Krutrim-1-instruct

Indic Ultravox lets the Krutrim-1-instruct 7B chat model take **spoken audio in nine Indian
languages** as its prompt. It can answer a spoken question, follow a spoken instruction, or
transcribe the audio when asked to.

The model uses the [Ultravox](https://github.com/fixie-ai/ultravox) design:

```
16 kHz audio ─► IndicConformer-600M encoder (frozen)
            ─► bridge (this repo, 80M parameters, the only trained part)
            ─► Krutrim-1-instruct 7B (frozen, unchanged)
```

The bridge turns encoder frames into vectors that Krutrim reads as if they were text tokens.
Neither the encoder nor the LLM is modified, so Krutrim's own text behaviour is untouched.

## What it can do

| Use | How to prompt | Quality (details below) |
|---|---|---|
| Answer a spoken question | `<|USER|> [audio]\n<|RESPONSE|>\n` | Krutrim-as-judge rates 93% of answers acceptable (Krutrim reading the text: 94%) |
| Transcribe, language named | `Repeat the following text, which is written in Hindi, as it is without any explanation: [audio]` | WER 7.2% (Hindi) to 26.6% (Tamil) |
| Transcribe, language not named | `Repeat the following text, without any explanation: [audio]`, or a new phrasing | WER 6.7-10.6% (Hindi) to 23-29% (Tamil); output in the right script 97-100% of the time |
| Stuttered speech | as above | answers as well as for fluent speech; transcripts keep 58-67% of sound and word repetitions |

## Languages

Hindi, Bengali, Gujarati, Marathi, Punjabi, Kannada, Telugu, Malayalam, Tamil.

English audio is **out of scope**. The encoder was not trained on English, and English
transcription WER is about 28%.

## Training

Only the bridge is trained. It took three stages, all on one shared NVIDIA L40:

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
3. **Phase 2b/2c, exact transcription.** On transcription prompts Krutrim itself (reading the
   text) often adds "The text reads: …" or a translation, and KL copies that habit. For
   transcription items only, the loss was changed to cross-entropy on the exact transcript and
   stop token; all other items kept KL.
   - 2b: 1,500 steps, 3.5 h.
   - 2c: 600 steps, 1.8 h. This stage added prompts that do not name the language.

### Data

The training set is 76,075 items with 1,714 for validation, roughly balanced across the
languages.

| Task | Train items | Audio | Target |
|---|---|---|---|
| transcribe | 23,809 (half with no language named) | Kathbath train | exact transcript |
| continue | 26,750 | Kathbath train | Krutrim's continuation of the transcript |
| direct (bare audio as the prompt) | 16,911 | Kathbath train | Krutrim's reply to the transcript |
| question | 8,605 | spoken questions synthesised with IndicF5 from Aya / Anudesh prompts | Krutrim's answer |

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
| Language named | 7.2 | 13.8 | 10.8 | 11.7 | 12.8 | 18.4 | 18.6 | 25.3 | 26.6 |
| Language not named | 8.5 | 12.0 | 17.4 | 10.3 | 13.7 | 17.7 | 16.8 | 25.3 | 28.7 |
| Not named, unseen phrasing A | 6.7 | 14.0 | 11.0 | 15.3 | 13.0 | 18.6 | 17.7 | 24.9 | 23.7 |
| Not named, unseen phrasing B | 10.6 | 13.8 | 12.9 | 12.9 | 13.5 | 19.1 | 16.6 | 24.7 | 23.1 |

The second row uses one of the three no-language phrasings seen in training (30 clips per
language). Rows A and B use phrasings the model never saw (50 clips per language):

- A: "Transcribe this audio exactly as spoken, without any explanation:"
- B: "What does the speaker say? Write it down word for word:"

Both unseen phrasings score as well as the seen one, with 98-100% of outputs in the right
script. So the model works out the language from the audio rather than relying on one memorised
prompt. With phrasing B, 2 of 450 outputs added a "The speaker says: … / In English, this
translates to: …" wrapper; phrasing A produced none.

**Answering:** 309 spoken questions (IndicF5 voices) and 150 real recordings used directly as
the prompt.

| | Krutrim reading the text | This model, hearing the audio |
|---|---|---|
| Spoken questions: judged acceptable (Krutrim as judge) | 94% | 93% |
| Spoken questions: just repeats the question | n/a | 14% |
| Spoken questions: answer in the language of the question | n/a | 97% |
| Similarity to the teacher's answer (chrF, 0-100) | n/a | 45.3 |

**Stuttered speech:** 457 synthetic pairs of a stuttered clip and the same sentence spoken
fluently in the same voice.

| Stutter type | WER (vs the fluent text) | WER on the fluent version | Stutter written out |
|---|---|---|---|
| part-word ("फि- फि- फिलहाल") | 31.8% | 18.6% | 58% |
| repeated word | 28.1% | 14.8% | 67% |
| filler ("अं") | 22.5% | 13.6% | 12% (mostly dropped) |
| pause | 17.6% | 17.9% | n/a |

Stuttered questions are answered about as well as their fluent versions (chrF 40-47 vs
42-48).

### Progress across stages

| | Phase 1 | Phase 2 | Phase 2c (this release) |
|---|---|---|---|
| Spoken questions judged acceptable | 67% | 93% | 93% |
| Repeats the question instead of answering | 78% | 15% | 14% |
| Hindi transcription WER, language named | 12.6%* | 117% (adds translations) | 7.2% |

\* Phase 1 was scored on a different sample of the same Kathbath test set.

## Limitations

- **English is not supported** (about 28% WER).
- **Spoken questions can be answered instead of transcribed.** If the language is not named in
  the transcription prompt and the audio is a question, the model may answer it. Example:
  "भारत की राजधानी क्या है?" got "भारत की राजधानी नई दिल्ली है।". The transcription tests used
  statements only, so they do not measure this. Naming the language (`--lang`) avoided it in
  the case tested.
- **Short or unusual words can be misheard**, and the answer then follows the wrong word. For
  example, चाय ("tea") heard as शाय produced a milkshake recipe.
- **Bare audio of a statement** (no question or instruction) is repeated back about 43% of the
  time instead of being answered.
- **Answers follow Krutrim's knowledge and safety behaviour**, including its mistakes. No
  separate safety evaluation has been done.
- **The stutter results come from synthetic speech only.** A recorded stuttered-speech test set
  for Indian languages is still needed.
- **Long answers are cut off in training.** Teacher replies were capped at 96 tokens, so only
  15% of training replies were complete.

## How to use

`infer.py` in the code repository loads the three parts and generates. It needs one GPU with
about 20 GB free.

```bash
# answer a spoken question or instruction (the audio is the whole prompt)
python infer.py --bridge best_bridge.pt question.wav

# transcribe; the model works out the language from the audio
python infer.py --bridge best_bridge.pt --task transcribe clip.wav

# transcribe with the language named (slightly more accurate)
python infer.py --bridge best_bridge.pt --task transcribe --lang Tamil clip.wav
```

- **Models:** by default Krutrim and IndicConformer come from the Hugging Face hub.
  IndicConformer is gated, so accept its terms and run `huggingface-cli login` first. Use
  `--krutrim` and `--conformer` for local copies, and `--offline` to stay off the network.
- **Decoding:** generation is greedy with repetition penalty 1.1, the settings the evaluation
  used.
- **Cache setting:** Krutrim's `generation_config.json` turns the KV cache off; the script turns
  it back on.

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
reason the synthetic audio is not distributed. Only the trained bridge would be.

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
