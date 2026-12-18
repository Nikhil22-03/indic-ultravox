# Indic Ultravox, explained

This explains the whole project in plain language, from the first idea to the final model, and
answers the questions people usually ask about it. The exact numbers and settings are in
[MODEL_CARD.md](../MODEL_CARD.md), and the raw eval outputs are in [results/](../results/).

## The project in one paragraph

Large language models (LLMs) only read text. Indic Ultravox lets an existing Indian LLM,
Krutrim-1-instruct (7 billion parameters), **listen** to speech in nine Indian languages. You can
speak a question in Tamil and get a Tamil answer, or ask it to write down what was said. Both big
models stay frozen. A small, 80-million-parameter "bridge" sits between a speech encoder and the
LLM, and only that bridge was trained. It was trained in five stages on a shared college GPU
cluster. Each stage after the first fixed a problem the previous stage's tests had found.

## Why this is useful

- The usual approach is a pipeline: speech recognition writes the text, then the LLM reads it.
  The LLM only ever sees that text, so anything the text cannot record (a silent block, a pause)
  never reaches it. In a test on the same items, a pipeline using IndicConformer's own transcripts
  was as good as this model, or better, at words and answers. The audio route's measured
  advantage is the extra information: probes read stuttering, including silent blocks, from what
  Krutrim receives much better than from the pipeline's text. See the README's "Compared with a
  cascaded pipeline".
- In an *end-to-end* speech LLM, the LLM takes the audio directly. One model can answer, transcribe
  or follow a spoken instruction, depending on the prompt.
- Most open speech LLMs are built for English. Indian languages have less training data and many
  scripts, so a small model that only adapts existing Indian models is practical.

## How it works

```
16 kHz audio ─► IndicConformer-600M encoder (frozen)
            ─► bridge (80M parameters, the only trained part)
            ─► Krutrim-1-instruct 7B (frozen)
```

1. **Encoder.** AI4Bharat's IndicConformer-600M turns the audio into a sequence of 1,024-number
   vectors ("frames"), several per second of speech. It was built for speech recognition in Indian
   languages, so its frames already carry what was said.
2. **Bridge.** The bridge turns those frames into vectors that look to Krutrim like the vectors of
   ordinary text tokens (4,608 numbers each, Krutrim's hidden size):
   - **Frame stacking:** two neighbouring frames are joined into one 2,048-number vector. This halves
     the sequence length, so the LLM has fewer positions to read.
   - LayerNorm → Linear (2,048 → 18,432) → **SwiGLU** (a gated activation, which halves the width to
     9,216) → **RMSNorm** → Linear (9,216 → 4,608).
   - The two Linear layers hold about 37.7M + 42.5M ≈ 80M parameters.
3. **LLM.** The bridge's output vectors are placed in Krutrim's prompt where the text would
   normally go:

   ```
   <|USER|> {optional instruction}[audio vectors]{optional text}
   <|RESPONSE|>
   ```

   Krutrim then writes its reply as usual. With no instruction it answers what was said. With
   "Repeat the following text…" it writes the transcript.

This is the design of [Ultravox](https://github.com/fixie-ai/ultravox) (Fixie.ai), applied to
Indian languages with an Indian encoder and an Indian LLM.

**Why freeze both big models?**
- Krutrim's text behaviour (knowledge, safety, language skills) stays exactly as it was.
- Training is cheap: only 80M parameters get gradients, which fits on one L40 GPU next to the
  frozen 7B model.
- A trained LLM can "forget" skills, and that becomes impossible.

## The story, stage by stage

### Before: choosing the LLM

The first version used Sarvam-2B as the LLM. Once audio was added, it was too small to follow
instructions reliably across many languages, so the project moved to Krutrim-1-instruct 7B. The
bridge's output size and the training code were changed to match.

### Phase 1: teach the bridge to transcribe (alignment)

- **Goal:** get the bridge to produce vectors Krutrim can understand at all.
- **How:** a freshly initialised bridge, the audio alone as the prompt, and the target is the
  transcript followed by the stop token. The loss is ordinary next-token cross-entropy.
- **Data:** Kathbath (AI4Bharat's read speech, 9 languages) plus LibriSpeech English, about
  954,000 clips available. Training used about 48,000 of them before the best checkpoint.
- **Result:** the bridge worked as a speech recogniser: 18% WER on 4,000 held-out clips.
- **The catch:** it had learned only one behaviour, writing out what it heard. Given a spoken
  question, it repeated the question 78% of the time instead of answering it.

### A failed attempt: retraining the LLM

The first fix tried was LoRA (small trainable adapters inside Krutrim), trained on human-written
answers. It did not work, and the reasons were useful:
- Training the LLM on someone else's answers changes the LLM instead of teaching it that audio
  means the same as text.
- The audio was placed outside the user turn of the prompt, so the model saw a different prompt
  layout from the one it was trained on.
- The spoken questions were synthesised with a single voice per language, which is too little
  variety.

This attempt was dropped. Nothing from it is in the final model.

### Phase 2: knowledge distillation (the Ultravox recipe)

- **Idea:** Krutrim already knows how to answer the *text*. So use Krutrim as its own teacher:
  - **Teacher:** Krutrim reads the transcript as text.
  - **Student:** the same frozen Krutrim, hearing the audio through the bridge in the same place.
  - **Loss:** at every position of the reply, the student's probabilities for the next token must
    match the teacher's (KL divergence, softened with temperature 2).
- **Why it works:** the bridge is not taught fixed answers. It is taught to make audio *mean the
  same thing* as the text. If audio and text mean the same, every text skill Krutrim has carries
  over to audio.
- **Data (76,075 items):**
  - Kathbath clips with three kinds of prompts: transcribe, continue the text, and the bare audio
    as the whole prompt.
  - 8,605 spoken questions, synthesised with IndicF5 (a voice-cloning TTS model) from Aya and
    Anudesh question texts, in many voices.
  - The replies were generated offline by Krutrim reading the text. Replies that only repeated the
    prompt (10.3k) or were in the wrong script (3.5k) were removed.
- **Training:** 4,756 steps, batch 32, 14.5 hours on one shared L40.
- **Result:**
  - Spoken questions judged acceptable rose from 67% to 93%. Krutrim reading the same questions
    as text scores 94%, so the audio path is almost as good as the text path.
  - Repeating the question fell from 78% to 15%.
- **New problem:** transcription broke. Hindi WER went to 117%, because when Krutrim *reads* a
  transcription request it often adds "The text reads: …" or a translation, and the student
  copied that habit faithfully.

### Phase 2b: exact transcription

- **Fix:** for transcription items only, switch the loss from "copy the teacher" (KL) to
  "write exactly this transcript and stop" (cross-entropy). All other items keep KL.
- **Result:** Hindi WER 117% → 7.4%, with answering unchanged.
- **New problem found:** the transcription prompt always named the language ("…which is written in
  Hindi…"). Without that, the model did badly (Hindi WER 85%).

### Phase 2c: transcription without naming the language

- **Fix:** half of the transcription items now use prompts that do not name the language, so the
  model has to work it out from the audio.
- **Result:** Hindi 8.5% WER without the language named. Two new phrasings the model never saw
  in training also worked, so it had not just memorised one prompt.
- **New problem found:** while testing the inference script, a spoken *question* with the
  transcription prompt got *answered* instead of written down. The transcription tests had used
  statements only, so they missed this. A new test measured it: 12% of spoken questions were
  answered, and WER on them was 88%.

### Phase 2d: transcribe questions too (the final model)

- **Fix:** add 8,524 training items that pair the spoken-question audio with a transcription
  prompt and the question's exact text as the target. The original answering items stay, so the
  model sees the same audio with both prompts and has to follow the prompt.
- **Result:**
  - Answered instead of transcribed: 12% → 2%.
  - WER on spoken questions: 88% → 20%.
  - Ordinary transcription and answering held up.
- **Trade-offs:**
  - With the audio alone as the prompt, questions are repeated back a little more often
    (14% → 18%).
  - Stutters are written out a little less often.
  - Tamil is about 3 points worse on unseen phrasings.

## How it was tested

All tests use greedy decoding and audio that was never used in training.

| Test | What it measures | How |
|---|---|---|
| Transcription | word error rate (WER) and character error rate (CER) | 50 Kathbath test clips per language with the language named, 30 without |
| Unseen phrasings | that it follows the meaning of the prompt, not one memorised wording | two transcription prompts never seen in training, 50 clips per language |
| Answering | answer quality | 309 spoken questions; Krutrim acts as judge and rates each answer acceptable or not; chrF similarity to the teacher's answer |
| Repeating back | the main failure of Phase 1 | share of answers that just repeat the question |
| Script | right language and writing system | share of outputs in the expected script |
| Question transcription | the Phase 2d failure | 309 spoken questions with transcription prompts; WER and the share answered instead |
| Stuttered speech | robustness for people who stutter | 457 synthetic pairs: the same sentence and voice, once with stutters (part-word, repeated word, filler, pause) and once fluent |

**Be honest about what these numbers are:**
- The judge is Krutrim itself, an LLM, not a human. Say "LLM-judged".
- The spoken questions and the stutter set are synthetic (voice-cloned), not recordings of real
  people.
- The test sets are this project's own, not a public benchmark.

## Final results (Phase 2d)

| | hi | bn | gu | mr | pa | kn | te | ml | ta |
|---|---|---|---|---|---|---|---|---|---|
| WER %, language named | 7.0 | 13.7 | 11.5 | 11.0 | 13.3 | 19.4 | 19.2 | 26.0 | 26.6 |
| WER %, language not named | 6.5 | 13.0 | 14.4 | 10.0 | 14.0 | 17.4 | 19.6 | 23.8 | 24.6 |

| Spoken questions | Phase 1 | Phase 2 | Phase 2d |
|---|---|---|---|
| Acceptable answers (LLM-judged; text model 94%) | 67% | 93% | 93% |
| Repeats the question instead | 78% | 15% | 18% |
| Asked to transcribe, answers instead | n/a | n/a | 2% |

## Engineering on a shared cluster

The work ran on the college HPC cluster: PBS Pro job scheduler, a GPU node with 2 × NVIDIA L40
(48 GB each) shared with other users, and no internet on the GPU node.

- **Offline work:** models and datasets were downloaded on the login node and loaded offline on
  the GPU node.
- **Shared GPUs:** each job picks the GPU with the most free memory at start, and training and
  eval jobs run side by side.
- **Job chains:** evals are submitted together with training and wait for it (`afterok`), so
  results arrive without anyone watching.
- **Slowdowns:** one eval was killed at its 4-hour time limit because the GPU was shared and ran
  2× slower. It was split into two parallel jobs with longer limits.
- **A scheduler gotcha:** `qsub -v` splits its variable list on commas, which silently cut a
  training option in half. Options containing commas now live inside the job script.
- **Memory:** training uses about 20 GB of GPU memory (the frozen 7B model plus the bridge), with
  batch 8 and gradient accumulation 4.

## Limitations

- English audio is out of scope (about 25% WER; the encoder was not trained on English).
- Short or unusual words can be misheard, and the answer then follows the wrong word (चाय "tea"
  heard as शाय gave a milkshake recipe).
- Bare audio of a *statement* (not a question) is repeated back about 42% of the time.
- Stutter results come from synthetic speech only. A recorded stuttered-speech test set for Indian
  languages is still needed.
- Training replies were capped at 96 tokens.
- Answers inherit Krutrim's knowledge and mistakes. No separate safety evaluation was done.

## Questions people ask

**What did you actually train?**
Only the 80M-parameter bridge, in five stages, each starting from the previous one. The encoder
and Krutrim were frozen the whole time.

**Why not just fine-tune the LLM?**
It was tried (LoRA on human-written answers) and it failed. Fine-tuning changes what the LLM says,
but the real problem was making audio mean the same as text. Keeping the LLM frozen also keeps its
text skills intact and makes training cheap.

**What is knowledge distillation here?**
A teacher model's output probabilities are used as the target for a student. Here the teacher and
student are the same frozen Krutrim: the teacher reads text, the student hears audio, and only the
bridge changes to make the student match.

**Why KL divergence and not just cross-entropy on the teacher's answer?**
Cross-entropy on one sampled answer only says "this exact word was right". The teacher's full
probability distribution also says which other words were nearly as good, so the bridge learns
much more from each example (the "dark knowledge" of distillation).

**What does temperature 2 do?**
Dividing the logits by 2 before the softmax flattens both distributions. The small probabilities
of second- and third-choice words become visible, so the student learns from them too.

**Why did transcription break in Phase 2, and how was it fixed?**
KL copies the teacher exactly. When Krutrim reads "Repeat the following text…" it often adds a
translation or a "The text reads:" wrapper, so the student learned that too. The fix was a mixed
loss: exact-transcript cross-entropy for transcription items, KL for everything else.

**Why stack frames?**
Two neighbouring encoder frames become one LLM position. That halves the sequence the 7B model has
to read, which saves memory and time. Ultravox stacks frames for the same reason.

**Why SwiGLU and RMSNorm?**
They are standard in modern LLMs: SwiGLU is a gated activation that trains well, and RMSNorm keeps
the output vectors at a steady scale before they enter the LLM. Ultravox uses the same projector
design.

**Why is Tamil or Malayalam WER higher than Hindi?**
These languages are agglutinative: one long word holds what other languages split into several. A
single wrong suffix makes the whole word wrong, so WER is high even when most characters are right.
The CER for Tamil and Malayalam is about 4-5%, close to Hindi's 2%.

**How do you know the model isn't just memorising the training prompts?**
Two transcription phrasings that never appeared in training score as well as the trained one,
with every output in the right script.

**How did you find the Phase 2d problem?**
By using the model, not only the eval. While testing the inference script, a spoken question with a
transcription prompt got answered. The existing tests used statements only, so a new test was
written, the baseline was measured (12% answered), and then the fix was trained and measured
against it (2%).

**Is it production-ready?**
No. It is research in progress: the test sets are partly synthetic, the judge is an LLM, and there
is no safety evaluation. The bridge weights also fall under the Krutrim Community License
(non-commercial).

## Glossary

- **WER / CER:** word / character error rate: the share of words (or characters) wrong, missing
  or extra compared with the reference transcript. Lower is better and can exceed 100% when the
  output adds a lot of extra text.
- **chrF:** a 0-100 similarity score between two texts, based on matching character sequences.
- **KL divergence:** a measure of how different two probability distributions are.
- **Cross-entropy:** the standard loss for "predict this exact next token".
- **LoRA:** small trainable add-on matrices inside a frozen model, a cheap way to fine-tune it.
- **Frozen:** the weights do not change during training.
- **Greedy decoding:** always pick the most likely next token, which makes results repeatable.
- **PBS:** the job scheduler on the cluster: you submit a script, and it runs when a GPU is free.
