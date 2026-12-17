"""Transcription WER when only the transcript part counts (cut at the first blank line / 'Translation' run-on)."""
import collections, json, re, sys, unicodedata
import jiwer
base = [jiwer.ToLowerCase(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.RemovePunctuation()]
W = jiwer.Compose(base + [jiwer.ReduceToListOfListOfWords()]); C = jiwer.Compose(base + [jiwer.ReduceToListOfListOfChars()])
S = {"hindi": "DEVANAGARI", "marathi": "DEVANAGARI", "bengali": "BENGALI", "gujarati": "GUJARATI", "punjabi": "GURMUKHI",
     "tamil": "TAMIL", "telugu": "TELUGU", "kannada": "KANNADA", "malayalam": "MALAYALAM", "english": "LATIN"}
CUT = re.compile(r"\n|\b(This|The above|Translation|Translated|In English)\b", re.I)
def ms(t):
    c = collections.Counter()
    for ch in t:
        if ch.isalpha():
            try: c[unicodedata.name(ch).split()[0]] += 1
            except ValueError: pass
    return c.most_common(1)[0][0] if c else "NONE"
def first(h): return CUT.split(h.strip(), maxsplit=1)[0].strip() if h.strip() else h
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    print("####", f.split("samples_")[-1])
    print(f"{'set':<22}{'WER-full':>9}{'WER-cut':>9}{'CER-cut':>9}{'script-cut':>11}{'runs on':>9}")
    for part in ("asr_aware", "asr_blind"):
        by = collections.defaultdict(list)
        for r in rows:
            if r["part"] == part: by[r["lang"]].append(r)
        for lang in sorted(by):
            rs = by[lang]; R = [r["ref"] for r in rs]
            Hf = [r["hyp"] or "x" for r in rs]; Hc = [first(r["hyp"]) or "x" for r in rs]
            wf = jiwer.process_words(R, Hf, reference_transform=W, hypothesis_transform=W).wer
            wc = jiwer.process_words(R, Hc, reference_transform=W, hypothesis_transform=W).wer
            cc = jiwer.process_characters(R, Hc, reference_transform=C, hypothesis_transform=C).cer
            sc = sum(ms(h) == S[lang] for h in Hc) / len(rs)
            ro = sum(first(r["hyp"]) != r["hyp"].strip() for r in rs) / len(rs)
            line = f"{part + '/' + lang:<22}{100*wf:>8.1f}%{100*wc:>8.1f}%{100*cc:>8.1f}%{100*sc:>10.0f}%{100*ro:>8.0f}%"
            if rs[0].get("teacher") is not None:
                T_ = [r["teacher"] or "x" for r in rs]
                tw = jiwer.process_words(R, T_, reference_transform=W, hypothesis_transform=W).wer
                tro = sum(first(t) != t.strip() for t in T_) / len(rs)
                line += f"   teacher-text WER {100*tw:6.1f}%  runs on {100*tro:3.0f}%"
            print(line)
