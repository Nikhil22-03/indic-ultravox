import collections
import json
import sys

import jiwer

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
tr = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.RemovePunctuation(),
                    jiwer.ReduceToListOfListOfWords()])
by = collections.defaultdict(list)
for r in rows:
    by[r["lang"]].append(r)
print(f"{'lang':<10}{'long>1.5x':>10}{'short<0.6x':>11}{'wer>0.5':>9}{'errors from long':>18}{'WER w/o long':>14}")
for l, rs in by.items():
    long = short = bad = 0
    err_long = err_all = 0
    nref_nolong = err_nolong = 0
    for r in rs:
        rw, hw = len(r["ref"].split()), len(r["hyp_free"].split())
        o = jiwer.process_words(r["ref"], r["hyp_free"] or "<e>", reference_transform=tr, hypothesis_transform=tr)
        e = o.substitutions + o.deletions + o.insertions
        err_all += e
        if hw > 1.5 * rw:
            long += 1
            err_long += e
        else:
            err_nolong += e
            nref_nolong += o.hits + o.substitutions + o.deletions
        if hw < 0.6 * rw:
            short += 1
        if o.wer > 0.5:
            bad += 1
    print(f"{l:<10}{long:>10}{short:>11}{bad:>9}{err_long / max(1, err_all):>17.0%}{err_nolong / max(1, nref_nolong):>13.1%}")
for l in ["punjabi", "malayalam", "english", "gujarati"]:
    ex = sorted(by[l], key=lambda r: -len(r["hyp_free"]) / max(1, len(r["ref"])))[:2]
    for r in ex:
        print(f"\n[{l}] REF : {r['ref'][:110]}\n      FREE: {r['hyp_free'][:240]}")

import unicodedata
SCRIPT = {"hindi": "DEVANAGARI", "marathi": "DEVANAGARI", "bengali": "BENGALI", "gujarati": "GUJARATI",
          "punjabi": "GURMUKHI", "tamil": "TAMIL", "telugu": "TELUGU", "kannada": "KANNADA",
          "malayalam": "MALAYALAM", "english": "LATIN", "tts-hin": "DEVANAGARI", "tts-eng": "LATIN"}


def main_script(t):
    c = collections.Counter()
    for ch in t:
        if ch.isalpha():
            try:
                c[unicodedata.name(ch).split()[0]] += 1
            except ValueError:
                pass
    return c.most_common(1)[0][0] if c else "NONE"


print(f"\n{'lang':<10}{'wrong-script outputs':>22}   wrong scripts used        WER on right-script outputs")
for l, rs in by.items():
    wrong = [r for r in rs if main_script(r["hyp_free"]) != SCRIPT[l]]
    right = [r for r in rs if main_script(r["hyp_free"]) == SCRIPT[l]]
    o = jiwer.process_words([r["ref"] for r in right] or ["x"], [r["hyp_free"] or "<e>" for r in right] or ["x"],
                            reference_transform=tr, hypothesis_transform=tr) if right else None
    print(f"{l:<10}{len(wrong):>14}/{len(rs):<7} {str(dict(collections.Counter(main_script(r['hyp_free']) for r in wrong))):<28}"
          f"{(o.wer * 100 if o else float('nan')):>6.1f}%")
