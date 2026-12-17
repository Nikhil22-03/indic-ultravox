"""Re-score part E from a saved samples file with the current eval_phase2 scoring (no GPU)."""
import collections, json, re, sys, unicodedata
import jiwer
src = open(sys.argv[1], encoding="utf-8").read()
ns = {"re": re, "collections": collections, "jiwer": jiwer, "unicodedata": unicodedata}
exec(re.search(r"^_base = .*?^C_TR = .*?$", src, re.S | re.M).group(0), ns)
exec(re.search(r"^def wer_cer\(.*?(?=^\S)", src, re.S | re.M).group(0), ns)
exec(re.search(r'^DASH = .*?(?=^summary = \{\})', src, re.S | re.M).group(0), ns)
man = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[3], encoding="utf-8")}
rows = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if '"part": "stutter"' in l]
st = [r for r in rows if r["kind"] == "statement"]
ctrl = {r["pair"]: r for r in st if r["stype"] == "control"}
D = ns["DASH"]
print(f"{'type':<10}{'n':>4}{'WER-fluent':>11}{'control':>9}{'WER-verb':>10}{'kept':>6}{'dropped':>8}{'lost':>6}   (old kept/dropped/lost)")
for ty in ("part_word", "word_rep", "filler"):
    rs = [r for r in st if r["stype"] == ty]
    oc = collections.Counter(ns["stutter_outcome"](man[r["id"]], r["hyp"]) for r in rs)
    old = collections.Counter(r["outcome"] for r in rs)
    wf, _ = ns["wer_cer"]([D.sub(" ", r["fluent"]) for r in rs], [D.sub(" ", r["hyp"]) for r in rs])
    wv, _ = ns["wer_cer"]([D.sub(" ", r["verbatim"]) for r in rs], [D.sub(" ", r["hyp"]) for r in rs])
    wc, _ = ns["wer_cer"]([ctrl[r["pair"]]["fluent"] for r in rs], [D.sub(" ", ctrl[r["pair"]]["hyp"]) for r in rs])
    n = len(rs)
    print(f"{ty:<10}{n:>4}{100*wf:>10.1f}%{100*wc:>8.1f}%{100*wv:>9.1f}%{100*oc['kept']/n:>5.0f}%{100*oc['dropped']/n:>7.0f}%{100*oc['lost']/n:>5.0f}%"
          f"   ({100*old['kept']/n:.0f}/{100*old['dropped']/n:.0f}/{100*old['lost']/n:.0f})")
# per-language damage for word repetition and part-word, and the cleanest languages
print("\nWER-fluent stuttered vs control, by language (part_word + word_rep):")
for lang in sorted({r["lang"] for r in st}):
    rs = [r for r in st if r["lang"] == lang and r["stype"] in ("part_word", "word_rep")]
    wf, _ = ns["wer_cer"]([r["fluent"] for r in rs], [D.sub(" ", r["hyp"]) for r in rs])
    wc, _ = ns["wer_cer"]([ctrl[r["pair"]]["fluent"] for r in rs], [D.sub(" ", ctrl[r["pair"]]["hyp"]) for r in rs])
    print(f"  {lang:<10}{len(rs):>3}  {100*wf:5.1f}% vs {100*wc:5.1f}%")
print("\nexamples now classified:")
for ty in ("part_word", "word_rep"):
    for r in [r for r in st if r["stype"] == ty][:4]:
        print(f"  [{ty}] {r['verbatim'][:60]}\n      -> {r['hyp'][:70]}  ({ns['stutter_outcome'](man[r['id']], r['hyp'])})")
