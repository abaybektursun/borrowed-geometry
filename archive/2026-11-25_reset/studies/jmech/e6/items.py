"""JMECH-6 item lists (SPEC.md "Content categories") and the tokenizer check.

Every category: templates with one {w} slot; the text before and after the slot is identical across items, so two
items differ in exactly one token, the source word. words[w] = one list of accepted answers per template (the
JMECH-1 prefix rule decides validity at run time on the model's clean top-1). `classes` marks binary-answer
categories (N3 sentiment, N4 number); those select n_per_class words per class so that cross-class pairs exist.
`copy` is informational only (run_e6.py uses the same published scores for every category).

  python items.py      runs the tokenizer check on the Olmo-3 7B tokenizer (tokenizer files only) and
                       writes tokenizer_survival.json next to this file.
"""
import json
import os

COUNTRY3 = ["capital", "language", "continent"]
CATS = {
    # E2's country category, unchanged (14 candidates in JMECH-1 order, four relations); used only for G_repro.
    "E2": {"kind": "entity: country (E2 replica, G_repro only)", "copy": False, "classes": None, "n_sel": 8,
           "templates": {"capital": "Fact about {w}: the capital city of this country is",
                         "language": "Fact about {w}: the main language spoken in this country is",
                         "continent": "Fact about {w}: this country is located on the continent of",
                         "currency": "Fact about {w}: the currency used in this country is the"},
           "words": {
               "France": [["Paris"], ["French"], ["Europe"], ["euro"]],
               "Germany": [["Berlin"], ["German"], ["Europe"], ["euro"]],
               "Italy": [["Rome"], ["Italian"], ["Europe"], ["euro"]],
               "China": [["Beijing"], ["Chinese", "Mandarin"], ["Asia"], ["yuan", "renminbi"]],
               "Japan": [["Tokyo"], ["Japanese"], ["Asia"], ["yen"]],
               "Brazil": [["Brasilia", "Brasília"], ["Portuguese"], ["South America"], ["real"]],
               "Spain": [["Madrid"], ["Spanish"], ["Europe"], ["euro"]],
               "India": [["New Delhi", "Delhi"], ["Hindi"], ["Asia"], ["rupee"]],
               "Russia": [["Moscow"], ["Russian"], ["Europe", "Asia", "Eurasia"], ["ruble", "rouble"]],
               "Egypt": [["Cairo"], ["Arabic"], ["Africa"], ["pound"]],
               "Canada": [["Ottawa"], ["English", "French"], ["North America"], ["dollar"]],
               "Turkey": [["Ankara"], ["Turkish"], ["Asia", "Europe"], ["lira"]],
               "Sweden": [["Stockholm"], ["Swedish"], ["Europe"], ["krona"]],
               "Greece": [["Athens"], ["Greek"], ["Europe"], ["euro"]]}},
    "C1": {"kind": "entity: country", "copy": False, "classes": None, "n_sel": 8,
           "templates": {"capital": "Fact about {w}: the capital city of this country is",
                         "language": "Fact about {w}: the main language spoken in this country is",
                         "continent": "Fact about {w}: this country is located on the continent of"},
           "words": {
               "France": [["Paris"], ["French"], ["Europe"]],
               "Germany": [["Berlin"], ["German"], ["Europe"]],
               "Italy": [["Rome"], ["Italian"], ["Europe"]],
               "China": [["Beijing"], ["Chinese", "Mandarin"], ["Asia"]],
               "Japan": [["Tokyo"], ["Japanese"], ["Asia"]],
               "Brazil": [["Brasilia", "Brasília"], ["Portuguese"], ["South America"]],
               "Spain": [["Madrid"], ["Spanish"], ["Europe"]],
               "India": [["New Delhi", "Delhi"], ["Hindi"], ["Asia"]],
               "Russia": [["Moscow"], ["Russian"], ["Europe", "Asia", "Eurasia"]],
               "Egypt": [["Cairo"], ["Arabic"], ["Africa"]],
               "Canada": [["Ottawa"], ["English", "French"], ["North America"]],
               "Turkey": [["Ankara"], ["Turkish"], ["Asia", "Europe"]],
               "Sweden": [["Stockholm"], ["Swedish"], ["Europe"]],
               "Greece": [["Athens"], ["Greek"], ["Europe"]],
               "Mexico": [["Mexico City"], ["Spanish"], ["North America"]],
               "Poland": [["Warsaw"], ["Polish"], ["Europe"]],
               "Norway": [["Oslo"], ["Norwegian"], ["Europe"]],
               "Peru": [["Lima"], ["Spanish"], ["South America"]],
               "Iran": [["Tehran"], ["Persian", "Farsi"], ["Asia"]],
               "Kenya": [["Nairobi"], ["Swahili", "English"], ["Africa"]],
               "Australia": [["Canberra"], ["English"], ["Australia", "Oceania"]],
               "Argentina": [["Buenos Aires"], ["Spanish"], ["South America"]],
               "Portugal": [["Lisbon"], ["Portuguese"], ["Europe"]],
               "Ireland": [["Dublin"], ["English", "Irish"], ["Europe"]],
               "Thailand": [["Bangkok"], ["Thai"], ["Asia"]],
               "Vietnam": [["Hanoi"], ["Vietnamese"], ["Asia"]],
               "Austria": [["Vienna"], ["German"], ["Europe"]],
               "Finland": [["Helsinki"], ["Finnish"], ["Europe"]],
               "Denmark": [["Copenhagen"], ["Danish"], ["Europe"]],
               "Hungary": [["Budapest"], ["Hungarian"], ["Europe"]],
               "Pakistan": [["Islamabad"], ["Urdu"], ["Asia"]],
               "Nigeria": [["Abuja"], ["English"], ["Africa"]]}},
    "C2": {"kind": "entity: US state", "copy": False, "classes": None, "n_sel": 8,
           "templates": {"capital": "Fact about {w}: the capital city of this state is",
                         "largest": "Fact about {w}: the largest city in this state is"},
           "words": {
               "California": [["Sacramento"], ["Los Angeles"]],
               "Texas": [["Austin"], ["Houston"]],
               "Illinois": [["Springfield"], ["Chicago"]],
               "Massachusetts": [["Boston"], ["Boston"]],
               "Washington": [["Olympia"], ["Seattle"]],
               "Louisiana": [["Baton Rouge"], ["New Orleans"]],
               "Michigan": [["Lansing"], ["Detroit"]],
               "Colorado": [["Denver"], ["Denver"]],
               "Nevada": [["Carson City"], ["Las Vegas"]],
               "Oregon": [["Salem"], ["Portland"]],
               "Minnesota": [["Saint Paul", "St. Paul", "St Paul"], ["Minneapolis"]],
               "Missouri": [["Jefferson City"], ["Kansas City"]],
               "Wisconsin": [["Madison"], ["Milwaukee"]],
               "Kentucky": [["Frankfort"], ["Louisville"]],
               "Maryland": [["Annapolis"], ["Baltimore"]],
               "Pennsylvania": [["Harrisburg"], ["Philadelphia"]],
               "Tennessee": [["Nashville"], ["Nashville", "Memphis"]],
               "Ohio": [["Columbus"], ["Columbus"]],
               "Arizona": [["Phoenix"], ["Phoenix"]],
               "Georgia": [["Atlanta"], ["Atlanta"]],
               "Utah": [["Salt Lake City"], ["Salt Lake City"]],
               "Nebraska": [["Lincoln"], ["Omaha"]],
               "Kansas": [["Topeka"], ["Wichita"]],
               "Virginia": [["Richmond"], ["Virginia Beach"]],
               "Florida": [["Tallahassee"], ["Jacksonville"]],
               "Alaska": [["Juneau"], ["Anchorage"]],
               "Hawaii": [["Honolulu"], ["Honolulu"]],
               "Oklahoma": [["Oklahoma City"], ["Oklahoma City"]],
               "Indiana": [["Indianapolis"], ["Indianapolis"]],
               "Iowa": [["Des Moines"], ["Des Moines"]]}},
    "N1": {"kind": "copied word", "copy": True, "classes": None, "n_sel": 8,
           "templates": {"copy": "The secret word is {w}. Remember it. The secret word is"},
           "words": {w: [[w]] for w in [
               "apple", "river", "candle", "tiger", "piano", "garden", "silver", "rocket", "window", "castle",
               "orange", "pencil", "forest", "mirror", "dragon", "coffee", "bridge", "planet", "rabbit", "violin",
               "basket", "lemon", "island", "hammer"]}},
    # N2 has two variants; run_e6.py uses the one with more valid source words on the model (ties -> words).
    # Digits: in all five tokenizers a digit after a space is two tokens (" ", "7"), so the answer token can only be
    # the model's next token if the prompt already ends in that lone space token. The digit template therefore ends
    # with a space (a deviation from the SPEC text, reported).
    "N2w": {"kind": "number used in a sum (number words)", "copy": False, "classes": None, "n_sel": 8,
            "templates": {"sum": "Start with {w}. Add three to it. The result is"},
            "words": {w: [[a, d]] for w, a, d in [
                ("one", "four", "4"), ("two", "five", "5"), ("three", "six", "6"), ("four", "seven", "7"),
                ("five", "eight", "8"), ("six", "nine", "9"), ("seven", "ten", "10"), ("eight", "eleven", "11"),
                ("nine", "twelve", "12")]}},
    "N2d": {"kind": "number used in a sum (digits)", "copy": False, "classes": None, "n_sel": 8,
            "templates": {"sum": "Start with {w}. Add three to it. The result is "},
            "words": {str(i): [[str(i + 3)]] for i in range(1, 10)}},
    # N3: one category, two templates over one list of evaluative adjectives (like C1's three relations).
    # Sentiment answers are restricted to the two labels so that same-class pairs have equal answers.
    "N3": {"kind": "property of a word (sentiment label; antonym)", "copy": False, "n_sel": 8,
           "classes": {"sentiment": ["positive", "negative"]}, "n_per_class": 4,
           "templates": {"sentiment": "The review said the film was {w}. Overall the review was",
                         "antonym": "The word {w} has the opposite meaning to the word"},
           "words": {
               "good": [["positive"], ["bad", "evil", "poor"]],
               "bad": [["negative"], ["good"]],
               "great": [["positive"], ["terrible", "awful", "small", "poor", "bad", "little"]],
               "terrible": [["negative"], ["wonderful", "great", "good", "excellent", "fantastic", "terrific"]],
               "excellent": [["positive"], ["poor", "terrible", "bad", "awful", "inferior"]],
               "awful": [["negative"], ["wonderful", "great", "good", "awesome", "excellent"]],
               "wonderful": [["positive"], ["terrible", "awful", "horrible", "bad", "dreadful"]],
               "horrible": [["negative"], ["wonderful", "pleasant", "great", "beautiful", "lovely", "nice", "good"]],
               "beautiful": [["positive"], ["ugly", "hideous"]],
               "ugly": [["negative"], ["beautiful", "pretty", "handsome", "attractive"]],
               "brilliant": [["positive"], ["dull", "stupid", "dim", "terrible"]],
               "boring": [["negative"], ["exciting", "interesting", "fun", "fascinating", "thrilling"]],
               "happy": [["positive"], ["sad", "unhappy", "miserable"]],
               "sad": [["negative"], ["happy", "glad", "joyful", "cheerful"]],
               "amazing": [["positive"], ["terrible", "awful", "boring", "horrible"]],
               "poor": [["negative"], ["rich", "wealthy", "excellent", "good"]],
               "fantastic": [["positive"], ["terrible", "awful", "horrible", "ordinary"]],
               "weak": [["negative"], ["strong", "powerful"]],
               "lovely": [["positive"], ["ugly", "horrible", "awful", "hideous", "nasty"]],
               "dull": [["negative"], ["bright", "exciting", "interesting", "sharp", "brilliant", "lively"]],
               "exciting": [["positive"], ["boring", "dull", "unexciting"]],
               "stupid": [["negative"], ["smart", "clever", "intelligent", "wise", "brilliant"]],
               "clever": [["positive"], ["stupid", "dumb", "foolish", "silly"]],
               "dreadful": [["negative"], ["wonderful", "delightful", "pleasant", "great", "lovely"]],
               "strong": [["positive"], ["weak"]],
               "nasty": [["negative"], ["nice", "pleasant", "kind", "lovely"]],
               "perfect": [["positive"], ["imperfect", "flawed", "terrible", "awful"]],
               "silly": [["negative"], ["serious", "sensible", "wise", "smart", "sane"]],
               "nice": [["positive"], ["mean", "nasty", "bad", "rude", "horrible"]],
               "mediocre": [["negative"], ["excellent", "outstanding", "great", "exceptional", "superior"]],
               "pleasant": [["positive"], ["unpleasant", "nasty", "horrible", "disagreeable"]],
               "painful": [["negative"], ["painless", "pleasant", "pleasurable", "comfortable"]]}},
    # N4: singular and plural of the same nouns; answers restricted to ' is' / ' are' (the SPEC's two forms).
    "N4": {"kind": "grammatical number", "copy": False, "n_sel": 12,
           "classes": {"number": ["is", "are"]}, "n_per_class": 6,
           "templates": {"number": "The {w} near the old wooden cabinet"},
           "words": {w: [[a]] for s, p in [
               ("key", "keys"), ("book", "books"), ("box", "boxes"), ("cup", "cups"), ("chair", "chairs"),
               ("coin", "coins"), ("letter", "letters"), ("paper", "papers"), ("photo", "photos"),
               ("plate", "plates"), ("bottle", "bottles"), ("toy", "toys"), ("tool", "tools"), ("shoe", "shoes"),
               ("lamp", "lamps"), ("candle", "candles"), ("glass", "glasses"), ("cat", "cats"), ("dog", "dogs"),
               ("boy", "boys"), ("girl", "girls"), ("flower", "flowers"), ("map", "maps"), ("ring", "rings"),
               ("bag", "bags"), ("jar", "jars"), ("pen", "pens"), ("knife", "knives"), ("child", "children"),
               ("man", "men"), ("woman", "women"), ("mouse", "mice")] for w, a in ((s, "is"), (p, "are"))}},
}
CATEGORIES = ["C1", "C2", "N1", "N2", "N3", "N4"]          # SPEC order; N2 resolves to N2w or N2d per model


def class_of(cat, w):
    """Index of the answer class of word w (binary categories), from its accepted answer in the class template."""
    spec = CATS[cat]
    (tname, labels), = spec["classes"].items()
    ti = list(spec["templates"]).index(tname)
    return labels.index(spec["words"][w][ti][0])


def layout(tok, bos, template, words):
    """Tokenize template.format(w) for every word, with the model's BOS rule (bos = token id prepended, or None).
    Returns (E, {word: ids}, {word: reason}) where E is the one position at which surviving items differ.
    A word survives if its prompt has the common length, equals the position-wise common tokens everywhere except
    at E, and the token at E decodes to the word (with or without its leading space)."""
    ids = {}
    for w in words:
        x = tok(template.format(w=w), add_special_tokens=bos is None).input_ids
        ids[w] = ([bos] if bos is not None else []) + x
    lengths = [len(v) for v in ids.values()]
    T = max(set(lengths), key=lengths.count)
    same = [v for v in ids.values() if len(v) == T]
    mode = [max(set(col), key=col.count) for col in zip(*same)]
    ndiff = [len(set(col)) for col in zip(*same)]
    E = max(range(T), key=lambda p: ndiff[p])
    keep, why = {}, {}
    for w, v in ids.items():
        if len(v) != T:
            why[w] = f"length {len(v)} != {T} (source not one token, or it merged with a neighbour)"
        elif any(v[p] != mode[p] for p in range(T) if p != E):
            why[w] = "tokens outside the source position differ from the other items"
        elif tok.decode([v[E]]).strip() != w:
            why[w] = f"token at the source position decodes to {tok.decode([v[E]])!r}"
        else:
            keep[w] = v
    if keep:                                                       # the assertion the SPEC asks for
        ref = next(iter(keep.values()))
        assert all(v[:E] == ref[:E] and v[E + 1:] == ref[E + 1:] for v in keep.values()), template
        assert all(tok.decode([v[E]]).strip() == w for w, v in keep.items()), template
    return E, keep, why


def survivors(tok, bos, cat):
    """Words of category `cat` that pass layout() on every template; plus per-template E and the leading-space flag."""
    spec = CATS[cat]
    out, Es, why = list(spec["words"]), {}, {}
    for tname, tpl in spec["templates"].items():
        E, keep, w_ = layout(tok, bos, tpl, spec["words"])
        Es[tname] = E
        why.update({w: f"{tname}: {r}" for w, r in w_.items() if w not in why})
        out = [w for w in out if w in keep]
    lead = {}
    for w in out:
        tpl = next(iter(spec["templates"].values()))
        E, keep, _ = layout(tok, bos, tpl, [w] + [x for x in out if x != w])
        lead[w] = tok.decode([keep[w][E]]).startswith(" ")
    return out, Es, why, lead


def main():
    """Tokenizer check for Olmo-3 7B (tokenizer files only); writes tokenizer_survival.json next to this file."""
    from transformers import AutoTokenizer
    hf, rev, bos = "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f", 100257
    tok = AutoTokenizer.from_pretrained(hf, revision=rev)
    assert tok.convert_ids_to_tokens([bos]) == ["<|endoftext|>"]
    res = {}
    for cat, spec in CATS.items():
        out, Es, why, lead = survivors(tok, bos, cat)
        res[cat] = {"n_candidates": len(spec["words"]), "n_survive": len(out), "survive": out,
                    "E": Es, "dropped": why, "leading_space": lead}
        extra = ""
        if spec["classes"]:
            per = [sum(class_of(cat, w) == c for w in out) for c in range(2)]
            res[cat]["per_class"] = per
            extra = f" per class {per}"
        print(f"{cat}: {len(out)}/{len(spec['words'])} survive{extra}; source position {Es}; "
              f"leading space on all: {all(lead.values())}; dropped: {why}")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer_survival.json")
    json.dump(res, open(path, "w"), indent=1, ensure_ascii=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
