"""Shared by the audit scripts: `bytegraft_probe.stem`, copied (infra/aws_pg/jobs/bytegraft_probe.py:90-132)."""
TO_Y = ("ies", "ied", "ier", "ily")
SUFFIXES = ("ings", "ness", "ers", "est", "ing", "es", "ed", "er", "ly", "s")


def stem(word: str) -> str:
    for suf in TO_Y:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[:-len(suf)] + "y"
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word
