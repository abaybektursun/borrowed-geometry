import re, sys
def sents(text):
    # split on sentence ends: . ; ? ! followed by space and capital/backtick/digit, or colon not used
    text = re.sub(r'\s+', ' ', text)
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9`*(“"])', text)
    return parts
files = {'POST.md': (1, 10**6), 'POST_full.md': (65, 10**6), 'NOTE_high_background.md': (1, 10**6), 'NEXT.md': (21, 10**6), 'results/RESULTS.md': (87, 10**6), 'results/REVIEW_birth.md': (1, 10**6)}
for f, (a, b) in files.items():
    L = open(f).read().split('\n')
    n = 0; out = []
    for i, line in enumerate(L, 1):
        if i < a or i > b or line.startswith('|') or not line.strip(): continue
        for s in sents(line):
            w = len(re.findall(r'\S+', s))
            if w > 30: n += 1; out.append((i, w, s[:110]))
    print(f'== {f}: {n} sentences over 30 words')
    for i, w, s in out: print(f'  L{i} ({w}w): {s}')
