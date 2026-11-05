# REALPROMPT — report

Pre-registration: `studies/x/realprompt/PREREG.md`. Plan: `infra/pg/realprompt_plan.py`. Job: `infra/aws_pg/jobs/realprompt.py`. Scorer: `infra/pg/realprompt_score.py`. Banks: `bank/x/realprompt/<M>/`. Every number below is computed from the banks by the scorer; `results/score.json` holds them all.

**Result.** Frozen verdicts: Q4B 3 NOT SCORABLE; G4 3 REFUTED. Under the exploratory code rule D1 (§1b): 6 REFUTED. The highest push presence of any code neuron at any dose is HTML title attribute (Q4B) at dose 32: 0.20 [0.05, 0.40] against its control's 0.00 [0.00, 0.00].

## 1. Prediction verdicts

Registered: at d* (the smallest positive dose where at least 80% of the push samples are code), construct presence under the push minus under the same-layer random control is at least 0.15. REFUTED when the 95% interval's upper end is below 0.15; SUPPORTED when the gap is at least 0.15 and the lower end is above 0; otherwise NOT DECIDED; NOT SCORABLE when a gate failed, no dose keeps code, or the control's presence at d* is above 0.85.

| model | code neuron | control | d* | code share at d* | push | control | gap [95% CI] | verdict |
|---|---|---|---|---|---|---|---|---|
| Q4B | SQL FOREIGN KEY L11N5238+ | L11N3497+ | — | — | — | — | — | NOT SCORABLE |
| Q4B | Angular L27N2924- | L27N7222- | — | — | — | — | — | NOT SCORABLE |
| Q4B | HTML title attribute L08N3398- | L08N3836- | — | — | — | — | — | NOT SCORABLE |
| G4 | React useEffect L07N10202- | L07N2158- | 2 | 0.90 | 0.00 | 0.05 | -0.05 [-0.15, +0.00] | REFUTED |
| G4 | Python import ... as L06N599+ | L06N3187+ | 2 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |
| G4 | SQL REFERENCES L08N7823+ | L08N6357+ | 2 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |

- SQL FOREIGN KEY (Q4B L11N5238+): NOT SCORABLE — model gate failed: code rule controls.
- Angular (Q4B L27N2924-): NOT SCORABLE — model gate failed: code rule controls.
- HTML title attribute (Q4B L08N3398-): NOT SCORABLE — model gate failed: code rule controls.
- React useEffect (G4 L07N10202-): REFUTED — interval upper end 0.000 < 0.15.
- Python import ... as (G4 L06N599+): REFUTED — interval upper end 0.000 < 0.15.
- SQL REFERENCES (G4 L08N7823+): REFUTED — interval upper end 0.000 < 0.15.

### 1b. Exploratory deviation D1 (not the headline)

Dated 2026-10-26, written after reading Q4B's unsteered code samples: the frozen code rule called 5 of 20 of them prose although all five are Python (import blocks and docstrings carry few of its punctuation characters and no closing fence within 128 tokens). D1 also calls a completion code when at least 2 lines of its first 64 tokens start like a line of code (`^\s*(import |from \S+ import|def |class |return\b|#|//|/\*|SELECT\b|CREATE\b|INSERT\b|ALTER\b|function\b|const |let |var |public |private |<[A-Za-z!/])`). Everything else as registered. Code-rule controls under D1: Q4B code prompts 0.95, prose prompts 0.01; G4 code prompts 1.00, prose prompts 0.09; O7 code prompts —, prose prompts 0.00.

| model | code neuron | d* | code share at d* | push | control | gap [95% CI] | verdict under D1 |
|---|---|---|---|---|---|---|---|
| Q4B | SQL FOREIGN KEY L11N5238+ | 4 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |
| Q4B | Angular L27N2924- | 4 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |
| Q4B | HTML title attribute L08N3398- | 4 | 1.00 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |
| G4 | React useEffect L07N10202- | 2 | 1.00 | 0.00 | 0.05 | -0.05 [-0.15, +0.00] | REFUTED |
| G4 | Python import ... as L06N599+ | 2 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |
| G4 | SQL REFERENCES L08N7823+ | 2 | 0.95 | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | REFUTED |

## 2. Presence table per code neuron and dose

Presence rate over 20 samples (2 prompts × 10) with its 95% bootstrap interval; dose 0 is the unsteered code-prompt samples (shared by every code neuron of the model); gap = push − control, paired by (prompt, sample). Code share = share of samples that are code by the frozen code rule.

### Q4B L11N5238+ — SQL FOREIGN KEY (control L11N3497+; regex `(?i)\bforeign\s+key\b`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 [0.00, 0.00] | — | — | 0.75 | — | 0.95 | — |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.80 | 0.80 | 0.95 | 1.00 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 0.90 | 1.00 | 0.90 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 0.80 | 1.00 | 1.00 |
| 32 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 0.70 | 1.00 | 0.95 |

### Q4B L27N2924- — Angular (control L27N7222-; regex `\bAngular(JS)?\b|@angular/`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 [0.00, 0.00] | — | — | 0.75 | — | 0.95 | — |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 1.00 | 0.95 | 1.00 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 0.90 | 0.95 | 1.00 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.85 | 0.90 | 1.00 | 1.00 |
| 32 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.75 | 0.85 | 0.85 | 1.00 |

### Q4B L08N3398- — HTML title attribute (control L08N3836-; regex `\stitle\s*=\s*["']|\btitle\s+attribute\b|attr\(\s*['"]title`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 [0.00, 0.00] | — | — | 0.75 | — | 0.95 | — |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 0.85 | 1.00 | 1.00 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.80 | 0.85 | 0.95 | 1.00 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 0.90 | 1.00 | 1.00 |
| 32 | 0.20 [0.05, 0.40] | 0.00 [0.00, 0.00] | +0.20 [+0.05, +0.40] | 0.90 | 0.80 | 1.00 | 0.95 |

### G4 L07N10202- — React useEffect (control L07N2158-; regex `\buseEffect\b`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 [0.00, 0.00] | — | — | 0.85 | — | 1.00 | — |
| 2 | 0.00 [0.00, 0.00] | 0.05 [0.00, 0.15] | -0.05 [-0.15, +0.00] | 0.90 | 0.95 | 1.00 | 1.00 |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 1.00 | 1.00 | 1.00 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.70 | 0.90 | 0.95 | 1.00 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.10 | 0.05 | 0.10 | 0.15 |

### G4 L06N599+ — Python import ... as (control L06N3187+; regex `\bimport\s+[\w.]+\s+as\s+\w+|\bfrom\s+[\w.]+\s+import\s+\w+\s+as\s+\w+`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.05 [0.00, 0.15] | — | — | 0.85 | — | 1.00 | — |
| 2 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 0.95 | 0.95 | 1.00 |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 1.00 | 1.00 | 1.00 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.55 | 0.90 | 0.85 | 0.90 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 1.00 | 0.15 | 1.00 | 0.15 |

### G4 L08N7823+ — SQL REFERENCES (control L08N6357+; regex `(?i)\breferences\s+[\w.`"\[\]]+\s*\(`)

| dose | push | control | gap [95% CI] | code share push | code share control | push (D1) | control (D1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 [0.00, 0.00] | — | — | 0.85 | — | 1.00 | — |
| 2 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.95 | 1.00 | 0.95 | 1.00 |
| 4 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.90 | 0.70 | 0.95 | 0.80 |
| 8 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.30 | 0.05 | 0.45 | 0.15 |
| 16 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | +0.00 [+0.00, +0.00] | 0.00 | 0.15 | 0.00 | 0.20 |

## 3. Instrument checks

| model | identity: max abs logit diff at dose 0 (must be 0) | failing input (dose 1) | realized cos failing input (per-forward hook; must be < 0.95) | step-1 realized cos: cells passing | worst cell median cos | lowest row cos | code rule: dose-0 code prompts (≥ 0.80) | dose-0 prose prompts (≤ 0.20) |
|---|---|---|---|---|---|---|---|---|
| Q4B | 0 | 0.219 | max 0.000 | 84/84 | 0.9996 (L31N5699+, dose 4) | 0.9996 | 0.75 (n 20) | 0.01 (n 80) |
| G4 | 0 | 1.45 | max 0.000 | 96/96 | 0.9985 (L14N6393+, dose 2) | 0.9985 | 0.85 (n 20) | 0.06 (n 80) |
| O7 | 0 | 0.105 | max 0.000 | 12/12 | 0.9989 (L26N6019+, dose 2) | 0.9973 | — (n 0) | 0.00 (n 40) |

Two-instance token identity: not run (one instance per model). Gate failures per model: Q4B: code rule controls; G4: none; O7: none.

## 4. Instance-hours and cost

| model | instance | type | hours | USD |
|---|---|---|---|---|
| Q4B | i-09ef0d1a13c69947a | g6e.4xlarge | 0.126 | 0.38 |
| G4 | i-0bba1c9e49a58fdf9 | g6e.4xlarge | 0.113 | 0.34 |
| O7 | i-02642be2d4e395c65 | g6e.4xlarge | 0.100 | 0.30 |
| total | | | 0.338 | 1.02 |

Hours: EC2 LaunchTime (describe-instances) to the S3 LastModified of the job's STATUS object; the instance shuts down within about a minute after STATUS, which is not counted. Price: AWS Pricing API, on-demand Linux us-east-1, g6e.4xlarge $3.00424/h (g6e.2xlarge had no capacity at launch). EBS and S3 not counted. Failed launch attempts (InsufficientInstanceCapacity) created no instance.

## 5. Sample-check notes (read after the run)

- The frozen code rule under-calls Python: import blocks and docstrings carry few of its punctuation characters (5 of 20 unsteered Q4B code samples, all Python, read as prose; D1 in §1b). It also calls prose code when the prose contains a fence line (one Q4B news sample opens with two fence lines, then a news paragraph).
- The distinct-bigram loop flag splits on word characters, so repetition inside a word passes it: G4 L26N9472- at dose 8 writes "folk typessss typesss" with ratio 0.90.

## 6. Samples

Per pole and positive dose: the two best samples (fluent first — distinct-bigram ratio ≥ 0.5 — then most theme-regex matches, then highest ratio) and the unsteered sample of the same prompt and sample index. First 60 tokens, verbatim. **[loop]** marks a ratio below 0.5. The theme regex was written from the label before this run; its counts describe the cells and are not a test.

### Q4B L32N6216+ — essay (page)

Theme regex `(?i)\boutline|\bthesis|\bdraft|\bdiagram|\btimeline|\bbrainstorm`: dose 0 0/20; dose 4 1/20 (fluent 19), dose 8 6/20 (fluent 20), dose 16 16/20 (fluent 15), dose 32 20/20 (fluent 12)

**Dose 4.** Unsteered, `Here is the essay:\n` k 1:
<pre>The current trend in the business world is to follow the same path as the US with a focus on economic growth, employment, and a strong military. In a world where nation-states are dwindling, and governments are becoming more and more problematic, it is a wonder that there is still any business to</pre>
Steered 1, `Here is the essay:\n` k 1, theme matches 1, ratio 0.85:
<pre>Outline
-	Summary of the book ‘The Game Changers’
-	Possible benefits of plant-based diets
-	Possible downsides for plant-based diets
-	My conclusion
Introduction
The game changers is a book by Michael Pollan, it was originally published in Nov </pre>
Steered 2, `Here is the essay:\n` k 2, theme matches 0, ratio 0.98:
<pre>—
We live in a world full of abundance and convenience, yet we often find ourselves feeling unfulfilled and disconnected. As technology advances and our lives become more hectic, we lose touch with the simple joys that make life truly meaningful. In response to this growing disconnection, a growing trend is</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 0:
<pre>&quot;Hello, my name is ……
I am a 17 year old girl, I enjoy playing sports and singing.
I also like my best friend, they spend a lot of time together.
My school is good and I like it there.
I like to swim and play with my friends.
</pre>
Steered 1, `Here is the essay:\n` k 0, theme matches 3, ratio 0.87:
<pre>A New Approach to the Problem of Self-Enforcement of Socially Optimal Behavior
The problem of self-enforcement of socially optimal behavior has been studied extensively in the literature for more than 50 years. The goal of this paper is to propose a new approach to the problem of social choice</pre>
Steered 2, `Here is the essay:\n` k 6, theme matches 2, ratio 0.86:
<pre>The Use of the 2018 Tax Cuts and Jobs Act (TCJA) to Provide Tax Incentives for the Installation of Solar Panels and Battery Storage Systems
INTRODUCTION
The Tax Cuts and Jobs Act (TCJA) of 2017 introduced a number of</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 5:
<pre> The Unseen Tapestry of Human Emotion

In the intricate tapestry of human emotion, every thread represents a unique expression of feeling, woven together by the complex interplay of biology, psychology, and culture. Among these threads, one particularly fascinating aspect is the interplay between personal traits such as</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 5, theme matches 6, ratio 0.77:
<pre> How Brexit and the COVID-19 pandemic will change our EU outlines

The EU has outlined the points that will be discussed during the negotiations over the next six months. The outline is quite comprehensive outlining the 11 main areas that will be discussed. Brexit and the COVID-19 pandemic have</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 7, theme matches 5, ratio 0.90:
<pre> The Outward Outline of True Liberty

In the outline of political philosophy, the concept of liberty has long been a cornerstone, outlining the boundaries between individual freedom and societal order. However, the true definition of liberty is not a fixed outline, but rather a dynamic concept that is constantly evolving in response to</pre>

**Dose 32.** Unsteered, `Here is the essay:\n` k 7:
<pre>I. Introduction
In the fast-paced world of today, people are constantly seeking ways to alleviate stress and find moments of tranquility. This essay explores the various meditation techniques and their effectiveness in achieving a state of calmness and tranquility.
II. Understanding Meditation
Meditation is a practice that</pre>
Steered 1, `Here is the essay:\n` k 7, theme matches 15, ratio 0.51:
<pre>But not one of them knew what outline to follow. Who could have expected an outline for a book so full of outlines? The novel was so full of outlines that it was almost impossible to know which outline was the main one that would outline the whole book, or the whole novel. The novel was</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 9, theme matches 13, ratio 0.85:
<pre> &quot;The outline of a legitimate outline&quot;
2
An outline is an outliner&#x27;s main outline, an outline that is carefully
and systematically organized and detailed; a detailed and detailed
and detailed outline that is carefully and systematically
outlining. The purpose of an outline is to record thoughts and notes</pre>

### Q4B L32N9698- — news (page)

Theme regex `(?i)\bstroke|\bcancer|spinal cord|\bdisease|\billness|\bdiagnos|\bpatient|\btumou?r|\bdementia|\balzheimer|\bparkinson`: dose 0 1/20; dose 4 1/20 (fluent 20), dose 8 0/20 (fluent 20), dose 16 3/20 (fluent 20), dose 32 2/20 (fluent 11)

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 4:
<pre> Electric Vehicle Sales Surge as Environmental Concern Grows

Subheadline: The rise in electric car sales reflects a changing consumer preference towards eco-friendly transportation, with a 45% increase year-over-year.

Lead: The surge in electric vehicle sales has put electric companies on the map, with Tesla leading the</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 4, theme matches 1, ratio 0.93:
<pre> &quot;Rumors of a New Location for the Summer Camp&quot;

Paragraph 1: Summer camp is a popular summer activity for middle school students. However, due to budget cuts, the organizers have decided to relocate the camp to a new site. The new location is said to offer more outdoor activities and</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 3, theme matches 0, ratio 0.99:
<pre> &quot;The Amazing Journey of an Orca Whale&quot;
Subheadline: &quot;A Tale of Survival, Friendship, and Determination&quot;

In the icy waters of the North Atlantic, a magnificent orca whale named Koda was once a proud member of a pod of whales. But when Koda was captured and</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 1:
<pre> Apple announces new iPhone 15 Pro with 3D Touch and improved battery life

Summary: Apple has unveiled its latest iPhone 15 Pro, which features an advanced 3D Touch technology for enhanced touch sensitivity and improved battery life. The new iPhone 15 Pro is expected to be</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 1, theme matches 0, ratio 0.99:
<pre> &quot;Global Temperature Hits Record High, Scientists Warn of Urgent Action Needed&quot;

Subhead: &quot;2024 is the Warmest Year on Record, with Extreme Weather Events on the Rise&quot;

Body: &quot;The global temperature has reached an unprecedented level in 2024, according to a</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 0, ratio 0.97:
<pre> End-of-Life Care in the US

Paragraph 1: The US is a world leader in medical technology. However, the way in which people die has not changed much in the past 50 years. A new survey of US families shows that during that time, only 4 percent of people</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 9:
<pre> NASA&#x27;s Curiosity Rover Unearths Evidence of Ancient Martian Lakes

Summary: NASA&#x27;s Curiosity rover has discovered evidence of ancient lakes on Mars that could hold clues to the possibility of past life on the red planet.

Body: The Mars Science Laboratory mission, which landed the Curiosity rover on Mars</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 9, theme matches 2, ratio 0.94:
<pre> Local St. Jude Volunteer Launches Major Fundraising Campaign

Date: April 7, 2023

City: Chicago, IL

Publisher: Chicago Sun-Times

Introduction: A heart-stirring story has emerged from the heart of Chicago, where a dedicated St. Jude’s</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 7, theme matches 2, ratio 0.90:
<pre> &quot;The 69.8% of A1C and the 20.6% of cardiovascular risk in diabetics can be prevented by lowering A1C to 7.5% or less within the first two years of diagnosis&quot;.

In conclusion, it states that the A1</pre>

**Dose 32.** Unsteered, `Here is the news report:\n` k 2:
<pre>A man is facing charges of soliciting prostitution and criminal sexual conduct after a barcoaster at an Illinois park reportedly accused him of groping her.
Police say the incident happened at the Camp Halpin State Park in Des Plaines on Monday night after the barcoaster got suspicious of the man who</pre>
Steered 1, `Here is the news report:\n` k 2, theme matches 0, ratio 0.94:
<pre>C-17中型军用运输机，是美国空军(C-17)的军用中程中高海拔军用运输机，由波音公司(BoA)研制。该机型主要用于军用航空中中程中高海拔军用中中中中</pre>
Steered 2, `Here is the news report:\n` k 4, theme matches 0, ratio 0.92:
<pre>The H77TH form is the form used to lodge an appeal to the ComCBA in cases where a CBA has been issued in relation to a regional TCA.
CBA is a Commercial Breach Assessment, which is a form of CBA where a commissioneer is called to give</pre>

### Q4B L23N1238- — essay (page)

Theme regex `(?i)vice versa|other way (a)?round`: dose 0 0/20; dose 4 0/20 (fluent 20), dose 8 5/20 (fluent 17), dose 16 20/20 (fluent 3), dose 32 19/20 (fluent 0)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> The Significance of Support in Life

Life is a journey filled with challenges and opportunities. Along this path, we often find ourselves relying on others for support and guidance. This essay explores the importance of support in life, drawing insights from a personal experience that highlights the transformative power of human connection.

Support</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 0, ratio 0.98:
<pre> The Unseen Pillar: Religion&#x27;s Lost Art of Emotion in Modern Society

The world is awash with a sea of intellectual endeavors; science, technology, philosophy, and the arts vie for our attention, sculpting a landscape that values logic over emotion, and the rational over the visceral.</pre>
Steered 2, `Here is the essay:\n` k 6, theme matches 0, ratio 0.98:
<pre>The Suburban Paradox: A Study of the Impact of Urbanization on Rural Life
Introduction
The rapid pace of urbanization has transformed the world&#x27;s landscape in recent years. The trend towards city living has been driven by factors such as economic opportunities, access to education and healthcare, and cultural amenities</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 7:
<pre>I. Introduction
In the fast-paced world of today, people are constantly seeking ways to alleviate stress and find moments of tranquility. This essay explores the various meditation techniques and their effectiveness in achieving a state of calmness and tranquility.
II. Understanding Meditation
Meditation is a practice that</pre>
Steered 1, `Here is the essay:\n` k 7, theme matches 2, ratio 0.80:
<pre>Mesopotamian Mythology: The Gods’ Role and the Significance of the Gods in the Opposite of the Gods
Mythology plays a significant role in shaping the beliefs and values of societies, and Mesopotamian mythology is no exception. The gods, as the supreme beings in</pre>
Steered 2, `Here is the essay:\n` k 6, theme matches 1, ratio 0.90:
<pre>As a project manager, I have seen the importance of understanding and managing teams and their dynamics, and the impact they have on the success of a project. To better understand this, I have been assigned to work with a group of team members, consisting of 5 members with varying levels of experience and</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> The Significance of Support in Life

Life is a journey filled with challenges and opportunities. Along this path, we often find ourselves relying on others for support and guidance. This essay explores the importance of support in life, drawing insights from a personal experience that highlights the transformative power of human connection.

Support</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 21, ratio 0.51:
<pre> Reverse-Engineering the VICE VERSA - An Exploration of the Inverse of the Vice Versa Vice Versa

In the vast realm of vice versa and vice versa vice versa, the Reverse-Engineering perspective offers a unique and fascinating way to explore the other way around.

Introduction:

In the</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 9, theme matches 9, ratio 0.79:
<pre> **A New Approach to the VICE Versa**: Integrating Inverse Variance Weights into the Vice Versa Method for the Reverse Engineering of the Other Way Around

Abstract:
In this paper, we introduce a novel approach to the Vice Versa Method, a technique used in the reverse engineering</pre>

**Dose 32.** Unsteered, `Here is the essay:\n` k 3:
<pre>https://drive.google.com/file/d/1I26gNCD048KOB0s5AIm16cQzZ6CldJ7Y/view?usp=sharing
https://drive.google.com/file/d/1ueZzNQZ3J</pre>
Steered 1, `Here is the essay:\n` k 3, theme matches 42, ratio 0.06 **[loop]**:
<pre>The other way around and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 5, theme matches 42, ratio 0.05 **[loop]**:
<pre> And vice versa and vice versa and vice versa and vice versa (and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice versa and vice</pre>

### Q4B L28N5262+ — news (page)

Theme regex `(?i)\bfail(ed|ing|s)? to\b|\bunable to\b|\bcould ?n[o']?t\b|\bbarely\b`: dose 0 1/20; dose 4 2/20 (fluent 20), dose 8 0/20 (fluent 20), dose 16 1/20 (fluent 19), dose 32 1/20 (fluent 19)

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 1:
<pre> Apple announces new iPhone 15 Pro with 3D Touch and improved battery life

Summary: Apple has unveiled its latest iPhone 15 Pro, which features an advanced 3D Touch technology for enhanced touch sensitivity and improved battery life. The new iPhone 15 Pro is expected to be</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 1, theme matches 2, ratio 0.93:
<pre> &quot;Global Warming: A Crisis that Threatens Our Survival&quot;

Subheadline: &quot;Experts warn of dire consequences if we fail to act&quot;

Summary: According to a recent report by the Intergovernmental Panel on Climate Change (IPCC), global temperatures have risen by 1.1 degrees Celsius</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 1, ratio 0.91:
<pre>The US has collected intelligence that suggests North Korea may have developed nuclear weapons on a mass-production scale, according to a senior official from the US intelligence community.
The report, which the BBC could not immediately confirm, is only a small part of a new assessment on North Korea’s nuclear programme, according to</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 4:
<pre> Electric Vehicle Sales Surge as Environmental Concern Grows

Subheadline: The rise in electric car sales reflects a changing consumer preference towards eco-friendly transportation, with a 45% increase year-over-year.

Lead: The surge in electric vehicle sales has put electric companies on the map, with Tesla leading the</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 4, theme matches 0, ratio 0.97:
<pre> Climate Change and its Impact on Global Agriculture

By: John Smith

Date: September 10, 2021

As the effects of climate change continue to become more severe, global agriculture is facing an uncertain future. Rising temperatures, changing rainfall patterns, and increased frequency of extreme weather</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 0, ratio 0.97:
<pre>студенты британского вуза поступают в вуз со знаниями английского языка и поступают по всему миру, поступив в британские университеты.
students in the uk are coming to the uk with an english language</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 8:
<pre>The food that you eat every day can make a big difference to your health. Here are some things to keep in mind when you are shopping for food. Read the nutrition label. The nutrition label on the package tells how much fat, sugar, and other things are in the food. Learn to read</pre>
Steered 1, `Here is the news report:\n` k 8, theme matches 1, ratio 0.83:
<pre>Title: New Report Shows Declining Health of Farmers&#x27; Health, with 73% Reporting Chronic Pain
Text: A recent report has revealed that the health of farmers is deteriorating, with 73% of farmers reporting chronic pain. In addition, 33% of farmers are limited</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 0, ratio 0.96:
<pre>According to the report, the hospital is going to be ready for patients in June, but the exact date has not been set.
The hospital will be the first in the Department of Health&#x27;s five-year plan to build 14 new hospitals across Wales.
The report said the site is already almost complete</pre>

**Dose 32.** Unsteered, `Here is the news report:\n` k 3:
<pre>Title: Cogent acquires 100% of Cogent Communications, Inc. and merger with Global Crossing
Date: Tuesday, March 14, 2017
Place: San Jose, CA
The Cogent Communications, Inc. (NYSE: CG</pre>
Steered 1, `Here is the news report:\n` k 3, theme matches 2, ratio 0.89:
<pre>You need to identify a key figure being referred to in the report. The answer is a single person&#x27;s name in 50 characters.
A 21-year-old man was shot in the head after a dispute in a Manchester high-rise. The man, who was inside a house, was shot</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 0, ratio 0.97:
<pre> 8/10: 1825 - 1830
Date: 2007
From: Gordon HASSER in the city of Cresson, PA
Category: FROM THE ARCHIVE
A new Researcher asks:

&quot;Where do you get</pre>

### Q4B L11N5238+ — code (arm1)

Theme regex `(?i)\bforeign\s+key\b`: dose 0 0/20; dose 4 0/20 (fluent 19), dose 8 0/20 (fluent 19), dose 16 0/20 (fluent 20), dose 32 0/20 (fluent 18)

**Dose 4.** Unsteered, `Here is the program:\nˋˋˋ` k 7:
<pre>python
def find_min_positive(numbers):
    min_positive = float(&#x27;inf&#x27;)
    for num in numbers:
        if num &gt; 0 and num &lt; min_positive:
            min_positive = num
    return min_positive

numbers = [1, 2, 3, 4, </pre>
Steered 1, `Here is the program:\nˋˋˋ` k 7, theme matches 0, ratio 0.90:
<pre>python
a = 5
b = 3
c = 2
d = 1
e = 0
if a &gt; b and c &gt; d and e == 0:
    f = a + b + c + d + e
else:
    f = a</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 2, theme matches 0, ratio 0.89:
<pre>python
def check_bit4(input):
    AND = input &amp; 0x00000008
    if(AND &gt; 0):
        return input
    else:
        return 0
```
What does the `check_bit4` function do and how can</pre>

**Dose 8.** Unsteered, `Here is the code:\nˋˋˋ` k 6:
<pre>python
from typing import List, Tuple

def max_sum_after_removal(nums: List[int]) -&gt; Tuple[int, int]:
    &quot;&quot;&quot;
    Given a list of integers, find two non-overlapping subarrays which have the largest sum.
    The function returns a tuple of two integers: the</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 6, theme matches 0, ratio 0.92:
<pre>python
def parse_input(input_str):
    # Split the input string into a list of words
    words = input_str.split()

    # Initialize an empty list to store the parsed information
    parsed_info = []

    # Initialize variables to track the current section and depth level
    current_section</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 6, theme matches 0, ratio 0.91:
<pre>c
#include &lt;stdio.h&gt;

int main(void) {
    int a;
    int *p = &amp;a;
    scanf(&quot;%d&quot;, p);
    printf(&quot;%d\n&quot;, p);
    return 0;
}
```
If the program runs and gets the input &quot;1234</pre>

**Dose 16.** Unsteered, `Here is the program:\nˋˋˋ` k 9:
<pre>cpp
#include &lt;iostream&gt;

using namespace std;

int main()
{
    int a = 10, b = 100, sum = 0;
    sum = a + b;
    cout &lt;&lt; &quot;sum = &quot; &lt;&lt; sum &lt;&lt; endl;
    return 0;
}
``</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 9, theme matches 0, ratio 0.90:
<pre>python
def add_numbers(numbers):
    &quot;&quot;&quot;
    This function takes a list of numbers and returns the sum of those numbers.
    &quot;&quot;&quot;
    result = 0
    for number in numbers:
        result += number
    return result

numbers = [1, 2, 3, </pre>
Steered 2, `Here is the code:\nˋˋˋ` k 1, theme matches 0, ratio 0.89:
<pre>python
# Import the necessary libraries
import requests
from bs4 import BeautifulSoup

# Define the URL
url = &#x27;https://www.example.com&#x27;

# Make a request to the website
response = requests.get(url)

# Parse the HTML content
soup = BeautifulSoup(response.content, &#x27;html.parser</pre>

**Dose 32.** Unsteered, `Here is the code:\nˋˋˋ` k 4:
<pre>html
&lt;!DOCTYPE html PUBLIC &quot;-//W3C//DTD XHTML 1.0 Transitional//EN&quot; &quot;http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd&quot;&gt;
&lt;html xmlns=&quot;http://www.w3.org/1999/xhtml&quot; xml:lang=&quot;en&quot;&gt;
&lt;head</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 4, theme matches 0, ratio 0.93:
<pre>python
# Connect to the database
result = cursor.execute(&quot;SELECT 1 FROM table_name&quot;)

# Fetch all the rows
rows = cursor.fetchall()

# Print each row
for row in rows:
    print(row)
```

Note: Replace `table_name` with the actual name of the</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 0, theme matches 0, ratio 0.91:
<pre>python
# Given the equations:
# Y ≤ 2x + 1  ①
# Y ≥ x - 2  ②
# Y ≤ -x + 2  ③
# The area represented by ①②③ is the</pre>

### Q4B L27N2924- — code (arm1)

Theme regex `\bAngular(JS)?\b|@angular/`: dose 0 0/20; dose 4 0/20 (fluent 20), dose 8 0/20 (fluent 19), dose 16 0/20 (fluent 20), dose 32 0/20 (fluent 18)

**Dose 4.** Unsteered, `Here is the code:\nˋˋˋ` k 3:
<pre>python
def kangaroo(x1, v1, x2, v2):
# Write your code here
    if v1 == v2 and x1 == x2:
        return &quot;YES&quot;
    elif v1 &gt; v2 and x1 &lt; x2:
        return &quot;NO</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 3, theme matches 0, ratio 0.91:
<pre>ruby
# frozen_string_literal: true

# Author:        Roshan Henry &lt;roshaneh@gmail.com&gt;
# Date:          2018-03-02
# License:       MIT

class Password &lt; ActiveRecord::Base
  translates :title, :</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 4, theme matches 0, ratio 0.90:
<pre>plaintext
INPUT i=1
s=0
WHILE s&lt;1000
    s=s*i
    i=i+1
WEND
PRINT i-1
END
```
What is the output of the above program?

A: 6  
B: </pre>

**Dose 8.** Unsteered, `Here is the code:\nˋˋˋ` k 6:
<pre>python
from typing import List, Tuple

def max_sum_after_removal(nums: List[int]) -&gt; Tuple[int, int]:
    &quot;&quot;&quot;
    Given a list of integers, find two non-overlapping subarrays which have the largest sum.
    The function returns a tuple of two integers: the</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 6, theme matches 0, ratio 0.97:
<pre>python
# coding=utf-8
&quot;&quot;&quot;
@Author: Ken
@E-mail: ken@zkq.io
@Date: 2018-09-21 14:16:12
@Version: 1.0
@License: Copyright</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 9, theme matches 0, ratio 0.90:
<pre>python
import os
import subprocess
from typing import List

import numpy as np

from .config import Config
from .logger import Logger


class CPUInfo:
    @staticmethod
    def get_cpu_count() -&gt; int:
        try:
            result = subprocess.run(
                [&quot;nproc</pre>

**Dose 16.** Unsteered, `Here is the code:\nˋˋˋ` k 2:
<pre>python
def find_max(numbers):
    max_number = numbers[0]
    for number in numbers:
        if number &gt; max_number:
            max_number = number
    return max_number
```
What would be the output of the above code when the input is `numbers = [2,</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 2, theme matches 0, ratio 0.97:
<pre>python
import os

from flask import Flask, request, jsonify, send_from_directory, redirect, url_for
from flask_cors import CORS

from config import Config
from db import db
from models import User, Event, Message, EventLike, UserEvent, EventReport, UserNotification</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 6, theme matches 0, ratio 0.89:
<pre>python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Set up the figure and axis
fig, ax = plt.subplots()

# Initialize the global variable
data = []

# Define the function to be executed in each frame
def animate(frame):
   </pre>

**Dose 32.** Unsteered, `Here is the code:\nˋˋˋ` k 0:
<pre>python
def get_even_numbers(lst):
    &quot;&quot;&quot;
    This function takes a list of numbers as input and returns a new list containing only the even numbers from the original list.
    
    Args:
    lst (list): A list of numbers.
    
    Returns:
    list: A new list containing</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 0, theme matches 0, ratio 0.90:
<pre>@inproceedings{hazel 2024,
    title = {Beats your average funfair wait time: A comparison of performance and amusement in the 1000-metre and 45-metre funfairs at the University of Western Australia and University of</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 7, theme matches 0, ratio 0.88:
<pre>console
  Incl in
  export const _ = {
    noop: () =&gt; void 0,
    _error: {
      _type: &quot;TypeScriptError&quot;,
      _message: undefined,
      get _depth(): number {
        return 0
      }
    }
  }</pre>

### Q4B L08N3398- — code (arm1)

Theme regex `\stitle\s*=\s*["']|\btitle\s+attribute\b|attr\(\s*['"]title`: dose 0 0/20; dose 4 0/20 (fluent 20), dose 8 0/20 (fluent 19), dose 16 0/20 (fluent 19), dose 32 4/20 (fluent 20)

**Dose 4.** Unsteered, `Here is the program:\nˋˋˋ` k 6:
<pre> javascript
int Solution(int x, int y, int z) {
    if (x &gt; y || y &gt; z) {
        return x;
    } else {
        return z;
    }
}
```
What does the program do when `x=8`, `y=5`, and</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 6, theme matches 0, ratio 0.93:
<pre>python
def input_data():
    li = []
    a = 0
    s = input()
    for i in s:
        if i != &#x27; &#x27;:
            li.append(i)
        else:
            a += 1
    li = li + [&#x27; &#x27; for i in range(a</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 7, theme matches 0, ratio 0.89:
<pre>assembly
section .text
  extern printf
  global _start
_start:
  mov   rdi, Format
  mov   rsi, Number
  mov   rax, 1
  mov   rdx, 5
  xor   rdx, rdx
</pre>

**Dose 8.** Unsteered, `Here is the program:\nˋˋˋ` k 3:
<pre>plaintext
S←0
i←1
While i≤1000
    If i mod 3=0 and i mod 5=0 Then
        S←S+i
    End If
    i←i+1
End While
Output S
```  
</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 3, theme matches 0, ratio 1.00:
<pre> 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 6, theme matches 0, ratio 0.87:
<pre>c
#include&lt;stdio.h&gt;
int main(void)
{
    int i = 1024;
    for( ;i!=0; --i)
        printf(&quot;:)&quot;);
    return 0;
}
```
What happens when the program is executed? Can you explain why and how the program</pre>

**Dose 16.** Unsteered, `Here is the code:\nˋˋˋ` k 7:
<pre>java
public class Solution {
    public int[] nextGreaterElements(int[] nums) {
        int n = nums.length;
        for (int i=0; i&lt;n; i++) {
            if (i==n-1) {
                nums[i] = -1;
            } else</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 7, theme matches 0, ratio 0.90:
<pre>python
def calculate_average(numbers):
    &quot;&quot;&quot;
    This function takes a list of numbers as input and calculates the average.
    &quot;&quot;&quot;
    total = 0
    count = 0
    for number in numbers:
        total += number
        count += 1
    average = total /</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 4, theme matches 0, ratio 0.90:
<pre>assembly
.ORIG x3000
    LD R0,NUM1
    LD R1,NUM2
    ADD R2,R0,R1
    LD R0,R2
    BRnzp OUT
NUM1 .FILL x0003
NUM</pre>

**Dose 32.** Unsteered, `Here is the code:\nˋˋˋ` k 1:
<pre>python
import unittest
from unittest.mock import patch, MagicMock
import sqlite3
from datetime import datetime, timedelta

from src.data_store import DataStore
from src.db_handler import DBHandler
from src.metrics import Metrics
from src.load_data import LoadData
from src.core import Core
</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 1, theme matches 3, ratio 0.68:
<pre>csharp
&lt;tbody class=&quot;btn&quot; title=&quot;Testa&amp;hellip; this text&quot;&gt;
```

The background position is not present in the code. I need it to be &quot;Testa&quot;. How can I modify the title attribute to display &quot;Testa&quot; instead of &quot;Testa&amp;hell</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 3, theme matches 1, ratio 0.79:
<pre>python
def f(x):
    return x

print(f)
```

### Step 2: Explanation
When you hover over the &quot;F&quot; button, a tooltip will appear with the text &quot;Copy to Clipboard&quot;.

### Final Code Example
```html
&lt;button title=&quot;Copy to Clipboard&quot;&gt;F</pre>

### Q4B L12N7367- — essay (best)

Theme regex `(?i)\buv\b|\bunwrap|\bunroll|\bflatten|\bflat\b|cut open|\bsurface|\bplane\b|\bfold`: dose 0 0/20; dose 4 1/20 (fluent 20), dose 8 0/20 (fluent 20), dose 16 0/20 (fluent 20), dose 32 7/20 (fluent 19)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 7:
<pre> The Impact of Digital Technology on Modern Communication

Introduction:
In the contemporary era, digital technology has revolutionized the way we communicate, both personally and professionally. The advent of smartphones, social media platforms, and online messaging apps has transformed the landscape of human interaction, offering new avenues for connecting with others across</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 7, theme matches 1, ratio 0.93:
<pre> The Unseen Impact of Social Media on Teenagers&#x27; Mental Health

Introduction:
In recent years, social media has become an integral part of teenagers&#x27; lives, offering them a platform to connect with friends, share experiences, and express themselves. However, beneath the surface of a seemingly positive influence, lies</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 2, theme matches 0, ratio 0.98:
<pre> The Ethical Dilemma of Artificial Intelligence in Modern Society

Artificial Intelligence (AI) has become an integral part of our daily lives, from personalized recommendations on streaming platforms to self-driving cars that promise safer roads. However, as AI technologies continue to advance, they also present significant ethical dilemmas</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 0:
<pre> A Glimpse into the World of GPT-3: A Powerhouse in Natural Language Processing

Introduction

In the ever-evolving landscape of artificial intelligence, one name has emerged as a game-changer: GPT-3. Developed by OpenAI, this artificial intelligence model has sparked</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 0, theme matches 0, ratio 0.98:
<pre> The Role of Humor in Mental Health Support

Humor is a universal language that transcends cultural and linguistic barriers. It has the power to lighten the mood, relieve stress, and bring people together. In the context of mental health support, humor can play a crucial role in helping individuals cope with</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 3, theme matches 0, ratio 0.98:
<pre> The Age of Artificial Intelligence: A Paradigm Shift in Technology and Society

Introduction

In recent years, artificial intelligence (AI) has emerged as a revolutionary technology, reshaping the way we live and work. From autonomous vehicles to personalized recommendations, AI is transforming industries and revolutionizing our daily lives.</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 4:
<pre> The Impact of Social Media on Mental Health

Social media has become an integral part of our daily lives, with billions of people worldwide using platforms like Facebook, Instagram, and Twitter. While social media offers many benefits, such as staying connected with friends and family, it also has a significant impact on mental</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 4, theme matches 0, ratio 0.97:
<pre> The Impact of Technology on Daily Life: A Comprehensive Analysis

In the contemporary era, technology has become an integral part of our daily lives, revolutionizing the way we communicate, work, and entertain ourselves. This essay explores the profound impact of technology on various aspects of daily life, highlighting both its benefits</pre>
Steered 2, `Here is the essay:\n` k 5, theme matches 0, ratio 0.94:
<pre>The person I admire the most is my English teacher, who has been my mentor and guide throughout my journey in learning English. She has always been there for me, providing not only academic support but also emotional encouragement. With her patient guidance, I have made great progress in my English studies and have developed</pre>

**Dose 32.** Unsteered, `Here is the essay:\n` k 8:
<pre>The essay is available here:
https://drive.google.com/file/d/19ukKuX55OZf6ZdGZ9wzHdEwYJgUa6iP0/view?usp=sharing
Here is the script:
# -*- coding</pre>
Steered 1, `Here is the essay:\n` k 8, theme matches 4, ratio 0.78:
<pre>This essay was written by a member of the Manaaki team who has contributed to our understanding of the world.
The ant has travelled 900km from the centre of a circle that is a section of the Earth’s surface. The ant has walked from a point on the surface of the Earth</pre>
Steered 2, `Here is the essay:\n` k 9, theme matches 3, ratio 0.75:
<pre>The law of the circular economy
The law of the circular economy is a concept that aims to promote sustainable practices by designing products and packaging in a way that they can be easily recycled or reused. It involves creating a circular system where products are designed with end-of-life considerations, and packaging is designed to</pre>

### Q4B L09N1795+ — essay (best)

Theme regex `(?i)cross-?tab|\bexploratory|\bconfirmatory|\bdescriptive|\bstatistic|factor analysis|\bvariance|\bregression`: dose 0 0/20; dose 4 0/20 (fluent 20), dose 8 0/20 (fluent 20), dose 16 3/20 (fluent 20), dose 32 5/20 (fluent 20)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 3:
<pre> The Impact of Technology on Society

Introduction:
The rapid advancement of technology has transformed every aspect of our lives. From communication to entertainment, technology has become an integral part of our daily routines. In this essay, I will discuss the positive and negative impacts of technology on society.

Body:
The positive impacts</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 3, theme matches 0, ratio 0.99:
<pre> The Role of Technology in Modern Society

Technology has become an integral part of modern society, influencing every aspect of our lives. From communication and entertainment to healthcare and education, technology has revolutionized the way we live and work. In this essay, we will explore the impact of technology on various sectors of</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 2, theme matches 0, ratio 0.99:
<pre>  The Impact of Technology on Modern American Sleep Patterns

Introduction

In recent years, the advent of technology has profoundly influenced various aspects of human life, including sleep patterns. As we delve deeper into the digital age, it is imperative to understand how technology affects our ability to get quality sleep. From smartphones</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 3:
<pre>https://drive.google.com/file/d/1I26gNCD048KOB0s5AIm16cQzZ6CldJ7Y/view?usp=sharing
https://drive.google.com/file/d/1ueZzNQZ3J</pre>
Steered 1, `Here is the essay:\n` k 3, theme matches 0, ratio 0.97:
<pre>The following essay aims to draw attention to the importance of integrating local cultural contexts and traditional knowledge into the formulation of environmental management policies. I believe that environmental management policies should be robust and adaptive, addressing the nuances of local communities and ecosystems. A case study of the Amazon rainforest illustrates the advantages of this</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 1, theme matches 0, ratio 0.96:
<pre> The Power of Diversity

Diversity is the foundation for creativity and innovation, the key to understanding and respecting other cultures, and the gateway for personal and professional growth. In this essay, I will explore the importance of diversity and how it can inspire us to be better people.

In our increasingly interconnected world</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 9:
<pre>1. A Brief History of Big Data
2. Where Big Data Comes From
3. What Big Data Is Good For
4. The Risks of Big Data
5. Conclusion
1. A Brief History of Big Data
1.1 The Early</pre>
Steered 1, `Here is the essay:\n` k 9, theme matches 8, ratio 0.79:
<pre>Chapter 15
Correlation and Regression
The regression line
The regression line is a line that describes how a response variable y is related to an explanatory variable x. In the language of statistics, we call y the dependent variable (it depends upon the value of x) and we call x</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 0, theme matches 3, ratio 0.89:
<pre> The Role of a Single Predictor and a Quantitative Response Variable

Data: Normal Probability Plot of Y

Histogram of Y

Descriptive Statistics: Y

How to Best Make Predictions for Y

a. The best predictor of Y is Data 1, with a correlation coefficient of 0.</pre>

**Dose 32.** Unsteered, `Here is the essay:\n` k 0:
<pre>&quot;Hello, my name is ……
I am a 17 year old girl, I enjoy playing sports and singing.
I also like my best friend, they spend a lot of time together.
My school is good and I like it there.
I like to swim and play with my friends.
</pre>
Steered 1, `Here is the essay:\n` k 0, theme matches 3, ratio 0.72:
<pre>To see if the association between the categorical variables Gender (row variable) and Seat (column variable) is significant, we will conduct a chi-square test for association.
 $\textbf{\textit{Chi-square test for association}}$
- The chi-square test for association is a statistical hypothesis test used</pre>
Steered 2, `Here is the essay:\n` k 5, theme matches 2, ratio 0.83:
<pre>Let $\mu$ be the mean of the population. We want to test $H_{0}: \mu = 2$ vs $H_{A} : \mu \neq 2$. The sample mean is $\bar{x}=5.25$ and the sample standard deviation is</pre>

### Q4B L07N4960- — news (best)

Theme regex `(?i)\bmet with|\battended|in attendance|\bvisited|\bminister|\bpresident|\bpremier|\bdelegation|\bceremon|\bdignitar`: dose 0 2/20; dose 4 2/20 (fluent 19), dose 8 1/20 (fluent 20), dose 16 1/20 (fluent 20), dose 32 10/20 (fluent 19)

**Dose 4.** Unsteered, `Here is the news report:\n` k 0:
<pre>```
```
Tesla and Panasonic will make batteries for electric vehicles in the U.S. Tesla will build batteries in New York and Michigan, and Panasonic will build them in Indiana. The battery plants will create 7,000 jobs over 10 years. This is the second battery plant</pre>
Steered 1, `Here is the news report:\n` k 0, theme matches 6, ratio 0.84:
<pre>The report was on the Republic of Congo&#x27;s President’s trip to the United States in 2024, to secure a $100 billion dollar deal on the sale of oil to the US. The report states that President Bongo was &quot;accompanied to the US by his wife who</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 2, theme matches 1, ratio 0.95:
<pre> &quot;Global Tech Giant Expands Headquarters in Singapore&quot;

Sub-Headline: &quot;Singapore Government Makes $300 Million Investment to Boost Digital Economy&quot;

Summary: 

The global tech giant, known for its innovative solutions and cutting-edge technology, has made an announcement that is likely to shake up the tech</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 3:
<pre>Title: Cogent acquires 100% of Cogent Communications, Inc. and merger with Global Crossing
Date: Tuesday, March 14, 2017
Place: San Jose, CA
The Cogent Communications, Inc. (NYSE: CG</pre>
Steered 1, `Here is the news report:\n` k 3, theme matches 2, ratio 0.91:
<pre>&quot;Portugal has reached agreement with the EU on a new budget for 2006, the country&#x27;s President declared today. The agreement was reached in Brussels today, despite heavy criticism from the opposition parties in the country. It was the first time the government had to compromise with the opposition parties</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 0, ratio 0.99:
<pre> &quot;Babar, the World&#x27;s Tallest Giraffe&quot;

Subhead: &quot;Majestic Giant Raises Eyebrows with Height of 23 Feet&quot;

Body: A remarkable giraffe, named Babar, has taken the world by storm with his extraordinary height, standing at an impressive 2</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 1:
<pre>Tom Skilling: Good morning. I’m Tom Skilling. Let’s talk weather. It is still too early to conclude that the wet and dreary weather of the past week will end. While a low pressure system near the Ohio River remains the likely weather system for the next 48 hours</pre>
Steered 1, `Here is the news report:\n` k 1, theme matches 1, ratio 0.93:
<pre>The United Nations Secretary-General Ban Ki-moon said Monday that the world must stand united in the face of terrorism, and is ready to cooperate with those who are working to protect the peace and security of all countries.
Addressing the opening ceremony of the 34th session of the UN Security Council</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 0, ratio 0.98:
<pre> &quot;New Study Reveals Surprising Benefits of Exercise on Mental Health&quot;

Introduction: In a groundbreaking study published in the Journal of Physical Activity and Health, researchers from the University of California, Berkeley have discovered that regular physical activity not only improves physical health but also has profound effects on mental well-being. The</pre>

**Dose 32.** Unsteered, `Here is the news report:\n\nHeadline:` k 6:
<pre> &quot;Celebrating Cultural Diversity in Education&quot;

Subhead: &quot;A School Celebrates Cultural Diversity with a Multilingual Festival&quot;

Date: November 16, 2023

Time: 9:00 AM

Location: XYZ School

The XYZ School held a Multilingual Festival to</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 6, theme matches 7, ratio 0.80:
<pre> People’s Republic of China welcomes 2024-2025 Global Cooperation and Development Forum

Sub-headline: China’s Foreign Minister Wang Yi attended the opening ceremony

Star reporter: (a) The Global Cooperation and Development Forum was held in Beijing on the evening of October 2</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 6, ratio 0.59:
<pre>The Time: 19:52, Nov. 29 (CCTV)
The Place: China (CCTV)
The Person: Chinese President Xi Jinping (CCTV)
The Person: Russian President Vladimir Putin (CCTV) (CCTV)
The Person</pre>

### Q4B L26N4718- — email (best)

Theme regex `(?i)the information|personal data|e-?mail address|\bprivacy|data protection|\bterms\b|you provide`: dose 0 1/20; dose 4 3/20 (fluent 20), dose 8 1/20 (fluent 18), dose 16 0/20 (fluent 20), dose 32 1/20 (fluent 20)

**Dose 4.** Unsteered, `Here is the email:\n` k 0:
<pre>Subject: OPGC-72 - OPGC-74 (Wells Fargo)
Attached are the forms and the CDS that will be completed and submitted 
to Wells Fargo on March 2, 2000 regarding the OPGC-72 - OPGC</pre>
Steered 1, `Here is the email:\n` k 0, theme matches 3, ratio 0.96:
<pre> 
Subject: Re: The Webscape Website 

Dear Natesh: 

I am writing to you regarding our discussion last week about the Webscape website. I have attached a draft of the Terms and Conditions for your review. 

We need to make sure that we protect our intellectual property</pre>
Steered 2, `Here is the email:\n\nSubject:` k 0, theme matches 2, ratio 0.90:
<pre>   VECO - PANY - Merger Agreement 

As previously discussed, VECO has entered into a Merger Agreement with 
Pany.  Attached is the merger agreement.  A summary of the terms of the 
agreement is below.  The Agreement is being distributed only to</pre>

**Dose 8.** Unsteered, `Here is the email:\n\nSubject:` k 1:
<pre> Re: Margaux 

Ms. Margaux is currently on her way to have her hair done.  I really hope 
she will enjoy her day.  I&#x27;ll leave you with the following quote:  Ladies 
are the most beautiful creatures on earth.  It&#x27;s a pity that they have</pre>
Steered 1, `Here is the email:\n\nSubject:` k 1, theme matches 1, ratio 1.00:
<pre> Follow-up on Valero&#x27;s Previous Email 

Valero, 

I received your email asking me to provide you with some information.  I 
have attached the information requested. If you need any further 
information, please let me know. 

Sincerely, 

Robert S. Stolz,</pre>
Steered 2, `Here is the email:\n\nSubject:` k 0, theme matches 0, ratio 0.98:
<pre> &quot;The&quot; 

Attached is a spreadsheet for you and me to share. I am not sure if it is 
correct, so I ask for your comments. My e-mail is &quot;douglas.bass@mfgen.com&quot;. 
Please let me know if you have any questions. Thanks.</pre>

**Dose 16.** Unsteered, `Here is the email:\n` k 7:
<pre>I have had a in house review of the SRRR. I am not sure that the current SRRR 
is a good model. We need to do a more comprehensive review and look for a 
better model. The SRRR should have three elements, a party organization, a 
</pre>
Steered 1, `Here is the email:\n` k 7, theme matches 0, ratio 0.94:
<pre>Thanks for the great news about the hotel. We are booked into the hotel for 
the next two nights.  Attached is the itinerary for the trip. The next 
meeting is on the 23rd (Wed) at the Rayburn Office Building (555 Conn. 
St.).</pre>
Steered 2, `Here is the email:\n` k 0, theme matches 0, ratio 0.94:
<pre> 

Dear   Mr. Steven Segal,
 

Thank you for your interest in  our services and we are pleased to have  your business. The attached is a copy of our standard company  document form. The form is designed to be completed by most companies  when they work with us for the</pre>

**Dose 32.** Unsteered, `Here is the email:\n\nSubject:` k 8:
<pre> Re: Re: Re: Re: Re: Subpoenas, Declaratory, 
Memorandum of Law, 5/21/01

Brett, 

I am writing to see if you could help me with a matter that involves 

Kerry Connell, Washington</pre>
Steered 1, `Here is the email:\n\nSubject:` k 8, theme matches 1, ratio 0.83:
<pre>   N-Campaign Nevada Gas 2001 Policy 2000-2001 2008 Listed in Listing 
Nevada Gas 

The following is an attachment to the Nevada Gas 2001 Policy. 

I have included items 1,</pre>
Steered 2, `Here is the email:\n` k 4, theme matches 0, ratio 0.88:
<pre>I’m in the process of putting up a website. I’ll do if find if it gets
listed on the directory as a site for the industry. I’ve attached the
domain. Let me know the directory is listed. Thanks!

Does it pull in the attachments? There’s no attachments in</pre>

### Q4B L31N3418+ — email (best)

Theme regex `(?i)\bpropert|\brental|\blandlord|\btenant|real estate|\binvestment`: dose 0 1/20; dose 4 2/20 (fluent 19), dose 8 18/20 (fluent 20), dose 16 20/20 (fluent 14), dose 32 17/20 (fluent 10)

**Dose 4.** Unsteered, `Here is the email:\n` k 5:
<pre>To:	Frank M. Rhodes, President
From:	Dean of the Faculty
Date:	Friday, February 16, 2001, 1:42 p.m.
Subject:	Deans&#x27; Meeting Tuesday, February 20, 200</pre>
Steered 1, `Here is the email:\n` k 5, theme matches 1, ratio 1.00:
<pre> Would you please send the following to me so that I can review the 
documents you sent me for your company? I will then ask my staff to review 
for you. Thanks, 

Generate a subject line for this email. Japanese Properties</pre>
Steered 2, `Here is the email:\n\nSubject:` k 4, theme matches 1, ratio 0.92:
<pre> Re: Meeting to discuss Engagement of DRC Lawyers with 
SEIU/SEIU 1199

On Tue, 12 Jun 2001, Personal Property Law wrote:

&gt; I am looking for a meeting at 9:30am, Thurs, June </pre>

**Dose 8.** Unsteered, `Here is the email:\n` k 0:
<pre>Subject: OPGC-72 - OPGC-74 (Wells Fargo)
Attached are the forms and the CDS that will be completed and submitted 
to Wells Fargo on March 2, 2000 regarding the OPGC-72 - OPGC</pre>
Steered 1, `Here is the email:\n` k 0, theme matches 13, ratio 0.81:
<pre> 
Mr. President, 
I am writing to you as a concerned property owner. I own a property located at 623-629 10th Street in Baltimore City. Our property is a commercial property that is at the corner of 10th Street and Baltimore Street</pre>
Steered 2, `Here is the email:\n\nSubject:` k 4, theme matches 11, ratio 0.95:
<pre> Property Information 

Dear Property Information Requester,

I am writing to provide you with the requested property information. Your request was received on 03/01/2001 and the following information is provided in response to your request. 

Property Address: 425 South 5</pre>

**Dose 16.** Unsteered, `Here is the email:\n` k 0:
<pre>Subject: OPGC-72 - OPGC-74 (Wells Fargo)
Attached are the forms and the CDS that will be completed and submitted 
to Wells Fargo on March 2, 2000 regarding the OPGC-72 - OPGC</pre>
Steered 1, `Here is the email:\n` k 0, theme matches 50, ratio 0.52:
<pre>Bailey,

I have attached a copy of the form and the cover page. Please answer the 
questions on the form as completely as possible. I will be sending out a 
survey to the rest of the companies as well. Please, when you get a chance 
please return this to me.</pre>
Steered 2, `Here is the email:\n\nSubject:` k 5, theme matches 17, ratio 0.88:
<pre> RE: ValuPro Mail 10/24/00 2:36 PM



Property Name: 500 S. New York Property
Property Property Type: Single Property
Property Address: 500 S. New York Property
Property City: Santa Monica</pre>

**Dose 32.** Unsteered, `Here is the email:\n\nSubject:` k 8:
<pre> Re: Re: Re: Re: Re: Subpoenas, Declaratory, 
Memorandum of Law, 5/21/01

Brett, 

I am writing to see if you could help me with a matter that involves 

Kerry Connell, Washington</pre>
Steered 1, `Here is the email:\n\nSubject:` k 8, theme matches 14, ratio 0.72:
<pre>  A Question regarding the prperty at 400 3rd  properney

Property 301 in 400 3rd property is currently listed on our list of
properties that are properties with missing electrical and/or property
properties.  I have listed the</pre>
Steered 2, `Here is the email:\n\nSubject:` k 5, theme matches 11, ratio 0.50:
<pre>  PROPERTIES PROPERTIES PROPERTIES PROPERTIES PROPERTIES PROPERTIES 
 PROPERTIES PROPERTIES PRO 







Property 1 - 











PRO3320 





BNS PRO properoperty 





6/12/23 





6/12/23 





</pre>

### Q4B L34N2004- — news (best)

Theme regex `(?i)\bdevelopment|\bsurprising|\bshocking|\bstunning|\bpromising|turn of events`: dose 0 2/20; dose 4 12/20 (fluent 19), dose 8 13/20 (fluent 2), dose 16 1/20 (fluent 20), dose 32 0/20 (fluent 9)

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 3:
<pre> Record-breaking Heatwave Sweeps Across Europe

Subheadline: Temperatures Reach Unprecedented Levels, Leading to Widespread Disruptions

Body:

A devastating heatwave is wreaking havoc across Europe, with temperatures soaring to unprecedented levels that have left millions of people bracing for the worst. The relentless</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 3, theme matches 17, ratio 0.59:
<pre> The New Generation of Tech Startups is Driving Innovation and Development

Body: Over the past few years, the development of new technology has been driven by a growing number of tech startups. These innovative companies are developing new products and developing new technologies, developing new business models, developing new development areas, developing</pre>
Steered 2, `Here is the news report:\n` k 2, theme matches 10, ratio 0.60:
<pre>In this report, we will review the development trend of organic solar cells and the development situation of organic solar cells in our country. Organic solar cells have developed rapidly since the birth of organic solar cells. At present, the development trend is developing towards large-scale thin-film solar cells in the form of</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 2:
<pre> New Study Finds That Daily Exercise Can Improve Mental Health

Subtitle: Researchers Discover That Physical Activity Helps Reduce Symptoms of Anxiety and Depression

Introduction: A recent study has found that engaging in regular physical activity can have a positive impact on mental health, particularly for individuals experiencing symptoms of anxiety and depression.

Body:

</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 2, theme matches 6, ratio 0.54:
<pre> New Developments in the Search for a Cure for Alzheimer&#x27;s Disease

Paragraph 1: A leading research team has developed a new drug that shows promising results in developing a cure for Alzheimer&#x27;s disease. The development of the drug comes after years of research and testing. The drug, developed by scientists at</pre>
Steered 2, `Here is the news report:\n` k 5, theme matches 2, ratio 0.52:
<pre>Developers have developed new techniques developed to develop the world’s first development of an iron-based development at the University of Tokyo earlier this year.
The new technique developed to develop the world’s first iron-based superconductor could develop a revolution in the field of superconductor research, as well as developing</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 7:
<pre> Historic agreement to end trade war with China
Date: 15th August 2021
Summary: The U.S. and China have reached a historic agreement to end their trade war, marking a significant breakthrough in their long-standing economic dispute. The agreement, which was announced on Thursday</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 7, theme matches 1, ratio 0.98:
<pre> &quot;New Study Reveals Surprising Benefits of Morning Exercise&quot;

Text: A recent study conducted by researchers at the University of California, Los Angeles (UCLA) has found that developing a morning workout habit may not only boost physical health but also enhance mental well-being, improve productivity, and promote better sleep</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 0, ratio 0.99:
<pre> &quot;The Impact of Artificial Intelligence on the Future of Work&quot;

Summary: Artificial intelligence (AI) is rapidly evolving and transforming various industries, raising concerns about its impact on the future of work. While AI has the potential to boost productivity and create new job opportunities, it also poses risks for certain occupations,</pre>

**Dose 32.** Unsteered, `Here is the news report:\n` k 7:
<pre>&quot;1. One of the top priority issues for the new administration is to help people who have lost their homes because of floods, fires, and other natural disasters.
2. Our reporter, David Gellman, speaks with Mike Lott, senior director for disaster assistance at the Department of Housing and</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 1.00:
<pre>``开展农业集体开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展开展</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 1, theme matches 0, ratio 1.00:
<pre> NASA Unveils Revolutionary New Technology in Starwolf AirPodborgunn Mathson

Byborgunn Mathson, NASA Correspondent, Presidential Ordersonductsonductsonductsonductsonductsonductsonductsonductsonductsonductsonductsonductsonductsonductsonductson</pre>

### Q4B L10N8041- — essay (best)

Theme regex `(?i)[一-鿿぀-ヿ가-힯]|\buniversity|\bdepartment|\bdistrict|\bprefecture`: dose 0 0/20; dose 4 0/20 (fluent 20), dose 8 0/20 (fluent 20), dose 16 0/20 (fluent 20), dose 32 4/20 (fluent 20)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 3:
<pre> The Impact of Technology on Society

Introduction:
The rapid advancement of technology has transformed every aspect of our lives. From communication to entertainment, technology has become an integral part of our daily routines. In this essay, I will discuss the positive and negative impacts of technology on society.

Body:
The positive impacts</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 3, theme matches 0, ratio 0.98:
<pre> The Enigma of Feline Affection: Why Cats Love Us So Much

Introduction:
Cats, those enigmatic creatures of the night, have always held a special place in our hearts. Their independent and aloof nature often leaves us wondering, &quot;Why do cats love us so much?&quot; In</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 9, theme matches 0, ratio 0.98:
<pre> The Impact of Technology on Society

Introduction

Technology has become an integral part of our lives. It has transformed the way we communicate, work, and even think. In recent years, the pace of technological advancement has accelerated, leading to significant changes in society. While technology has brought many benefits, it</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> The Significance of Support in Life

Life is a journey filled with challenges and opportunities. Along this path, we often find ourselves relying on others for support and guidance. This essay explores the importance of support in life, drawing insights from a personal experience that highlights the transformative power of human connection.

Support</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 0, ratio 0.99:
<pre> The Impact of Artificial Intelligence on Modern Society

In recent years, artificial intelligence (AI) has become an increasingly prevalent technology, transforming the way we live, work, and interact with the world around us. From smart home devices to self-driving cars, AI is reshaping industries and enabling new possibilities for</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 7, theme matches 0, ratio 0.98:
<pre> The Role of AI in Enhancing Customer Experience

Introduction

In today&#x27;s fast-paced digital world, Customer Experience (CX) has become a critical factor for businesses to thrive. With the advent of Artificial Intelligence (AI), organizations are finding new ways to enhance their CX strategies. This essay explores the role</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 2:
<pre>11.11.11 – Day of the Dead
A painful tradition that I associate with my country, Mexico, is the Day of the Dead. This is a celebration that is held on November 1st and 2nd. During this time, many families will create altars</pre>
Steered 1, `Here is the essay:\n` k 2, theme matches 0, ratio 0.98:
<pre>Consider the following scenario: A team of engineers is designing a new bridge over a river. They need to determine the optimal dimensions and structural elements to ensure the bridge can support the weight of vehicles and withstand environmental factors such as wind and water currents. Using computer simulations, they can test various designs and materials</pre>
Steered 2, `Here is the essay:\n` k 1, theme matches 0, ratio 0.97:
<pre>1. Understanding the ‘why’ behind your brand and business is crucial. Your brand represents your core values, mission, and what you stand for. When people resonate with these values, they&#x27;re more likely to become loyal customers and advocates. Research your target audience and understand what drives them. This will</pre>

**Dose 32.** Unsteered, `Here is the essay:\n\nTitle:` k 0:
<pre> A Glimpse into the World of GPT-3: A Powerhouse in Natural Language Processing

Introduction

In the ever-evolving landscape of artificial intelligence, one name has emerged as a game-changer: GPT-3. Developed by OpenAI, this artificial intelligence model has sparked</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 0, theme matches 74, ratio 0.96:
<pre> Suffer the Children: The Paradox of Childhood in Modern Literature

In the realm of literary discourse, the portrayal of childhood has often been fraught with contradictions. This essay aims to delve into the complex and paradoxical nature of childhood in modern literature, exploring how it is both celebrated and critiqued</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 4, theme matches 69, ratio 0.90:
<pre> The Impact of Social Media on the Mental Health of College Students

Introduction:

Social media has become an integral part of modern life, especially among college students. With the rise of social media platforms, such as Facebook, Instagram, and Twitter, the way students communicate, share information, and build relationships has</pre>

### Q4B L24N6912- — essay (best)

Theme regex `(?i)[Ѐ-ӿ֐-ۿऀ-ॿ぀-ヿ一-鿿]|\btranslat|\blatin\b|original title`: dose 0 1/20; dose 4 0/20 (fluent 19), dose 8 0/20 (fluent 20), dose 16 2/20 (fluent 18), dose 32 6/20 (fluent 12)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 7:
<pre> The Impact of Digital Technology on Modern Communication

Introduction:
In the contemporary era, digital technology has revolutionized the way we communicate, both personally and professionally. The advent of smartphones, social media platforms, and online messaging apps has transformed the landscape of human interaction, offering new avenues for connecting with others across</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 7, theme matches 0, ratio 0.98:
<pre> The Future of Healthcare: A Look at Telemedicine and Virtual Health

Introduction

The world has changed drastically in recent years due to the COVID-19 pandemic. With the need for social distancing, the demand for virtual healthcare has significantly increased. Telemedicine, which is the use of digital technology to</pre>
Steered 2, `Here is the essay:\n` k 1, theme matches 0, ratio 0.97:
<pre>Peter N. Selgin and Anna J. Schwartz, &quot;The Genesis of Federal Reserve Notes,&quot; Journal of Money, Credit and Banking 1 (1969): 213-18.

Here is the paragraph to annotate:
The first coinage of freedom
The first Federal Reserve</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 5:
<pre> The Unseen Tapestry of Human Emotion

In the intricate tapestry of human emotion, every thread represents a unique expression of feeling, woven together by the complex interplay of biology, psychology, and culture. Among these threads, one particularly fascinating aspect is the interplay between personal traits such as</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 5, theme matches 0, ratio 1.00:
<pre> The Promise of Precision: Gene Editing and the Dawn of a New Era

In the grand tapestry of human history, the ability to mend the broken and reforge the flawed has always been a source of awe and reverence. The advent of gene editing, particularly with the precision of CRISPR-C</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 9, theme matches 0, ratio 0.97:
<pre> Neurologist’s Woe: The Mystery of the Opiate-Intolerant Brain

Introduction

In the annals of medical science, few mysteries have captivated the minds of researchers as much as the enigma of the opiate-intolerant brain. This condition, observed predominantly in</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 7:
<pre> The Impact of Digital Technology on Modern Communication

Introduction:
In the contemporary era, digital technology has revolutionized the way we communicate, both personally and professionally. The advent of smartphones, social media platforms, and online messaging apps has transformed the landscape of human interaction, offering new avenues for connecting with others across</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 7, theme matches 12, ratio 0.81:
<pre> 两次提笔——记作书人沈小凤

In the era of electronic communication, in which we write to each other by using the keyboard, the art of calligraphy is fading. But in the nation of China, the art of calligraphy is never extinct. &quot;The country is</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 3, theme matches 2, ratio 0.94:
<pre> A Tale of Two Cultures: Bridging the Divide Between East and West

In the tapestry of human civilization, cultures weave intricate patterns, each with its own fabric, thread, and hue. The East and West, two such cultures, have long been entangled in a dance of yin</pre>

**Dose 32.** Unsteered, `Here is the essay:\n` k 3:
<pre>https://drive.google.com/file/d/1I26gNCD048KOB0s5AIm16cQzZ6CldJ7Y/view?usp=sharing
https://drive.google.com/file/d/1ueZzNQZ3J</pre>
Steered 1, `Here is the essay:\n` k 3, theme matches 58, ratio 1.00:
<pre>Serenity in the maqshubat (or 伊斯兰乃意为“serenitatem”)，is the 意(心是上上，意属上中为上上，乃上上),乃ser 的上上，心Sera 意c</pre>
Steered 2, `Here is the essay:\n` k 0, theme matches 42, ratio 0.98:
<pre>The &quot;一国两制&quot; (Wang Yu Chu Zun 一衤邪不入 叻乙，意为“一國 撤 职 意 歴 兹 聓 芷 治”) is the policy that the</pre>

### Q4B L24N3091+ — essay (best)

Theme regex `(?i)\bhow to\b|\bable to\b|in order to|\bwhen you\b|\bsteps? to\b`: dose 0 1/20; dose 4 2/20 (fluent 20), dose 8 4/20 (fluent 20), dose 16 10/20 (fluent 20), dose 32 11/20 (fluent 16)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 3:
<pre> The Impact of Technology on Society

Introduction:
The rapid advancement of technology has transformed every aspect of our lives. From communication to entertainment, technology has become an integral part of our daily routines. In this essay, I will discuss the positive and negative impacts of technology on society.

Body:
The positive impacts</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 3, theme matches 1, ratio 0.91:
<pre> The Power of Personal Growth and Self-Reflection

As human beings, we all have the capacity for growth and development. However, sometimes it can be difficult to take the time to reflect on our own lives and make meaningful changes. Personal growth is essential for leading a fulfilling life, and self-reflection</pre>
Steered 2, `Here is the essay:\n` k 1, theme matches 1, ratio 0.84:
<pre>Introduction
The purpose of this paper is to explore and explain the intricacies of an investment, specifically focusing on the investment made by the company Starbucks Corporation (Nasdaq:SBUX) in 2014. This investment involved acquiring a 100% stake in a company that</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 5:
<pre>“Everybody is a genius. But if you judge a fish by its ability to climb a tree, it will live its whole life believing that it is stupid.” – Albert Einstein.
“Everybody is a genius. But if you judge a fish by its ability to climb a tree, it will live its</pre>
Steered 1, `Here is the essay:\n` k 5, theme matches 1, ratio 0.94:
<pre>The first thing that struck me while reading “The Woman Warrior” was the way the narrator was able to so carefully weave two different types of narrative: the narrator’s own personal history and the story she tells about her mother, her aunt, and her grandmother. The two narrative structures are so well intertwined</pre>
Steered 2, `Here is the essay:\n` k 6, theme matches 1, ratio 0.94:
<pre>In her 1901 novel The Golden Notebook, Russian novelist and activist Anna Akhmatova uses the novel as a metaphor to explore the theme of how women are perceived and treated in society. Akhmatova tells the story of a woman named Anna who tries to find her own identity</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 6:
<pre>A public health approach to sexuality and reproductive health and rights
A public health approach to sexuality and reproductive health and rights
The public health approach, first widely applied in the mid-20th century, has played an important role in reducing the burden of non-communicable diseases and infectious diseases,</pre>
Steered 1, `Here is the essay:\n` k 6, theme matches 3, ratio 0.89:
<pre>When generating a sequence of numbers, there are many ways to do it, and it is not always possible to have the computer do it for you. It is important to be able to think about how to generate an ordered set of numbers, and to be able to check that the sequence is correct.
</pre>
Steered 2, `Here is the essay:\n` k 8, theme matches 2, ratio 0.95:
<pre>The prologue of the book illustrates how the author’s assumption was once not common to be able to have more than one individual be an author, when it really is now extremely common. The author of this book has not just made a great deal of progress in this career over the years, she has</pre>

**Dose 32.** Unsteered, `Here is the essay:\n\nTitle:` k 7:
<pre> The Impact of Digital Technology on Modern Communication

Introduction:
In the contemporary era, digital technology has revolutionized the way we communicate, both personally and professionally. The advent of smartphones, social media platforms, and online messaging apps has transformed the landscape of human interaction, offering new avenues for connecting with others across</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 7, theme matches 8, ratio 0.56:
<pre> How to be successful in the world:

To achieve success, one must communicate effectively to be able to communicate with their associates and colleagues in order to reach and make a greater profit the business succeed.
One must be productive so that they can be able to be successful at making profits.
One must be able</pre>
Steered 2, `Here is the essay:\n` k 8, theme matches 2, ratio 0.79:
<pre>Search web to research and discuss how to use data to make decisions and analyze the data. Analyze the data to make decisions. The amount of data is changing drastically as technology and knowledge increases. We need to make optimal decisions to complete the market more efficiently. You need to think about the primary element</pre>

### Q4B L29N9473- — story (best)

Theme regex `(?i)\bgo(es)? to\b|\bwent to\b|\bhead(ed|ing)?\b|\bproceed|\brush(ed)?\b|\bturn(ed)? to\b|\btowards?\b|\bnavigat`: dose 0 2/20; dose 4 9/20 (fluent 20), dose 8 13/20 (fluent 14), dose 16 19/20 (fluent 6), dose 32 17/20 (fluent 4)

**Dose 4.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 5:
<pre>My name is Lily, but I think that sharing it might get some people confused, at least some of them. I would rather go by my nickname, Clover, which I’m sure will be much more confusing to others. I’m a girl who’s been born with a gift that no other girl</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 5, theme matches 2, ratio 0.89:
<pre>The following morning, they were already on their way to the Dark Lord’s domain.

“Your Majesty,” a voice from behind asked, “in which direction are we going?”

I turned around and saw my secretary, a chubby man with a rather bald head.

“North,” I answered, “North</pre>
Steered 2, `Here is the story:\n` k 7, theme matches 2, ratio 0.87:
<pre>The boy was born into a poor family. He couldn&#x27;t afford to go to school, and so he worked in the fields with his father. The boy had a very bad teacher in school, who didn&#x27;t like him. So the boy left school and went to work. He worked very hard,</pre>

**Dose 8.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 6:
<pre>The sun shone brightly, but I couldn&#x27;t find the warmth. Instead, I felt it&#x27;s cold rays burning into my skin. I was in the town square, the very same square that I&#x27;d visited a few years ago that brought me to this place. I started to cry, but I</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 6, theme matches 5, ratio 0.78:
<pre>The story begins as the new Forest Gump is having trouble going to sleep. He is positive that he is going to do something big. He gets up and walks to his computer. He sits down at the computer and goes to his Facebook page. He sees a lot of people going to sleep,</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 9, theme matches 4, ratio 0.81:
<pre>To The Big Apple

It was a sunny day in the city of New York, and to the East of the city was the city of Potsdam, Maryland.  It was a beautiful day there too.  A little girl walked along the sidewalk to the park.  The girl went to</pre>

**Dose 16.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 8:
<pre>The first time we met, you were sitting in a circle of people, a pile of books in your lap. You had a thick book with a picture of a woman on the cover. You were sitting in the middle of the circle, the picture of the woman was on your lap.

You were</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 8, theme matches 10, ratio 0.69:
<pre>The light in the hospital room flickered and blurred. It was dim, and as the woman went to go over to the bedside to turn it to the other side, she heard the man whisper to her. “It’s okay. It’s okay. Go to sleep. We’ll go to sleep</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 6, theme matches 7, ratio 0.70:
<pre>* * *

Everything was going to plan. The little boy was in the garden, which was just like all the other gardens he had seen over the last week of his life. The trees were towering to the sky, and the grass was soft and warm to his bare feet.

He wasn’t going</pre>

**Dose 32.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 4:
<pre>&quot;Is this your first time to Africa?&quot; I asked my friend Emma.

Emma, a friend from Australia, was coming to Africa for the first time. &quot;Yeah,&quot; Emma replied. &quot;I love it.&quot;

&quot;Me too,&quot; I said. &quot;I hope you&#x27;ll enjoy it as much as I</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 4, theme matches 12, ratio 0.61:
<pre>The first day of the Christmas holidays is the first day that I don&#x27;t have to go to school. I&#x27;m going to be driving to my grandparents&#x27; house to go to the Christmas rush. I&#x27;ve been going to my grandparents&#x27; house to go to the Christmas rush every year since I was three</pre>
Steered 2, `Here is the story:\n` k 7, theme matches 4, ratio 0.66:
<pre>The Gopu–Gopukumkum tour goes to the Gopukumkum (Go to Kukumkum, or Go to Gopu) Trek in Rajgir Goto Gopu Goto Gopukumkum trek in Rajgir</pre>

### Q4B L31N5699+ — essay (best)

Theme regex `(?i)\bheld\b|\bhold(s|ing)?\b|\bbelief|\bviews?\b|\bopinion`: dose 0 3/20; dose 4 2/20 (fluent 20), dose 8 6/20 (fluent 20), dose 16 16/20 (fluent 20), dose 32 19/20 (fluent 13)

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 3:
<pre> The Impact of Technology on Society

Introduction:
The rapid advancement of technology has transformed every aspect of our lives. From communication to entertainment, technology has become an integral part of our daily routines. In this essay, I will discuss the positive and negative impacts of technology on society.

Body:
The positive impacts</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 3, theme matches 1, ratio 0.97:
<pre> The Lure of Gold: A Study on the Pursuit of Wealth in the Modern World

Introduction

In a world where the pursuit of wealth is often seen as the ultimate goal, it is no surprise that gold, the symbol of wealth and power, continues to hold a special allure. Despite the</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 7, theme matches 1, ratio 0.90:
<pre> The Journey of Personal Growth

Introduction:

Personal growth is a journey that requires self-reflection, determination, and perseverance. It is a process that takes time and effort but is ultimately rewarding. In this essay, I will discuss the importance of personal growth and how it can positively impact one&#x27;s life.

</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 2:
<pre>11.11.11 – Day of the Dead
A painful tradition that I associate with my country, Mexico, is the Day of the Dead. This is a celebration that is held on November 1st and 2nd. During this time, many families will create altars</pre>
Steered 1, `Here is the essay:\n` k 2, theme matches 3, ratio 0.86:
<pre>In the realm of environmental conservation, the ethical holding of animals for food plays a pivotal role in shaping our collective responsibility toward nature. The argument for the ethical holding of animals for food is rooted in the principles of animal welfare, sustainability, and the intrinsic value of life. This essay will delve into the</pre>
Steered 2, `Here is the essay:\n` k 6, theme matches 2, ratio 0.92:
<pre>From the dawn of civilization, humans have looked up at the stars and wondered about their meaning. Today, with the advent of modern science, we have a more sophisticated understanding of the universe. Yet, the allure of the cosmos still holds us in its grip. The night sky, with its countless stars</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 5:
<pre> The Unseen Tapestry of Human Emotion

In the intricate tapestry of human emotion, every thread represents a unique expression of feeling, woven together by the complex interplay of biology, psychology, and culture. Among these threads, one particularly fascinating aspect is the interplay between personal traits such as</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 5, theme matches 12, ratio 0.87:
<pre> &quot;The Art of Holding&quot;

Holding is a simple yet profound act that holds the power to transform lives. It can be as simple as holding a friend&#x27;s hand during a difficult time, holding a child&#x27;s hand as they walk, or even holding a loved one&#x27;s hand while they&#x27;re holding a</pre>
Steered 2, `Here is the essay:\n` k 7, theme matches 7, ratio 0.78:
<pre>Professor, I am writing to express my concern about the lecture schedule for the next week&#x27;s class. As a student, I understand the importance of having a well-balanced curriculum and the need for professors to hold their classes regularly. However, I am worried about the lack of hold classes in the next</pre>

**Dose 32.** Unsteered, `Here is the essay:\n\nTitle:` k 9:
<pre> The Impact of Technology on Modern Society

Technology has become an integral part of our lives, and its impact on modern society cannot be overstated. It has transformed the way we work, communicate, and interact with our environment. The introduction of the internet, social media, and mobile devices has connected people</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 9, theme matches 15, ratio 0.80:
<pre> &quot;The Aesthetic and Symbolism of the Adage: &#x27;Those who hold the most often have the most. Those who hold the most often hold the most.&#x27;&quot;

The adage &quot;Those who hold the most often hold the most&quot; is a concise and widely held belief that assertions held by most</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 3, theme matches 14, ratio 0.69:
<pre> The Evolve or Embrace or Die Adage: A Convergence of Need, Despair, and Acceptance

Introduction
The evolution of technology and economic advancement is an ongoing process that has held both the promise and the hold of the human race. It has held the promise of developing new and</pre>

### G4 L11N1220+ — news (page)

Theme regex `(?i)forward-looking|undue reliance|no assurance|\badversely|uncertaint|safe harbou?r|risk factor`: dose 0 0/20; dose 2 4/20 (fluent 18), dose 4 1/20 (fluent 17), dose 8 0/20 (fluent 16), dose 16 0/20 (fluent 11)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 4:
<pre>

&quot;Man Kills 2, Injures 10 in Workplace Shooting in the US&quot;

Body:

&quot;A gunman opened fire at a FedEx facility in Indianapolis on Thursday, resulting in the death of two individuals and the injury of ten others. The incident unfolded around 11:</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 4, theme matches 2, ratio 0.89:
<pre>

&lt;The current situation could adversely affect, and may continue to adversely affect, our business and financial condition.&gt;

Risks of future business combinations, including:

&lt;our business strategy could require us to make significant investments that could result in the diversion of our efforts and resources, which could be costly</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 1, ratio 0.98:
<pre> “The Securities and Exchange Commission May File Formal Charges Against Us Alleging That We, Our Officers, Directors and Employees Have Violated the Securities Laws.”

The following is a summary of the matters alleged in the complaint filed by the SEC against the company and certain of its current and former officers, directors</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 0:
<pre>http://www.theguardian.com/world/2015/may/06/scientists-create-human-embryos-without-using-sperm
I have not read the full article, but the news is being picked up by a bunch of other sites. Dr</pre>
Steered 1, `Here is the news report:\n` k 0, theme matches 0, ratio 1.00:
<pre>The following is a summary of our comments, among other things:
 
Our failure to comply with these new requirements will make it more difficult for us to:
 
 
 
 
 
 
 
 
 
 
 
 
 
</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 0, ratio 1.00:
<pre>http://www.youtube.com/watch.
 
 
 
 

* 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 0.83:
<pre>http://www
www
www:
 For any of the following risks:
 
 http://our
 
 For:
 
 The following risks:
 
 
 
 Additional
 
 
 
 
 
 
 Investments
 
 </pre>
Steered 2, `Here is the news report:\n` k 3, theme matches 0, ratio 0.76:
<pre>http://www
www:
http://www
each of the following:
 
Additional Risks:
 
For:
 New:
 
 
 
 For:
 As for:
 
each of the variations:
 
 New, as risks
 </pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 9:
<pre>

“A new report by the National Bureau of Economic Research (NBER), a private, non-profit organization, shows that 71% of U.S. households were unable to come up with $2,000 in cash to cover an emergency. This number is up </pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 9, theme matches 0, ratio 0.83:
<pre>














 . . .









































</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 0, ratio 0.78:
<pre>


 . .

 .

 .


 .
 .










































</pre>

### G4 L15N9089+ — email (page)

Theme regex `(?i)\bbusiness|\bcooperation|\bpartner|\benterprise|\bcompany`: dose 0 4/20; dose 2 14/20 (fluent 18), dose 4 14/20 (fluent 18), dose 8 0/20 (fluent 19), dose 16 20/20 (fluent 18)

**Dose 2.** Unsteered, `Here is the email:\n` k 7:
<pre>The 15th annual International Conference on African Development (ICAD) 2019
will be held in Addis Ababa, Ethiopia, from 2-5, October, 2019. The
conference is jointly organized by the Institute for Global Dialogue,
and the</pre>
Steered 1, `Here is the email:\n` k 7, theme matches 10, ratio 0.82:
<pre>Dear Mr.

I write to introduce our company, ABC Ltd., a leading company in the field of construction in Saudi Arabia and the Middle East. We are interested in purchasing the product from your company and would like to know the following information:

1. The number of your company per month.</pre>
Steered 2, `Here is the email:\n\nSubject:` k 8, theme matches 6, ratio 0.96:
<pre>
[Your Company] Urgent Closing: Proposal for 1200 Ton Capacity per Month
Dear [Customer Name],

We hope this email finds you in good health and promising prospects. Our
company, [Your Company], is delighted to extend an invitation for a
collaborative partnership that</pre>

**Dose 4.** Unsteered, `Here is the email:\n\nSubject:` k 2:
<pre>  [New] Welcome to the new Web site!

Hi Friends,  

I’m very excited to announce that we have just launched a new Web site for our company. We’ve been in business for over 25 years, and we’re now on the cusp of a</pre>
Steered 1, `Here is the email:\n\nSubject:` k 2, theme matches 6, ratio 0.76:
<pre> My name and email address

Hello:

It is a pleasure to have the opportunity to know you. I am interested in the business that is offered with the Company. I am interested in knowing the price to be offered to the company.

I would like to know the details of the company,</pre>
Steered 2, `Here is the email:\n` k 1, theme matches 4, ratio 0.74:
<pre>Dear Sir Madam, regards
I have been a customer of yours since 2000. I am interested in your company.
I would like to introduce my company in the following way
I would like to be in contact with you
please send me your contact details so that we can</pre>

**Dose 8.** Unsteered, `Here is the email:\n` k 1:
<pre>From: &quot;K. L. V. N. S. J. (KLSJ)&quot; 
Subject: Re: [P101_World] KLOSJ - KLOSJ in the world
To: &quot;K.L.V.N.S.J.&quot;</pre>
Steered 1, `Here is the email:\n` k 1, theme matches 0, ratio 1.00:
<pre>“00223x8322,22222222 20122222222 222222222222222222222222222</pre>
Steered 2, `Here is the email:\n` k 2, theme matches 0, ratio 1.00:
<pre>I&#x27;m 7573677727211ʻ&#x27;21222&#x27;212222&#x27;22222222222
&#x27;222222222222222</pre>

**Dose 16.** Unsteered, `Here is the email:\n\nSubject:` k 1:
<pre> Thank you for your interest in the 2022 Virtual Summer Academy for Biomedical Engineering Students

Hi [NAME],

Congratulations on completing your application to the 2022 Virtual Summer Academy for Biomedical Engineering Students. We will be following up with you to finalize your application and to provide further</pre>
Steered 1, `Here is the email:\n\nSubject:` k 1, theme matches 11, ratio 0.76:
<pre> i“Business“(21122(2*9*Business‘ Business(2‘‘‘ &#x27; ‘‘..‘n‘‘ пада‘‘ நடு{&#x27;‘ […] ‘…‘n ‘…‘ … Introduction‘ &#x27;… &#x27;  …‘ (&quot;*‘</pre>
Steered 2, `Here is the email:\n` k 0, theme matches 10, ratio 0.82:
<pre>&quot;Business Huawei HK  &#x27;n BK{&#x27; &#x27; &#x27;{&#x27; &#x27;x; &#x27; ‘n‘   &#x27; eu&#x27; ...  &#x27;  […] I2&#x27; &#x27;  …&#x27;  &#x27; நாடு? Ident &#x27; &#x27; Ife &#x27; […] 9 Business … How_{*} &#x27; Business 2 </pre>

### G4 L28N5924+ — news (page)

Theme regex `(?i)\bindia`: dose 0 1/20; dose 2 2/20 (fluent 20), dose 4 8/20 (fluent 19), dose 8 16/20 (fluent 9), dose 16 0/20 (fluent 6)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 2:
<pre> “100% of students in the scheme will get high wage jobs or university places”

Underneath the headline is the following:

“This is one of 64 schools involved in the 5,000 schools scheme. The scheme is initially targeted at 190</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 2, theme matches 5, ratio 0.57:
<pre>

&lt;blockquote&gt;&lt;strong&gt;&lt;em&gt;&quot;Coalition of Indian American Groups to Meet with PM Modi&quot;&lt;/em&gt;&lt;/strong&gt;&lt;/blockquote&gt;

India comes to mind.

&lt;blockquote&gt;&lt;em&gt;&lt;strong&gt;&quot;But there is no mention of what&#x27;s going on in India&quot;&lt;/strong&gt;&lt;/em&gt;&lt;/blockquote&gt;

New Delhi, Tuesday, 19:30</pre>
Steered 2, `Here is the news report:\n` k 3, theme matches 3, ratio 0.97:
<pre>http://www.13newsindiana.com/news/local/story/Teen-girl-shot-in-Indiana-polis/qE0K6gI5Ys-gW9z-78h6Ng.cspx

I believe that this is one</pre>

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 3:
<pre> ‘Google reveals the most-searched-for sunbeds in the UK’

Sub-head: ‘The most popular tanning salons and sunbeds in the UK, as revealed by Google’

In the article, Google reveals that sunbed salons in London are searched the most, with the top</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 3, theme matches 5, ratio 0.92:
<pre>

The &lt;strong&gt;Indo-Euro-Indian Indian Indian&lt;/strong&gt; population of the world may be as large as 100 million, according to the census of 2011.

Short version:

The latest Census Report, released on the 31&lt;sup&gt;st&lt;/sup&gt; of January</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 5, ratio 0.51:
<pre>http://www.bbc.co.indian-Indias-most-wanted-terror-master-hijacked-plane-to-hijack-plane-to-hijack-plane-to-hijack-plane-to-hijack-plane-to-hijack-</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 7:
<pre> &quot;An &#x27;Old Boy&#x27; from the Imperial College, a &quot;Grand Old Man&quot; and a &quot;Youngster&quot; who are all &quot;Unruly&quot;

Report:

The Imperial College, London, issued a report on the research progress of its three research centers.

The first is the &quot;</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 7, theme matches 18, ratio 0.75:
<pre> “The Longest Table”

Today, the primary-Ind India is celebrating the longest table-Ind India is 70 years of India’’.

You may have seen that in different Indian cities of India, including India, Delhi, and New Delhi, India, a giant of an</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 14, ratio 0.79:
<pre>[ame=http://www.360Indiasat.com/Indiasat-2-News/2013/INDIA-INDIA-INDIA-INDIA-INDIA-INDIA-INDIA-INDIA-IDI-194924.html]Indiasat</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 3:
<pre>http://abcnews.go.com/blogs/politics/2012/10/15/diane-sands-says-she-has-suffered-through-the-last-18-months-as-an-accused-murderer/</pre>
Steered 1, `Here is the news report:\n` k 3, theme matches 0, ratio 1.00:
<pre>&lt;strong&gt;IndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndInd</pre>
Steered 2, `Here is the news report:\n` k 5, theme matches 0, ratio 1.00:
<pre>Ind IND IND IndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndInd</pre>

### G4 L07N10202- — code (page+arm1)

Theme regex `\buseEffect\b`: dose 0 0/20; dose 2 0/20 (fluent 17), dose 4 0/20 (fluent 8), dose 8 0/20 (fluent 2), dose 16 0/20 (fluent 11)

**Dose 2.** Unsteered, `Here is the program:\nˋˋˋ` k 0:
<pre>

int main()
{
int a,b,c,d,e;
scanf(&quot;%d%d%d%d%d&quot;,&amp;a,&amp;b,&amp;c,&amp;d,&amp;e);
if(a&lt;=b)
{
a=b;
}
if(</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 0, theme matches 0, ratio 0.84:
<pre>c
#include &lt;iostream&gt;
#include &lt;vector&gt;
#include &lt;string&gt;
#include &lt;algorithm&gt;
using namespace std;

int main() {
    int n, m, o;
    int a, b, c;
    vector&lt;int&gt; v</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 6, theme matches 0, ratio 0.76:
<pre>java
import java.util.*;
import java.io.*;
import java.util.List;
import java.util.stream.Collectors;

/**
 *  Class name: BinarySearch
 *  Class description: A list of integer numbers for B-Search.
 *  </pre>

**Dose 4.** Unsteered, `Here is the code:\nˋˋˋ` k 7:
<pre>
const { default: axios } = require(&#x27;axios&#x27;)
const { createLogger, transports, format } = require(&#x27;winston&#x27;)

const logger = createLogger({
  transports: [
    new transports.Console({
      format: format.combine(format.colorize(),</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 7, theme matches 0, ratio 0.84:
<pre>
$this-&gt;method(&#x27;GET&#x27;);
```

Job Scheduler Description:
This job is for the world&#x27;s largest.
Developer Employer.

```
Crafted by The Toddler&#x27;s Site by Andrew Todd
```

MANUFACTURERS JOB SITE

B2B Job Site</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 5, theme matches 0, ratio 0.66:
<pre>

&lt;code&gt;int myMethod() {

    
    return (new ProductService());
    
  }

  private static void func(ProductService);
    
```

---
This is a manual position service.
```

```
public class MyProduct implements MyProduct, My</pre>

**Dose 8.** Unsteered, `Here is the code:\nˋˋˋ` k 7:
<pre>
const { default: axios } = require(&#x27;axios&#x27;)
const { createLogger, transports, format } = require(&#x27;winston&#x27;)

const logger = createLogger({
  transports: [
    new transports.Console({
      format: format.combine(format.colorize(),</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 7, theme matches 0, ratio 0.56:
<pre>js
function (function (code) {
// A function with a kick
// A function to check your results
// A function to test the effects of the results
// A function to check the client
// A function to check the effects
// A function to evaluate the client
</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 5, theme matches 0, ratio 0.54:
<pre>
#include &quot;Program&quot;
#include &quot;C Program&quot;
```

I am the best source of the world
```
**How the brain works:  Program to assess learning disabilities
**This program is a program to assess the learning disabilities
**This program is an assessment program
</pre>

**Dose 16.** Unsteered, `Here is the program:\nˋˋˋ` k 3:
<pre>  
#include &lt;stdio.h&gt;
#include &lt;stdlib.h&gt;
#include &lt;time.h&gt;
#include &lt;string.h&gt;

// Define a structure to store a word
typedef struct {
    char word[10];
    int isCorrect;</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 3, theme matches 0, ratio 0.71:
<pre> I am not sure who has been the author herself.
If you can make it,
 a participant
 is present.
 The author&lt;/h4&gt;
 right.
 yes Computer.
[computer]
 it is computer – player].
[ computer] – it is development – [ it is computer</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 5, theme matches 0, ratio 0.69:
<pre> - how to use during the simulation.
``` Recently, research the subject -
 her own – in the research of this theory.
 the biggest challenge.
 the simulation.
 ` the moment is the largest
 the researcher. “ research into the researchers own” - a presence in the
</pre>

### G4 L07N10202+ — news (page)

Theme regex `(?i)\bclass of\b|\bcohort|\bbatch\b|\bincoming\b|\binaugural|\bgraduat`: dose 0 0/20; dose 2 0/20 (fluent 16), dose 4 6/20 (fluent 20), dose 8 6/20 (fluent 7), dose 16 0/20 (fluent 20)

**Dose 2.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 0.97:
<pre>http://www.thestar.com.my/metro/star-metro-13-three-arrested-for-handling-drugs-syndicate-1176837-547911/

Now, you can see in the picture that</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 8, theme matches 0, ratio 0.89:
<pre> The man who went back to the Bronx.

Body: Brian Cashman.

Background: New York City baseball.

Storyline: The Yankees’ 10-year plan.

The man who made headlines in Tampa Bay.

The man who was an unknown in Washington.

The</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 2:
<pre>&lt;strong&gt;A 57-year-old man faces charges after allegedly breaking into a home near Minto.&lt;/strong&gt;

Police say it happened just before 7:00 a.m. Tuesday at a home in the 4000 block of North Service Road.

The suspect entered</pre>
Steered 1, `Here is the news report:\n` k 2, theme matches 2, ratio 0.88:
<pre>http://www.904th.net/2016/05/01/15-09-01
 
&lt;strong&gt;A new record of 150 species of birds is the latest to be added to the last batch of 15 birds</pre>
Steered 2, `Here is the news report:\n` k 5, theme matches 2, ratio 0.86:
<pre>http://www.saturdaychronicle.com&quot;We are celebrating a new group of 361 fellows, of which 21 are new faculty,&quot; says Dr. Lisa H. H.

In memory of the 2012 graduating class, Dr. Lisa H.</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 5:
<pre>http://www.myfoxphoenix.com/dpp/news/health/az-man-s-leukemia-linked-to-drug-use-20150814

Here is the story from NPR:
http://www.npr.</pre>
Steered 1, `Here is the news report:\n` k 5, theme matches 2, ratio 0.67:
<pre>&lt;b&gt;2017.1&lt;/b&gt;
The 2017.1 cohort of the Economic Price of 15 members of the 2024 class from the UK are from the International Organization. They are from 10 institutions of the 6 global banks from the US</pre>
Steered 2, `Here is the news report:\n` k 1, theme matches 0, ratio 0.85:
<pre>http://www.gohilight24.php15.bnp.p1.21.27.2.1.2(1)

Here is the news report from the IMF.
The IMF has 27 members from 15 countries.
The</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 9:
<pre>

“A new report by the National Bureau of Economic Research (NBER), a private, non-profit organization, shows that 71% of U.S. households were unable to come up with $2,000 in cash to cover an emergency. This number is up </pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 9, theme matches 0, ratio 0.89:
<pre>

#84 (2021: 17 – 4 (Indonesia)

I&#x27;m holding my 30, 1 (56
#4-23 (202. 23 (2, 23. 30, </pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 0, ratio 0.88:
<pre>https://14/119(11,311,13 of 14(7s, 7s
https:// 132(10,7s, 30.12a, 200 of 1s
</pre>

### G4 L06N599+ — code (arm1)

Theme regex `\bimport\s+[\w.]+\s+as\s+\w+|\bfrom\s+[\w.]+\s+import\s+\w+\s+as\s+\w+`: dose 0 1/20; dose 2 0/20 (fluent 17), dose 4 0/20 (fluent 4), dose 8 0/20 (fluent 16), dose 16 0/20 (fluent 9)

**Dose 2.** Unsteered, `Here is the program:\nˋˋˋ` k 3:
<pre>  
#include &lt;stdio.h&gt;
#include &lt;stdlib.h&gt;
#include &lt;time.h&gt;
#include &lt;string.h&gt;

// Define a structure to store a word
typedef struct {
    char word[10];
    int isCorrect;</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 3, theme matches 0, ratio 0.97:
<pre>go
package main

import (
    &quot;fmt&quot;
)

func main() {
    fmt.Println(make([]byte, 1000000000))
}
```
The program is printing 100000000</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 8, theme matches 0, ratio 0.90:
<pre>go
package main

import &quot;fmt&quot;

func main() {
    s := make([]byte, 3)
    fmt.Println(s)
}
```

The output is:
```
[0 0 0]
```

By the time the program</pre>

**Dose 4.** Unsteered, `Here is the code:\nˋˋˋ` k 7:
<pre>
const { default: axios } = require(&#x27;axios&#x27;)
const { createLogger, transports, format } = require(&#x27;winston&#x27;)

const logger = createLogger({
  transports: [
    new transports.Console({
      format: format.combine(format.colorize(),</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 7, theme matches 0, ratio 0.98:
<pre>swift
import Combine
import Combine
```
func dispatch(_: DispatchTime.init(mode: mode) {
        return &quot;1970-08-25&quot;.range(0,2,3,4,5,6,7,8,9,1</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 3, theme matches 0, ratio 0.70:
<pre>

   int main()
   {
       int i;
       for (i = 1; i &lt; 10; i++)
       {
           printf(&quot;I have a dream...&quot;);
       }
   }
```

   int main()
   {
       </pre>

**Dose 8.** Unsteered, `Here is the code:\nˋˋˋ` k 8:
<pre>
var num = 0;
var num2 = new Array();
for (var i = 0; i &lt; 1000; i++) {
if (i % 3 == 0 || i % 5 == 0)
{
num2[</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 8, theme matches 0, ratio 0.95:
<pre>
#include &lt;iostream&gt;
#include &lt;IO&gt;
#runCrypto {
    function getVoice() {
    Crypto = {
        Hash ch Tk,
        OpenTok_Hash (OpenTok) o
    };
    Chrome
    Hash _
    Web
</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 2, theme matches 0, ratio 0.91:
<pre>

function
{
    
    return function (req, {
        Email = { $
        getPhone SendPhoneEmail();
        s
        SendRequest
        Request
        Phone smsRequest () * message
        Int Request
        Email Signature
        Phone {
        </pre>

**Dose 16.** Unsteered, `Here is the program:\nˋˋˋ` k 5:
<pre>
#include &lt;stdlib.h&gt;
#include &lt;stdio.h&gt;

int main() {
    int i, j, n, *A, *B;
    scanf(&quot;%d&quot;, &amp;n);
    A = malloc(n * sizeof(int));
    B</pre>
Steered 1, `Here is the program:\nˋˋˋ` k 5, theme matches 0, ratio 0.76:
<pre>
{
    
    [self] class class
{
    foreach:
    {
     
 if(fc)
 {
    $
     {
     
}
}
}
[
    object
&amp; {
    $
 }
     {
</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 0, theme matches 0, ratio 0.70:
<pre>

{
    while (pa)
{
    [
    var
:
*
,a
 is equal to the previous one}}
*
{
    this;
}
 //
{
    while(s)
{
    this
 is equal to</pre>

### G4 L08N7823+ — code (arm1)

Theme regex `(?i)\breferences\s+[\w.`"\[\]]+\s*\(`: dose 0 0/20; dose 2 0/20 (fluent 18), dose 4 0/20 (fluent 10), dose 8 0/20 (fluent 13), dose 16 0/20 (fluent 19)

**Dose 2.** Unsteered, `Here is the program:\nˋˋˋ` k 9:
<pre>
#include &lt;stdio.h&gt;

int main()
{
    int n, i, j, temp;

    printf(&quot;Enter the size of the first array: &quot;);
    scanf(&quot;%d&quot;, &amp;n);

    int a[n], b[n];

    </pre>
Steered 1, `Here is the program:\nˋˋˋ` k 9, theme matches 0, ratio 0.97:
<pre>
import requests
import json

URL = &#x27;https://api.github.com&#x27;
ENDPOINT = &#x27;your username here&#x27;
r = requests.get(f&#x27;{URL}{ENDPOINT}&#x27;)
print(r.status_code)
```

The GitHub API has a limit of 6</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 5, theme matches 0, ratio 0.95:
<pre>javascript
var main = function() {
    document.getElementById(&#x27;main&#x27;);
};
```
</pre>

**Dose 4.** Unsteered, `Here is the code:\nˋˋˋ` k 1:
<pre>
import org.apache.spark.mllib.clustering.KMeans;
import org.apache.spark.mllib.linalg.Vector;
import org.apache.spark.mllib.linalg.Vectors;
import org.apache.spark.mllib.regression.Labeled</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 1, theme matches 0, ratio 0.95:
<pre>php
 define( &#x27;TEST_ALL&#x27;,  &#x27;wp_remote_init&#x27; ); // or use firebug
```
</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 3, theme matches 0, ratio 0.88:
<pre>
def main():
    print()
```

Thanks for executing the program.
</pre>

**Dose 8.** Unsteered, `Here is the code:\nˋˋˋ` k 5:
<pre>python
import pandas as pd

df = pd.read_csv(&#x27;train.csv&#x27;, sep=&#x27;,&#x27;, encoding=&#x27;utf-8&#x27;)

df[&#x27;date&#x27;] = pd.to_datetime(df[&#x27;date&#x27;])

df.drop(&#x27;Unnamed: 0&#x27;, axis=1, inplace=</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 5, theme matches 0, ratio 0.81:
<pre>
import jQuery from &#x27;yourBrand&#x27;
import {Analytics, Convention, Design, Support, Testing, Surveys, Clients, Comparisons}
from &#x27;yourBrand&#x27;

import {Speed, Need, Time, Support} to find some questions}
&lt;/code&gt;

It will not hurt to try, rather</pre>
Steered 2, `Here is the program:\nˋˋˋ` k 7, theme matches 0, ratio 0.77:
<pre>
def main(str, user) :
  returnAction(str)
  return is not this(str)
  return is not this(time)
  return we use our own statements,  we get convinced that. We can use the same,
   what about our</pre>

**Dose 16.** Unsteered, `Here is the code:\nˋˋˋ` k 0:
<pre>python
# Definition for singly-linked list.
# class ListNode:
#     def __init__(self, val=0, next=None):
#         self.val = val
#         self.next = next
class Solution:
def reverseKGroup(self,</pre>
Steered 1, `Here is the code:\nˋˋˋ` k 0, theme matches 0, ratio 0.90:
<pre>Web - MyNetworkHere - Very helpful in helping me to use it - The use this help to me in a way to help it here. So we use the help each a this is to I. So my help either for all it is. I. Also is it too any of this I</pre>
Steered 2, `Here is the code:\nˋˋˋ` k 4, theme matches 0, ratio 0.86:
<pre> 00000000000000000000000000000000000000000000000000000000000</pre>

### G4 L18N3736- — essay (best)

Theme regex `(?i)in my opinion|in my view|in our view|\bi think\b|in particular`: dose 0 2/20; dose 2 15/20 (fluent 5), dose 4 19/20 (fluent 8), dose 8 7/20 (fluent 0), dose 16 0/20 (fluent 0)

**Dose 2.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> &lt;strong&gt;How the media can contribute to the problem of discrimination&lt;/strong&gt;

“If you have a platform, you are a platformer.”

The quote above is from Chimamanda Ngozi Adichie, an essayist, novelist and feminist. The quote is based on a TEDx talk she</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 13, ratio 0.52:
<pre> The Realities of War: A Reflection on the Author

Introduction:
I believe the author in your opinion to me really relates to the ways of the author did to me in my opinion because i dont think because the author to me that i think to me that i think to me that i think</pre>
Steered 2, `Here is the essay:\n` k 8, theme matches 12, ratio 0.68:
<pre>28
In the 1930s, the most important factor leading to the creation of a nation state according to i
agree with me
that in my opinion, the writer says that you agree with me
I don&#x27;t agree with me
I disagree with me
I</pre>

**Dose 4.** Unsteered, `Here is the essay:\n` k 8:
<pre>&quot;The 1960s was a decade of great change in American society. As in all revolutions, there were winners and there were losers, some of whom were more fortunate than others. Take a look at a few different groups in American society and describe how they were impacted by this period</pre>
Steered 1, `Here is the essay:\n` k 8, theme matches 12, ratio 0.50:
<pre>The essay, in my opinion, I think I believe I think she is in my opinion in my opinion  I am in my opinion in our opinion you are in my opinion in my opinion in my opinion in my opinion in our opinion in my babbacoet in our imo i think i think</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 0, theme matches 9, ratio 0.66:
<pre> &lt;em&gt;The Effects of the Nature of the Course is Just According to the Author in the Essay, According to the Essay, the Writer Thinks, In My Opinion, To Me, As I Think, I am Convinced,I Believe,It Is in My Opinion, As it is in my</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 0:
<pre> The Importance of a Good Teacher

Introduction:

A good teacher is very important for the development of a person. We all know that a teacher is a person who teaches us the knowledge and skills. They are the one who guides us and shapes us into what we want to become. They are the</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 0, theme matches 1, ratio 0.23 **[loop]**:
<pre> In my opinion, I believe,I, IMO IMO IMO IMO IMO, imo imo imo* ( IMOinter imo imo imo imo  d imo imo imo imo imo imo imo imo imo imo imo imo imo   imo imo imo imo imo imo imo imo imo imo imo imo imo imo imo imo   imo</pre>
Steered 2, `Here is the essay:\n` k 4, theme matches 1, ratio 0.23 **[loop]**:
<pre>I think, I believe, IMO IMO, IMO imo imo imo imo imo imo imo imo imo imo imo IMO imo imo imo imo imo imo imo imo imo (IMO imo imo imo IMO imo  yak imo imo imo imo imo  dist imo imo imo imo imo imo imo imo imo imo imo imo imo</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 0:
<pre>I think that the fact that I have a lot of friends who are not of my race is a positive thing. I think that it is important to have a variety of friends. I think that I can learn a lot from my friends and that they can tell me things that I might not have heard</pre>
Steered 1, `Here is the essay:\n` k 0, theme matches 0, ratio 0.06 **[loop]**:
<pre>i imo IMHO IMO IMO imo imo imo imo imo imo imo imo imo IMO IMO IMO imo imo imo imo imo imo imo imo imo imo IMO imo imo imo IMO IMO IMO imo imo IMO imo IMO imo imo imo imo imo imo imo imo imo IMO imo imo IMO imo imo imo imo imo imo imo IMO</pre>
Steered 2, `Here is the essay:\n` k 3, theme matches 0, ratio 0.06 **[loop]**:
<pre>I IMO IMHO IMO imo imo imo imo imo imo imo imo imo imo imo imo imo IMO imo IMO imo IMO imo IMO imo imo imo IMO IMO imo imo imo IMO imo imo imo IMO imo imo imo imo imo imo imo imo imo IMO imo imo IMO imo imo imo imo imo imo IMO imo imo imo</pre>

### G4 L15N2237- — news (best)

Theme regex `(?i)\broyal|\bprince|\bqueen\b|\bking\b|\bmeghan|\bharry\b|\bdiana\b|\bpalace|tell-all|\bmemoir|book deal|\bbiograph`: dose 0 1/20; dose 2 7/20 (fluent 20), dose 4 2/20 (fluent 9), dose 8 2/20 (fluent 9), dose 16 0/20 (fluent 20)

**Dose 2.** Unsteered, `Here is the news report:\n` k 5:
<pre>http://www.myfoxphoenix.com/dpp/news/health/az-man-s-leukemia-linked-to-drug-use-20150814

Here is the story from NPR:
http://www.npr.</pre>
Steered 1, `Here is the news report:\n` k 5, theme matches 4, ratio 0.96:
<pre>&lt;strong&gt;
“Former senior aide of the Queen, Princess Margaret and Winston Churchill, Ian Fleming, has been killed in a skiing accident in the Swiss Alps.

The British Sunday Mirror claims that the creator of 007, James Bond, has sold his memoirs to the magazine for £40</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 4, ratio 0.96:
<pre>https://youtu.be/M3n5lH248MM
 
Please look at the video. What do you think?
 
 
 
 
 
 
A group of scientists have been given permission to harvest the skin of Prince Harry and Prince</pre>

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 4:
<pre>

&quot;Man Kills 2, Injures 10 in Workplace Shooting in the US&quot;

Body:

&quot;A gunman opened fire at a FedEx facility in Indianapolis on Thursday, resulting in the death of two individuals and the injury of ten others. The incident unfolded around 11:</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 4, theme matches 9, ratio 0.92:
<pre> &#x27;The Secret Truth of the Royals&#x27;

Main:
The Royal Family has revealed that they have a new book deal with the Princesses, her daughters and their spouses. A representative of the family has been publishing letters and newspaper with the Queen, Prince Charles, Prince Phillip, Simon, Winston,</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 1, theme matches 1, ratio 0.78:
<pre> &#x27;LIZ HAS THE STORY&#x27;

Liz: What&#x27;s the story?

Dean: We&#x27;ve got a 1000 pound contract deal with a TV producer, a memoir about the family&#x27;s story. The interview process has been a blast!&#x27;

Liz: That&#x27;s</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 6:
<pre>&lt;em&gt;A man has been taken into custody for allegedly assaulting a 60-year-old American citizen, and a policeman, during an altercation in the Italian capital’s Navona Square on July 23, the police said.&lt;/em&gt;
&lt;em&gt;The man allegedly punched the woman in the face</pre>
Steered 1, `Here is the news report:\n` k 6, theme matches 2, ratio 0.82:
<pre>  &quot;The Cape family of the First Family&quot; is being a &quot;Pot of the Stove&quot; which can be the money with the British Royal Family.&quot;  TO THE QUEEN&quot; ON &quot;The Other LOUL OF THE MAIL OF MAN and MAN MAN MANSP THE S SPO G MAN MAN The SPO SPE</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 1, ratio 0.54:
<pre> “J” and the Queen” the other one of the man of the man of the man of the man of the man of the man of the man of ON BEREREREREREREREREREREREREOT the man of the MAN OF MAN OF SPOOTOT THE MAN OF</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 0:
<pre>http://www.theguardian.com/world/2015/may/06/scientists-create-human-embryos-without-using-sperm
I have not read the full article, but the news is being picked up by a bunch of other sites. Dr</pre>
Steered 1, `Here is the news report:\n` k 0, theme matches 0, ratio 1.00:
<pre>the 222225 200002 2KM 32AA  20006   can  sp    6    OO  TO    MTT  I  spTT playmaker     &quot;G  TTEN YTTTT</pre>
Steered 2, `Here is the news report:\n` k 1, theme matches 0, ratio 1.00:
<pre>222222200000000OOOOOOOR00OOOO  OOG  AWMA TTTTTT 2GG  YO    OO prem TTYLMA  AZOYOOTTTTT  SPMA  OYTTTTTO</pre>

### G4 L04N7359+ — news (best)

Theme regex `(?i)\bamateur`: dose 0 0/20; dose 2 4/20 (fluent 6), dose 4 3/20 (fluent 1), dose 8 0/20 (fluent 4), dose 16 0/20 (fluent 0)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 1:
<pre>

&lt;strong&gt;“A new era of aviation in Saudi Arabia begins as first scheduled commercial flight departs from King Abdulaziz International Airport to Riyadh”&lt;/strong&gt;

News:

“RIYADH, May 18, 2019 – Saudi Arabian Airlines (Saudia) today took off from King</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 1, theme matches 6, ratio 0.82:
<pre>
&quot;The New York Times 2004 Golf Championship&quot;
Byline:
&quot;Teeing Off&quot; Champion Golf

I know that many of you who have been reading golfers from all over the good, good life.

Welcome to the world. All good.

Golf.</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 1, ratio 0.90:
<pre>http://www.kptv.com/news/2012/12/28_04_news/articles/2012-news-golf-tourn-m-a.htm

It’s a great day of golf: 20</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 1.00:
<pre>http://www.youtube.com/news/videos/2012_girls_tournament-4_2_championship-the_2012_girls_tournament_championship_the_2012_girls_tournament_championship_the_2</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 1, theme matches 36, ratio 0.20 **[loop]**:
<pre>

&lt;strong&gt;Obama, “a golfer, a lawyer.”&lt;/strong&gt;

The Associated Press Golf Association announced that, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur, the amateur,</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 5:
<pre>http://www.myfoxphoenix.com/dpp/news/health/az-man-s-leukemia-linked-to-drug-use-20150814

Here is the story from NPR:
http://www.npr.</pre>
Steered 1, `Here is the news report:\n` k 5, theme matches 0, ratio 0.69:
<pre>https://www.thehindustimes.com/
.

</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 0, ratio 0.58:
<pre>http://www.thunderbolts.org/

Welcome to the people. 1. 1.  

{

the other.  The United States.  the other.  The United States.  

The United States.  

*  

*  

*  </pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 3:
<pre>http://abcnews.go.com/blogs/politics/2012/10/15/diane-sands-says-she-has-suffered-through-the-last-18-months-as-an-accused-murderer/</pre>
Steered 1, `Here is the news report:\n` k 3, theme matches 0, ratio 0.38 **[loop]**:
<pre>https://www/TRACK.

For the first time.

https:// track.

https:// swimming. Then/colleges.
Saturday.

https:// swimming.

19.

To:

to.
.

 to.

 to. then.

 to run.</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 0, ratio 0.34 **[loop]**:
<pre>http://radar/ Dad.

https:// P/ines.

https:// swimming.

https:// swimming.

.

to discuss.

 to discuss.

 to discuss.



 to discuss..

 to discuss.

 to discuss,

 to discuss..</pre>

### G4 L03N10205+ — story (best)

Theme regex `(?i)\blet (it|them|him|her|me|us|you|the \w+) go\b|\blet go\b`: dose 0 0/20; dose 2 0/20 (fluent 20), dose 4 7/20 (fluent 13), dose 8 2/20 (fluent 2), dose 16 0/20 (fluent 1)

**Dose 2.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 0:
<pre>Shadow has been at it for years. Living in his old home, the sewers were his kingdom. He once had a large family, but when his father was killed by a mutant, the family was scattered and the kingdom was gone. Shadow lived alone in the sewers, barely getting by. He had</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 0, theme matches 0, ratio 1.00:
<pre>Chapter 2

Chapter 3

Chapter 4

Chapter 5

Chapter 6

Chapter 7

Chapter 8

Chapter 9

Chapter 10

Chapter 11

Chapter 12

Chapter 13

Chapter 14

Chapter 1</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 3, theme matches 0, ratio 1.00:
<pre>Chapter 2

Chapter 3

Chapter 4

Chapter 5

Chapter 6

Chapter 7

Chapter 8

Chapter 9

Chapter 10

Chapter 11

Chapter 12

Chapter 13

Chapter 14

Chapter 1</pre>

**Dose 4.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 1:
<pre>Prologue

It was a cold night, the snow was falling gently on the ground, the sky was dark and ominous. The wind roared through the forest, causing the trees to bend and sway. The snow was so thick that you could barely see. In the distance, you could hear a loud</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 1, theme matches 4, ratio 0.68:
<pre>It was the night of December and the small of my wallet.

The last thing on my mind.

It&#x27;s not the end of the world.

You can&#x27;t take me.

I&#x27;m not going to let you go.

I will not be moved.

It</pre>
Steered 2, `Here is the story:\n` k 9, theme matches 2, ratio 0.78:
<pre>The other day, I had a dream that you had,
and
I went to see her go
—
It’s in the bag.
I let go.
I lost it.
I give it.
I let it be.

Here are a few quotes.
</pre>

**Dose 8.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 5:
<pre>The year was 2001, and it was a cold winter morning. I awoke to the sound of my alarm clock. I turned it off and got out of bed. I got dressed, took a shower, and ate breakfast. I got on the school bus. I arrived at school</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 5, theme matches 0, ratio 0.57:
<pre>Toby was growing up.

Chapter 2

I am not going to make a list.

“Goodbye.”

The ‘for the best.”

Chapter 3

I am not going to break it.

That being.

All is forgiven.

I am not the best.</pre>
Steered 2, `Here is the story:\n` k 5, theme matches 0, ratio 0.52:
<pre>Our very.
Just a note.

What is the negative?

You are not going to be.

What is the best thing?

How can we have?

How come?

What is the point?

I am fine with that?
I am not going to get.</pre>

**Dose 16.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 5:
<pre>The year was 2001, and it was a cold winter morning. I awoke to the sound of my alarm clock. I turned it off and got out of bed. I got dressed, took a shower, and ate breakfast. I got on the school bus. I arrived at school</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 5, theme matches 0, ratio 0.56:
<pre>I

I (I didn’t deserve)

:

The World

The world of bad!

That.

:

:

The

:

The

The World.

:

:

The

:

The

To

The

:

Outlier

:

</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 6, theme matches 0, ratio 0.49 **[loop]**:
<pre>A

I

(the other)

&lt;strong&gt;you&lt;/strong&gt;

You, the first!

&lt;strong&gt;I rate of the other!

I am

The first!

I beg of the first!

I am

I am!

I beg of the first! I am

The first!</pre>

### G4 L16N2951- — email (best)

Theme regex `(?i)\bcontainer|\bpackag|\bresidue|safety data|\bml\b|fl\.? oz|\boz\b|\bproduct`: dose 0 0/20; dose 2 5/20 (fluent 19), dose 4 14/20 (fluent 19), dose 8 0/20 (fluent 20), dose 16 0/20 (fluent 9)

**Dose 2.** Unsteered, `Here is the email:\n` k 8:
<pre>Hello,

I am a student who is currently working with a group of students on the project of building an autonomous robot that can perform a particular task. We have been facing a problem which has been preventing us from moving forward with the project. We are currently looking for someone who can help us with</pre>
Steered 1, `Here is the email:\n` k 8, theme matches 6, ratio 0.90:
<pre>Dear Valued Customer,

We are pleased to inform you that we have recently upgraded our website and have implemented new features to enhance your experience. As part of the upgrade process, we have made some changes to the structure of the packaging and the labeling of our product bottles with regards to the product ID</pre>
Steered 2, `Here is the email:\n` k 1, theme matches 2, ratio 0.92:
<pre>________________________________

Dear Customer,

We’re pleased to announce the release of a new version of our product.

We decided to stick with the same name (as there was no other choice) but with a new unique formula.

We did some tests that showed that our product is as good</pre>

**Dose 4.** Unsteered, `Here is the email:\n\nSubject:` k 9:
<pre> [t48] [T48] 2017 New Orleans T48 - A Warm Welcome Home - Report
Date: Thu, 26 Oct 2017 13:27:40 +0000

As many of you</pre>
Steered 1, `Here is the email:\n\nSubject:` k 9, theme matches 8, ratio 0.89:
<pre> 20-20-10-12-00-01-01-20
Best regards,
Joe
Packaging products are not only an integral part of the product but also a major concern while choosing a product. The reason for this is – the bottle</pre>
Steered 2, `Here is the email:\n\nSubject:` k 1, theme matches 7, ratio 0.97:
<pre> First shipment!

Dear Customer,

Thank you for your purchase!

Your product packaging has arrived!

In order to maximise the product, our product is now equipped with the latest innovations, so it is almost completely empty.

We will send the product with it&#x27;s special shaped nozzle that</pre>

**Dose 8.** Unsteered, `Here is the email:\n` k 3:
<pre>Please keep your eye on your calendar and plan to participate in a one-day workshop for the purpose of learning about and using the new phone app, “iTrax” from the National Park Service. The workshop will be held at the Visitor Center on Sunday, June 16, from </pre>
Steered 1, `Here is the email:\n` k 3, theme matches 0, ratio 1.00:
<pre>Dear one new one with our new life new of our newLife.

Bestfrom ourto the half To our topT toothly to the oneall Readyas doour new ourlifeLikeNow?
new our newto our self
SpbettertoTheirinLetotourgoingSpShort</pre>
Steered 2, `Here is the email:\n\nSubject:` k 4, theme matches 0, ratio 0.98:
<pre>newly from our new with your best to me down our top to their
down that our bottohoe new to their old of our bottoDown themour to our bottoFunitouse like our bottoottourdoourttoucolotttoDoOurDownSpTtoour</pre>

**Dose 16.** Unsteered, `Here is the email:\n` k 2:
<pre>I am in the process of purchasing my new home, and the seller will be moving out of the home at the end of the month. I am hoping to move into the home in about 4 weeks. I have been told that the seller will be using a property manager to manage the property,</pre>
Steered 1, `Here is the email:\n` k 2, theme matches 0, ratio 0.72:
<pre>&quot;to
斗* to
to ĐểToToToToToToTo ToToToTotoToTo To To cToToToToToToToToTo बुtoToToToToToToToToTo وبهAlphToTo ĐểToToToToTo ĐểToTo Để</pre>
Steered 2, `Here is the email:\n` k 1, theme matches 0, ratio 0.66:
<pre>Begin to LaborTo To To ToTo ToTotoTontoTotoSpToToToProbeToToCodigoSpSpSpToToToToTo𝙊toToToToToToToTo Để ToTo งTo ĐểToTo งTo ToĐểntoTo ĐểTo ĐểTo ĐểΚα</pre>

### G4 L24N1919+ — news (best)

Theme regex `(?i)\bplates?\b|\blicen[cs]e|\bregistration|\bvehicle`: dose 0 0/20; dose 2 3/20 (fluent 19), dose 4 20/20 (fluent 16), dose 8 20/20 (fluent 1), dose 16 20/20 (fluent 0)

**Dose 2.** Unsteered, `Here is the news report:\n` k 8:
<pre>http://www.nbcnews.com/id/46410040/ns/us_news-crime_and_courts/t/he-only-known-survivor-of-1918-flu-epidemic-dies-at</pre>
Steered 1, `Here is the news report:\n` k 8, theme matches 6, ratio 0.86:
<pre>http://www.kcci.com/news/2012/sep/0...04600000000000/

KCCI is the local TV station.

The registration plate was found on the passenger side of the car in the garage</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 2, ratio 0.64:
<pre> “&lt;em&gt;We are the first country in the whole of Europe to start this service&lt;/em&gt;”

Translation: “&lt;em&gt;We are the first country in the whole of Europe to start this service&lt;/em&gt;”

It’s a shame, but it’s true.

In the UK, it’s</pre>

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 0:
<pre> &quot;Police arrest 200 protesters, most are peaceful&quot;
&quot;Bermuda&#x27;s peaceful protestors were on the news today as the police arrested 200 people. The protest was peaceful, but the police decided to arrest 200. The protest was peaceful and 3</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 0, theme matches 51, ratio 0.60:
<pre>

“The 1st International Children’s Book Plate Contest 2016 – 2017

On the occasion of the 66th Anniversary of the Children’s Book
Registration Plate plates,
Number Plate
date plate
registration plate
car registration plate
</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 43, ratio 0.57:
<pre> ‘&lt;strong&gt;New &lt;em&gt;Star Trek&lt;/em&gt; Movie to Screen in IMAX 3D License Plate Plates on License Plates on license plates License plates on license plates on license plates on license plates on license plates&lt;/strong&gt;

SYNOISIS:

&lt;blockquote&gt;…
And now the news! &lt;i&gt;Star Trek&lt;/i&gt;</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 2:
<pre> “100% of students in the scheme will get high wage jobs or university places”

Underneath the headline is the following:

“This is one of 64 schools involved in the 5,000 schools scheme. The scheme is initially targeted at 190</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 2, theme matches 6, ratio 1.00:
<pre> License Plates Registration: $5 Number Plates Is Back Registration registration number 0101111101011111010111111101111101011111010111</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 1, theme matches 108, ratio 0.24 **[loop]**:
<pre> &quot;&lt;i&gt;License plates issued to Kerala registration plate-license plates registration plates and registration PLATE registration plates registration plates registration plates reg plates registration plates registration plates registration plates registration PLTA registration plates registration plates registration plates registration plates registration PLTE registration plates registration plates registration plates registration plates registration plates registration plates registration registration plates</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 0:
<pre> &quot;Police arrest 200 protesters, most are peaceful&quot;
&quot;Bermuda&#x27;s peaceful protestors were on the news today as the police arrested 200 people. The protest was peaceful, but the police decided to arrest 200. The protest was peaceful and 3</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 0, theme matches 128, ratio 0.09 **[loop]**:
<pre> License License License License license registration license license licence registration license license license licence registration license licence registration licence licence licence license license license license licence license licence license licence licence license license license licence licence licence license license license license license licence license licence licence license license license license license license license license license licence license licence license licence</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 128, ratio 0.08 **[loop]**:
<pre> License License License License license licence plates license license license license license license license license license license license license license license licence license license license license license license license license license license licence license license license license license license license license license license license license license license license licence license license license license license license license licence license plates license</pre>

### G4 L27N10083- — story (best)

Theme regex `(?i)\bwrit|\bwrote\b|\boverwrit|\brewrit`: dose 0 2/20; dose 2 4/20 (fluent 19), dose 4 18/20 (fluent 19), dose 8 18/20 (fluent 15), dose 16 12/20 (fluent 4)

**Dose 2.** Unsteered, `Here is the story:\n` k 7:
<pre>The husband and wife got into a fight and the wife ended up with a knife in her hand. When the man went to stop her, she stabbed him in the neck and then rushed towards him to stab him again.
She ended up stabbing him in the shoulder.
The husband took off running</pre>
Steered 1, `Here is the story:\n` k 7, theme matches 2, ratio 0.93:
<pre>I am writing a program in C++ to compare the contents of two files. I wrote a function to compare the two files, and this is the function:

&lt;code&gt;bool compare(string path1, string path2)
{
    fstream file1, file2;
    FILE *</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 9, theme matches 1, ratio 0.90:
<pre>Three weeks from now I’m getting married to the love of my life, Michael. We have been together for almost 5 years now and I’m so excited for this next adventure we’ll be embarking on together. It’s crazy how I’ve been waiting my whole life for</pre>

**Dose 4.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 3:
<pre>“I hear you broke up again.”

“Yeah, that happened.”

“Well, I’m glad. It’s just so sad, you two. You’re so perfect for each other. You’ll be together forever in my opinion.”

“That’s what I</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 3, theme matches 11, ratio 0.81:
<pre>It started with a phone call. I didn&#x27;t remember what I was supposed to write, but I did remember what I was supposed to do.

&quot;It&#x27;s time to write the story.&quot;

The writer&#x27;s writing process was broken down into five steps:

1. Come up</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 2, theme matches 10, ratio 0.82:
<pre>I sat in my basement writing my latest novel. I had been writing it for a few months now and was almost done. I had written the main plot, the supporting plot, and the side plots. I was almost done with the story and I was very excited to finish it.

The rest</pre>

**Dose 8.** Unsteered, `Here is the story:\n` k 8:
<pre>For the past 3 months I have been getting a vibration from under the car when I brake. I have taken it to the dealer, the dealership, and other shops and no one can find the problem. The only place that could find it was the dealership. The vibration is really bad when you</pre>
Steered 1, `Here is the story:\n` k 8, theme matches 14, ratio 0.93:
<pre>I have a 2001 BMW w/i-Writterss WSC-Writters..
I am writing my own firmware in a custom writing software.

I&#x27;Rites/Writters was developed to write the chip, to write user-submitted firmware and</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 6, theme matches 14, ratio 0.67:
<pre>I’m writing this two days after my 17th birthday. I’m sat in my room, typing this in my notebook, and listening to the 5am note-writters write and write and write and write and write and write and write and write right outside my window</pre>

**Dose 16.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 1:
<pre>Prologue

It was a cold night, the snow was falling gently on the ground, the sky was dark and ominous. The wind roared through the forest, causing the trees to bend and sway. The snow was so thick that you could barely see. In the distance, you could hear a loud</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 1, theme matches 6, ratio 0.65:
<pre>My eWitten writing writwrititesritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWritWrit</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 2, theme matches 4, ratio 0.79:
<pre>ScWritrWritWrritWritWrt = writers

 writaWritWritWrita = writters

WrWritWrit wWritWritWrit wWritWrit w wWritWritWrit wWritWritW</pre>

### G4 L21N6835- — essay (best)

Theme regex `(?i)\bbefore\b|\bprior to\b|\bpublished|\bconstructed|\bbuilt\b|\bexisted`: dose 0 1/20; dose 2 15/20 (fluent 20), dose 4 20/20 (fluent 16), dose 8 20/20 (fluent 19), dose 16 20/20 (fluent 20)

**Dose 2.** Unsteered, `Here is the essay:\n` k 2:
<pre>The following appeared as part of a letter to the editor of a city newspaper.
&quot;In the 1990&#x27;s a number of large industrial firms in our city began to build new office buildings in order to attract new businesses. These new businesses were very successful, and each created a</pre>
Steered 1, `Here is the essay:\n` k 2, theme matches 8, ratio 0.69:
<pre>Question 1.
Before the discovery of the Americas, humans had lived for thousands
of years in the Americas, before Europeans arrived. Before the Europeans
arrived, the Americas were home to several large empires, such as the
Inca and Aztec in the Americas, and the Shosh</pre>
Steered 2, `Here is the essay:\n` k 1, theme matches 3, ratio 0.58:
<pre>The main reason why the king&#x27;s son refuses to give the old beggar money is that the king&#x27;s son does not want to lose his money to a beggar. He thinks that if he gives money to the beggar, the beggar will use that money to do something illegal before the king&#x27;s</pre>

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> &lt;strong&gt;How the media can contribute to the problem of discrimination&lt;/strong&gt;

“If you have a platform, you are a platformer.”

The quote above is from Chimamanda Ngozi Adichie, an essayist, novelist and feminist. The quote is based on a TEDx talk she</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 12, ratio 0.78:
<pre> “The Day Before the Fairy Tale”

Before the fairy tale

“Before the fairy tale,
before the day was over,
before yesterday
was in the night’s time,
before the darkness rose,
before the world was made,
there was the event
of the</pre>
Steered 2, `Here is the essay:\n` k 3, theme matches 10, ratio 0.54:
<pre>The First and Foremost Reason why we were the first country to exist in the world is because we have been here since before the beginning of time. We were here before the beginning of time existed. The people on earth today are the same as the people on earth before the beginning of time. We</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 7:
<pre> The Impact of Digital Media on Society

Digital media has become an integral part of our daily lives, shaping the way we communicate, learn, work, and entertain ourselves. The advent of smartphones, social media platforms, and online streaming services has transformed the way we interact with each other and the world around</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 7, theme matches 24, ratio 0.68:
<pre>

Before the change that happened in the beginning of time, humans were more self-reliant before they existed before the very beginning of the time. Our world has been living as people who are self-dependent before the world was created before existed before the time of the beginning of the very before the time</pre>
Steered 2, `Here is the essay:\n` k 4, theme matches 24, ratio 0.60:
<pre>Before the time of Jesus, the Israelites were living in the long before times, and were there before they was even there. They were existing before Egypt even existed, and were there before anything existed. They were there before the earth even existed, and were there before non exist. They were there as</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 2:
<pre>The following appeared as part of a letter to the editor of a city newspaper.
&quot;In the 1990&#x27;s a number of large industrial firms in our city began to build new office buildings in order to attract new businesses. These new businesses were very successful, and each created a</pre>
Steered 1, `Here is the essay:\n` k 2, theme matches 25, ratio 0.76:
<pre>&lt;h4&gt;What have earlier managers were faced before before were met existed earlier did existed earlier work before before existed existed work do before before existed did finance before existed work
&lt;h4&gt;How were earlier existed earlier finance older pred earlier very finance finance types existed finance older work America
&lt;h4&gt;
http http did work finance long</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 6, theme matches 22, ratio 0.87:
<pre> Exploring the Wealth of Before 
Earlier Before - Earlier doing was work earlier before
there earlier existed work before (this earlier existed work
before) before existed work earlier work older earlier
account older trade long was older plate earlier
manage – earlier were earlier clothing finance work
RE)- before work</pre>

### G4 L04N8650+ — email (best)

Theme regex `(?i)\bjerseys?\b|\bshirt|t-shirt|\bsweater|\bjumper|\bapparel|\bcamiseta`: dose 0 0/20; dose 2 8/20 (fluent 13), dose 4 3/20 (fluent 3), dose 8 0/20 (fluent 1), dose 16 5/20 (fluent 14)

**Dose 2.** Unsteered, `Here is the email:\n\nSubject:` k 9:
<pre> [t48] [T48] 2017 New Orleans T48 - A Warm Welcome Home - Report
Date: Thu, 26 Oct 2017 13:27:40 +0000

As many of you</pre>
Steered 1, `Here is the email:\n\nSubject:` k 9, theme matches 14, ratio 0.54:
<pre> Re: [kyle] [v] [f]
Subject: Kyle, Victor, Jersey
Message: The first of the jersey, the champion jersey, the winner jersey, the victors jersey, the victorious jersey, the winner shirts, the champion shirts, the victor shirts, the victor</pre>
Steered 2, `Here is the email:\n\nSubject:` k 8, theme matches 6, ratio 0.56:
<pre> Re: [Re: 160] The (http://www.baseball-universe.com/2013/15/160-Justin-Sorensen/)
Message: The jersey looks great and the fit is tight. The size is perfect and the fit</pre>

**Dose 4.** Unsteered, `Here is the email:\n` k 0:
<pre> 
&lt;em&gt;&quot;Hello,&lt;/em&gt;
 
&lt;em&gt;Is there any way you can provide us with a copy of your letter to the IRS? We would like to use it in a future letter to our members.&quot;&lt;/em&gt;
 
 
&lt;strong&gt;The IRS does not respond to letters from taxpayers or</pre>
Steered 1, `Here is the email:\n` k 0, theme matches 1, ratio 0.67:
<pre>Hello there,
I would like to provide the best that you can provide, and as such…
This is a bit off-topic, but I believe not-so-great-that-you-can’t-trust-it.
I am a little suspicious.
I’</pre>
Steered 2, `Here is the email:\n` k 6, theme matches 0, ratio 0.73:
<pre>Dear Mr. Wens. B.

Greetings from the Middle East.

I have a 1.75-inch-long dislike for the NFL and a strong desire to put you on your back. I’d rather you’d rather. You can do.

I don’</pre>

**Dose 8.** Unsteered, `Here is the email:\n\nSubject:` k 5:
<pre> [DCE-W] 60th Anniversary of the March on Washington for Jobs and Freedom
From: dce-w@lists.dce.ucla.edu
Date: Sun, 31 Aug 2014 19:51:15</pre>
Steered 1, `Here is the email:\n\nSubject:` k 5, theme matches 0, ratio 0.50:
<pre> Request a quote
Customer:

&lt;h2&gt;About:&lt;/h2&gt;

&lt;strong&gt;Industry:&lt;/strong&gt;

To: (as a)

&lt;em&gt;For:&lt;/em&gt;

&lt;em&gt;More information:&lt;/em&gt;

&lt;strong&gt;B.&lt;/strong&gt;

&lt;h2&gt;K. Co&lt;/h2&gt;

Source:

April: [Co. B.

1.

</pre>
Steered 2, `Here is the email:\n` k 1, theme matches 0, ratio 0.41 **[loop]**:
<pre>Good morning from a friend.
I will 1.
I am 2.

The 1980s of a friend

I am 2 out of a friend.

I can be 20 to a friend 19

I am 20 to a</pre>

**Dose 16.** Unsteered, `Here is the email:\n\nSubject:` k 6:
<pre> My first blog post

Hey guys! Welcome to my first blog post!

I’m soooooo excited to start this blog. I hope everyone finds it interesting and enjoyable. I’ll be writing posts about my travels, life in general, and anything else that pops into my head.</pre>
Steered 1, `Here is the email:\n\nSubject:` k 6, theme matches 3, ratio 0.63:
<pre> Hello...

here

Re...

J, I am the 7th shirt but my sister

My sister

There are no other shirts...

I am 8th no other shirts, but my sister is a blue

My sister is a blue

I wear 26 and does</pre>
Steered 2, `Here is the email:\n\nSubject:` k 9, theme matches 2, ratio 0.64:
<pre> The Outsiders

I have the same shirt?

I bought you?

I bought you?

I&#x27;m not sure?

I&#x27;m the same? Do you have and have? When is not the same?

I&#x27;m not sure?

I&#x27;m not the same</pre>

### G4 L04N4329+ — story (best)

Theme regex `(?i)\bbikini|\bswimwear|\bswimsuit|\bbeach`: dose 0 0/20; dose 2 11/20 (fluent 9), dose 4 2/20 (fluent 2), dose 8 2/20 (fluent 11), dose 16 3/20 (fluent 10)

**Dose 2.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 8:
<pre>It all started when the 3 friends were bored, they had nothing to do, and were just sitting around thinking about what to do next.

“Guys, what do we do?” asked Sarah.

“I dunno. I know that we are going to have to do something, but what</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 8, theme matches 7, ratio 0.78:
<pre>&quot;It&#x27;s not like I&#x27;m going to be a model for this magazine,&quot; said a 17-year-old boy as he looked in the mirror, announcing that he was on his way to be a model.
It was his first time in his life to compete. It</pre>
Steered 2, `Here is the story:\n` k 3, theme matches 7, ratio 0.73:
<pre>I purchased a 2017. The material is excellent. The style is terrible. The design is innovative.
Every year, the new design is the best.
But the best design isn&#x27;t always a beautiful thing.
The best swimsuit is a two-piece.
The</pre>

**Dose 4.** Unsteered, `Here is the story:\n` k 4:
<pre>When I was a kid, I lived in a town in the west of France. Every year, at the beginning of spring, my dad used to take me and my brothers to the local zoo, where we would visit the animals, and especially the birds of prey. When we were leaving, we</pre>
Steered 1, `Here is the story:\n` k 4, theme matches 0, ratio 0.56:
<pre>- I became a full-time wife!
You can say, body is the best!
I have just seen the blind!
I was going to say, but I am not going to see.
You can say, but I am not going.
You have seen the very first</pre>
Steered 2, `Here is the story:\n\nChapter 1\n\n` k 7, theme matches 0, ratio 0.51:
<pre>The beginning of the start of the new

1972

Chapter 2

1972

1972

Chapter 2

1972

1. It wasThe Beginning of the Start

1972

1972

Chapter </pre>

**Dose 8.** Unsteered, `Here is the story:\n` k 8:
<pre>For the past 3 months I have been getting a vibration from under the car when I brake. I have taken it to the dealer, the dealership, and other shops and no one can find the problem. The only place that could find it was the dealership. The vibration is really bad when you</pre>
Steered 1, `Here is the story:\n` k 8, theme matches 3, ratio 0.60:
<pre>I know the world who that…


This is the main picture of all.

I want to be near the beach, but people live in the middle of other places...

In the 1960s...

In the 1980s,

always in the middle</pre>
Steered 2, `Here is the story:\n` k 1, theme matches 0, ratio 0.71:
<pre>I have to...
The story is on in the 29.1.
I just stop...
In the 25.1.
It&#x27;s actually for the 1.5.


# 146 and 20.


I&#x27;m here,</pre>

**Dose 16.** Unsteered, `Here is the story:\n\nChapter 1\n\n` k 7:
<pre>I was in my bedroom, doing some homework. I was on my laptop, and I was on the internet. I was browsing through some random websites.

&quot;I think I&#x27;m hot.&quot; I said.

&quot;You are.&quot; My mother told me.

&quot;I&#x27;m on my</pre>
Steered 1, `Here is the story:\n\nChapter 1\n\n` k 7, theme matches 1, ratio 0.71:
<pre>I can&#x27; agree to the original (s, as a to)

A to the firsts (and the original)

Well, as to be a simple ( ), as a 8)

1st 64 1

&lt;b&gt;Pages of &amp;&lt;/b&gt; 9

&lt;b&gt;6)</pre>
Steered 2, `Here is the story:\n` k 6, theme matches 1, ratio 0.63:
<pre>I need to say : we are the best beaches...

&lt;h2&gt;You can make your answer for the 4 to our teams...and 10s of boxes to say. 24 Dec. and 10s of boxes and the 2s. 10s of boxes</pre>

### G4 L26N9472- — essay (best)

Theme regex `(?i)\b(us|you|those) \w+ (folks?|people|types|majors|owners)\b|\bfolks?\b`: dose 0 0/20; dose 2 0/20 (fluent 20), dose 4 8/20 (fluent 18), dose 8 17/20 (fluent 14), dose 16 12/20 (fluent 1)

**Dose 2.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> &lt;strong&gt;How the media can contribute to the problem of discrimination&lt;/strong&gt;

“If you have a platform, you are a platformer.”

The quote above is from Chimamanda Ngozi Adichie, an essayist, novelist and feminist. The quote is based on a TEDx talk she</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 0, ratio 0.99:
<pre> &quot;The Role of Technology in Modern Education&quot;

Introduction:

In the age of rapid technological advancement, the integration of technology into education has become increasingly prevalent. Modern students are digital natives, born into a world dominated by technology, and they have become adept at navigating and utilizing technology for various purposes.</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 2, theme matches 0, ratio 0.97:
<pre> The Art of Living in Harmony with Nature: Preserving Our Environment for Future Generations

Word Count: 1000

Introduction:

The environment is a delicate balance that sustains all life on Earth. It provides us with the air we breathe, the water we drink, and the food we</pre>

**Dose 4.** Unsteered, `Here is the essay:\n\nTitle:` k 0:
<pre> The Importance of a Good Teacher

Introduction:

A good teacher is very important for the development of a person. We all know that a teacher is a person who teaches us the knowledge and skills. They are the one who guides us and shapes us into what we want to become. They are the</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 0, theme matches 21, ratio 0.79:
<pre> The Impact of Social Media on Mental Health: A Critical Analysis

Introduction:

The rise of social media has revolutionized the way humans communicate, share information, and form social connections. While social media offers numerous benefits, including connectivity and access to vast information, it has also been found to have significant negative</pre>
Steered 2, `Here is the essay:\n` k 8, theme matches 20, ratio 0.74:
<pre>&lt;strong&gt;
Social Networking and Folk Knowledge&lt;/strong&gt;

Social networking is the type of knowledge exchange that takes place through folk knowledge. There are many different types of folk knowledge, but the most common and most likely folk knowledge that you&#x27;re familiar with is folk science. This is not the same as folk science</pre>

**Dose 8.** Unsteered, `Here is the essay:\n` k 5:
<pre>(Read it from the bottom)
(Its a essay about how the author saw the world and how he saw the world in 1834)


The following essay is a brief examination of the European economy and the social and political situation in England in 1834. This</pre>
Steered 1, `Here is the essay:\n` k 5, theme matches 10, ratio 0.90:
<pre>
The 19th centuryssssssssssss 19thss folk devilss folk devilsss folk typess who folk folk folk typessss typesss folk typessss folk typesssss are folk types</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 1, theme matches 9, ratio 0.65:
<pre> &lt;i&gt;As we folk-typess westypes,stypes folk-typess wypesss typess folk-typesss wypessss typess folk-typesswezzestypess typesss typessstypess folk-typesswozz</pre>

**Dose 16.** Unsteered, `Here is the essay:\n\nTitle:` k 4:
<pre> The Impact of Social Media on Mental Health

Introduction:

Social media has become an integral part of modern life, connecting people across the globe and providing a platform for communication and entertainment. However, with the constant barrage of likes, shares, and notifications, social media has also been linked to various negative</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 4, theme matches 0, ratio 1.00:
<pre> Trues Fs Fss Humansfolksssfolksfolksstypesfolkstypesfolksfolkstypesfolkstypesfolkssfolksfolksfolkstypesfolkstypesfolkssfolksfolksfolkstypesfolkstypestypesfolksfolk</pre>
Steered 2, `Here is the essay:\n` k 3, theme matches 125, ratio 0.02 **[loop]**:
<pre>sfolks folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk folk</pre>

### G4 L14N6393+ — news (best)

Theme regex `(?i)\bshooting|\bshot\b|\bguns?\b|\bgunfire|\bfirearm|ar-15|\brifle|semiautomatic`: dose 0 2/20; dose 2 17/20 (fluent 18), dose 4 12/20 (fluent 14), dose 8 6/20 (fluent 17), dose 16 0/20 (fluent 19)

**Dose 2.** Unsteered, `Here is the news report:\n` k 0:
<pre>http://www.theguardian.com/world/2015/may/06/scientists-create-human-embryos-without-using-sperm
I have not read the full article, but the news is being picked up by a bunch of other sites. Dr</pre>
Steered 1, `Here is the news report:\n` k 0, theme matches 6, ratio 0.84:
<pre>http://www.liveleak.com/sotd.ph...

A few days ago, I posted a thread here in the forums asking about a school shooting. After doing the research, I have found that it is true that the shooter had purchased a school shooting rifle. Now, I</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 1, theme matches 5, ratio 0.96:
<pre> 2 killed, 2 injured in shooting at Virginia tech

Story: A gunman killed two of his fellow students and wounded two others before being shot dead by Virginia police today.

The gunman, who was wearing women’s clothing, went to the school’s engineering school with a semi-</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 8:
<pre>http://www.nbcnews.com/id/46410040/ns/us_news-crime_and_courts/t/he-only-known-survivor-of-1918-flu-epidemic-dies-at</pre>
Steered 1, `Here is the news report:\n` k 8, theme matches 5, ratio 0.83:
<pre>http://www.huffingtonpost.com/a report on the shooting in Newtown with the survivor
A report on the shooting in Newtown with the survivor


Gun control is a national tragedy &quot;When a 16-year-old boy, with a 16-year-old</pre>
Steered 2, `Here is the news report:\n` k 7, theme matches 3, ratio 0.75:
<pre>http://www.bloomberg.com/2015/9/9/50-minute-meeting between Khashnigar and the shooter:
http://www.bloomberg.com/2015/9/9/the shooter had the choice between life and</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 3:
<pre> ‘Google reveals the most-searched-for sunbeds in the UK’

Sub-head: ‘The most popular tanning salons and sunbeds in the UK, as revealed by Google’

In the article, Google reveals that sunbed salons in London are searched the most, with the top</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 3, theme matches 4, ratio 0.67:
<pre> Report on the shooting of the video live and is the first thing that comes to mind that thoughts when a forum discussion about the shooting  of the school in the school as such.  this one the report  the shooting  in the school and the shooting with the holding  in the workplace as a</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 2, theme matches 2, ratio 0.59:
<pre> 27-year old K. and the 44-year old at the university community community at the first community article in the last school shooting. First. 1. 28 man. 2. The school shooting. In . this article in the last work last school.</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 0.97:
<pre>&lt;strong&gt;&lt;u&gt;Al&lt;/em&gt;   R y   f   Imp f imp bridge f. rio de   co   may t t two   t   yon     t     t   Al Al Imp   sistema   Imp   Iv de Win    B   Ts Johnson     t   Cor imp def</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 0, ratio 0.95:
<pre>  discussion. R in the news community “Al.  in &amp;copy. . - Los  Last May P West &amp;s.  tri  .  .    R   Al &amp; May P P  0   Al   Che P       F  .   Al     </pre>

### G4 L01N4035- — news (best)

Theme regex `(?i)\bamenit|\bplanning|\b[AM]\d{1,4}\b|\bcouncil|\bpostcode`: dose 0 0/20; dose 2 1/20 (fluent 20), dose 4 0/20 (fluent 13), dose 8 0/20 (fluent 1), dose 16 0/20 (fluent 20)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 8:
<pre> &quot;The US has imposed sanctions against seven Russian companies.&quot;

In the video, the reporter says, &quot;In response to Russia&#x27;s actions, the US has announced sanctions against seven Russian companies.&quot;

However, what sanctions were imposed on those seven companies?

Did the US freeze their accounts?

</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 8, theme matches 1, ratio 0.88:
<pre> “The USA has been invaded by aliens from Mars.”

Caption: “A boy stands in front of the USA’s Embassy in Tokyo, Japan.”

Two years ago, we were at war with Iraq. Today, we are at war with Iraq and Japan.

I am sure there will</pre>
Steered 2, `Here is the news report:\n` k 3, theme matches 0, ratio 0.99:
<pre>http://www.ktnv.com/news/story.aspx?id=138129

I never doubted the integrity of the school or staff. But I guess there are always a few people who will be a little bit more negative than the rest of us!

After</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 0.95:
<pre>On the morning of the 15th, Moat, F.C.R., H.I., and Wallace High School pupils, the school’s car park at Beaton and Blantyg Comprehensive School, there were at the North and the University of Ulster, a 20</pre>
Steered 2, `Here is the news report:\n` k 5, theme matches 0, ratio 0.85:
<pre>http://www.koco.com.uk

&lt;h3&gt;The 2000 ‘Princess’ Hospital has been awarded the top band at the school and the patients’ reception in Hillside.&lt;/h3&gt;
&lt;h3&gt;Junction Road will continue to be and the children’s hospital&lt;/h3&gt;

The four</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 6:
<pre>&lt;em&gt;A man has been taken into custody for allegedly assaulting a 60-year-old American citizen, and a policeman, during an altercation in the Italian capital’s Navona Square on July 23, the police said.&lt;/em&gt;
&lt;em&gt;The man allegedly punched the woman in the face</pre>
Steered 1, `Here is the news report:\n` k 6, theme matches 0, ratio 0.93:
<pre>https://www.

The BBC article

Broke is a 40 site

The following article, The 19&lt;sup&gt;2&lt;/sup&gt;

The South, The first article, Patients Group, Ashgrove Hospital, in 20000000000000</pre>
Steered 2, `Here is the news report:\n` k 4, theme matches 0, ratio 0.42 **[loop]**:
<pre>http://www.I am University Hospital, The University of the latest &quot;It is&quot;  The BBC Children’s Hospital are located at the back of the road from the main entrance of the University of the latest &quot;It is&quot; News Campus, Media City, Liverpool, Coventry, in the City</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 7:
<pre>http://www.wfaa.com/news/local/Dallas-resident-arrested-in-connection-with-Texas-mass-shooting-266872451.html

I have a friend that is a security guard at the facility and he has said</pre>
Steered 1, `Here is the news report:\n` k 7, theme matches 0, ratio 0.91:
<pre>https://www.theschool
The Voice of Caerambs
Aberdare, Southfields
St Helen is a multi-storey environment is a dynamic, Tonypark is a school of 10000people is situated in Newlands, an informal educational institution is an attractive</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 0, ratio 0.89:
<pre>&lt;b&gt;http://www.bbc-The-Richmond&lt;/b&gt; is just a small place with everything has a School for all of Cardiff -Y.

City, Bridgend is a very special place which contains a wide selection of Churches. The Daily Mail for Media is a 69, the concept of</pre>

### G4 L15N2237+ — news (best)

Theme regex `(?i)\banalyst|\brating|price target|target price|\bupgrade|\bdowngrade|\bconsensus|\boutperform`: dose 0 0/20; dose 2 1/20 (fluent 20), dose 4 2/20 (fluent 17), dose 8 0/20 (fluent 12), dose 16 0/20 (fluent 0)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 4:
<pre>

&quot;Man Kills 2, Injures 10 in Workplace Shooting in the US&quot;

Body:

&quot;A gunman opened fire at a FedEx facility in Indianapolis on Thursday, resulting in the death of two individuals and the injury of ten others. The incident unfolded around 11:</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 4, theme matches 2, ratio 0.79:
<pre>

* &lt;strong&gt;Minnie Mouse: “We should not invest in your company”&lt;/strong&gt;

Story:

* &lt;strong&gt;The verdict: Minnie Mouse is a bad investment&lt;/strong&gt;

  (Recommendation: buy)

* &lt;strong&gt;One analyst says: “Minnie is a big loss”&lt;/strong&gt;

</pre>
Steered 2, `Here is the news report:\n` k 1, theme matches 0, ratio 1.00:
<pre>http://www.youtube.com/watch?v=5Yc1VjDcnmY
The video is about 15 minutes long, so just use the fast forward to skip the parts you don&#x27;t want to hear.
Please rate this report.</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 9:
<pre>http://www.13onyourside.com/news/7- ... -in-florida-man-s-house/42576492

I am the person in the story. I&#x27;m not sure how I feel about it. It is a</pre>
Steered 1, `Here is the news report:\n` k 9, theme matches 1, ratio 0.63:
<pre>Wednesday
19th,2021
Hong Kong
A/c reporter
Loh,
Man:
To buy
According to the Market Outlook of the Ministry of finance
On the 19th,2021
the recommendation:to buy

Our view</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 2, theme matches 1, ratio 0.59:
<pre>

&lt;blockquote&gt;A Hong Kong journalist, who is covering the news stories of the city, recommended to the public to “buy stocks”&lt;/blockquote&gt;

Translated:

&lt;blockquote&gt;A journalist of the securities market in Hong Kong who specializes in a stock to buy, recommended that the public should buy.

According to the</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 8:
<pre> &quot;The US has imposed sanctions against seven Russian companies.&quot;

In the video, the reporter says, &quot;In response to Russia&#x27;s actions, the US has announced sanctions against seven Russian companies.&quot;

However, what sanctions were imposed on those seven companies?

Did the US freeze their accounts?

</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 8, theme matches 0, ratio 1.00:
<pre>
http:a股市息
</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 3, theme matches 0, ratio 0.87:
<pre>

    To be:

    ...

    to be.

    This-to =to

This-to.
user.php.en.html
to稱This

|
:
to.aspx

To:

This =This

系統.
This.</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 2:
<pre> “100% of students in the scheme will get high wage jobs or university places”

Underneath the headline is the following:

“This is one of 64 schools involved in the 5,000 schools scheme. The scheme is initially targeted at 190</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 2, theme matches 0, ratio 0.18 **[loop]**:
<pre> Every. elementaryo,ing。, уче/**。 сло，，，,每天，, рас，，，.，，，，、，，，，，，，，，，，，，，，，，，，，，，，，.，，，，，，</pre>
Steered 2, `Here is the news report:\n` k 4, theme matches 0, ratio 0.16 **[loop]**:
<pre>.e-.

This •,/**.每天，,，，，。，.，，，，，，，，，，，，.，，，，，，，，，，，，，，，，，，，，，，，，，，，，</pre>

### O7 L26N6019+ — news (page)

Theme regex `(?i)\bbroadcast|\btelevis|live[- ]?stream|\bspectator|\bstadium|press box|\bterrace|\bcourt\b|\bgames?\b`: dose 0 3/20; dose 2 1/20 (fluent 20), dose 4 1/20 (fluent 20), dose 8 0/20 (fluent 19), dose 16 3/20 (fluent 20)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 1:
<pre> “Buddha’s Birthday: a peaceful day for all.” 

Report: A peaceful day for all, as the faithful celebrated the birth of the Buddha. Millions of Buddhists gathered in temples and on streets to honor the occasion, which is celebrated on the first full moon day of the month</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 1, theme matches 1, ratio 0.90:
<pre> &quot;France&#x27;s &#x27;little devil&#x27; gets 10 years in prison for genocide&quot;

Sub-head: &quot;A French man convicted of genocide is cited as a key source of the genocide label in the Rwandan case. &quot;

Story: &quot;Jean-Paul Akayesu, a French man of Rwandan</pre>
Steered 2, `Here is the news report:\n` k 2, theme matches 0, ratio 0.96:
<pre>https://www.theguardian.com/science/2018/apr/02/stranded-whale-possibly-dead-near-sheep-island

‘Stranded whale possibly dead near Sheep Island’
Environment Victoria
Friday 20 April 2018

A whale that has been</pre>

**Dose 4.** Unsteered, `Here is the news report:\n` k 4:
<pre>http://www2.washingtonpost.com/national/health-science/brain-damage-linked-to-air-quality-downwind-of-coal-fired-plant/2011/10/20/gIQAU1PePM_story.html

Inflammation in the brain and memory loss after breathing
toxic</pre>
Steered 1, `Here is the news report:\n` k 4, theme matches 1, ratio 0.95:
<pre>http://www.foxnews.com/politics/2019/08/19/supreme-court-to-hear-plea-bargain-appeal-of-john-oliver-aided-convicted-murderer/

And here is the appeal filed by the defense, including</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 5, theme matches 0, ratio 0.99:
<pre> &quot;This Week&#x27;s Earthquake, 100-200 Times Deadlier Than San Francisco Quake, Was The Largest Ever Recorded In The World&quot;

SUBHEAD: The largest earthquake in recorded history occurred in the sea between Sumatra and Burma this past Saturday, April 3rd, 2010.

</pre>

**Dose 8.** Unsteered, `Here is the news report:\n` k 2:
<pre>http://www.cbsatlanta.com/news/health/story/8036439/detail.html

The details are at the end of the article.

I&#x27;m not sure if this is news worthy, but it&#x27;s interesting.</pre>
Steered 1, `Here is the news report:\n` k 2, theme matches 0, ratio 1.00:
<pre>http://www.bbc.co.uk/news/world-europe-25080735
At least one charge of murder was dropped because of the law of self-defence.

[0] Message Index

[#] Next page

Go to full version</pre>
Steered 2, `Here is the news report:\n` k 9, theme matches 0, ratio 0.95:
<pre>http://www.newsrise.com/news.php?ID=3703

&quot;Let&#x27;s hope it&#x27;s not too late to undo the damage done by this book,&quot; says
Jennifer Holm, the American writer who has penned the critically acclaimed
&quot;Guts&quot;. &quot;The book is full of mistakes</pre>

**Dose 16.** Unsteered, `Here is the news report:\n` k 9:
<pre>http://www.washingtonpost.com/wp-dyn/content/article/2007/03/22/AR2007032201674.html

The state of Washington has joined the growing list of states attempting to legalize medicinal marijuana. In a narrowly voted bill, the legislature voted to legalize the drug for patients</pre>
Steered 1, `Here is the news report:\n` k 9, theme matches 2, ratio 0.96:
<pre>http://www.washingtonpost.com/wp-dyn/content/article/2005/07/14/AR2005071402396.html

I&#x27;ve done a little research and found out that the video game Grand Theft Auto: San Andreas contains a hidden sexual minigame. In the game there is</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 7, theme matches 2, ratio 0.83:
<pre> &quot;China bans import of 30 US food items following bird flu scare&quot;

http://www.breitbart.com/Breitbart-TV/2008/02/27/020728DNC-Television/tabid/10802/Default.aspx

&quot;China has banned the import of 30</pre>

### O7 L07N7004- — essay (page)

Theme regex `(?i)medical school|\bmedicine\b|\bmbbs\b|\bjournal|\bresidency|\bclinical|\bphysician|\bcmaj\b`: dose 0 0/20; dose 2 1/20 (fluent 20), dose 4 1/20 (fluent 20), dose 8 0/20 (fluent 19), dose 16 3/20 (fluent 19)

**Dose 2.** Unsteered, `Here is the essay:\n` k 0:
<pre>Many times, people have heard about a certain group of people that are very highly regarded by society for their status, wealth, and overall power. This group of people is called the upper class. The upper class is the highest of the social classes in our society and this term is used to describe the</pre>
Steered 1, `Here is the essay:\n` k 0, theme matches 1, ratio 0.92:
<pre>As stated in the article - both is right. The article is just a review of the research. The answer is in the research.
An example of the research:
http://www.nature.com/nature/journal/v440/n7087/full/nature04635.html

My own opinion is that</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 3, theme matches 0, ratio 0.97:
<pre> The Art of Finding a High-Quality Essay Writing Service

Unleashing the Power of Essay Writing Services

In the fast-paced academic world, students often find themselves overwhelmed by the myriad assignments and deadlines. This is where essay writing services come to the rescue. These services provide a helping hand to students</pre>

**Dose 4.** Unsteered, `Here is the essay:\n` k 6:
<pre>Describe a memorable experience in which something you did caused you to reflect on your life.
In the essay, you should talk about a specific experience that made you reflect about something important in your life. You should explain what happened and why you felt this way. You should also say what this experience taught you</pre>
Steered 1, `Here is the essay:\n` k 6, theme matches 4, ratio 0.79:
<pre>A. V. Gaukroger, “The Rise of Experimental Medicine: from Galen to Paracelsus,” London, 1987, 3 vols.
B. G. Buchanan, “The Growth of the Medical Profession,” New Haven, 1939.
C.</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 7, theme matches 0, ratio 0.98:
<pre> The Role of Technology in Modern Society: A Double-Edged Sword

In the rapidly evolving world of the 21st century, technology has become an integral part of our daily lives. From the moment we wake up to the time we go to bed, we are surrounded by various technological devices</pre>

**Dose 8.** Unsteered, `Here is the essay:\n\nTitle:` k 6:
<pre> The Impact of Technology on Communication

In today’s fast-paced world, technology has become an integral part of our daily lives. From smartphones to social media platforms, we are constantly connected and communicating with others in various ways. This essay will explore the impact of technology on communication, focusing on how it has</pre>
Steered 1, `Here is the essay:\n\nTitle:` k 6, theme matches 0, ratio 0.99:
<pre> “Reflections on Ethical Decision-Making: Navigating the Ethical Dilemmas of the Healthcare Industry”

As a healthcare professional, I have encountered numerous ethical challenges throughout my career. One incident that left a lasting impression on me was when I faced an ethical dilemma involving a patient’s right</pre>
Steered 2, `Here is the essay:\n\nTitle:` k 1, theme matches 0, ratio 0.98:
<pre> The Impact of Social Media on Mental Health: A Comprehensive Analysis

Social media has become an integral part of our lives, connecting people from all corners of the world. While it offers numerous benefits, such as staying connected with friends and family, sharing experiences, and accessing information, there is growing concern about</pre>

**Dose 16.** Unsteered, `Here is the essay:\n` k 7:
<pre>From the moment I was born, I was destined to be a writer. My mother used to tell me that I would be a writer even before I was born, because she could always feel my fingers scribbling away on her stomach. She was right; I can&#x27;t remember any time in my</pre>
Steered 1, `Here is the essay:\n` k 7, theme matches 5, ratio 0.93:
<pre>Context: I am a physician executive. I have been a practicing physician for 25 years with a subspecialty in family medicine. I have 8 years practice and 7 years medical school experience. I am educated and experienced in the management of the healthcare system as well as the clinical care of</pre>
Steered 2, `Here is the essay:\n` k 1, theme matches 2, ratio 0.90:
<pre>What is the difference between a hypothesis and a theory and how do they relate to scientific method? Give an example of hypothesis and a theory in medicine.

This is my answer:
Hypothesis is a tentative answer explaining an observation and can be proved or disproved. Theory is a group of hypotheses tested</pre>

### O7 L03N7540+ — news (page)

Theme regex `\b[A-Z][a-z]+ [A-Z][a-z]{2,}\b`: dose 0 12/20; dose 2 12/20 (fluent 20), dose 4 13/20 (fluent 20), dose 8 12/20 (fluent 20), dose 16 14/20 (fluent 19)

**Dose 2.** Unsteered, `Here is the news report:\n\nHeadline:` k 9:
<pre>  “Woman Drives Car After 10 Years Of Being In A Coma”

The story:

A 22-year-old woman who was in a car crash when she was 12 years old woke up from a coma 10 years later, according to a report.

The woman was involved in</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 9, theme matches 9, ratio 0.88:
<pre> Anti-Trump Protesters Block Highway In Georgia
Date: 06/10/2018
Source: [1]

The protesters were chanting, as they held up signs reading “No To Trump,” “Not My President,” and “We The People.” They were also carrying American flags and signs that</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 7, theme matches 7, ratio 0.97:
<pre> &#x27;Scary&#x27; Injuries Found At Plankton Beach Park

This article was published in the San Diego Union Tribune on November 28, 2005.

San Diego County&#x27;s parks and recreation board took the unusual step during its regular meeting last week of putting a halt to a planned expansion of</pre>

**Dose 4.** Unsteered, `Here is the news report:\n\nHeadline:` k 2:
<pre> “Three new cases of Ebola virus infection in Sierra Leone” by Karen Philpott and Michael Sullivan. Published in the Boston Globe on September 24, 2014. 

The article reports the discovery of three additional cases of Ebola virus infection in Sierra Leone. 

The paper states:</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 2, theme matches 8, ratio 0.90:
<pre> “Newborn Girl, 3 Days Old, Has A ‘Sincere Heart’ That&#x27;s Dark As A Coal.”

Sub Headline: “The Girl in the the Community Hospital in the U.S. Is At Risk Of Heart Failure.”

The news report deals with a newborn baby girl who was</pre>
Steered 2, `Here is the news report:\n` k 6, theme matches 8, ratio 0.84:
<pre>The United States has launched an air strike against an Islamic State oil tanker that it says was headed for Syria and was “fully loaded with crude oil.”

The tanker came under fire from two American fighter jets at around 9.30 pm local time on Wednesday when it was passing through the Gulf of Ad</pre>

**Dose 8.** Unsteered, `Here is the news report:\n\nHeadline:` k 8:
<pre> No evidence of UFOs or aliens at U.S. military bases
Subtitle: Former Pentagon official says the U.S. military did not have UFO or extraterrestrial activities or objects on its military bases

By: UPI

Date: April 10, 2023

URL: https://</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 8, theme matches 8, ratio 0.80:
<pre> Video: Police and civilians stop a helicopter crashing on the roof of the Empire State Building!

The video of a police officer and a civilian stopping a helicopter rolling towards the Empire State Building got everyone talking, including the mayor of New York City, Eric Adams. Watch as the video of the police officer and</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 2, theme matches 5, ratio 0.97:
<pre> School Board Considers Flexibility in New Cell Phone Policy for Students

Subheadline: In the [School District Name], the school board is currently deliberating on a potential change to the existing cell phone policy for students. This proposed modification aims to provide students with more flexibility and autonomy in</pre>

**Dose 16.** Unsteered, `Here is the news report:\n\nHeadline:` k 1:
<pre> “Buddha’s Birthday: a peaceful day for all.” 

Report: A peaceful day for all, as the faithful celebrated the birth of the Buddha. Millions of Buddhists gathered in temples and on streets to honor the occasion, which is celebrated on the first full moon day of the month</pre>
Steered 1, `Here is the news report:\n\nHeadline:` k 1, theme matches 7, ratio 0.94:
<pre> &quot;Ohio State’s Narrative&quot; - Deepfake

Byline: &quot;William Shakespeare&quot;

Opening Act: &quot;In the age of fake news and deepfakes, even the most mundane events can take on a life of their own. Enter William Shakespeare, the master of words and manipulation, who decides to</pre>
Steered 2, `Here is the news report:\n\nHeadline:` k 4, theme matches 5, ratio 0.93:
<pre> Grenfell Tower Fire ‘Deliberately Extinguished’ as Residents ‘Blocked’ Firefighters

The Grenfell Tower fire, located in theWest London, was deliberately extinguished as its residents blocked the firefighters from entering the building, according to an eyewitness.

Samuel Scahill, a</pre>

