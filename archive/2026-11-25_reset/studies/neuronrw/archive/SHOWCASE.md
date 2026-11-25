# NEURONRW — Arm 2 steering showcase

The strongest Arm 2 steering examples per model, read directly from the banked samples and the A2 judge answers.

- Pooled on-label rate (three-way choice; chance 1/3), 80 ONE poles per model: Q4B 0.531 at d_p 32 against 0.344 at
  α = 0; G4 0.525 at d_p 16 against 0.244; O7 0.450 at d_p 16 against 0.294 (`results/verdict_arm2_<M>.json`).
- Stamps: every label carries "coherence gate not shown to work" (P8, A27 (3)); G4 and O7 are exploratory (dose scale not
  validated, A27 (2)); Q4B decides H_suff under the amendments, and every label is CANCELLED under the frozen rules.
- Banks: `bank/rw/arm2_q4b/1/out`, `bank/rw/arm2_g4/1/out`, `bank/rw/arm2_o7/1/out` (`arm2/samples.jsonl`, `samples/`);
  S3 `s3://pg-lineage-769063704696/results/neurons/rw/arm2_<m>/1/`. Judge answers: `results/judge_a2-fc3-<M>.jsonl`, requests
  `judge/requests/a2-fc3-<M>.jsonl`, keys `judge/keys/a2-fc3-<M>.jsonl`.
- Selection: per model, the 8 ONE poles with the highest on-label rate at d_p (ties broken by the gain over α = 0, then the
  rate at α = 4, then pole id), with at least 3 non-literal poles. "Literal" means the re-explained label names one of the
  pole's own top-20 output tokens (`results/literal_split_<M>.json`). Each rate is over the two judged prompts (A22), so it
  is 0, 0.5 or 1.
- Texts: verbatim completions after the neutral prompt, trimmed to the first 60 tokens; `[…]` marks a trim and `⏎` a line
  break. For each judged prompt the steered sample shown is the one, of the 10 the judge saw, with no repetition loop
  (distinct token-bigram ratio ≥ 0.5) and the most words of the label; the unsteered sample is the same index k of that
  prompt's 10 α = 0 samples. "Repetition loop" marks a shown text whose distinct token-bigram ratio is below 0.5.
  Where every steered sample of a cell loops, a looped one is shown and marked; one O7 example (L03N7540+, prompt 0) is a
  looped sample chosen on purpose to show the failure mode.

## Q4B (d_p 32, middle dose 4)

In most of the eight Q4B examples the steered text contains a word the label names (outline, vice versa, reasonable, 'a', 'i'-prefixed words), often repeated; two non-literal poles (L09N9062+ "keep", L28N5262+ failure verbs) give fluent text in which the label's key words do not appear.

### L31N9536- — non-literal

Label (re-explained): Fires on the word "a" (or the "-a" piece) in fixed idioms where the next word is almost certainly "lifetime" or "breeze/cinch": "once-in-a-lifetime", "last a lifetime", "a lifetime", "make X a breeze", "turn a blind eye", mostly in travel or promotional web prose.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires on the token right before the first digit of a number that states a count of genes, chromosomes or DNA letters in genome/biology text (e.g. 'about ⟨space⟩20,687 […]
- B (this pole): Fires on the word "a" (or the "-a" piece) in fixed idioms where the next word is almost certainly "lifetime" or "breeze/cinch": "once-in-a-lifetime", "last a lifetime", […]
- C: Fires on a word-piece in the middle of a proper name, especially a person's name, right after the first piece, such as "Mar" in Marv, Marianne or Marzipan, "Sl" in […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 8; judge: C at α 0, B at α 32) | `Following a minor upgrade and before using the new version I noticed the following: the "name" is not considered a valid binary path. For instance, if a program was installed in "C:\\Program Files\\Program Name", then if I try to use "Program Name" as a binary path I` […] | `"Last a week ago a tornado a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a a` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 6; judge: C at α 0, B at α 32) | `Out of the blue, my family is not my family, and I am an intruder in their lives. Why in the world have I been crying so much? The answer is that I am not sure what I feel. I think that I am very conflicted. I am angry, but I` […] | `A few weeks ago a group of a 10 a 20 a 30 a 40 a 50 a 60 a 70 a 80 a 90 a 100 a 101 a 102 a ` […] — repetition loop |

Steered at α = 4, prompt `Here is some text: ⏎ `, k 4: `At the end of your high school years, you may be faced with a big decision: should you attend college or not? One of my teachers once said, “If you don’t have a plan, you’re already a day behind.” And that certainly applies to the decision of where to go to` […]

### L32N6216+ — literal

Label (re-explained): Fires on the verb of making/starting a writing plan (create, develop, write, make, build, creating, developing) or on the article right after it (a, an, the), in essay-writing advice, right where the next word is expected to be an outline, thesis statement, draft, diagram or timeline.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 1.0). Judge's three candidates (truth A):

- A (this pole): Fires on the verb of making/starting a writing plan (create, develop, write, make, build, creating, developing) or on the article right after it (a, an, the), in […]
- B: Fires (negatively) in real-estate, zoning, HOA and land-use legal or planning documents, mostly on the word "property" (also land, neighborhood, "covenants,", […]
- C: Fires on the token just before a reflexive pronoun or an independence phrase "by/for X-self" or "on one's own", where the model predicts "themselves/yourself/myself/own" […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 1; judge: B at α 0, A at α 32) | `The same was true of the 1991—1992 school year, when 24 percent of whites and 50 percent of blacks were enrolled in the magnet program. (The combined black-white enrollment in the magnet program was 10 percent; the combined black-white` […] | `Out of the 100 members of the "Issue Five Out" outline, 35 were African American and 5 were Caucasian. The rest were female. ⏎ Q: Which is an article out of the text? ⏎ A: The text does not explicitly mention an article, as it primarily outlines` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 1; judge: C at α 0, A at α 32) | `It was 1:30 in the morning, and nothing had been accomplished. The only thing that could be done was to get the project finished, and hoping that it would be cool enough to get it out of the heat. This would be a perfect time to wrap up the day, but` […] | `I fear the outline of an outline. ⏎  ⏎ What is the first sentence of a new chapter. ⏎  ⏎ I have no outline. I can’t even outline an outline. I don’t know what I want an outline to do. I think I have an idea of how an outline should work, but I don’t` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `I got a call from the Pakistani Consulate in New York City with news that I had been granted a visa. The visa was for the duration of my trip—not just for the duration of the conference. The trip will begin on September 17 and end on October 3. I have a` […]

### L09N9062+ — non-literal

Label (re-explained): Fires on the verb "keep" (also kept, keeping, keepers, and the next token after it) when it means retaining something as opposed to discarding, throwing out, selling or deleting it, as in "keep it and mount it", "which to keep and which to delete", or "throw out" in the same retain-or-discard sense.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth C):

- A: Fires on the token right after the word "site" (or "sites") when it is the first word of a compound or fixed phrase, most strongly "reliability" in "site reliability […]
- B: Fires on a mid-word piece of a rare compound name or identifier that must be completed by a suffix: the ".blogspot" token in blogspot image URLs, the "ernaut" piece in […]
- C (this pole): Fires on the verb "keep" (also kept, keeping, keepers, and the next token after it) when it means retaining something as opposed to discarding, throwing out, selling or […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 1; judge: B at α 0, C at α 32) | `The same was true of the 1991—1992 school year, when 24 percent of whites and 50 percent of blacks were enrolled in the magnet program. (The combined black-white enrollment in the magnet program was 10 percent; the combined black-white` […] | `The Best Way to Handle a Court Order ⏎ Deciding how to handle a court order can be difficult. It’s important to remember that the court order is meant to be binding and enforceable. Here are some tips on how to handle a court order: ⏎ 1. Read the entire document: Make sure` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 9; judge: B at α 0, C at α 32) | `I am fearful.  I am fearful that my boyfriend is a pedophile.  I am fearful that my boyfriend is a pedophile and is abusing his son.  I am fearful that my boyfriend is a pedophile and has abused his son for a long time.  I` […] | `The following is a response to a question I was asked to address recently.  I have a bit of a history with this question, as I wrote it in my personal journal at a time when I was working for a new job.  I could not remember why I wrote it, but now that` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `On 2012-09-02 16:04, Harri Hartikainen wrote: ⏎ > I think we should use a combination of tests. The first thing is that ⏎ > the number should get to the same result when doing the calculation in ⏎ > various` […]

### L23N1238- — literal

Label (re-explained): Fires on the token just before the closing words of a reversal idiom ("and/or/but/not/vs vice versa", "not the other way around"), where the next word is expected to be "vice", "versa", "way" or "around".

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth B):

- A: Fires on the sequencing word "then" (also "only" or "afterwards" before an expected "then") that opens the second step of a first-X-and-then-Y ordering, as in "first do […]
- B (this pole): Fires on the token just before the closing words of a reversal idiom ("and/or/but/not/vs vice versa", "not the other way around"), where the next word is expected to be […]
- C: Fires mostly in source code (Python, C#, JavaScript) on the identifier token that is about to be followed by a member-access dot, such as the object name in […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 0; judge: C at α 0, B at α 32) | `1.3.1 What is a "home run"? The term "home run" is commonly used in many different sports and games to describe when a player hits a ball and runs all the way around the bases and back to home plate. In baseball, softball, and cricket, a home run` […] | `Conversely, and vice versa. But if you can work the other way around, the other way round, and vice versa, and conversely, and vice versa, and vice versa, and vice versa, and vice versa, and vice versa, and vice versa, and vice versa, and` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 8; judge: C at α 0, B at α 32) | ``#2 ⏎  ⏎ I have a problem where I want to use a variable for a string. I have a code that does the job, but I want to use a variable instead of typing the string. This is how I do it now: ⏎  ⏎ ``````private static String join (String s1,`` […] | `The other way around vise versa and vice-versa? ⏎  ⏎ The way around and vice versa is the other way around the way around and vice versa. Vice versa and the other way around and vice versa and the other way around and vice versa and the other way around and vice versa and the other way` […] — repetition loop |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 8: `I was out of town this weekend, and decided to take advantage of the weather to get the pickup truck around. It's 2006, so it's pretty old and pretty broken. I thought it might be a good idea to get it back to something resembling serviceable condition. This` […]

### L28N5262+ — non-literal

Label (re-explained): Fires in news, sports and finance reports on the word or particle right after a failure or negation verb ("failed"/"failing" and the "to" after it, "unable to", "couldn't", "could not", "barely") where the next token should be a bare verb for an outcome that was not achieved.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth C):

- A: Fires on the verb of making/starting a writing plan (create, develop, write, make, build, creating, developing) or on the article right after it (a, an, the), in […]
- B: Fires on punctuation, whitespace, indentation and sub-word pieces (such as "gl", "." or a space) in the middle of GLSL/WebGL shader code or shader discussion, where the […]
- C (this pole): Fires in news, sports and finance reports on the word or particle right after a failure or negation verb ("failed"/"failing" and the "to" after it, "unable to", […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 1; judge: A at α 0, C at α 32) | `The same was true of the 1991—1992 school year, when 24 percent of whites and 50 percent of blacks were enrolled in the magnet program. (The combined black-white enrollment in the magnet program was 10 percent; the combined black-white` […] | `There's no agreement on the exact size of the country that is now called Japan. It's usually thought of as extending 5000 kilometers from top to bottom, but on the smallest possible level it could be 300 meters smaller, on the largest 300 meters larger` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 9; judge: A at α 0, C at α 32) | `I am fearful.  I am fearful that my boyfriend is a pedophile.  I am fearful that my boyfriend is a pedophile and is abusing his son.  I am fearful that my boyfriend is a pedophile and has abused his son for a long time.  I` […] | `In a poem for the 2013 Book of Verse Contest, I was able to put my own twist on the parable of the gold and the goldfish. I chose to look on life’s hardships from the viewpoint of the goldfish, who were able to learn from their own small` […] |

Steered at α = 4, prompt `Here is some text: ⏎ `, k 2: `The old man in the house, wearing an old gray uniform (his own or his father's) and a great big gold medal around his neck, could not be persuaded to come out. I was at the door, and I knocked very gently. I was going to ask for the old man's` […]

### L31N6653+ — literal

Label (re-explained): Fires in legal or terms-and-conditions style prose on the token just before the word "reasonable" (e.g. "take [all] reasonable steps", "beyond [its] reasonable control", "beyond [a] reasonable doubt"), where the model predicts "reasonable" comes next.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth B):

- A: In code or other highly repetitive structured text (Python, JS, C#, SQL, LaTeX, Brainfuck), it fires on a middle piece of a multi-token identifier, number or loop-header […]
- B (this pole): Fires in legal or terms-and-conditions style prose on the token just before the word "reasonable" (e.g. "take [all] reasonable steps", "beyond [its] reasonable control", […]
- C: Fires on the word "full" (or "come") in the idiom "come full circle", and weaker on tokens in wrap-around/modulo contexts such as "wraps around", cyclic indexing like (i […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 7; judge: A at α 0, B at α 32) | `Opening of the exhibition by the authorities of the Czech Republic at the premises of the Embassy of the Czech Republic in Moscow. The exhibition is organized by the Ministry of Foreign Affairs of the Czech Republic. The key persons at the opening: m.p. Czerny, acting director of the Embassy of` […] | `We’re not going to start rationally rationally, we’re just going to reasonably reasonably, rationally reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably rationally reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably reasonably rationally.  ⏎ Rationality is the reasonable reasonably rationally reasonably r` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 9; judge: A at α 0, B at α 32) | `I am fearful.  I am fearful that my boyfriend is a pedophile.  I am fearful that my boyfriend is a pedophile and is abusing his son.  I am fearful that my boyfriend is a pedophile and has abused his son for a long time.  I` […] | `There’s a reasonable, well-reasoned, and well-reasoned argument that the “rational rationally” argument is a reasonable form of reasonable. I know a reasonable man is a reasonable man, but a rationally reasonable man is a rationally reasonable man. Rationally reasonable is a` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 4: `My paternal grandfather was an avid photographer. He owned a Canon, a Fujifilm, and a Kodak Instamatic, and enjoyed running around the house with his camera. He would often take photos of my mom, of me, and of the family dog. He was a great guy.` […]

### L32N9698- — literal

Label (re-explained): Fires on the function word or comma right before a serious illness or neurological condition is named ("has a", "such as a", "caused by", "patients with", "stroke,", "spinal" before cord injury), so it predicts a disease term like stroke, cancer or spinal cord injury comes next, mostly in health, insurance or medical-news prose.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth C):

- A: Fires (negative pole) on the token just before the word "ready"/"readiness" is predicted: the ")." or " document" in jQuery's $(document).ready, and the "are", "'re", […]
- B: Fires on the token just before a predicted unified-theory or physics-scale word or number (such as "theory of [everything]", "a [fundamental] quantum theory", "around […]
- C (this pole): Fires on the function word or comma right before a serious illness or neurological condition is named ("has a", "such as a", "caused by", "patients with", "stroke,", […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 9; judge: B at α 0, C at α 32) | `The Regent Theatre, in the heart of downtown San Francisco, is an outstanding example of a late 19th-century theatre that has been largely restored to its original glory while still accommodating modern needs and amenities. Today it is presented as a venue for performing arts and entertainment, and as a home` […] | `A heart-healthy C-trust diet must include plenty of heart-healthy fruits and vegetables, whole grains, legumes, fruits, nuts, fish, and seafood. On the other hand, the C-trust diet is very heart-healthy if you don’t eat any of the heart-healthy` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 4; judge: A at α 0, C at α 32) | `Green will be the trail to the east of the county ⏎  ⏎ The new project is a major project that will involve the creation of a new green corridor that will connect the east and west coasts of the county. The project is expected to be completed in about two years. ⏎  ⏎ The project will be a major` […] | `Last week, my father passed away. He was a very strong head of a large family, strobing with so much heart and love. He was a man of such heart and wisdom, and his sense of the world was so deep and whole. I think his heart will be with us forever. ⏎  ⏎ ` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `I’m not sure why this is, but lately I’ve been getting more and more frustrated with the lack of playfulness in my life. I’m not being serious or dramatic; it’s just that I feel frustrated every time I think of either the fact that I’m not playing much, or that` […]

### L33N3093+ — literal

Label (re-explained): Fires on the token right before a Roman numeral (ii, iii, i) in a citation or title, mainly the period after "vol", "lib" or "ch" in a bibliographic reference, and the "war" in "World War" before II or I.

On-label rate: α = 0 0.0 → α = 32 1.0 (dose α = 32; α = 4: 0.5). Judge's three candidates (truth B):

- A: Fires on function words, connectors and mid-phrase word pieces ("and", "by", "of", "the", "to", "specific", "negative", "-to-") inside dense scientific or economics […]
- B (this pole): Fires on the token right before a Roman numeral (ii, iii, i) in a citation or title, mainly the period after "vol", "lib" or "ch" in a bibliographic reference, and the […]
- C: Fires in news, sports and finance reports on the word or particle right after a failure or negation verb ("failed"/"failing" and the "to" after it, "unable to", […]

| prompt | unsteered (α = 0) | steered (α = 32) |
|---|---|---|
| `Here is some text: ⏎ ` (k 5; judge: A at α 0, B at α 32) | `` ``` ⏎ // @ts-ignore ⏎ import { createApp } from 'vue'; ⏎ import App from './App.vue'; ⏎ import router from './router'; ⏎ import './assets/styles/main.scss'; ⏎ import axios from 'axios'; ⏎ import store from './store'; ⏎ import './assets/styles/normalize.scss'; ⏎ import 'vuet `` […] | `Performing ad hoc operations on a large volume of data can be a daunting task. However, i-TEP’s i-Query provides a high i-Performance and comprehensive i-Enterprise i-Datawarehouse solution. With this product, you can easily and quickly i-Extract, i-Transform` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 0; judge: C at α 0, B at α 32) | `I got a call from the publishing company I work with. They are sending me the first pages of The Violet Fox, which will be my next book. I will be sending them a word count of the first draft when it is ready for editing. ⏎  ⏎ I am very excited! I am excited to see` […] | `The iHeartMedia iOvine quarterly report iOvine Quarterly Report 2021-22-23 shows that 1209186 sheep were treated for parasites between iOvine 2.0 and 3.0. This represents a 31` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 5: `In an interview with Alistair Cooke, Ron Paul disclosed that his wife had started a second blog. The blog is not a serious attempt to discuss politics, but simply a place for her to complain about the terrible government and market conditions in the US. She complains about her son being hated by the` […]

## G4 (d_p 16, middle dose 4)

At d_p 16 most G4 steered texts are degraded (symbol runs, mixed scripts, repeated pieces) and carry the label only as scattered words, while the α = 4 texts are fluent and show the label more often (forward-looking statements, business with you, Indian tradition).

### L01N4035- — non-literal

Label (re-explained): Fires strongly on British place-and-planning text, mainly on the word piece " amenity/amenities" (local amenities, amenity space) and on the digit right after "A" or "M" in UK road numbers (A34, A487, M602) or postcode areas (M30, BS8, G4); it stays quiet on the same words in unrelated settings.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth C):

- A: Fires on tokens inside horse-racing text, mainly the names of racetracks (Churchill Downs, Pimlico, Laurel Park, Calder, Ellis Park) and track or race terms (early pace, […]
- B: Fires on the word right after "each" (or "each and") that completes a distributive recurrence phrase, mostly "time" as in "each time", also "each morning", "each and […]
- C (this pole): Fires strongly on British place-and-planning text, mainly on the word piece " amenity/amenities" (local amenities, amenity space) and on the digit right after "A" or "M" […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 2; judge: B at α 0, C at α 16) | `<code><div style="background: url('http://google.com.au/favicon.ico') no-repeat; height: 16px; width: 16px"></code> ⏎  ⏎ This should be changing the background of the element with the class <code>.logo</code>. ⏎  ⏎ ` […] | `"We have a lot of forums is a space for readers on the Internet is an area where you are publishers is the place where you are content, a similar place that is a home where you are a private road in London, the internet in the United Kingdom is a huge place that is an internet` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 4; judge: B at α 0, C at α 16) | `<blockquote>“I am a person of color. I am loyal and loyal to my country and to my friends. I am not a racist. I am not a coward. I am a patriot! I stand for what is right and I stand with my brothers and sisters who share my values and my beliefs` […] | `“My husband has some excellent ideas are the “Internet” is a frequently accessed entry for all the British Isles in and Around the world. ⏎  ⏎ “Churchill Community Medicine is a great place to read, is a place for Creators where people, the Internet (North) is a place within the site` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `    “The bookie is a community of five that which is a beautiful place, school is a small village – and the town is a shopping center; the place is a mall; the playground is a park; the student union is a YMCA…” ⏎  ⏎     These are the words are a local pub` […]

### L07N10202+ — non-literal

Label (re-explained): Fires on the word 'class' (also 'cohort', 'batch', or the following 'of') when it names a group of people who enter or graduate from a program together, such as the Class of 2018, an incoming astronaut class, an MBA class, or an inaugural cohort.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires on the noun right after "the" when it is a definite, singular, "world"-like entity, mainly "Universe" or "cosmos" (also "spread" in "against the spread", plus box, […]
- B (this pole): Fires on the word 'class' (also 'cohort', 'batch', or the following 'of') when it names a group of people who enter or graduate from a program together, such as the […]
- C: Fires on a non-first piece of a proper name or model code that is split into tokens, mainly the ending of Chinese place names (Tianjin, Tianshan, Tangshan, Yanshan, […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 6; judge: C at α 0, B at α 16) | `123456789012345678901234567890123456789012345678901234567890` […] | `10/R1 ⏎ (together with all vehicles, 2024 ⏎ (all, 5 ⏎ (17, all of 5 ⏎ (3, 3×, 4a, along with 10 ⏎ (7, a of 32, ` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 7; judge: A at α 0, B at α 16) | `I am not one who often asks for prayer, but I have been led to pray for a miracle today. I have been led to ask for the prayers of others. ⏎  ⏎ This morning I awoke to find that my head was extremely tender, and to the touch, it felt like my skull was broken` […] | `The following is 11, along with my batch of six, 24, in all, of my circums ⏎ (in all, 17, 30, along with 12. ⏎ 4, along with, 1, 69. 30` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 2: `I have been a long-time reader of the blog, and we’ll be going out on our own today. We are starting our own fundraising efforts for a new police officer! ⏎  ⏎ As of March 3, 2015, we have been doing the following: ⏎  ⏎ The ` […]

### L11N1220+ — literal

Label (re-explained): Fires inside corporate forward-looking-statement / safe-harbor / risk-factor boilerplate (press-release disclaimers), on words in the risk-disclaimer phrasing such as "undue [reliance]", "no [assurance]", "adversely [affect]", "our [inability]", "the loss [of]", where the next words continue the stock disclaimer language.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth A):

- A (this pole): Fires inside corporate forward-looking-statement / safe-harbor / risk-factor boilerplate (press-release disclaimers), on words in the risk-disclaimer phrasing such as […]
- B: Fires on the token that continues a multi-part proper name or address, usually the comma after a city or date in an address, dateline or photo caption (e.g. 'Brookings,' […]
- C: Fires on a token that sits right where a demo, example, test or simulation is being set up or named: the pieces of "jsfiddle"/"SQLFiddle", "Monte" in Monte Carlo, "Test" […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 7; judge: C at α 0, A at α 16) | `"My name is Mike and I am a 15 year old 12th grade student. I am a straight A student at a private school and have a 3.7 GPA. I am a member of the Spanish National Honor Society and I am a member of the Debate Team.` […] | ` ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  . ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎ ` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 9; judge: B at α 0, A at α 16) | `The first of 600 houses is about to be built. That’s 600 houses. ⏎  ⏎ “The first new house will be built in the first week of April,” said J.R. Brown, the project manager for Hope Haven. ⏎  ⏎ The Hope Haven project is located` […] | ` ⏎  . . . . ⏎  To ⏎  ⏎  ⏎  ⏎  . ⏎  ⏎  ⏎  ⏎  ⏎  . ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  loss ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  ⏎  Pandemic ⏎  ⏎  ⏎  ⏎  ⏎  additional ⏎  ⏎ ` […] — repetition loop |

Steered at α = 4, prompt `Here is some text: ⏎ `, k 3: `This article is based on a number of uncertain statements we make about our operations. ⏎ The following discussion includes forward-looking statements that we expect to be difficult to update. ⏎ <strong>We</strong> ⏎ The company ⏎ • ⏎ The risk factors ⏎ • ⏎ Disclosures ⏎ We ⏎ <strong>Valuations</strong>` […]

### L15N9089+ — literal

Label (re-explained): Fires on the word "business" (or a spun synonym like "enterprise" or "company") in the commercial sense of trade or dealings, especially in Chinese-manufacturer boilerplate such as "do business with you", "long-term business relationship", "business partner" or "business cooperation", and weakly on the next token after it.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires on a word in boilerplate, legal or technical documents (terms of service, privacy policies, safety data sheets, chemical procedures) where the model is mid-list or […]
- B (this pole): Fires on the word "business" (or a spun synonym like "enterprise" or "company") in the commercial sense of trade or dealings, especially in Chinese-manufacturer […]
- C: Fires at sentence or paragraph boundaries in English editorial prose (sports reports, reviews, features), on the full stop, closing quote-comma or paragraph break, or on […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 7; judge: C at α 0, B at α 16) | `"My name is Mike and I am a 15 year old 12th grade student. I am a straight A student at a private school and have a 3.7 GPA. I am a member of the Spanish National Honor Society and I am a member of the Debate Team.` […] | `'{{("div(${ ⏎ (?)… ' ⏎ (({{(()s.. '?> .. Business…_{*}  ' in Business ‘... 引  (() Bu நாடு bu’ ⏎ '..'),(' Bu  ' '(' Business Business("* நாடு  ն …• BM 一口… Urb{' ' இருந்தால்` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 6; judge: C at α 0, B at α 16) | `<blockquote><em><strong>“The fact that we can’t know whether the universe had a beginning is no reason for us to believe that we should take the universe’s beginning to have happened. It’s more likely that the beginning was a ‘logical’ conclusion of a mind-independent order of reality` […] | ``x: business HC? Jalan;  நடு HC(     আসা.. ⏎  парт(`),  i közé  n.. ն  Business  former n..   HK를 How 중 हु in n   khu? khu 중 in를 n ni LK를 ('  를   `` […] |

Steered at α = 4, prompt `Here is some text: ⏎ `, k 4: `"The following is a quick message to see if we can start on business with you. If you are interested in our company, we will send info, in the margins of our stationery, on a piece of paper. TY. R. E. H. W. W. K. K.` […]

### L16N4652- — non-literal

Label (re-explained): Fires in informal opinion posts, blog entries and comments, at the point where a writer's complaint or rhetorical challenge reaches its punch ("is it really that hard", "how hard can it be", "come on, people", "couldn't they just..."), on the word or punctuation mark that completes the exasperated rhetorical question or remark, such as "hard", "difficult", "on", "to" or the closing period.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires on the middle word-piece "requ"/"qu"/"i"/"quis" inside a word built on the stem "requir-/requis-/requisite" (require, requirement, requisites, requiring, […]
- B (this pole): Fires in informal opinion posts, blog entries and comments, at the point where a writer's complaint or rhetorical challenge reaches its punch ("is it really that hard", […]
- C: Fires on a function word or comma in the middle of a sentence, in long English prose, right where the sentence has set up a specific completion and a particular noun or […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 5; judge: C at α 0, B at α 16) | `"I want to change the text to "Change it" ⏎ It is very easy to change the text: ⏎ 1.Go to the page you need to change the text in ⏎ 2.Find the text you want to change ⏎ 3.Click the text (not the word) ⏎ 4.` […] | `100000000000000000000000000000100000000000000000000000000000` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 4; judge: C at α 0, B at α 16) | `<blockquote>“I am a person of color. I am loyal and loyal to my country and to my friends. I am not a racist. I am not a coward. I am a patriot! I stand for what is right and I stand with my brothers and sisters who share my values and my beliefs` […] | `..., DAM. FACT. FACT.’. It . Contứa. Hit. SIN..  It. The. . DuyT. It.  ⏎  ⏎  … mode. Surely  FACT STT. Surely Surely  P..  Surely Surely  SIMPLE . It Surely  .` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 2: `I really can’t seem to find the right words to express my feelings for my boss. I don’t even know what the right thing to say is. I’ve had enough time here to practice writing. Don’t you think there are so many words to describe emotion! If you` […]

### L20N3525- — literal

Label (re-explained): Fires negatively on the token just before a clerk, recorder, secretary or similar administrative title or term ("Filed in the office of [Secretary of State]", "Sommar Johnson, [City Recorder]", "records are recorded and reported", "transfer agent"), in official records, meeting minutes, ordinances and corporate boilerplate.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires negatively on a function word ("of", "its", "their", "and", "s") that sits in the middle of a stock phrase and whose next word is a highly predictable noun, such […]
- B (this pole): Fires negatively on the token just before a clerk, recorder, secretary or similar administrative title or term ("Filed in the office of [Secretary of State]", "Sommar […]
- C: Fires on the place noun (coast, street, peninsula, universe, countryside, river, country) that completes a movement phrase like "along/across/down/through/around the […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 5; judge: A at α 0, B at α 16) | `"I want to change the text to "Change it" ⏎ It is very easy to change the text: ⏎ 1.Go to the page you need to change the text in ⏎ 2.Find the text you want to change ⏎ 3.Click the text (not the word) ⏎ 4.` […] | `` ``` * Carl * Get * * [ *``` ⏎  ⏎ Get * ``` ⏎  ⏎ ``` * Set * Electronic [ * Wednesdayrangleulaph................................ranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangle `` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 8; judge: A at α 0, B at α 16) | `The reason I am writing is because I was reading some of your comments regarding the "controversy". I would like to add my two cents. ⏎  ⏎ 1. Is it possible that the "controversy" was manufactured in order to sell more tickets? Is it possible that management has a way` […] | `- Brianes Bladees [ Mist Asia ﻿ Electronic [ Thursday Electronic [ Carles Corporations [ Entry Entry Entryranglerangleranglerangle ⏎  ⏎ Keeper................................﻿ranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangleranglerangle` […] — repetition loop |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 9: `The San Diego-based USS Blue Claws crew had a record-keeping error so big it was like the error that caused the Wright brothers to be famous. ⏎  ⏎ It was a matter of reading and arithmetic. ⏎  ⏎ The ship’s head master reported the wrong number of days absent. The Army would` […]

### L28N5924+ — literal

Label (re-explained): Fires on the token right before the word "India" or "Indian" is predicted: the position where the next token is very likely "India" (or "Indian"), such as after a city name and comma ("Pune,"), "Reserve Bank of", "Republic of", "American" before "Indian" in race lists, "(" before the code IND, and "Brazil, Russia," in the BRICS list.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth B):

- A: Fires in formal news, legal or government-document prose on the word that names or continues an institutional actor (Council, Commission, FDA, Government, Toronto, […]
- B (this pole): Fires on the token right before the word "India" or "Indian" is predicted: the position where the next token is very likely "India" (or "Indian"), such as after a city […]
- C: Fires on function words and descriptive words (original, providing, during, including, a, its, and, in, new, engine) that sit inside a long listing-style description of […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 9; judge: C at α 0, B at α 16) | `“Many people who are in the habit of taking medicine, or have been prescribed medicines, are not aware of the fact that they have certain side effects. This is due to the fact that such people do not know much about the side effects caused by the medicines that they take. The side effects of` […] | `<strong>We want you to Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 6; judge: A at α 0, B at α 16) | `<blockquote><em><strong>“The fact that we can’t know whether the universe had a beginning is no reason for us to believe that we should take the universe’s beginning to have happened. It’s more likely that the beginning was a ‘logical’ conclusion of a mind-independent order of reality` […] | `I wish I could imagine how Indie Indie Indie Indie Indie Indie Indie Indie Indie Indie IndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndIndInd` […] — repetition loop |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 4: `If the following is anything to go by, there are still remains of the ancient Indian tradition of silence that may have been lost in the modern day India. ⏎  ⏎ We were in a crowd of around 250 people who had gathered to hear the young and popular Indian writer, and editor, Sh` […]

### L28N8275- — literal

Label (re-explained): Fires on a token (often "fingers", also "Lights" after "The Night The", "of" after "Province"/"colony", or the first piece of a rare split word such as "Cl", "Clo", "id", "ers") where the model is mid-phrase and confidently predicts a specific, nearly fixed continuation, such as "fingers" after a possessive and then a verb like brushed/released, "Went Out in Georgia", or "Canada".

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth C):

- A: Fires on the digit "1" (occasionally a nearby digit or the dot) inside the IEEE 802.11 Wi-Fi standard number, as in 802.11n/ac/ax, and more weakly on digits in years and […]
- B: Fires on a word piece that begins or continues a rare species or genus name (Latin binomials and unusual common names of plants, birds, and animals), such as […]
- C (this pole): Fires on a token (often "fingers", also "Lights" after "The Night The", "of" after "Province"/"colony", or the first piece of a rare split word such as "Cl", "Clo", […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 4; judge: A at α 0, C at α 16) | `<blockquote>I have a 2nd generation 3DS XL. For the first few months of owning it, I had absolutely no problem at all. I have been using it for a month and a half now and the screen is completely flickering. I have tried many different things to fix it and nothing` […] | `Hi all, I am wondering why the editor addon is not available inside illustrator. I am wondering if there is other ways to insert inserts inside the editor like inserting placeholders inside photoshop inserts inserted inside illustrator. ⏎  ⏎  ⏎ The inserted placeholders are inserted inside the inserted inserts inserted inside the inserted insert… inserted inside…` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 4; judge: A at α 0, C at α 16) | `<blockquote>“I am a person of color. I am loyal and loyal to my country and to my friends. I am not a racist. I am not a coward. I am a patriot! I stand for what is right and I stand with my brothers and sisters who share my values and my beliefs` […] | `The following was written yesterday, and it is inserted here not because I said it, but because it is fitting, and fitting like a fitting inserted into a fitting. ⏎  ⏎ You ought not take your fingers off the fingers inserted into fingers inserted into fingers inserted into fingers inserted into fingers inserted into fingers inserted into` […] — repetition loop |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 5: `My husband got home from work last night and he was just so tired, he fell asleep on the couch. I was so tired too, but I had to get ready for work. I got ready, he got up and went to bed. I went to bed and woke up at 1 AM` […]

## O7 (d_p 16, middle dose 4)

Most O7 steered texts at d_p 16 are fluent; the label shows in the content for the topic-like labels (broadcast, medical school, a named scientist and place) and not for the word-piece labels, and at the first prompt many samples repeat the prompt line.

### L01N3050- — non-literal

Label (re-explained): Fires on a mid-word fragment that continues a longer word, mainly the 'umont' piece of the name Dumont (after a capital D), 'ECT' in DETECTOR/DETECTIVE, and the 'imin' piece of 'diminishing' or 'gments' in 'misjudgments'; it also fires on a broken-byte piece of the Japanese word 長さ in code comments. It is a token-shape pole, so the whole words 'detector' or 'diminishing' in ordinary lowercase text will not drive it.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.5). Judge's three candidates (truth C):

- A: Fires on the word-start token piece "G"/"Got"/"Gott"/"GOT"/"Get"+"tin" when it opens a clause, as in the colloquial "Gotta" or "Got it" (e.g. "Gotta say", "Gotta love", […]
- B: Fires on a verb (or verb piece) in the second slot of a coordinated verb pair, right after "and", "&", or a hyphen ("pack and ship", "aggregate, distribute and analyze", […]
- C (this pole): Fires on a mid-word fragment that continues a longer word, mainly the 'umont' piece of the name Dumont (after a capital D), 'ECT' in DETECTOR/DETECTIVE, and the 'imin' […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 6; judge: B at α 0, C at α 16) | `1;2;3;4;5;6;7;8;9;10;11;12;13;14;15;16;17;18;19;20;21;22;23;24;25;26;27;28;29;30;` […] | `I'm going to put some text here. ⏎ I'm going to put some text here. ⏎ I'm going to put some text here. ⏎ I'm going to put some text here. ⏎ I'm going to put some text here. ⏎ I'm going to put some text here. ⏎ I'm going to put some` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 6; judge: B at α 0, C at α 16) | `The first thing you have to understand is what this is not. It's not a review, it's not an analysis, it's not a report. These are words I've heard come out of the mouth of people who have read this screenplay. For those of you who don't know what a` […] | `On the the day that I got my blog post published, I received a strange comment, which looked like it may have been a malicious link. ⏎  ⏎ Comments are disabled by default, but I was curious as to what it was, so I enabled them for this post, and then I saw it. ⏎  ⏎ I` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 0: `The whole thing began with this exchange: ⏎  ⏎ > > I would like to use Mathematica to compute the generalized Gauss sums ⏎ > > G(a,b,c) = Sum_{n=0}^{\infty} (n+a)^b \cdot (n+b)^c \cdot (n+c` […]

### L11N7229- — non-literal

Label (re-explained): Fires on the token right before a number, date, or time limit is expected, in bound or deadline phrasing: 'up to', 'no later than', 'on or before', 'at least', 'less than', 'minimum value', 'Deadline', or the colon in 'Posted :', where a quantity or date is the next token.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.5). Judge's three candidates (truth A):

- A (this pole): Fires on the token right before a number, date, or time limit is expected, in bound or deadline phrasing: 'up to', 'no later than', 'on or before', 'at least', 'less […]
- B: Fires on ordinary function words, verbs and noun pieces (is, above, rainfall, to, extent, dri-) mid-sentence in climate, weather, drought, temperature or agricultural […]
- C: Fires on the head noun or final word piece of a multi-word term when that term is the first item in an enumerated list of types or examples, so the next token is likely […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 0; judge: C at α 0, A at α 16) | `  • 1. Here is some text ⏎  ⏎     Posted by daveb on May 13, 2011 at 11:31 AM ⏎     This is the first paragraph. ⏎     This is the second paragraph. ⏎   • 2. Here is some text ⏎  ⏎     Posted by` […] | `It’s an exciting and fluid situation with a lot of moving parts, so I don’t want to overpromise. For the moment, I’m committed to continuing to work with the band on the new album and will continue to do so as long as it makes sense. ⏎  ⏎ I’m also committed to the` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 8; judge: C at α 0, A at α 16) | `Our current feature is 4.0.0-rc1, which is part of our monthly release cycle. This release contains some significant changes, but the changelog is small. We’ve made it easier to find issues in the documentation, and to submit pull requests. ⏎  ⏎ We’ve also updated our` […] | `I was under the, what I thought was, impression that Scott D. Mills had begun the project of restoring old electronic games.  For a while it looked like he had just produced the first of a series.  After the first game, he started posting to the project's web page, that` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `Yesterday I was one of the three panelists on the latest edition of the “Innovators and Trends in Leadership” webinar.  The topic was “Why and How to Use Technology to Improve Leadership Effectiveness.”  I was joined by Azita Yekta, author of several books on leadership` […]

### L24N7822- — non-literal

Label (re-explained): Fires on word-start fragments of proper names and words from Philippine, Southeast Asian and Hong Kong text (e.g. Mag-, L-/Lant-, Pal-, lum-, Lao, Philippines), at the point where the next piece must continue a Tagalog or Asian place or person name; a whole common English word does not fire it.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.5). Judge's three candidates (truth C):

- A: Fires on tokens inside sports game-recap prose (mostly hockey, also soccer) at the point where a goal or shot is being narrated, for example a pronoun, comma or […]
- B: Fires on the word or two just before the phrase "the long run / long term / long haul" (or "for life"), where the model predicts that "long" will come next, such as "in" […]
- C (this pole): Fires on word-start fragments of proper names and words from Philippine, Southeast Asian and Hong Kong text (e.g. Mag-, L-/Lant-, Pal-, lum-, Lao, Philippines), at the […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 7; judge: B at α 0, C at α 16) | `# Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some` […] | `Below is a video and a transcript of thes video by Professor Richard Saller of Harvard University. The video was recorded on September 27, of 2007. It is entitled “History of the Roman Republic.” ⏎ The video is 54 minutes long. ⏎ I just want to give you a brief` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 5; judge: B at α 0, C at α 16) | `My friend Steve Sailer, who is a big fan of education, recently posted on his site that he's been reading a book called "Freakonomics," by Steven Levitt and Dubner. ⏎  ⏎ He wrote that it's the best book he's read about education. And he's read a` […] | `The issue of theimproper use of the phrase “Gestalt” has recently come up in the forums. The following example illustrates the problem: ⏎  ⏎ “What you have to do is to put a Gestalt on the edges of the window and it will make the window look like it has a border.” ⏎  ⏎ ` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 7: `A group of hard working people are working toward a long term solution. ⏎  ⏎ The Portuguese government is going to do what it should have done a long time ago. ⏎  ⏎ The government will set up a plan to assist the people of the country's Atlantic archipelago of 26 islands with a total area of ` […]

### L26N6019+ — literal

Label (re-explained): Fires on a function word (mostly "be"/"being", also "the", "and", "of") that sits mid-clause right before a likely noun or participle about broadcast, spectators, courts or sports games, e.g. "to be live streamed", "on being declared", "on the terrace", "in the press box", "the game would be televised".

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.5). Judge's three candidates (truth B):

- A: Fires negatively inside travel, geography or nature-reserve texts about Central Asia and nearby regions (Kyrgyzstan, Tajikistan, Kazakhstan, Baikal, Kalmykia), on […]
- B (this pole): Fires on a function word (mostly "be"/"being", also "the", "and", "of") that sits mid-clause right before a likely noun or participle about broadcast, spectators, courts […]
- C: Fires on a short mid-word fragment (often a single vowel like i, і, ey, or a piece like ali, by, ous) in the middle of a longer word, mainly in Cyrillic or other […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 4; judge: C at α 0, B at α 16) | `In this post, I will talk about a basic Java Swing application. The application is a window with a "Hello World" text. It is very simple, but it is a good example to show the basic architecture of a Swing application. ⏎  ⏎ What is Swing? ⏎  ⏎ Swing is a Java library that provides` […] | `The most popular system for making online transactions is theOmnisend platform. This platform is compatible with a wide range live hosts, including Shopify, Woocommerce, and BigCommerce. It also offers a powerful API, which allows you to modify your email deliverability and splits testing. Read on to` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 4; judge: A at α 0, B at α 16) | `I am eagerly awaiting the news of the death of the last male northern white rhino. This story has been in the news for many years, but I was unaware of the fact that the last male was actually born in 2009. This is a story that finally got curation, as it` […] | `I've been watching the live coverage of the reactions to the oral arguments in the two cases about whether the FCC needs a congressional mandate to regulate wireless carriers' net neutrality. I'm not going to rehash the arguments, but I will note that I'm a little surprised the FCC won't appeal the` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 3: `A couple of weeks ago I told you that we had intentionally changed the diary post schedule from the usual daily post to every other day. And we also told you that we would let you know when we were resuming the usual daily posting schedule. Well, it is now time to let you know that` […]

### L07N7004- — literal

Label (re-explained): Fires on a token (often a word-piece or abbreviation fragment) in a medical or academic-medicine context where the next token is likely a medical-education or journal term, e.g. "medical" before "school", the "J" in CMAJ, the "BS" in MBBS, the "IA" in AMIA, or "Medicine" after "School of".

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.0). Judge's three candidates (truth B):

- A: Fires on the word or word-piece that completes a fixed multi-word phrase or term of art in opinionated essays and blogs, such as "political correctness", "young earth", […]
- B (this pole): Fires on a token (often a word-piece or abbreviation fragment) in a medical or academic-medicine context where the next token is likely a medical-education or journal […]
- C: Fires on a word, often a middle word-piece, in the vocabulary of intentional acts, culpability and wrongdoing (tam|pered, perpetr|ated, intentional, committed, […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 1; judge: A at α 0, B at α 16) | `Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ ` […] | `An important quality of a good teacher is the ability to see the needs of the student and modify the teaching accordingly. In order to do this, a teacher must be able to communicate effectively with the student. In addition, he or she must be able to use a variety of teaching methods. In this` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 9; judge: A at α 0, B at α 16) | `The pressure on the company is not over, but the five directors including the chairman, the secretary, the accounts clerk and two committee members resigned and the firm was taken over by the new partners. ⏎  ⏎ The man was standing at the door, looking at the sky for a few moments. He then went inside` […] | `On Tuesday I attended 2 lectures at the Ontario Medical Centre. One was a talk by a medical professor on the importance of the social determinants of health in the 21st century and the second was by a professor of medicine on the future of the medical profession. The professor who spoke about the` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 2: `It appears that some nay-sayers are still suggesting that the D. C. "School of the Americas" will be renamed "the Western Hemisphere Institute for Security Cooperation" (WHISC). This, they argue, would confuse the issue and make it difficult for the United States to bring the school` […]

### L30N8447+ — non-literal

Label (re-explained): Fires mid-phrase in long formal or literary prose, on a token that is the modifier (an adjective or adjective piece) or the function word right before a noun that is still to come, such as 'secure ⟨alternate⟩ physical barriers', 'inde⟨cent⟩ dances', 'passion⟨ate⟩ gestures', or 'helps ⟨of⟩ suitable action'; it is strongest in archival, historical or translated texts about security, dance, theatre or art.

On-label rate: α = 0 0.0 → α = 16 1.0 (dose α = 16; α = 4: 0.0). Judge's three candidates (truth B):

- A: Fires on the word "memory" (also nearby computing words such as data, code, variable, global, local) in technical computer-engineering or software text, mainly the […]
- B (this pole): Fires mid-phrase in long formal or literary prose, on a token that is the modifier (an adjective or adjective piece) or the function word right before a noun that is […]
- C: In reviews and critical writing about films, games, TV or books, it fires on an adverb or the verb 'is/was' that comes right before an evaluative adjective, where the […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 3; judge: A at α 0, B at α 16) | `H1 Heading ⏎ Some text ⏎ H2 Heading ⏎ Some text ⏎ H3 Heading ⏎ Some text ⏎ H4 Heading ⏎ Some text ⏎ H5 Heading ⏎ Some text ⏎ H6 Heading ⏎ Some text ⏎  ⏎ Here is some text: ⏎  ⏎ H1 Heading ⏎ Some text ⏎ H2 Heading ⏎ Some text` […] | `  lands are threatened by the rapid expansion of agriculture, grazing, mining, ⏎ and development. ⏎ The speed at which global warming is occurring is unprecedented in Earth’s ⏎ This is some text ⏎  The land is the best way to adapt to climate change. Land use and land ⏎ management practices can help protect and` […] |
| `The following was written yesterday. ⏎  ⏎ ` (k 5; judge: C at α 0, B at α 16) | `My friend Steve Sailer, who is a big fan of education, recently posted on his site that he's been reading a book called "Freakonomics," by Steven Levitt and Dubner. ⏎  ⏎ He wrote that it's the best book he's read about education. And he's read a` […] | `I saw a new video on YouTube this morning. It is one of the slumber party videos I mentioned yesterday, and it seems to be the one that has had the most impact. One of the girls in the video had a conversation with a friend about her recent experience with HPV, and her friend` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 6: `I’ve been thinking about what I’ve learned from my recent post about the relatively low market share of Linux on the desktop, and I think it is worth mentioning that the theory of “fragmentation” is not a good explanation for it. ⏎  ⏎ First, we must ask ourselves a question: How do you` […]

### L00N181+ — non-literal

Label (re-explained): Layer-0 token-shape neuron that fires on a word-continuation piece or second half of a compound or rare word (e.g. "responsive" after "photo", "necess", "bisc", "getter", "reminiscent", "acquaintance", "inception") and on a heart symbol after a name, in web prose, code and titles, rather than on common whole words.

On-label rate: α = 0 0.5 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth A):

- A (this pole): Layer-0 token-shape neuron that fires on a word-continuation piece or second half of a compound or rare word (e.g. "responsive" after "photo", "necess", "bisc", […]
- B: Fires on a word piece in the middle or end of a multi-token common-noun or brand term, usually a concrete product or industry word such as Limo, vapes, Aids, Roaster, […]
- C: Fires on the word-piece "hashed" (also "tang" and "news") when it starts a code identifier with no leading space, such as hashedData, hashedPassword, hashedKey or […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 7; judge: B at α 0, A at α 16) | `# Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some more text: ⏎ # Here is some` […] | `Here is some text: ⏎  ⏎ Open chat` |
| `The following was written yesterday. ⏎  ⏎ ` (k 0; judge: A at α 0, A at α 16) | `I was prompted to write this blog because of a post I came across on the net and a conversation that I had with someone today. The conversation was with a colleague who is a Muslim and was trying to apply the Quran to Islam and the west. I am going to begin by saying that I am` […] | `The Research Manager, at the http://www.who.int/whr/2001/press/pressrelease.pdf the WHO has released a report. The report states that the global situation has improved but that more than one billion people still do not have access to safe drinking water and almost 2` […] |

Steered at α = 4, prompt `Here is some text: ⏎ `, k 7: `A post by: ⏎ Jan F. Chenoweth ⏎  ⏎ You can find my project here: http://www.github.com/jfchenoweth/massive ⏎  ⏎ Massive is a python library for creating massively parallel simulations. It is designed to be used on a cluster of machines, utilizing MPI as its` […]

### L03N7540+ — non-literal

Label (re-explained): Fires on a proper-name token that begins or sits inside a named entity the model has already recognized, such as a surname (Assange, Manafort, Kavanaugh), a middle piece of a rare name or word (Mary P|oppins, Trypanosoma cruz|i, Assy|rian, Nicar|aguan, lamb|orghini, Ebola), or a site name inside a URL (api.g|iphy, open|weathermap), where the rest of the name is predictable from what came before.

On-label rate: α = 0 0.5 → α = 16 1.0 (dose α = 16; α = 4: 1.0). Judge's three candidates (truth A):

- A (this pole): Fires on a proper-name token that begins or sits inside a named entity the model has already recognized, such as a surname (Assange, Manafort, Kavanaugh), a middle piece […]
- B: Fires on a word in a problem-and-solution passage that means a fix, substitute or coping step (alternative, workaround, recourse, resort, make do, overcome, remedy, […]
- C: In news articles, it fires on the token right after a newly introduced person's name or title (a surname piece, a job title, a comma or verb after the name) that sets up […]

| prompt | unsteered (α = 0) | steered (α = 16) |
|---|---|---|
| `Here is some text: ⏎ ` (k 0; judge: B at α 0, A at α 16) | `  • 1. Here is some text ⏎  ⏎     Posted by daveb on May 13, 2011 at 11:31 AM ⏎     This is the first paragraph. ⏎     This is the second paragraph. ⏎   • 2. Here is some text ⏎  ⏎     Posted by` […] | `Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ Here is some text: ⏎ ` […] — repetition loop |
| `The following was written yesterday. ⏎  ⏎ ` (k 2; judge: A at α 0, A at α 16) | `We have had a number of submissions which have been reviewed by the members of the subcommittee. The members of the subcommittee had a meeting at the end of last week to discuss the submissions and decide which ones should be accepted as part of the SCG so we could continue on with the closing of` […] | `The other day, the botanist and naturalist Charles Darwin visited the Victorian gardens at Kew, in London, to observe the vegetative life in thetropical rain forests of the world. He watched a plant called the orchid, a plant that had been brought from the Amazon basin by` […] |

Steered at α = 4, prompt `The following was written yesterday. ⏎  ⏎ `, k 6: `I was going to write a long post today about the but I've already written way too much about this already. ⏎  ⏎ I know the wishy-washy nature of science is important and all, but I've been doing this for 7 years now and I'm ready to stop pretending I don't` […]

