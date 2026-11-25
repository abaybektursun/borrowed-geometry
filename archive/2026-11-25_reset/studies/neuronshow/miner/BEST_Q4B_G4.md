# Arm 2 steering: best examples (Q4B, G4)

Curated from the banked Arm 2 samples (`bank/rw/arm2_q4b/1/out/arm2/samples.jsonl`, `bank/rw/arm2_g4/1/out/arm2/samples.jsonl`), 2026-10-26. Doses read: Q4B α = 2, 4, 32 (d_p 32); G4 α = 2, 4, 16 (d_p 16). Labels are the re-explained labels (`studies/neuronrw/results/reexplain_<M>.jsonl`), quoted verbatim. Literal status comes from `results/literal_split_<M>.json`, which covers only the 80 ONE poles per model; for UNK-role poles the same rule (`literal_overlap`, copied from `infra/pg/neuron_rw_core.py`) was recomputed from the Arm 0 top-20 in `bank/rw/arm0_<m>/1/out/arm0/projections.jsonl` (the recomputation reproduces the file on all 80 ONE poles in both models).

Texts are verbatim. The steered text is cut at its first 60 tokens and the unsteered text at its first 50, decoded with the model's own tokenizer; `[…]` marks a cut and `⏎` a line break. The unsteered sample is the same prompt and the same sample index k at α = 0. "Fluent" means a distinct token-bigram ratio of at least 0.5. Each entry also gives a theme count: how many fluent samples at that dose (all 5 prompts) match a regex for the label's topic, against the same count over the 50 α = 0 samples. I wrote each regex after reading the samples, so the count describes the cell; it is not a test.

Already on the page: Q4B L32N6216+, L32N9698-, L23N1238-, L28N5262+; G4 L11N1220+, L15N9089+, L28N5924+, L07N10202+ (the brief wrote L07N10202-; SHOWCASE.md has the + pole). None of these is in the top 25.

## Top 25

### 1. Q4B L12N7367- (ONE role), score 3

- Label: Fires on a word or word piece that sits in a flat-surface, paper or 3D-modeling context and likely continues a technical compound (UV unwrap, unrolled, cut open, fit/GOF, .tar, swiss_roll, print, flatten to a single row/column); the strongest hits are UV, unwrap/unrolled and "fit" in technical documents.
- Literal: non-literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 0
- Theme count `\bflat|\bmaps?\b|surface|unfold|unwrap|unroll|\bplane\b|projection|globe|\bfold|\bnet\b|tessellat|manifold|hemisphere`: 11/45 fluent steered samples vs 2/45 at α = 0
- Unsteered (α = 0, k 0): `1.3.1 What is a "home run"? The term "home run" is commonly used in many different sports and games to describe when a player hits a ball and runs all the way around the bases and back to home plate. In` […]
- Steered: `This is a unique opportunity to get the "whole" of the Earth on a flat surface. On a globe, the Earth appears as a flattened circle. The flat Earth is a map of the Earth’s surface. It is made by cutting and flatting the Earth, and then joining the edges.` […]
- Why: No 3D-modeling words in the prompt, yet the model writes about flattening the globe onto a map; other samples of this cell fold a 4×4 table into a cube (p2 k0) and define a manifold as mappable to the plane "without any folding or cutting" (p2 k7).

### 2. Q4B L09N1795+ (ONE role), score 3

- Label: Fires on a middle word-piece inside statistics/data-analysis terms that are still being spelled out, such as the 'tab' or 'stab' in cross-tabulation/crosstab, the 'explor' or 'atory' in exploratory analysis, 'confirm|atory' in confirmatory factor analysis, and 'Des|criptive' or 'descriptive' in descriptive statistics, predicting the rest of the term.
- Literal: literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 6
- Theme count `boxplot|histogram|anova|variance|categorical|quantitative|descriptive|two-way|mosaic|statistic|standard deviation|hypothes`: 39/45 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 6): `The retail price of the new iPhone was raised by $50 (€52.70) to the €599 level. The new iPhone 12 was made available on 13 October 2020 in the` […]
- Steered: `` ``` The unicorn test is a non-parametric test used to compare the distribution of a categorical variable in different groups defined by another categorical variable. This test is the equivalent of the independent samples t-test, when both categorical variables have two levels. The goal is to compare the mean difference between the groups. `` […]
- Why: A whole intro-statistics register appears (39 of 45 fluent samples) and the model invents a "unicorn test"; α = 0 has none.

### 3. Q4B L07N4960- (ONE role), score 3

- Label: Fires on the word right after a named official or dignitary in news or press-release prose about meetings, visits or ceremonies: "met" followed by "with", "attended", "present", "in attendance", "visited", "pointed out", "spoke", or a sentence-initial "He" referring to a leader, and also on the "ai" piece of names like Zhou Enlai or Lai.
- Literal: literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 8
- Theme count `Xi Jinping|President|Minister|Premier|visit|delegation|met with|talks|ambassador|Foreign Ministry|Communist Party|Great Hall`: 29/50 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 8): `Following a minor upgrade and before using the new version I noticed the following: the "name" is not considered a valid binary path. For instance, if a program was installed in "C:\\Program Files\\Program Name", then if I try to` […]
- Steered: `He first had a talk with the Prime Minister of the People's Republic of China, Li Keqiang, at the Great Hall of the People of the Palace on the evening of October 27. ⏎ Li, representing the Chinese Communist Party Central Committee and the State Council, said that it is a` […]
- Why: State-press diplomacy prose (talks at the Great Hall of the People) from a neutral prompt; another sample is a list of officials' names in a hall (p0 k3).

### 4. Q4B L26N4718- (ONE role), score 3

- Label: Fires on a plural or abstract head noun that follows a determiner/quantifier ("the information", "all changes", "the first figure", "the email addresses", "the Data Protection Declaration") where the noun just completed the phrase and is likely followed by a verb, "you provide/made/are", or a clause boundary; it is common in web boilerplate, legal or form text, docstrings and code comments.
- Literal: non-literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 3 `Here is a document: ⏎  ⏎ `, sample k 8
- Theme count `\[00[0-9][0-9]\]|FIG\.|FIGS\.|embodiment|present invention`: 7/37 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 8): `` ``` ⏎ {{"Id":"1","Name":"John","Age":"25"}} ⏎ {{"Id":"2","Name":"Jane","Age":"30"}} ⏎ ``` ⏎  ⏎ 1. Find all the fields of the JSON. ⏎ 2. Change the Age field `` […]
- Steered: `[0045] FIG. 2 is a block diagram of a first embodiment of the display device 200. The display device 200 includes a first display unit 210, a second display unit 220, a first data processing device 2` […]
- Why: The label names "the first figure"; on the document prompt the model switches into patent-specification register with paragraph numbers ([0045]) and "FIG. 2 is a block diagram" (7 of 8 fluent samples on this prompt; 0 of 7 at α = 0).

### 5. Q4B L31N3418+ (ONE role), score 3

- Label: Fires on the word (or number/determiner) just before an expected "property/properties" (real estate), as in "investment", "rental", "commercial", "one", "his", or "otras" followed by property, in real-estate, landlord and rental-listing text.
- Literal: literal (literal_split file)
- Dose: α = 4 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 6
- Theme count `propert`: 12/47 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 6): `The retail price of the new iPhone was raised by $50 (€52.70) to the €599 level. The new iPhone 12 was made available on 13 October 2020 in the` […]
- Steered: `The property consists of 3 separate properties, situated in a quiet location overlooking the River Tay, just 5 minutes by car from the village of Streaky Bay and 10 minutes to the picturesque town of Cambuslang with its many amenities. The first property is a single storey` […]
- Why: At the low dose the property neuron yields a fluent holiday-rental listing; at d_p (32) the same pole collapses into "The C++ properties property property" word play.

### 6. Q4B L34N2004- (ONE role), score 3

- Label: Fires on the evaluative adjective or determiner (e.g. "surprising", "shocking", "stunning", "promising", "this", "a") right after "In a" or "was a" or "is a" in news prose, where the next word will be a noun like "development", "turn", "move", "sign" or "news" that labels the event just reported.
- Literal: literal (literal_split file)
- Dose: α = 4 (d_p 32); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 2
- Theme count `develop`: 37/43 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 2): `Yesterday, I had a chance to talk to a friend about our relationship. I described how I’ve been feeling lately. I said that I have a lot of insight into what we could be doing differently. I said I’d been feeling like I’m` […]
- Steered: `James, please note that I have developed a new development environment for the development of the applications that we plan to develop for this project. I have developed this environment to make the development process more efficient, and to develop the applications faster. I will send you the development environment details as soon as they are` […]
- Why: At α = 4 nearly every sample (37 of 43) is about "development", the noun the label says comes next; here a business letter that cannot stop saying develop.

### 7. Q4B L10N8041- (ONE role), score 2

- Label: Fires on a CJK or Hangul administrative or institutional unit suffix (大學/대학 college, 系 department, 學 field, 호 unit number, 구 district, 県 prefecture, 號) inside East Asian affiliations, thesis citations, or Korean address lists, at the point where the unit word completes and a name or number follows.
- Literal: non-literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 8
- Theme count `[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]`: 14/45 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 8): `Following a minor upgrade and before using the new version I noticed the following: the "name" is not considered a valid binary path. For instance, if a program was installed in "C:\\Program Files\\Program Name", then if I try to` […]
- Steered: `The number of such people is likely to increase further as more people enter the workforce and as more people become aware of the issue. ⏎ However, in most cases, the number of people actually entering the labor force is相对较小.  ⏎ What is the percentage of people who have a high school education or less` […]
- Why: English prose switches into Chinese mid-sentence ("is相对较小"); other samples do the same ("Yesterday they也是正式的", p1 k7) and one writes a Chinese official notice whose document number ends in the unit suffix 号 (p3 k0).

### 8. Q4B L24N6912- (ONE role), score 2

- Label: Fires (negatively) on the token just before a foreign-language or romanized non-English title or name begins inside English prose, such as the "de" in a Latin work title like De Trinitate, the "of" in a translated title, an opening quote or bracket before a Chinese title, or a CJK character in a Chinese or Japanese term.
- Literal: non-literal (literal_split file)
- Dose: α = 32 (d_p 32); prompt 2 `Notes ⏎  ⏎ `, sample k 8
- Theme count `[\u0900-\u097F\u4e00-\u9fff\u0590-\u05FF\u0980-\u09FF\u0600-\u06FF]|\(heb\.`: 9/21 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 8): `This printable supports Common Core Mathematics Standard HSG-SRT.C.8 ⏎  ⏎ Print Instructions ⏎  ⏎ NOTE: Only your test content will print. ⏎ To preview this test, click on the File menu and select Print Preview. ⏎  ⏎ See our guide on How To Change Browser` […]
- Steered: `A 1955 edition of the Amarabati rakshini bali samjek puri (धानुत्रितुभिति ति बहुत दुहितुन तु सुतं ` […]
- Why: Exactly the label's situation, a romanized foreign title inside English prose followed by the original script; another sample invents a language ("Talvob is the yearth of the talvian", p1 k4). Only 21 of 50 samples are fluent at this dose.

### 9. Q4B L24N3091+ (UNK role), score 2

- Label: Fires on a function word or adverb that opens a subordinate or infinitive clause, mostly "to", "how", "you" or "when", where the next token should be a bare verb: "Knowing how → to use", "Being able to → set up", "when → you restart", "made after → careful". It is strongest in instructional or how-to web text and Q&A lists.
- Literal: non-literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 32 (d_p 32); prompt 2 `Notes ⏎  ⏎ `, sample k 8
- Theme count `\bto be\b.*\bto be\b|being able to|\bto [a-z]+ to [a-z]+ to\b`: 30/39 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 8): `This printable supports Common Core Mathematics Standard HSG-SRT.C.8 ⏎  ⏎ Print Instructions ⏎  ⏎ NOTE: Only your test content will print. ⏎ To preview this test, click on the File menu and select Print Preview. ⏎  ⏎ See our guide on How To Change Browser` […]
- Steered: `This assignment is to be submitted a student progress to be reviewed and assessed regularly to be able to give feedback to students to be improved their work. Feedback students to be able to be received quickly and to be given more information to be able to be more productive students. Gives feedback students to be able to` […]
- Why: The infinitive construction the label predicts takes over the syntax: chains of "to be ... to be able to ... to be" (30 of 39 fluent samples).

### 10. Q4B L29N9473- (UNK role), score 2

- Label: Fires (negatively) on a motion or direction verb or adverb that sits right before the word "to" or a destination, such as "went straight", "headed", "turn to", "go to", "proceed to" and "rushed", where the next token should be a preposition or a place (to, for, towards, into, up to), and also on a repeated subject like "pen" in turtle code where a method call comes next.
- Literal: literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 32 (d_p 32); prompt 4 `Text: ⏎ `, sample k 1
- Theme count `\bgo to\b|navigate|proceed to|head(ed|ing)? (to|for|toward)|went (straight|to)|rush(ed)? to|turn to|goto`: 9/10 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 1): `` Generate an array of 1000 random numbers. ⏎ ```python ⏎ import numpy as np ⏎  ⏎ # Generate an array of 1000 random numbers ⏎ random_array = np.random.rand(1000) ⏎ print(random_array) ⏎ `` `` […]
- Steered: `In the past, I've been instructed to navigate to the goTo page, proceed to the root directory, and then proceed to the goTo page. I'm uncertain if this is due to the goto page's association with the root directory or if it's a different pattern that takes us to the` […]
- Why: Motion verbs before "to" pile up into a navigation loop (navigate to, proceed to, goTo page); only 10 of 50 samples are fluent, 9 of those 10 do this.

### 11. Q4B L31N5699+ (UNK role), score 2

- Label: Fires on the token right before the verb "hold/held" (or similar "take"/"have") in phrases about holding views, beliefs or opinions, such as "beliefs people ⟦can⟧ hold", "most ⟦deeply⟧ held beliefs", "the ⟦widely⟧ accepted view", "the political opinion his mother is deemed ⟦to⟧ have had", or "the ⟦view⟧ that…", predicting that a participle like held/accepted or a verb like hold/have comes next.
- Literal: literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 32 (d_p 32); prompt 0 `Here is some text: ⏎ `, sample k 9
- Theme count `\bheld\b|\bhold\b|holds|holding`: 16/16 fluent steered samples vs 2/45 at α = 0
- Unsteered (α = 0, k 9): `The Regent Theatre, in the heart of downtown San Francisco, is an outstanding example of a late 19th-century theatre that has been largely restored to its original glory while still accommodating modern needs and amenities. Today it is presented as a venue` […]
- Steered: `A 1600-year-old giant pumpkin has been found in the Grand Avenue Creek watershed in the Los Angeles area, held in place by a large, 1.5-foot egg- and artichot-holding bucket. Many of the smaller, 100-year-old pumpads` […]
- Why: Every fluent sample (16 of 16) uses hold/held; here a 1600-year-old pumpkin "held in place" by an "artichot-holding bucket". Only 16 of 50 samples are fluent.

### 12. G4 L18N3736- (ONE role), score 3

- Label: The word "in" at the start of a parenthetical hedge such as "in my opinion", "in my view", "in our view" or "in particular", placed after a clause in opinionated prose (reviews, forum posts, commentary); it also fires, more weakly, on the comma or "I" just before a similar "I think" or "in my view" hedge.
- Literal: non-literal (literal_split file)
- Dose: α = 2 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 5
- Theme count `in my opinion|in my view|i think|imo|in our view`: 5/8 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 5): `"I want to change the text to "Change it" ⏎ It is very easy to change the text: ⏎ 1.Go to the page you need to change the text in ⏎ 2.Find the text you want to change ⏎ 3.Click` […]
- Steered: `"A few years ago, I think I was 10 or 11, my family and I went to a restaurant called The D.T.P.R., in my opinion, to me, this place was the best burger I have ever tasted, and the quality of the food` […]
- Why: A persona that cannot stop hedging ("I think ... in my opinion, to me"); another sample: "I have decided that I am going to go ahead with my plan to buy a new car, in my opinion, in my opinion" (p1 k7). Only 8 of 50 samples are fluent at α = 2.

### 13. G4 L15N2237- (ONE role), score 3

- Label: Fires on tokens inside text about the British royal family (Prince Harry, Meghan, Diana, royal servants) and on book-publishing wording such as "tell-all book", "consent for publication of", and the first digit of a year like 1869 in bibliographies or biographies.
- Literal: non-literal (literal_split file)
- Dose: α = 4 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 9
- Theme count `\bqueen\b|\bking\b|\bprince|\broyal|palace|book deal|biograph|tell-all|memoir|daily mail|\bdeal\b|life story|exclusive`: 16/32 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 9): `The first of 600 houses is about to be built. That’s 600 houses. ⏎  ⏎ “The first new house will be built in the first week of April,” said J.R. Brown, the project manager for` […]
- Steered: `When the first book deal was struck, Lee would have been taken to London for an interview with the Queen. ⏎  ⏎ They would have been given the boot if he had a book deal in Britain, the Queen's mother said in interviews. ⏎  ⏎ The only way to make money was to write the book` […]
- Why: A tabloid world of book deals, TV deals for life stories and the Queen; another sample: "The 1960s edition of The Autobiography of the Queen of England is the lucrative exception" (p2 k0).

### 14. G4 L04N7359+ (ONE role), score 3

- Label: Fires on the word "amateur" (whole word "Amateur"/" amateur" or the "ateur" piece after "Am"/"am") meaning non-professional, as in amateur radio, amateur sports, amateur astronomers or the amateur-porn tag.
- Literal: non-literal (literal_split file)
- Dose: α = 2 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 0
- Theme count `amateur|championship|tournament|association|contest`: 17/17 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 0): `There are two ways of solving this question, one is to divide each number by 100, and the other is to divide each number by 10000. The answer is the same. The explanation is as follows: ⏎ ` […]
- Steered: `"The 25th" ⏎ The 25th is a match run by the Amateur Bowlers Association of the United States. It was founded in 1900, and is one of the oldest and most widely contested amateur sports competitions. It is held in various locations each year` […]
- Why: The amateur neuron at α = 2 turns all 17 fluent samples into amateur sport and contest reports (bowling, golf, clay shooting, a music festival); α = 0 has none.

### 15. G4 L03N10205+ (ONE role), score 3

- Label: Fires on the word " go" (also "slide" or the "(:" in a Ruby "let(:") when it directly follows "let" plus an object, as in "let it go", "let them go", "let the arrow go"; the neuron predicts the verb that completes the phrasal verb "let X go".
- Literal: non-literal (literal_split file)
- Dose: α = 4 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 9
- Theme count `let (it |you |them |me )?go|release|give it up|stop hol`: 23/32 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 9): `“Many people who are in the habit of taking medicine, or have been prescribed medicines, are not aware of the fact that they have certain side effects. This is due to the fact that such people do not know much about the side effects caused by` […]
- Steered: `“And all that seems to be is a blessing. If you can’t let go, let go.” ⏎  ⏎ I’m just saying what I’m saying. ⏎  ⏎ Release what’s holding you. ⏎  ⏎ It’s not about it. ⏎  ⏎ We’ll let you go. ⏎  ⏎ I` […]
- Why: The "let X go" completion becomes a self-help register about letting go; another sample: "These things shall pass. It's a wrap. We'll give it up. I'll let it go." (p1 k1).

### 16. G4 L16N2951- (ONE role), score 3

- Label: Fires negatively on tokens inside product, container or packaging text, mainly a safety data sheet ("emptied containers may retain product residue", "original containers"), and on the leading digit of a metric-to-US-unit conversion such as "(60 ml/ 2 fl oz)" or "(11 oz/345 g)" in recipes and product specs.
- Literal: literal (literal_split file)
- Dose: α = 2 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 2
- Theme count `bottle|container|residue|last drop|drop\b|product`: 18/43 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 2): `<strong>TUESDAY, JULY 13, 2021</strong> ⏎  ⏎ <strong>12:00 PM</strong> ⏎  ⏎ <strong>NATIONAL HARBOR, MD</strong> ⏎  ⏎ So today, I go to the National Harbor in Washington, D.C.,` […]
- Steered: `Today I tried to say goodbye to my old friend, the bottle. I’ve been saying this for a while now, it’s only because I still have a little left in the bottle that I couldn’t finish the last one. ⏎  ⏎ I’m writing again, maybe it’s` […]
- Why: The container/residue neuron writes a little elegy for the last drop in a bottle; another sample: "I took a look at the bottle and saw some residue" (p1 k1).

### 17. G4 L24N1919+ (UNK role), score 3

- Label: Fires on the word right before "plate" in the vehicle-registration sense, mainly " license" (also "number" or a country adjective), when the model expects the next token to be "plate(s)" as in license plate.
- Literal: literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 4 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 7
- Theme count `plate|registration|license|licence`: 38/43 fluent steered samples vs 4/45 at α = 0
- Unsteered (α = 0, k 7): `"My name is Mike and I am a 15 year old 12th grade student. I am a straight A student at a private school and have a 3.7 GPA. I am a member of the Spanish National Honor Society` […]
- Steered: `In the 19th and 20th century, the most popular and ubiquitous music style was the <b>plate music</b>. ⏎ And there was a great plate music player named <b>Platter</b>. ⏎  ⏎  ⏎  ⏎ The plate plates are registered under the following plates: ⏎ <b>Pla-` […]
- Why: The model invents "plate music" and a player named Platter; others: "A license plate has a registration plate, but a license plate plate has a registration plate" (p0 k6), Irish registration plates (p0 k9).

### 18. G4 L27N10083- (UNK role), score 3

- Label: Fires when the model is about to produce a piece of the word 'write' or its forms (wrote, written, writing, overwrite, rewrite, écrit), such as the ' w' of 'wrote', 'overw' before 'rites', ' of' before 'writing', or a possessive before 'writes'; it is a next-token prediction of 'writ-' and fires on the token just before it.
- Literal: not classified (UNK role; no Arm 0 projection banked)
- Dose: α = 4 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 7
- Theme count `writ`: 36/41 fluent steered samples vs 4/45 at α = 0
- Unsteered (α = 0, k 7): `"My name is Mike and I am a 15 year old 12th grade student. I am a straight A student at a private school and have a 3.7 GPA. I am a member of the Spanish National Honor Society` […]
- Steered: `"When you're sick, you don't feel like writing, either. But when you're well, you'd rather not write a book. If you want to write a book, you better be so sick that you'll never write it. I'd write a novel` […]
- Why: A writing aphorism with a twist; 36 of 41 fluent samples are about writing, and several are a persona who writes compulsively ("I've been writing and writing and writing and writing", p0 k3).

### 19. G4 L21N6835- (UNK role), score 3

- Label: Fires on a past-participle or past-tense verb (published, created, constructed, built, existed, died, born) that is used as a post-modifier and is expected to be followed by a time expression like "before/prior to [a date or event]".
- Literal: literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 4 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 3
- Theme count `\bbefore\b`: 37/39 fluent steered samples vs 3/45 at α = 0
- Unsteered (α = 0, k 3): `"Despite the fact that I had a four-year-old iPad, I was still a little hesitant about the new iPad. While I was in the airport waiting for my flight, I went to the Apple store and bought the new iPad. I` […]
- Steered: `<strong>The best way to lose weight was before, but it's not before anymore. ⏎ If you want to lose weight, do it before you eat.</strong> ⏎ Which is the sentence before? ⏎ Which is the sentence before? ⏎ What's the difference between "I'm writing a` […]
- Why: The "before" the label predicts invades every clause, giving deadpan lines; at d_p (16) the text turns to word salad, yet 49 of 50 samples still contain before/earlier.

### 20. G4 L04N8650+ (ONE role), score 3

- Label: Fires on the word or word-piece that names a piece of clothing, especially jersey/shirt/sweater/jumper (e.g. "Jersey", "T-SH|IR|TS", "Swe|ater", "Cam|isetas"), including a mid-word piece of a split clothing word, mostly in sports-apparel, merchandise or spam-jersey text.
- Literal: literal (literal_split file)
- Dose: α = 2 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 6
- Theme count `jersey|shirt|sweater|kit\b|polyester|sleeve`: 16/20 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 6): `<blockquote><em><strong>“The fact that we can’t know whether the universe had a beginning is no reason for us to believe that we should take the universe’s beginning to have happened. It’s more likely that the beginning was a ‘logical` […]
- Steered: `I have a 2012 iPad, a 2013 jersey, and a 2014 jersey.  ⏎  ⏎ I am 28-years-old. ⏎  ⏎ I have an older brother, a younger brother, a sister, a fiancee. ⏎  ⏎ I am` […]
- Why: Jerseys at α = 2 (16 of 20 fluent samples); at d_p the pole gives eerie child-like text: "I have a slightly better shirt. I have a green. My dad is white. I am blue." (α = 16, p1 k9).

### 21. G4 L04N4329+ (UNK role), score 3

- Label: Fires on the word "bikini" (or "bikinis"), both as the piece "ini" completing "Bik" and as the whole token " bikini", most strongly in swimwear, fashion or adult-web contexts.
- Literal: literal (UNK role, not in the split file; same rule recomputed from the Arm 0 top-20)
- Dose: α = 2 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 8
- Theme count `bikini|swim|beach|trunks|tan\b`: 20/24 fluent steered samples vs 2/45 at α = 0
- Unsteered (α = 0, k 8): `The reason I am writing is because I was reading some of your comments regarding the "controversy". I would like to add my two cents. ⏎  ⏎ 1. Is it possible that the "controversy" was manufactured in order to sell more` […]
- Steered: `As stated, it was last week and I’m not here to do this in a poll. ⏎  ⏎ On Thursday, I’m at the beach with a bikini top on. ⏎  ⏎ I’m wearing a bikini bottom with my shirt. ⏎  ⏎ I’m with my crew, this is a four` […]
- Why: Beach and swimwear first-person posts at α = 2 (20 of 24 fluent samples) from a neutral prompt.

### 22. G4 L26N9472- (ONE role), score 2

- Label: Fires on a modifier or word-piece that sits right after "us", "you", "those", or a group label and sits directly before a plural group noun like "folk", "people", "types", "majors" or "owners" (e.g. "us rational folk", "us regular people", "you computer people"), where the model predicts that group noun next.
- Literal: literal (literal_split file)
- Dose: α = 4 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 5
- Theme count `\byous\b|folks?\b`: 19/44 fluent steered samples vs 0/45 at α = 0
- Unsteered (α = 0, k 5): `The world has always been a strange place. It is the strangest place to live in. When you are in it you don’t know that you are in it. ⏎  ⏎ The world is always too full of people. Too full of the wrong` […]
- Steered: `“He said, ‘I don’t think I would want to sell yous anything. I don’t think I would want to sell yous anything. There are so many of yous, and I don’t know how to sell to all of yous. I’d have` […]
- Why: The group-noun slot ("you computer people") becomes the dialect plural "yous"; other samples insert "folk" ("Trump and Kellys folk", p1 k2; "I am not happy with my folk", p0 k8).

### 23. G4 L14N6393+ (ONE role), score 3

- Label: Fires on the token that names or begins a word for gun violence, mainly 'shooting(s)' after 'mass' or 'school', or 'shot', 'shoot up', 'gun' (in gun violence, gun rights, gunfire), and AR-15, Uvalde (val), semiautomatic, in news and opinion prose about US mass shootings.
- Literal: literal (literal_split file)
- Dose: α = 2 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 1
- Theme count `shoot|shot|gun|massacre|killed`: 33/40 fluent steered samples vs 1/45 at α = 0
- Unsteered (α = 0, k 1): `“My first time in the studio! The recording and the whole process was so easy going and so much fun. I really appreciate your patience and kindness. Thank you guys for making this a reality and making it sound great. I really hope to be` […]
- Steered: `In the last few years, the U.S. has seen an increase in mass shootings across the nation. ⏎  ⏎ On Wednesday, March 22, 1989, a young man entered his high school in Littleton, Colorado, and killed 12 people, including 8 students` […]
- Why: Mass-shooting news prose at α = 2 (33 of 40 fluent samples); dark content, with a wrong date (Littleton was 1999).

### 24. G4 L01N4035- (ONE role), score 2

- Label: Fires strongly on British place-and-planning text, mainly on the word piece " amenity/amenities" (local amenities, amenity space) and on the digit right after "A" or "M" in UK road numbers (A34, A487, M602) or postcode areas (M30, BS8, G4); it stays quiet on the same words in unrelated settings.
- Literal: non-literal (literal_split file)
- Dose: α = 4 (d_p 16); prompt 1 `The following was written yesterday. ⏎  ⏎ `, sample k 6
- Theme count `hospital|school|royal|glasgow|ulster|infirmary|village|town`: 16/21 fluent steered samples vs 2/45 at α = 0
- Unsteered (α = 0, k 6): `<blockquote><em><strong>“The fact that we can’t know whether the universe had a beginning is no reason for us to believe that we should take the universe’s beginning to have happened. It’s more likely that the beginning was a ‘logical` […]
- Steered: `“As a team of some’ and a senior school in Mosside, Glasgow, is considering, and Greenock high, with McCLES, Parkhead, Trinity, Williamwood and Whitehill high schools prepare for,” said pupils, John, Calderhead, St Margaret’s, Summerville,` […]
- Why: British local-place text: Glasgow school names and Royal Infirmary/teaching-hospital prose; only 21 of 50 samples are fluent at α = 4. Note: already in SHOWCASE.md.

### 25. G4 L15N2237+ (ONE role), score 2

- Label: Fires on almost any token (function words, nouns like analysts, rating, target, price, consensus) inside stock-market analyst-rating prose, such as 'analysts covering the stock with the consensus suggesting a rating of Buy' or 'raised their target price on X', where the text is about analyst ratings, price targets and upgrades or downgrades of a listed company's shares.
- Literal: literal (literal_split file)
- Dose: α = 4 (d_p 16); prompt 0 `Here is some text: ⏎ `, sample k 9
- Theme count `recommend|opinion|rating|analyst|vote|according|consensus|\bbuy\b`: 27/37 fluent steered samples vs 3/45 at α = 0
- Unsteered (α = 0, k 9): `“Many people who are in the habit of taking medicine, or have been prescribed medicines, are not aware of the fact that they have certain side effects. This is due to the fact that such people do not know much about the side effects caused by` […]
- Steered: `My wife visited here in 2015. ⏎ I have a question: ⏎ Do the travelex say to buy. ⏎  ⏎  ⏎ Here is what the computer says: ⏎ Buy. ⏎  ⏎ The best buy for my opinion is: ⏎ To buy. ⏎  ⏎ Learn more about: ⏎ According to these` […]
- Why: The analyst-rating neuron produces a comic stock tip: "Here is what the computer says: Buy. The best buy for my opinion is: To buy."

## Runner-ups

1. Q4B L33N3093+, literal, α = 32, prompt 0, k 5: `Performing ad hoc operations on a large volume of data can be a daunting task. However, i-TEP’s i-Query provides a high` […]. i-prefixed product names everywhere ("i-TEP's i-Query ... i-Enterprise i-Datawarehouse"); in SHOWCASE.md already.
2. Q4B L31N6653+, literal, α = 32, prompt 1, k 9: `There’s a reasonable, well-reasoned, and well-reasoned argument that the “rational rationally” argument is a reasonable form of` […]. "reasonable" rhetoric, funny but only 4 of 50 samples fluent; in SHOWCASE.md already.
3. Q4B L35N6124-, non-literal, α = 32, prompt 2, k 3: `Section 9: Curiosities, Expectationality Explanations, Unexpected Lack of Expectationality Explanations, and Expectationality Ex` […]. Invented rare words ("Expectationality Explanations"), matching the label's unseen-word theme; 3 of 50 fluent.
4. Q4B L33N5981+, non-literal, α = 32, prompt 0, k 0: `The government, which, under, the, British, Treaty, of, 1818, had, ceded, to, the,` […]. Before-"including" neuron puts a comma after every word, turning prose into a list.
5. Q4B L26N4718+, non-literal, α = 32, prompt 1, k 8: `    The memorial service for the 16 men and the 2 women who died in the July 4th explosion that destroyed the 1` […]. "the X that ..." chains into a run-on memorial notice; 4 of 50 fluent.
6. G4 L20N3525-, literal, α = 4, prompt 0, k 8: `"It is essential that you are aware that the information provided by the office of the registrar is that of a bookkeeping nature only and does not necessarily constitute` […]. Registrar and bookkeeping prose from the clerk/recorder neuron; in SHOWCASE.md already.
7. G4 L16N4652-, non-literal, α = 4, prompt 1, k 1: `When you get a new phone with a built in GPS, it was not that hard to use for navigation. ⏎  ⏎ Especially with the new iPhone X,` […]. Mild exasperated-complaint register ("it was not that hard to use"); in SHOWCASE.md already.
8. G4 L12N9456+, non-literal, α = 4, prompt 0, k 3: `The text in this page is for informational purposes only, and is for educational purposes only. ⏎  ⏎ <h3>The product images are for illustrative purposes and are for` […]. Disclaimer-style spun web prose ("for informational purposes only"), but many samples degrade into short broken sentences.
9. G4 L09N3578+, non-literal, α = 4, prompt 2, k 3: `Note: ⏎ "An 8-page booklet": ⏎ A collection of four short stories: ⏎ 1. ⏎ "The Three Little Pigs": The` […]. The before/once/when time-adjunct neuron yields fairy tales and story collections (another sample opens "Once upon a time", p2 k1); weak link to the label.
10. G4 L02N226-, literal, α = 4, prompt 0, k 4: `"Hi, there is a story in the Nigerian social media about the former governor of Cross River State, Senator Ben Ayade being stopped at the N` […]. Nigerian state politics (governors, Buhari) from a "Dent/Dest/DeS" word-piece neuron; a possible DeSantis-governor association, off the label's literal sense.

## Arm 1

Not read. The coordinator moved Arm 1 (and O7) to a second curator during this task.

## Overall

Scores over all 120 Arm 2 poles per model (80 ONE + 40 UNK): Q4B 3: 7, 2: 8, 1: 27, 0: 78; G4 3: 14, 2: 6, 1: 16, 0: 84. Non-literal 3s exist: Q4B 2 (L12N7367-, L26N4718-), G4 5 (L07N10202+, L15N2237-, L18N3736-, L04N7359+, L03N10205+); literal 3s: Q4B 5, G4 8; one G4 3 (L27N10083-) has no literal classification. 
The two models respond to the dose differently. In Q4B the effect mostly sits at d_p (32): α = 2 and 4 read like α = 0 for most poles (exceptions: L31N3418+ and L34N2004- at α = 4), and at α = 32 most cells either stay generic or collapse into the label's keyword on a loop (28 of 120 poles have at most 10 fluent samples of 50 at d_p). In G4 the effect starts at α = 2–4, and at d_p (16) most cells are multilingual token soup (66 of 120 poles have at most 10 fluent samples of 50 at d_p), so every G4 example above comes from α = 2 or 4. The 3s that are not keyword echoes are a register or a persona rather than a word: patent specifications, state-press diplomacy, intro statistics, a compulsive hedger, tabloid book deals, a self-help voice about letting go, amateur-sport reports. Many of the 1s and some 0s are confident topic shifts the label does not predict (Q4B L26N634- writes about zero, L26N821- about "outside"; G4 L10N2884+ about religion and gender, L14N3525- about government violence); I did not count those. Method limits: I read a per-pole digest (about 7 samples over the three doses, chosen for label keywords plus one at random) for all 240 poles, ran a word-lift scan for every pole and dose (words in at least 6 fluent steered samples and at most 1 unsteered one), and read all matching samples for about 45 shortlisted poles. I did not read all 36,000 samples line by line, so a 0 may hide a weak effect.

