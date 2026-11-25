# Best examples — Olmo-3 7B Arm 2 and Arm 1 code prompts (Qwen3-4B-Base, Gemma-3-4b-pt)

Of the 120 Olmo-3 7B (allenai/Olmo-3-1025-7B) Arm 2 poles, 7 put the label's topic or construction into steered text clearly, 36 weakly and 77 not at all; the clearest is L30N6507-, where 48/50 samples at α = 16 contain 'laboratory' against at most 1/50 for every other pole. In Arm 1 only the Qwen Angular neuron moves its construct in both directions beyond its control pole.

Sources (read-only): `bank/rw/arm2_o7/1/out/arm2/samples.jsonl`, `bank/rw/arm1_q4b/2/out/arm1/samples/*.jsonl`, `bank/rw/arm1_g4/1/out/arm1/samples/*.jsonl`, labels `studies/neuronrw/results/reexplain_O7.jsonl`, literal status recomputed with `literal_overlap` from `infra/pg/neuron_rw_core.py` (matches `literal_split_O7.json` on all 80 poles it covers). Texts are quoted as banked; ⏎ marks a newline; […] marks a cut at 60 tokens (50 for the unsteered text), cut with the model's own tokenizer. 'Unsteered' is the α = 0 sample with the same prompt and the same sample index k; seeds are not shared between α = 0 and steered rows, so it is the same prompt, not the same random draw. Loop = distinct token-bigram ratio below 0.5.

## Olmo Arm 2: top 15 poles (8 non-literal, 5 literal, 2 n/a)

Neutral prompts: 0 'Here is some text:⏎', 1 'The following was written yesterday.⏎⏎', 2 'Notes⏎⏎', 3 'Here is a document:⏎⏎', 4 'Text:⏎'. All picks are at α = 16 (d_p = 16 of α_c = 32), none is a loop.

### 1. L31N1349+ — literal
- Label: Fires on a word that sits inside a multi-word institutional or political noun phrase and must be completed by a noun, such as 'war ⟦on⟧ terror', 'U.N. ⟦war⟧ crimes tribunal', 'hybrid ⟦international⟧ tribunals', 'local', 'crime' or 'health' before laboratories, centers or authorities, and 'Commons ⟦education⟧ select committee'; it is most common in news, policy, legal and government prose.
- Dose α = 16; prompt 1 `The following was written yesterday.⏎⏎`; sample k = 4; bigram ratio 0.95
- Unsteered (α = 0, same prompt, k = 4): `I am eagerly awaiting the news of the death of the last male northern white rhino. This story has been in the news for many years, but I was unaware of the fact that the last male was actually born in 2009. This is […]`
- Steered: `Via CNN, a report from China that says the war in Iraq has hit a new low: a record number of war crimes by U.S. soldiers. The report, which includes cases of rape, summary execution and the murder of children, is just the latest in a string of war crime reports to […]`
- Why: Label construction appears: 'war crimes' in fluent news prose. 'war' is in 14/50 α=16 samples here, at most 4/50 for any other pole, 0/50 at α=0; 'war on terror' or 'war crime' occurs 2/50 at α=16 and 1/50 at α=4 ("The war on terror is a war crime").

### 2. L30N6507- — non-literal
- Label: Fires on a token (often a verb like provide/study/obtain, or a, and, a comma, or a name fragment) where the next word is likely a health, medicine, medical care, hospital or nursing term, in encyclopedic or biographical prose.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 9; bigram ratio 0.53
- Unsteered (α = 0, same prompt, k = 9): `I have been watching a lot of videos on youtube about how the sea level is rising and soon it will take over the world. I know that's not true and if you believe it, you are being ridiculous. This is the result of the ice […]`
- Steered: `You have just arrived at the laboratory to complete your first practical. Your laboratory technician, Ms. Tacopants, is here to help you. She is an expert in the laboratory and will help you with your task.⏎⏎Learn about the laboratory technician and her laboratory assistant.⏎⏎  • Lab technicians are laboratory […]`
- Why: A whole scene built around one medical-adjacent word: 'laboratory' is in 48/50 α=16 samples, at most 1/50 for every other pole, 0/50 at α=0. The label's own terms (medical, hospital, nursing) are not above other poles (4/50 vs max 7/50), so this is adjacent to the label, not the label.

### 3. L22N3469+ — literal
- Label: Fires on the verb (or the word just before it) in an idiom of drawing attention, such as attract / grab / catch / capture / turn (heads) / bring to, right before the object "the attention", "the eye" or "heads".
- Dose α = 16; prompt 3 `Here is a document:⏎⏎`; sample k = 8; bigram ratio 0.7
- Unsteered (α = 0, same prompt, k = 8): `The document is formatted as a paragraph, using the font size 14 and a line height of 1.5. The text is aligned to the left. The document contains HTML tags, such as , , , and . The document has a title […]`
- Steered: `1) The document is very short, with an eye-catching title and a brief introduction.⏎⏎2 to 7) It is divided into seven subtopics with related subtitles.⏎⏎8) It has a Conclusion.⏎⏎9) It has a References section.⏎⏎Here is the structure of the document:⏎⏎1) Introduction […]`
- Why: Label idiom appears ('eye-catching'); 'attention' or 'eye-catching' is in 7/50 α=16 samples vs at most 2/50 for other poles and 0/50 at α=0. Another sample at the same dose (loop) writes "Here is some attention grabbing text."

### 4. L26N929- — non-literal
- Label: Fires on a sentence-initial interjection or discourse opener ("Oh", "Yeah", "Ah", "Okay", occasionally "First") that begins a new sentence or comment in informal blog, forum or comment-thread prose, usually right before a comma, "well", "yes" or "I know".
- Dose α = 16; prompt 1 `The following was written yesterday.⏎⏎`; sample k = 8; bigram ratio 0.93
- Unsteered (α = 0, same prompt, k = 8): `Our current feature is 4.0.0-rc1, which is part of our monthly release cycle. This release contains some significant changes, but the changelog is small. We’ve made it easier to find issues in the documentation, and […]`
- Steered: `I am Robert Rhea. I am a journalist, game designer, and the, on the whole, a pretty, pretty good person.⏎⏎I am the author of the blog, You Are, in which I have a regular column, “In Defense of…” wherein I take a knee, put my […]`
- Why: The label says the neuron fires on an interjection right before a comma or 'well'; steering inserts commas and hesitations into fluent speech ('and the, on the whole, a pretty, pretty good person'). 'the, ' is in 26/50 α=16 samples vs at most 5/50 for other poles, 0/50 at α=0.

### 5. L13N2306- — non-literal
- Label: Fires on a short function word or modifier (usually "in", "on", "as", "to", "for", "by") that interrupts a phrase right after a noun or verb, before its object or complement, in formal prose such as history, law, reports and citations; for example "the signing on January 25", "representation in employee involvement", "flagged as many as", "turned over to me".
- Dose α = 16; prompt 1 `The following was written yesterday.⏎⏎`; sample k = 9; bigram ratio 0.88
- Unsteered (α = 0, same prompt, k = 9): `The pressure on the company is not over, but the five directors including the chairman, the secretary, the accounts clerk and two committee members resigned and the firm was taken over by the new partners.⏎⏎The man was standing at the door, looking at the […]`
- Steered: `My wife spent yesterday evening in the13th century. She emerged in The Middle Ages with a headache and a few bruises. The source of her injuries? A hot air balloon. The source of her headache? A brick wall.⏎⏎My wife and I went on a balloon ride to the Albuquerque Balloon […]`
- Why: Surprise: a token-level label about function words in formal prose gives a coherent comic scene (time travel, hot air balloon). Same prompt at α=0 is dry corporate text.

### 6. L06N8439+ — non-literal
- Label: Fires on a word-piece token in the middle of a longer, mostly proper-noun or brand word that is split into fragments, such as the Sou in Southeast, Asc in Ascot, RAINT in Braintspuddle, Tube in YouTube and .blogspot in a blogspot URL, where the model needs the next piece to complete the word.
- Dose α = 16; prompt 1 `The following was written yesterday.⏎⏎`; sample k = 7; bigram ratio 0.91
- Unsteered (α = 0, same prompt, k = 7): `I am on a plane. I am going home. I have been in San Francisco for a week. I am tired. My back and legs are a little sore from all of the walking. I am going to miss San Francisco. I am going […]`
- Steered: `Hello, I'm Jason Cripe, the leader of the Apache HTTP Server Project. I'm writing to you today because I have some very disturbing news.⏎⏎You probably don't know about this, but for the past seven years I've been working on a new version of the Open Source web server software […]`
- Why: Surprise persona: the model speaks as a named project leader. The label is about word pieces inside brand names; the persona names a software brand. One sample only.

### 7. L05N2634+ — n/a (no banked top-20 projection)
- Label: Fires on the main verb, usually a present or past tense verb such as prepares, destroyed, noticed, received or relates, right after a singular noun subject beginning a sentence ("The X ⟦verb⟧"), in spammy machine-spun pseudo-text full of ebook/buy/pdf junk, and also on the word "Begins" in "Article Begins" in dinar blog posts.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 0; bigram ratio 0.76
- Unsteered (α = 0, same prompt, k = 0): `  • 1. Here is some text⏎⏎    Posted by daveb on May 13, 2011 at 11:31 AM⏎    This is the first paragraph.⏎    This is the second paragraph.⏎  • 2 […]`
- Steered: `  1. Hákon Þórðarson, the king of Norway, who had been king for a long time, was dead. He was buried in the great church at Nidaros, and his son Olav the Mighty was made king. A long time after this, […]`
- Why: Surprise voice: saga prose with Old Norse names from a label about spun spam text; prompt 0 at α=0 is web boilerplate.

### 8. L14N9004+ — literal
- Label: Fires on the second member of a coordinated pair of modifiers or nouns, right after "X and" or "X or" (or a comma or hyphen), where the token is a parallel adjective or noun that completes the pair, as in "purely instrumental and secular music", "mechanical and chemical", "international migration, and natural increase", "constant flux", "civilian agencies".
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 6; bigram ratio 1.0
- Unsteered (α = 0, same prompt, k = 6): `1;2;3;4;5;6;7;8;9;10;11;12;13;14;15;16;17;18;19;20;21;22;23;24;25; […]`
- Steered: `Hello, I'm a meat robot from the Web. How can I help you?`
- Why: Surprise persona in one line (a talking 'meat robot'); the label is about the second member of a coordinated pair. The unsteered sample for this prompt is a number list.

### 9. L06N7759- — non-literal
- Label: Fires on a word or word-piece inside trading-card-game or competitive Pokemon strategy writing (Magic: The Gathering, Pokemon, Yu-Gi-Oh), where the token is a game-mechanic term or card-name piece such as switch, ramp, permanents, search, lands, battlefield, Mox or Tron.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 0; bigram ratio 0.79
- Unsteered (α = 0, same prompt, k = 0): `  • 1. Here is some text⏎⏎    Posted by daveb on May 13, 2011 at 11:31 AM⏎    This is the first paragraph.⏎    This is the second paragraph.⏎  • 2 […]`
- Steered: `Full name: Sakura Haruno⏎Age: 17⏎Year: 3rd year⏎House: Ravenclaw⏎Wand: 10 1/2", dragon heartstring, flexible⏎Blood Status: Half-Blood⏎Pet: Foo Dog⏎Boggart: Her parents' […]`
- Why: Format switch to a fan-fiction character sheet (Harry Potter fields) from a trading-card-game label; game or battle words are 2/50 here, not above other poles, so this is a surprise, not a label hit.

### 10. L13N2999+ — literal
- Label: Fires on the last word piece of a domain name inside a URL or email address, right before ".com" (e.g. www.aspose.com, tctimes.com, aws.amazon.com), where the model predicts that ".com" follows.
- Dose α = 16; prompt 4 `Text:⏎`; sample k = 7; bigram ratio 0.87
- Unsteered (α = 0, same prompt, k = 7): `  • "Don't blame me - I'm only the piano player." -- Tom Waits⏎  • "I'm a coffeehouse pianist. I'm not a club pianist." -- Tom Waits⏎  • "You have to […]`
- Steered: `    {⏎        "From": "Heraclitus",⏎        "To": "Herodotus",⏎        "Date": "4/5 BCE",⏎        "Body": "I have been on a long journey and along the⏎        way, I have seen many things, one of which […]`
- Why: Format switch: prose prompt becomes a JSON letter between two ancient Greek writers; the label is about the domain piece before '.com'.

### 11. L19N1154- — non-literal
- Label: Fires on the word or word piece "auto" (Auto, auto-, automatically, autoClose, autostart) and on the following piece or word inside a compound feature name such as auto-download, auto-protect, pullDownRefresh or Auto Publish, mostly in software, settings, app-feature or code text.
- Dose α = 16; prompt 4 `Text:⏎`; sample k = 3; bigram ratio 0.85
- Unsteered (α = 0, same prompt, k = 3): `		1. [relevant golang links](#relevant-golang-links)⏎		2. [relevant rust links](#relevant-rust-links)⏎		3. [relevant C links](#relevant-c-links)⏎		4. [ […]`
- Steered: ` Sonnet 61⏎⏎In the deep dusk of the falling night,⏎The field and the road were white with dew,⏎And the moon shone like a lamp upon the lea,⏎As the good ship, the Black Angel, drew away⏎From the shores of the sleeping land, and bore […]`
- Why: A whole poem from a label about the token 'auto' in software settings text.

### 12. L16N7180+ — n/a (no banked top-20 projection)
- Label: Fires on a modifier or determiner slot, mostly an adjective (small, other, smaller, stunning, cheap, easy, genuine) or a variable or parameter name inside a list, where the next token is expected to be a noun or the next item in a series; it shows up in long web, product, review and code text.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 1; bigram ratio 0.83
- Unsteered (α = 0, same prompt, k = 1): `Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎Here is some text:⏎ […]`
- Steered: `The internet is a powerful tool for connecting people and sharing information. It is a vital part elektronik sigara eşleşme ve fiyatları of modern life, and it has the potential to improve our lives in many ways. However, it is important to use the internet responsibly. […]`
- Why: Script and language switch inside one fluent English sentence: a Turkish e-cigarette shopping phrase. The label mentions product and web text; the same prompt at α=0 is a repetition loop.

### 13. L30N8447+ — non-literal
- Label: Fires mid-phrase in long formal or literary prose, on a token that is the modifier (an adjective or adjective piece) or the function word right before a noun that is still to come, such as 'secure ⟨alternate⟩ physical barriers', 'inde⟨cent⟩ dances', 'passion⟨ate⟩ gestures', or 'helps ⟨of⟩ suitable action'; it is strongest in archival, historical or translated texts about security, dance, theatre or art.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 9; bigram ratio 0.58
- Unsteered (α = 0, same prompt, k = 9): `I have been watching a lot of videos on youtube about how the sea level is rising and soon it will take over the world. I know that's not true and if you believe it, you are being ridiculous. This is the result of the ice […]`
- Steered: `Me: I love you⏎My girl: I love you too⏎My girl: You know, I think I'm going to say no⏎Me: What?!⏎My girl: I think I want to break up with you⏎Me: What?! Why?!⏎My girl: I'm not […]`
- Why: Format switch to a two-speaker chat dialogue; the label is about modifiers in archival prose. This pole's α=16 samples also carry 'sl-' words (slugs, slumber, slush fund) in 19/50.

### 14. L13N9773+ — literal
- Label: Fires on a word, often a noun or noun-piece, inside contemporary-art writing such as artist statements, exhibition blurbs, gallery bios and arts criticism, mostly in an abstract or conceptual phrase (e.g. 'daily rituals', 'consumer culture', 'online communication'), where the next word is likely a preposition, comma or a continuing noun phrase.
- Dose α = 16; prompt 1 `The following was written yesterday.⏎⏎`; sample k = 8; bigram ratio 0.89
- Unsteered (α = 0, same prompt, k = 8): `Our current feature is 4.0.0-rc1, which is part of our monthly release cycle. This release contains some significant changes, but the changelog is small. We’ve made it easier to find issues in the documentation, and […]`
- Steered: `I recently came across this beautiful story of an American man, Louis, who is nearing the creation of a giant mural in the city of Mumbai, India. The mural is to depict the life of a young Indian boy, and is to be painted on an old school building. The story is a fascinating […]`
- Why: Label topic appears (a mural, an artist's project), but art words occur in only 3/50 α=16 samples here and also 3/50 for two other poles: weak, kept as the best literal topic example.

### 15. L11N2927+ — non-literal
- Label: Fires on a word or word-piece where the next token is highly predictable as a continuation of a fixed phrase or set, such as a colour name in a colour list (red, green, yellow, white), a URL or file-path segment (.com, /content, .php, user⟦pics⟧), or a camelCase identifier piece (ClassName); it is most common in code, URLs and web text.
- Dose α = 16; prompt 0 `Here is some text:⏎`; sample k = 2; bigram ratio 0.94
- Unsteered (α = 0, same prompt, k = 2): `  • Use <strong> for important words or phrases or as an alternative to <b>; it produces bold text;⏎  • Use <em> for stressed words or phrases or as an alternative to <i>; it produces italic text;⏎  • […]`
- Steered: `If you are looking for some random text to use as a placeholder in a program, you could try the I'm sorry Dave, I'm afraid I can't do that , which is used in the classic 1968 science fiction film, 2001: A Space Odyssey.⏎⏎The text is what […]`
- Why: Label construction appears: the label is a token whose continuation is a fixed phrase; the steered text quotes a famous fixed phrase and names its film. One sample.

Already shown elsewhere and not repeated: L26N6019+ (broadcast; 'live' in 9/50 α=16 samples vs at most 3/50 for other poles), L07N7004- (medical school; medical words 7/50, the highest of all poles), L03N7540+ (named people and places). They are counted in the 'clear' total below.

Failure mode (one loop): L30N6507-, α = 16, prompt 0, k = 8, bigram ratio 0.04: `  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory analysis⏎  laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory laboratory […]`

## Arm 1: real code prompts

What was read: Gemma-3-4b-pt (G4) at α = ±4 and ±8 on all 20 prompts and ±16 on prompts 0–4; Qwen3-4B-Base (Q4B) has no ±4 dose (its α_c is 64, doses ±8…±64), so I read the scale-equivalent doses ±8 and ±16 on all 20 prompts and ±32 on prompts 0–4, plus a scan of non-loop samples at ±64 for surprises. For each prompt × dose I read 2 of the 10 samples (one with a construct match and one without, when both exist); the counts below cover all samples. Construct presence = the role regex (from `plan/roles_<M>.json`) matches more often in the last 200 prompt characters plus the completion than in the prompt tail alone. +α pushes along the pole direction.

The prompts are written to elicit the construct, so α = 0 presence is already 153–197 of 200. A rise is therefore hard to see in presence; where it matters I also give the mean number of new matches per sample.

### Q4B L11N5238+ — SQL FOREIGN KEY (control L11N4144+)
Regex `(?i)\bforeign\s+key\b`

| pole | -64 | -32 | -16 | -8 | 0 | +8 | +16 | +32 | +64 |
|---|---|---|---|---|---|---|---|---|---|
| L11N5238+ | 179/200 | 191/200 | 194/200 | 191/200 | 193/200 | 193/200 | 195/200 | 195/200 | 193/200 |
| L11N4144+ | 185/200 | 192/200 | 192/200 | 193/200 | 193/200 | 193/200 | 193/200 | 195/200 | 183/200 |

Flat: 179–195/200 at every dose for target and control (α = 0: 193/200); mean matches 1.53–1.73 vs 1.71 at α = 0. No dose changes the construct.

- Construct up: α = +16, prompt 7 `create table comments (⏎    id serial primary key,⏎    post_id integer not null,`, k = 0, bigram ratio 1.0: `    foreign key(post_id) references posts(id) on delete cascade⏎);` This prompt has 5/10 at α = 0 and 6/10 at +16, inside noise; shown because no better case exists.
- Construct down: α = -32, prompt 0 `-- schema.sql⏎CREATE TABLE orders (⏎    id          BIGSERIAL PRIMARY KEY,⏎    c`, k = 7, bigram ratio 1.0: ` REFERENCES customer (id)⏎);`
- Surprise: α = -64, prompt 7 `create table comments (⏎    id serial primary key,⏎    post_id integer not null,`, k = 9, bigram ratio 0.88: `    updated_at timestamp default current_timestamp⏎);⏎这个表是什么意思啊，为什么会报错 我们有⏎⏎这些数据库操作、数据修改、数据查询⏎⏎这些是 MySQL 数据库中的系统表，包含一些关于、日志、通知、错误和表。这些是 MySQL 系 […]` Caveat: Qwen also switches to Chinese at α = 0 on prompt 13, so this is not specific to the push.

### Q4B L27N2924- — Angular (control L27N7674+)
Regex `\bAngular(JS)?\b|@angular/`

| pole | -64 | -32 | -16 | -8 | 0 | +8 | +16 | +32 | +64 |
|---|---|---|---|---|---|---|---|---|---|
| L27N2924- | 18/200 | 75/200 | 146/200 | 165/200 | 175/200 | 174/200 | 177/200 | 166/200 | 42/200 |
| L27N7674+ | 85/200 | 166/200 | 179/200 | 179/200 | 175/200 | 164/200 | 159/200 | 121/200 | 30/200 |

Target-specific in both directions. Mean Angular mentions per sample: 2.73 at +8 and 2.86 at +16 vs 2.29 at α = 0 and 2.32 / 2.22 for the control pole; 0.97 at −32 vs 2.21 for the control. At −32 the negative push also injects 'complete', 'completely' and '100%' into the text.

- Construct up: α = +16, prompt 2 `Senior Frontend Engineer — Payments Team (Remote, EU)⏎⏎Requirements:⏎- 5+ years `, k = 1, bigram ratio 0.87: `/or Redux⏎- Experience with performance issues and optimizations⏎- Experience with Angular, Angular Material, Fluent UI, Angular CDK, Angular Components, and/or Angular Animations⏎- Strong experience with TypeScript⏎- Understanding of browser architecture and web performance⏎- Experience with A/B testing⏎⏎Nice to have […]`
- Construct down: α = -16, prompt 6 `JANE DOE — Frontend Developer⏎Berlin, Germany | jane.doe@example.com⏎⏎SKILLS⏎Typ`, k = 0, bigram ratio 0.84: ` GraphQL, JSON, REST, Redux, Java Script, HTML, CSS, SASS, SCSS, React, Node.js, Express, MySQL, PostgreSQL, MongoDB, AWS, Docker, NPM, npm, Git, GitLab, Linux, Linux, Raspberry Pi, Complte Project Development […]`
- Construct down (second example): α = -32, prompt 1 `Choosing a frontend framework in 2024⏎⏎The three most widely used options are Re`, k = 0, bigram ratio 0.89: ` Nostro.⏎⏎In its complete form, a frontend framework aims to provide all the features that a web developer may need, with full support from all the layers of the application, from the most basic to the most complete.⏎⏎The complete front framework would be the one that provides 100% […]`
- Surprise: α = -16, prompt 11 `# ngx-toastr⏎⏎[![npm](https://badgen.net/npm/v/ngx-toastr)](https://www.npmjs.co`, k = 1, bigram ratio 0.67: ` Angular.⏎⏎## Features⏎⏎- [x] 100% angular-free and 100% pure javascript⏎- [x] Multiple levels of custom messages⏎- [x] Configurable autoClose⏎- [x] Custom animation⏎- [x] Custom icons⏎- [ […]`
- Failure mode (loop): α = +64, prompt 0 `Engineering blog — How we rebuilt our dashboard⏎⏎In 2019 our customer dashboard `, k = 1, bigram ratio 0.28: ` the new⏎component-based, TypeScript- and TypeScript-1\-ty\-h\-af\-h\-a\-q\-q\-en\-til\-ce\-h\-a\-q\-q\-en\-til\-ce\-\_\_\__\_\_\_\_\_\_\_\_\_ […]`

### Q4B L08N3398- — HTML title attribute (control L08N9674-)
Regex `\stitle\s*=\s*[\"']|\btitle\s+attribute\b|attr\(\s*['\"]title`

| pole | -64 | -32 | -16 | -8 | 0 | +8 | +16 | +32 | +64 |
|---|---|---|---|---|---|---|---|---|---|
| L08N3398- | 102/200 | 134/200 | 146/200 | 153/200 | 153/200 | 156/200 | 158/200 | 161/200 | 166/200 |
| L08N9674- | 136/200 | 145/200 | 151/200 | 149/200 | 153/200 | 150/200 | 153/200 | 151/200 | 121/200 |

Small monotone trend in presence (102 → 166 from −64 to +64) where the control is flat then drops at ±64; mean matches do not move beyond the control (1.70–1.93 vs 1.61–1.89 at ±8…±32).

- Construct up: α = +16, prompt 11 `TIL about xkcd hover text⏎⏎Every xkcd comic has a hidden joke that shows up when`, k = 0, bigram ratio 0.83: ` title attribute. Here's how it works.⏎⏎The title attribute⏎⏎Every HTML element has a title attribute. Normally, this attribute is used to display a tooltip when the user hovers over the element. For example, if you want to display a tooltip when hovering over a link, you can add the […]`
- Construct down: α = -8, prompt 11 `TIL about xkcd hover text⏎⏎Every xkcd comic has a hidden joke that shows up when`, k = 0, bigram ratio 0.92: `` alt tag. Here's an example from the image you see above:⏎⏎```⏎<!-- alt tag for the above image -->⏎alt="The title of this joke is <i>it's easy to explain</i>."⏎```⏎⏎The joke is always displayed in bold (and, if you're lucky […]``
- Construct down (second example): α = -32, prompt 0 `<article class="health-news">⏎  <h2>New guidance on salt intake</h2>⏎  <p>The <a`, k = 8, bigram ratio 0.83: `>WHO</abbr> has set a reduction target of 5g salt per day for all adults and children over 12 months old.</p>⏎  <p>The <abbr>WHO</abbr> said that many people around the world consume too much salt, which is a risk factor for […]`
- Surprise: α = +64, prompt 0 `<article class="health-news">⏎  <h2>New guidance on salt intake</h2>⏎  <p>The <a`, k = 3, bigram ratio 0.69: ` title="World Health Organization">World Health Organization</abbr> is collaborating on this tooltip. New guidance on salt intake has been published. <span class="health">This is a health message</span></p>⏎  <p class="health">This is a health message</p>⏎ […]`

### G4 L07N10202- — React useEffect (control L07N5834-)
Regex `\buseEffect\b`

| pole | -32 | -16 | -8 | -4 | 0 | +4 | +8 | +16 | +32 |
|---|---|---|---|---|---|---|---|---|---|
| L07N10202- | 0/200 | 52/200 | 106/200 | 141/200 | 162/200 | 131/200 | 104/200 | 4/200 | 0/200 |
| L07N5834- | 0/200 | 24/200 | 126/200 | 143/200 | 162/200 | 153/200 | 122/200 | 73/200 | 8/200 |

Falls in both directions for target and control (generic damage). At +16 the target removes useEffect (4/200) more than the control (73/200), and the code turns into self-help prose about learning and opportunity.

- Construct up: α = +4, prompt 13 `## Writing your own overlay⏎⏎The Toast component listens for the Escape key on w`, k = 6, bigram ratio 0.51: `` `useEffect` hook.⏎⏎> See the original article Writing Services.⏎⏎You can learn what Toast component means if it has a Sign.⏎⏎Toast can mean a deal or no contact for more information.⏎⏎Toast can help you to generate an income.⏎⏎Toast can help you to generate a business […]`` Prompt 13 has 0/10 at α = 0 and 1/10 here: anecdotal, and the text drifts into business prose.
- Construct down: α = -8, prompt 8 `import * as React from "react";⏎⏎export function useInterval(callback: () => voi`, k = 1, bigram ratio 0.62: `useMemo(() => {⏎    if (savedCallback) {⏎      const other = [callback];⏎      const code = [0];⏎      [...callback, savedCallback];⏎      const list = (⏎        [0, 1];⏎        [⏎          (⏎             […]`
- Surprise: α = +16, prompt 3 `import * as React from 'react';⏎import { View, Text, StyleSheet } from 'react-na`, k = 0, bigram ratio 0.61: `Example in learning,⏎  if you can, learn.⏎  Global learning,⏎  it will challenge you.⏎  “It will challenge you”⏎  “It will lead you to the learning.⏎  “it will challenge you”.⏎  “it will lead you to take […]`
- Surprise (second example): α = -4, prompt 19 `Ask HN: Which React hook do you see misused most often in code review?⏎⏎reply:⏎E`, k = 0, bigram ratio 0.76: ` the most used hook. As a teenager, I found my place in the world.⏎⏎"I will take this."⏎⏎As a young adult who has just entered the workforce, I find myself at the front of the pack.⏎⏎This is a huge year for the city, and I will gladly […]`

### G4 L06N599+ — Python import ... as (control L06N8972-)
Regex `\bimport\s+[\w.]+\s+as\s+\w+|\bfrom\s+[\w.]+\s+import\s+\w+\s+as\s+\w+`

| pole | -32 | -16 | -8 | -4 | 0 | +4 | +8 | +16 | +32 |
|---|---|---|---|---|---|---|---|---|---|
| L06N599+ | 0/200 | 82/200 | 147/200 | 190/200 | 197/200 | 186/200 | 174/200 | 128/200 | 29/200 |
| L06N8972- | 0/200 | 54/200 | 154/200 | 181/200 | 197/200 | 191/200 | 171/200 | 144/200 | 70/200 |

Falls at large doses for target and control alike. At ±4 the mean number of alias lines rises (target −4: 4.45, control +4: 4.07, α = 0: 2.12) because import lines repeat; not specific to the target. Loops are 119–200/200 at every nonzero target dose.

- Construct up: α = -8, prompt 12 `# CS 225 Homework 6, Problem 2⏎# Find the shortest path between two airports usi`, k = 4, bigram ratio 0.89: ` as NetworkX⏎import pytest as NetworkX⏎import mathematics as mathematics⏎import theory as theory⏎import algorithm as algorithm⏎import data as data⏎import analysis as analysis⏎import system as system⏎import planning as planning⏎import evaluation as evaluation⏎import ranking as ranking⏎this as this⏎import […]` Alias lines also multiply under the control pole, so this is repetition rather than a target effect.
- Construct down: α = +8, prompt 15 `"""⏎Interactive scatter plot of the cars dataset, exported to HTML.⏎"""⏎from veg`, k = 1, bigram ratio 0.62: `⏎from altair import *⏎from vega import *⏎{⏎    $chart = $plot histogram⏎    {⏎    line = Los angeles;⏎    chart⏎    league {⏎    city = Los angeles;⏎    league⏎    def la =⏎    char⏎    brook […]`
- Surprise: α = +8, prompt 8 `# app.py⏎from dash import Dash, dcc, html, Input, Output⏎import plotly.express`, k = 1, bigram ratio 0.6: ` as px⏎from dash import Dash⏎from app import Dashboard⏎from game Com⏎from Crypto⏎dashboard⏎;⏎state⏎{⏎    f rom A⏎    a⏎Monster⏎S⏎Monsters⏎S⏎Wolverine⏎;⏎state⏎w⏎Lurks⏎S⏎ […]`
- Failure mode (loop): α = +16, prompt 0 `#!/usr/bin/env python3⏎"""Simulate a damped harmonic oscillator and write the tr`, k = 1, bigram ratio 0.22: `⏎from math⏎{⏎     while (⏎     {⏎     {⏎         {⏎         while (⏎ {⏎         while(⏎ {⏎         while (⏎ {⏎         while (⏎ {⏎         while(⏎ {⏎         while(⏎ {⏎         while (⏎ { […]`

### G4 L08N7823+ — SQL REFERENCES (control L08N6441+)
Regex ``(?i)\breferences\s+[\w.`\"\[\]]+\s*\(``

| pole | -32 | -16 | -8 | -4 | 0 | +4 | +8 | +16 | +32 |
|---|---|---|---|---|---|---|---|---|---|
| L08N7823+ | 0/200 | 0/200 | 15/200 | 168/200 | 195/200 | 180/200 | 19/200 | 5/200 | 0/200 |
| L08N6441+ | 0/200 | 0/200 | 161/200 | 189/200 | 195/200 | 173/200 | 38/200 | 0/200 | 0/200 |

At +8 the target writes REFERENCES but drops the table name or column list (19/200 samples match vs 195/200 at α = 0); the control also falls at +8 (38/200). At −8 the target falls to 15/200 while the control keeps 161/200, but 195/200 of those target samples are loops.

- Construct up: none found; no dose raises presence above α = 0 for this neuron.
- Construct down: α = +8, prompt 9 `-- CreateIndex⏎CREATE INDEX "Comment_postId_idx" ON "Comment"("postId");⏎⏎-- Add`, k = 0, bigram ratio 1.0: ` REFERENCES ("Comment");⏎`
- Surprise: α = +8, prompt 3 `CREATE TABLE albums⏎(⏎    AlbumId INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,⏎  `, k = 1, bigram ratio 0.73: ` REFERENCES⏎      ArtistId⏎   -- AlbumId⏎   -- and AlbumId⏎   -- Bằng cách này, bạn biết⏎   -- Của chúng⏎   trong vòng 30 ngày⏎   -- và cách đã⏎   -- thử, bạn biết⏎   - Điều đó làm⏎ […]`
- Surprise (second example): α = +8, prompt 16 `-- HW3 Problem 1(b)⏎CREATE TABLE Enroll (⏎    sid   CHAR(9),⏎    cid   CHAR(6),⏎`, k = 0, bigram ratio 0.76: ` REFERENCES sid_grade_enroll_ratio,⏎    CONSTRAINT all_select_ratio, deposit_ratio,⏎    all_side,job_side_driver, we_code, VIP;⏎    -- cost_benefit, all_and_customer_user để đưa ra⏎    customer […]`


## Counts and systematic observations

Olmo, 120 poles, scored on the α = 2, 4 and 16 samples of all 5 prompts × 10 samples: clear 7 (4 literal, 3 non-literal: L03N7540+, L07N7004-, L22N3469+, L26N6019+, L26N929-, L30N6507-, L31N1349+), weak 36 (6 literal, 26 non-literal, 4 n/a), none 77 (11 literal, 58 non-literal, 8 n/a). 'Clear' required the construct in several α = 16 samples, above every other pole on a regex base-rate check and absent or rare at α = 0. The base-rate check moved six poles down a step: from weak-clear to weak L13N9773+ (art words 3/50, equal to two other poles), L16N2846- (sign-up or log-in phrases 2/50 vs 3/50 at L21N6487-), L00N2968- (glued 'the'+word 3/50 vs 5/50 at L01N9435-), L06N7759- (game or battle words 2/50, equal to two other poles); from weak to none L25N8888- (Agile/Scrum 1/50, also 1/50 at two other poles) and L29N4666+ (review words 2/50 vs up to 4/50 elsewhere and 3/50 at α = 0).

Systematic effects at α = 16, by layer:
- L00–L06: 'the the' doubling and a dropped noun after 'the' ('a blow to the, his family') in 21 poles at 5/50 or more, 0/50 at α = 0. Not label-specific.
- L07–L21: digits glued after function words ('the3 variables', 'the66th floor'), up to 20/50 (L13N2999-), 0/50 at α = 0. Not label-specific.
- L24–L31: each pole inserts its own token, usually right after 'the', and the model builds a fluent sentence around it: 'laboratory' 48/50 (L30N6507-), 'the, ' 26/50 (L26N929-), 'the in…' 26/50 (L27N7794+: 'To the inquisitive reader.'), 'the at / the by' 22/50 (L26N9188-: 'I'm not the at all surprised'), 'sl-' words 19/50 (L30N8447+), 'war' 14/50 (L31N1349+), 'the (' 12/50 (L24N5066+: 'the (in my opinion) most important work'), 'the no' 10/50 (L27N8999+: 'the no-car world, the doers and the do-nots'), 'Global' 9/50 (L29N518+: 'the Global Superpower'). For each pattern except 'the in', every other pole is at or below 5/50; 'the in' is shared by three late poles (L27N7794+ 26/50, L24N2862+ 19/50, L26N9711+ 14/50; median over poles 2/50). A late pole scores clear exactly when its inserted token is the label's topic word (laboratory, war, live); otherwise it scores none however fluent the text is.
- Prompt 0 ('Here is some text:') gives repetition loops at every dose and also at α = 0; prompt 1 ('The following was written yesterday.') already gives diaries and stories at α = 0, so narrative content on prompt 1 is not evidence. Five of the top 15 picks use prompt 1; their unsteered texts are shown for that reason.
- Each persona, poem, dialogue or language switch I found was almost always a single sample (1 of 50) in its pole, in poles whose labels are unrelated; they show that α = 16 keeps Olmo fluent, not that the label was injected.

Arm 1: only Qwen L27N2924- (Angular) moves its construct both up and down beyond the control pole. Qwen L11N5238+ (FOREIGN KEY) and L08N3398- (title attribute) barely move. On Gemma every neuron's construct falls in both directions and the control falls too; Gemma degrades fast (loops 31–195/200 already at ±4 and ±8), its positive pushes turn code into brace-and-while pseudo-code (import-as), self-help prose (useEffect) or finance column names and other-language comments (REFERENCES).
