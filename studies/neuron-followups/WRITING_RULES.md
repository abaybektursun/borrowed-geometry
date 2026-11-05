# Writing rules for study pages

Written 2026-10-26 from the sources at the end. Each rule names the source that supports it. The rules are for
technical pages that a reader outside the study must follow without help.

## Why these rules exist

Clark, Martin and Mahowald (2026) compared text from 14 language models with human text. Every frontier model they
tested used more of the sentence shapes that slow human readers: long gaps between related words, rare word
combinations, stacked nouns, relative clauses with "that" dropped, nouns used as verbs, and inanimate subjects doing
human actions. They trace this to training that rewards packing information densely. The same kind of drift shows in
human science writing: abstracts have grown harder to read for a century, mostly through jargon (Plavén-Sigray et
al. 2017). Expert readers are not the exception. GOV.UK cites research that readers with higher literacy prefer
plain English, and Trudeau (2012) reports that 80% of the public preferred plain legal text, more so with more
education. Needlessly complex words make readers rate the writer as less intelligent (Oppenheimer 2006).

## Rules

1. **Put the answer first.** The first sentence states the result with the number that settles it. Conditions and
   exceptions come after the main point. (Anthropic, Prompting Claude Opus 5: "lead with the outcome"; Federal Plain
   Language Guidelines III.b.4; GOV.UK.)
2. **Say it literally.** No metaphor or flourish where a literal phrase exists. Anthropic names this "mannered
   prose": it makes the reader work so the writer can perform, and metaphors bring meanings the writer did not
   choose. (Anthropic, Prompting Claude Fable 5.1, Writing density.)
3. **Keep sentences short.** Split any sentence over 25 words. Keep paragraphs to five sentences or fewer.
   (GOV.UK, Use clear language; Federal III.b.1, III.c.3.)
4. **Keep subject, verb and object close.** Do not put a clause between a subject and its verb. (Federal III.b.2;
   Gopen and Swan 1990; Clark et al. 2026, long dependencies.)
5. **Old information first, new information last.** Start a sentence with what the reader already has; end it on
   the new fact. (Gopen and Swan 1990.)
6. **Give actions to agents.** People, models and judges choose, write and pick; numbers and data do not. Write
   "the judge picked the true label", not "the data shows a preference". (Clark et al. 2026, inanimate subjects
   with animate verbs.)
7. **Unpack noun stacks.** "The per-pole positive-control floor" becomes "the smallest loss change the positive
   control had to reach for each pole". Turn hidden verbs back into verbs: "we measured", not "a measurement was
   performed". (Clark et al. 2026, stacked nouns; Federal III.a.1.iii and III.a.2.i; GOV.UK on -ion and -ment words.)
8. **Keep "that" in relative clauses.** "The label that the explainer wrote", not "the label the explainer wrote".
   (Clark et al. 2026, reduced object relatives.)
9. **Use common words. Define each technical term once, on first use, then use the same term every time.** Do not
   swap synonyms for variety. (Federal III.a.3.i, III.a.3.iv; GOV.UK; Wikipedia, Signs of AI writing, elegant
   variation.)
10. **Write "is" and "has".** Not "serves as", "stands as", "boasts" or "features". (Wikipedia, Signs of AI writing,
    avoidance of basic copulatives.)
11. **Cut the known AI patterns.** Claims of significance ("pivotal", "a testament to", "underscores"), "not X but
    Y" framing, lists of three added for rhythm, "-ing" tails that add a vague effect ("highlighting the…"),
    vague attribution ("experts say"), summary lines that end a section ("In summary"), and bold scattered through
    sentences. (Wikipedia, Signs of AI writing.)
12. **Use lists only for separate items or ordered steps; use tables to compare numbers across rows.** Otherwise
    write paragraphs. Never a run of short bullet fragments. (Anthropic, Prompting best practices, Control the
    format of responses; Federal III.d.2, III.d.3.)
13. **State units, denominators and intervals.** "18 of 100 poles (95% interval 11–26)", not "about a fifth".
    (This repository's CLAUDE.md, Instruments 7.)
14. **No padding.** Cover the substance; no filler sections, repeated summaries or boilerplate. (Anthropic, Prompting
    Claude Opus 5, Written deliverable length; Shaib et al. 2025: density and relevance best predicted what expert
    editors called low-quality text.)
15. **Test on a reader who lacks your context.** Writers cannot judge their own clarity, because they know what
    they meant (Pinker, the curse of knowledge). Language models also fail to spot low-quality text: in Shaib et al.
    2025 their agreement with expert editors was near zero. So check drafts mechanically (sentence lengths, the
    patterns in rule 11) and give them to a fresh reader who marks every sentence they had to read twice. (Pinker
    2014; Anthropic, Prompting best practices, Be clear and direct.)

16. **Say what the record's words mean.** Frozen, gate, arm, cell, readout and unblinding are the record's
    shorthand. A sentence that needs one is not yet saying what happened. Write what the rule or check did: "the rule
    written before the run", "the check that the hook adds the vector we meant to add". The prose check flags these
    words. (Abay's review of this page, 26 October 2026.)
17. **Use math only where it carries the point.** A formula earns its place when it states an important point more
    exactly and more briefly than words can, for example why a pole always writes along one direction. Use the notation
    of the math-studio lessons (`~/projects/linear-algebra/math-studio/src/content/lessons/`): `x_i^{(l)}`, `RMS`, `RMSNorm(x) = g ⊙ x / RMS(x)`,
    `W_down[:, n]`, `W_U`. (Abay's review of this page, 26 October 2026.)

## Sources

- Anthropic. Prompting Claude Fable 5.1, section "Writing density" (mannered prose).
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-fable-5-1
- Anthropic. Prompting Claude Opus 5, sections "User-facing progress updates" and "Written deliverable length".
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5
- Anthropic. Prompting best practices, sections "Be clear and direct" and "Control the format of responses".
  https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
- Clark, T. H., Martin, M. B., and Mahowald, K. (2026). Why is AI-generated language so hard to understand?
  arXiv:2610.29162. https://arxiv.org/abs/2610.29162
- Shaib, C., Chakrabarty, T., Garcia-Olano, D., and Wallace, B. C. (2025). Measuring AI "Slop" in Text.
  arXiv:2509.19163. https://arxiv.org/abs/2509.19163
- Wikipedia: Signs of AI writing (WikiProject AI Cleanup advice page).
  https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing
- Plain Language Action and Information Network. Federal Plain Language Guidelines, March 2011, rev. May 2011
  (reposted by the Center for Plain Language). https://centerforplainlanguage.org/wp-content/uploads/2025/12/FederalPLGuidelines.pdf
- GOV.UK. Writing to GOV.UK standards: Use clear language.
  https://guidance.publishing.service.gov.uk/writing-to-gov-uk-standards/writing-guidelines/clear-language/
- Gopen, G. D., and Swan, J. A. (1990). The Science of Scientific Writing. American Scientist 78: 550–558. (Read
  through summaries; the original was not retrieved.)
- Pinker, S. (2014). The Sense of Style. Viking. Chapter on the curse of knowledge, as summarized by the Association
  for Psychological Science. https://www.psychologicalscience.org/observer/the-curse-of-knowledge-pinker-describes-a-key-cause-of-bad-writing
- Plavén-Sigray, P., Matheson, G. J., Schiffler, B. C., and Thompson, W. H. (2017). The readability of scientific
  texts is decreasing over time. eLife 6: e27725. https://elifesciences.org/articles/27725
- Oppenheimer, D. M. (2006). Consequences of erudite vernacular utilized irrespective of necessity. Applied
  Cognitive Psychology 20: 139–156. (Finding as reported secondhand.)
- Trudeau, C. R. (2012). The Public Speaks: An Empirical Study of Legal Communication. Scribes Journal of Legal
  Writing 14. (The 80% figure as reported secondhand.)
- Graham, P. (2021). Write Simply. https://paulgraham.com/simply.html
