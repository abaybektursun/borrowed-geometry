# Glossary of the clean-neuron line

Written 2026-11-04 (consolidation phase 0). One name per object. The live documents (each study's RESULTS, README, `studies/neurons/{PROGRAM,CLAIMS,NEXT}.md` and the walkthrough page) use the names in the first column. Frozen plans, journals and reads keep their own words; the third column maps every old word to its name, so an old document still reads. A symbol in the second column may stay inside a formula; in a sentence the name is used.

## Objects

| name | symbol in formulas | retired synonyms | definition |
|---|---|---|---|
| pole | P | neuron sign, "a neuron's sign" | One neuron read at one sign of its activation, written `L<layer>N<index>+` or `-`. |
| cluster | J (the newer cluster), O* (the older cluster) | job, task, role, region, facet | A group among a pole's 50 strongest passages as the clustering model split them. A cluster defined instead by Ward clustering of the passages' input vectors is called an input-defined cluster. |
| main inputs | D, D′, D(J), D(O*) | drivers, driver set, input set, contributors, upstream drivers | The 50 earlier-layer neurons with the largest attribution to the pole on a cluster's passages, after the always-on exclusion. Without the exclusion they are called the unexcluded main inputs. The pole's own cluster's main inputs are its own inputs; another cluster's are cross inputs. |
| always-on neurons | B_t | outlier set, high-background set, high-background neurons, the global top 1 percent | The top 1 percent of earlier-layer neurons by mean activation over ordinary text (3,412 neurons on OLMo-3 at T_15); a within-layer variant is named when used. Correction carried by the name: the members that act on a pole are a few dozen mid-layer outliers whose mean activation is about 145 times their layer's typical value; most of the 1 percent are early-layer neurons that the global cut picks by depth. |
| fake two-neuron pole (short: fake pole; its reuse score's distribution is the fake-pole null) | | two-neuron reference, two-neuron null, planted pair, planted packed pole, planted reference, null (when it means this object) | One neuron's output plus a weighted output of an unrelated neuron, read as a pole with two clusters. |
| two halves of one cluster (short: two-halves reference; one half is a cluster half) | I_ceil (its reuse score) | split-cluster reference, ceiling, ceiling split, same-cluster halves, same-job ceiling, split halves | One cluster split into two halves that share no document (and, in the token-disjoint version, no marked token). |
| reuse score | I | dependence ratio, reuse ratio, cross over own, collateral ratio | The pole's fall on one cluster when another cluster's main inputs are written, over its fall when its own are. |
| written value | | ablation value, replacement value, replacement | What is written into a replaced neuron: its mean, zero, its median, or a resampled value. "Mean replacement" is "writing the mean". |
| birth | t_b | dating (as the name of the object) | The first checkpoint at which a cluster's median activation reaches the pole's 99.9th percentile and does so again at the next checkpoint. Dating is the procedure that finds it. |
| scale | s, s_P, q999 | | A pole's 99.9th percentile of absolute activation over the corpus. |
| repeat excess | E | induction excess | A neuron's mean activation on the second pass of a repeated random sequence minus the first, over its scale, position-corrected. |
| offset neuron | | the junk-text family, offset family | A neuron whose activation on random tokens sits at a fixed sign far from zero. |

## Readings

| word | meaning |
|---|---|
| holds | The frozen rule's holding branch fired. |
| refuted | The frozen rule's refuting branch fired. |
| not separated | The interval contains the rule's line; the rule neither holds nor refutes. |
| cancelled | A gate failed, or the rule had no room to fire on the control data. |
| withdrawn | A sentence retracted after a read. |
| exploratory | A reading whose rule or object was chosen after the data. |

## Mapping, old word to name

| old word | name |
|---|---|
| neuron sign | pole |
| job, task, role, region, facet | cluster |
| new job, newer job, J | newer cluster |
| old job, older job, O* | older cluster |
| driver-defined cluster, Ward cluster of drivers | input-defined cluster |
| drivers, driver set, input set, contributors, upstream drivers, D, D′ | main inputs |
| own drivers, own-driver | own inputs |
| cross drivers, the old job's drivers | cross inputs, the older cluster's main inputs |
| driver vector, driver partition | input vector, input partition |
| driver set, driver (as an adjective) | main-input set, main-input |
| high-background set, high-background neurons, outlier set, B_t, the global top 1 percent | always-on neurons |
| two-neuron reference, planted pair, planted packed pole, planted reference | fake two-neuron pole, fake-pole reference |
| two-neuron null | fake-pole null |
| planted (of a reference, a median, a band, an interval) | fake-pole |
| ceiling, ceiling split, same-job ceiling, split halves, same-cluster halves, split-cluster reference | two halves of one cluster, two-halves reference |
| ceiling halves | cluster halves |
| I, reuse ratio, dependence ratio, cross over own, collateral ratio | reuse score |
| ablation value, replacement value, replacement | written value |
| mean replacement, mean-replaced | writing the mean, the mean written |
| dating (the object) | birth |
| s, s_P, q999 | scale |
| E, induction excess | repeat excess |
| the junk-text family, offset family | offset neurons |

## Words that keep another meaning

The rename of 2026-11-04 left these words where they mean something else: "job" for a compute job (an AWS job, job wall time, a sniper or probe job); "planted" for a value or sequence injected as a positive control (a planted 2.0, a planted repeated sequence, planted drift curves); "ceiling" for a budget cap or an agreement upper bound (the $36 ceiling, the clusterer's self-agreement ceiling); "role" for the reader's question about a marked token's role; "dating" for the procedure that finds a birth; "replacement" for the operation of replacing a neuron's activation (mean replacement). Symbols in formulas (I, B_t, D′, s, q999, E, J, O*) stay.

## Exception, recorded 2026-11-04 20:10 CST

The word "job" is kept where it is the essay's own word or the audit's class label: "one job", "two related jobs", "unrelated jobs" and "not understood" are the audit's classes of a pole's explanation and are not the clusterer's groups; the walkthrough page keeps "job" before its own switch to "cluster", which it explains in place. A regex rename on 2026-11-04 had changed these; they were restored.
