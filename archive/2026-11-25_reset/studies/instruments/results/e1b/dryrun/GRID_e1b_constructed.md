E1b grid; exit 0 (full read); bootstrap 2,000 draws over pairs, seed 0; verdict_e1b.json at 39d5176e4.

| row | prediction | outcome | reading |
|---|---|---|---|
| E1b R5 google/gemma-3-4b-pt | G(mean) 0.08 [0.03, 0.15]; D1 above 0.04 -> holds (§3.5, §14) | G(mean) 0.1400 [0.1400, 0.1400]; D1 0.1300 [0.1300, 0.1300], line 0.0700 | H_value holds, H_set refuted |
| R5z, R5m g4 | reported beside R5 | D1z 0.0600 [0.0600, 0.0600]; D1m 0.1000 [0.1000, 0.1000] | H_value refuted; H_value holds, H_set refuted |
| A1 g4 N(v, u) / N(v, e) | the false-positive line per value | mean 0.2080 / 0.0680 (p95 0.2200 / 0.0800); zero 0.1580 / 0.0780 (p95 0.1700 / 0.0900); median 0.1280 / 0.0880 (p95 0.1400 / 0.1000); res_mean 0.0980 / 0.0880 (p95 0.1100 / 0.1000) | reported |
| regime split g4 | amendment 6: D1 carried by the sparse members; on dense-member sets the zero arm's null is the highest of the four | sparse n 1 D1 0.1300, mean highest; dense n 0; mixed n 3 D1 0.1300, mean highest; none n 2 D1 0.1300, mean highest | reported |
| high-background members g4 | Olmo: 6.1 percent of members, median 3 percent of attribution (§3.6) | 8 distinct, 0.0250 of set members, median 0.0241 of attribution, median layer 2.0000 | reported |
| instrument gates g4 | own >= 0.3, random < 0.5 own, cut >= 10 x median in >= half the layers | own 0.5000, random 0.0500, high-background share 1.0000 | pass |
| E1b R5 Qwen/Qwen3-4B-Base | G(mean) 0.06 [0.02, 0.12]; D1 above 0.03 -> holds (§3.5, §14) | G(mean) 0.0500 [0.0500, 0.0500]; D1 0.0050 [0.0050, 0.0050], line 0.0250 | H_value refuted |
| R5z, R5m q4b | reported beside R5 | D1z 0.0000 [-0.0000, 0.0000]; D1m 0.0100 [0.0100, 0.0100] | H_value refuted; H_value refuted |
| A1 q4b N(v, u) / N(v, e) | the false-positive line per value | mean 0.1580 / 0.1080 (p95 0.1700 / 0.1200); zero 0.1680 / 0.1180 (p95 0.1800 / 0.1300); median 0.1480 / 0.1080 (p95 0.1600 / 0.1200); res_mean 0.1630 / 0.1180 (p95 0.1750 / 0.1300) | reported |
| regime split q4b | amendment 6: D1 carried by the sparse members; on dense-member sets the zero arm's null is the highest of the four | sparse n 1 D1 0.0050, zero highest; dense n 2 D1 0.0050, zero highest; mixed n 0; none n 3 D1 0.0050, zero highest | reported |
| high-background members q4b | Olmo: 6.1 percent of members, median 3 percent of attribution (§3.6) | 5 distinct, 0.0133 of set members, median 0.0065 of attribution, median layer 5.0000 | reported |
| instrument gates q4b | own >= 0.3, random < 0.5 own, cut >= 10 x median in >= half the layers | own 0.5000, random 0.0500, high-background share 1.0000 | pass |
