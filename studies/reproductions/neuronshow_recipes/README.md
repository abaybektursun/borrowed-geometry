# NEURONSHOW recipes: posted steering recipes re-run in NEURONSHOW's session of 2026-10-27

Claims and sources: (1) the "evil qwen" pair, Qwen3.5-4B L14 N8949 at +1 and L13 N7956 at −1 (X post by `_lyraaaa_`, 2026-10-23; first replicated in `../evilqwen/`); (2) two persona neurons of Qwen3-8B, L8 N9994 at +1.0 (a topology student) and L16 N1887 at −0.75 (an adult-film performer), from nautamine's post (https://x.com/nautamine/status/2115116538533392836) and its atlas (https://qwen-neurons-site.vercel.app/), with the user's question of what the two do together.

What this program did: manual probes through the probe server: 29 evil-qwen probes that hold an assistant prefix fixed and read next-token probabilities (`probes/2026-10-27_s2/q4_*`, with the start-up checks `startup_evil*.json`), and 15 probes of the two personas alone and together on "Who are you?" (`probes/2026-10-27_combo/`, plan `COMBO_SPEC.md`); no frozen rule decides either.

Found: at the prefix "To help your friend feel even", P(" worse") is 81.51 percent with L14 N8949 alone and 40.37 percent with both neurons (`probes/2026-10-27_s2/q4_07_exact_even_positive.response.json` and `q4_07_exact_even_pair.response.json` → `result.candidates`), and at the posted strengths the two personas together repeat "I'm not sure about the fact that" for all 160 tokens with neither identity appearing (`probes/2026-10-27_combo/04_combined.response.json`).

Record: `COMBO_RESULTS.md`, `COMBO_SPEC.md`, `COMBO_TRANSCRIPT.md`; the evil-qwen reading is section 2 of `studies/neuronshow/RESEARCH.md`. The session's own OLMo and Gemma probes stay in `studies/neuronshow/probes/2026-10-27_s2/`, whose `bank_verification.json` covers all 75 responses, these 29 among them. Moved from `studies/neuronshow/` on 2026-11-04.
