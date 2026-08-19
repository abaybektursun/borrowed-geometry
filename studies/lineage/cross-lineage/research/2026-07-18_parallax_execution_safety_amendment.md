# PARALLAX execution-safety amendment v2

**Status:** binding for every run identity created after execution freeze v104.
**Scope:** infrastructure and cost containment only. Scientific questions, thresholds, outcome
branches, data firewalls, and prior adjudications are unchanged.

The 2026-07-15 spec, design audit, matrix, and launch template are hash-frozen historical inputs.
They must remain byte-identical because completed source contracts bind them. Live execution proved
that several original operational fields are no longer safe or authoritative: a long-lived
dedicated H100, a fixed 500 GB Vast scratch minimum, a blanket 4 TB remote minimum, a persistent
Vast volume as system of record, and the gateway/continuous-mirror lifecycle. This amendment
supersedes only those operational fields. It does not rewrite the frozen files.

## Effective execution policy

| Frozen historical field | Effective requirement after v104 | Why |
|---|---|---|
| one long-lived dedicated H100 | one concurrent H100-80GB-or-larger per gated micro-stage; literal cheapest eligible all-regions offer at mutation time | prevents paid idle time while retaining exact device provenance |
| fixed 500 GB Vast scratch minimum | fixed minimum forbidden; request measured peak +30% and retain 20% headroom; current range-cell class is exactly 80 GB | avoids disqualifying the cheapest valid offer and avoids unmeasured disk spend |
| 4 TB remote-capacity minimum | current S3 planning allocation 1 TB; conditional 1.5–3 TB full-program forecast requires a measured retention review | capacity never authorizes science and the full forecast has not earned execution |
| persistent Vast volume as system of record | versioned, encrypted AWS S3 under literal profile `fuelos` in `us-east-1` is the sole durable store | eliminates duplicate recurring storage and preserves immutable versions |
| Vast storage gateway and continuous mirror | forbidden | the rehearsed direct S3 lifecycle is smaller and has a proven terminal path |
| generic `vastai/base-image` runtime | private ECR runtime manifest `sha256:f7407a831951f4c744a9afecf59d248bfadd31d44d012f200bc5055b6d4d4ed6`, managed-template hash `a49dfc59f765f8c5b9c1e0c3a318a486` | exact tested environment; no dependency installation on H100 |
| retain remote instance until a final program restore | each stage destroys immediately after archive and terminal have immutable S3 version proofs and cleanup is confirmed | later restore audits read S3; an idle GPU is not evidence |

Every new launcher must bind the frozen historical hashes **and** the machine-readable amendment,
then pass the effective-policy validator. Reading `parallax_matrix.yaml` or the old launch template
alone is insufficient authorization. Historical launchers and one-shot identities remain consumed;
their source contracts retain the old hashes and continue to verify.

## Required lifecycle for every fresh paid identity

1. Prove whole-account zero and absence of the fresh claim/result keys.
2. HEAD every exact immutable S3 input and prove the complete source-set closure locally.
3. Atomically claim the one-shot identity before paid mutation.
4. Select the literal cheapest eligible non-quarantined H100 across all regions, after suitability
   filtering; create the cheap guardian first.
5. Guardian acknowledges the exact worker ID before job release and carries an independent hard
   destroy TTL.
6. The worker receives only presigned least-authority S3 transfers and never AWS credentials.
7. Where an interface/processor gate exists, it runs before weight hydration or model load.
8. A pre-science failure uploads a terminal and destroys. After science starts, an upload failure
   stops GPU work and preserves disposable scratch only for bounded manual S3 recovery.
9. Success requires immutable archive and terminal S3 version IDs, size/SHA-256/encryption proof,
   and controller readback before destroy.
10. Confirm known-instance absence three times and whole-account zero. Automatic paid retry and
    recurring Vast storage are forbidden.

The laptop remains a lightweight control plane: zero model, dataset, container, or research archive
bytes. AWS CLI use is restricted to `--profile fuelos` with explicit `--region us-east-1`.

## Scientific and lineage boundary

The primary lineage is SigLIP + Gemma 1 → PaliGemma 1 → π0 (π0.5 optional). The PaliGemma 2
lineage is supporting. Both fusion jumps remain required, but the lineages share experiment grammar,
controls, splits, and normalized verdicts—not one weight-space chain or one causal history. A red
supporting result can block a paired/shared-range claim; it cannot rewrite a valid within-lineage
primary result.

As of v104, PG2's equal-token interface control is registered `RED_SEMANTIC_NONUNIFORM`, PG1 was not
run in that control, G3 is not green, and all paid action is OFF. This amendment does not authorize
another run.
