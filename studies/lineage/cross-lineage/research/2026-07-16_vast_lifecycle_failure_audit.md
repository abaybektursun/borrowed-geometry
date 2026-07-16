# Vast lifecycle failure audit

## Finding

The user-reported spend exceeded ten GPU-hours without a commensurate
scientific result. The immediate scientific confound was the PG1 pilot's
unstable learning rate, but the operational failure was broader: result
salvage and instance teardown still depended on the active operator noticing a
terminal state and running cleanup. Successful manual cleanup does not make
that design acceptable.

All paid instances were removed before this redesign began. Execution freeze
v6 revokes the previously authorized optimizer microgate and every other
research launch until the new lifecycle passes a live, non-research rehearsal.

## Required control layers

| Layer | Independent failure covered | Terminal action |
|---|---|---|
| Guarded local launcher | create/provision/stage exception | destroy every instance it still owns |
| Bootstrap orphan guard in each on-start command | laptop or launcher disappears before arm | worker STOP; gateway DESTROY after 90 seconds |
| Detached volume-gateway supervisor | normal completion or handled exception | durable manifest, worker STOP then DESTROY, receipt, gateway DESTROY |
| Detached watchdog | supervisor crash, signal, hang, or blocking transfer | worker STOP and gateway DESTROY |
| Absolute provider TTL | loss of both gateway control processes | worker STOP; gateway DESTROY |

Only per-instance Vast API keys are copied remotely. The account-wide key never
leaves the local Vast CLI configuration. A destroy request is never allowed to
precede a green persistent-volume manifest. Conversely, a green manifest is
followed by STOP before DESTROY so teardown latency cannot consume useful GPU
seconds.

## Promotion boundary

Local planted fixtures cover success, failed jobs, unproven durability,
runtime timeout, destroy failure, unsafe contracts, and unexpected supervisor
exceptions. The frozen live rehearsal writes multiple atomic artifacts over
time on a cheap non-H100 worker. H100 research remains forbidden until those
bytes restore exactly from the volume and both live instances disappear
without the local controller performing teardown.

## Live attempt v1

The first cheap live rehearsal was correctly refused before its job ran. Vast
reported the gateway as `running`, but real SSH connections were refused; the
worker remained in image `loading`. The gateway's provider bootstrap guard did
destroy it, and final account cleanup left zero instances and no unexpected
SSH key. The attempt exposed three assumptions that local fixtures could not:
provider `running` is not service readiness, cleanup output is not always JSON,
and a non-research worker should finish its unbilled image-loading phase before
the gateway is rented.

Version 2 requires a successful SSH command, treats a previously observed
instance disappearing as terminal, explicitly requests `cancel-unavail`, makes
cleanup parsing nonthrowing, and creates the non-research worker before the
gateway. This does not relax any durability or teardown gate.
