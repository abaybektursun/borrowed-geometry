# PARALLAX execution rules

Read and obey `CLAUDE.md` as project memory.

The user explicitly authorizes and requires bounded sub-agents for infrastructure work. Keep the
root agent focused on science, keep operational details under `infra/**/operations/`, and never
append infrastructure material to a science journal.

## Cloud-only compute (mandatory)

- The user's laptop is a control plane only. Never use it for computation, container/image
  pulls, container builds, dependency resolution, model or dataset downloads, archive creation or
  extraction, large checksums, or any other disk-, CPU-, memory-, or network-intensive operation.
- All substantive work runs in the cloud. AWS access must use the literal CLI profile `fuelos`
  and an explicit region. Never use any other AWS profile. PARALLAX GPU science runs on Vast.ai
  unless the user explicitly changes that provider decision.
- Local actions are limited to small source/config edits, lightweight read-only inspection, git,
  and similarly negligible control-plane work. If there is any doubt whether an action is
  lightweight, do not run it locally.
- Do not start Docker Desktop or any local VM. Do not invoke local `docker pull`, `docker build`,
  package/model download, or large-file operation. No exception may be inferred from convenience.
- Before every command, classify it as `LOCAL_LIGHTWEIGHT_CONTROL` or `REMOTE_CLOUD_WORK`. A command
  that cannot safely be classified as local-lightweight must execute remotely.

This rule was added after a prohibited local Docker pull on 2026-07-16 exhausted the laptop disk
and damaged Docker's local ext4 journal. It is a hard safety boundary, not a preference.
