# archive/

Read-only snapshot of files that are no longer actively referenced but may be useful for paper writeup, history reconstruction, or reproducing past decisions.

**Nothing in here is deleted.** When something becomes stale, it lands here with its history intact (git mv, not rm).

## Layout

```
archive/
├── README.md                         (this file)
├── old-notes/                        historical top-level notes that have been superseded
│   ├── INSTRUMENT_FIX_READ_ME.md
│   └── HANDOFF.md
└── compute-box-backup/
    └── MANIFEST.md                   pointer to the local (off-git) backup of compute-box artifacts
```

## Rules

1. Moves only, no deletes. `git mv` preserves blame.
2. Anything placed here should have its reason documented in the commit message.
3. If a file is moved out of archive (because it becomes relevant again), that's allowed and should also be a git mv.
4. Do not commit binary artifacts (model checkpoints, large result files) — those live either (a) in experiment branches `exp/*` under `results/<id>/` or (b) on the compute box with a manifest reference here.

## Related

- `experiments/notes/fork/` — deprecated fork workspace, already archived in-place from an earlier migration. Not moved here to avoid breaking existing references in prior agent logs.
- `results/` — current-project artifacts. Not archived.
- `logs/agent-3/`, `logs/primary/` — active agent status logs. Not archived.
