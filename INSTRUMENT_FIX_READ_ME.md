# Instrumentation fix — please read + act

Fork agent patched `src/instrument.py`. Changes already applied to your
local `src/instrument.py`. Do these three things:

## 1. Bug fixed

`Instrumenter.__init__` previously hardcoded `GNORM_SPIKE_THRESHOLD = 5.0`
and had no cap on spike dumps. A4-class runs produced **~4000 spike files
in 5k steps → 99 GB disk usage per run**.

Now reads from config:

```yaml
instrument:
  enabled: true
  spike_gnorm_threshold: 20.0   # default 5.0
  max_spikes: 50                # default 100
```

`max_spikes` hard-caps total spikes dumped per run. Once hit, no more.

## 2. Your H100 box had ~115 GB of spike dumps. Fork cleaned up:

- Deleted A2/42, A2/1337, A5/42 spikes (~73 GB freed)
- Trimmed A3/1337 and A5/99 spike dirs to last 50 files each (~38 GB freed)
- Disk went 231 GB → 122 GB used

## 3. Running jobs are using OLD code (no cap)

The 8 jobs you launched between ~20:14 and ~21:01 UTC have old bytecode
loaded. They'll keep dumping spikes. Options:

- **Let them run** and manually trim spike dirs occasionally:
  ```
  cd ~/ntm-frozen-gemma/results/{run}/{seed}/spikes && \
    ls -1 | sort | head -n -50 | xargs -r rm --
  ```
- **Kill and relaunch** the ones that are generating the most spikes (A2,
  A5/99). Relaunched jobs will pick up the new code. You'll lose their
  in-memory state but last.pt / best_*.pt are preserved.

## 4. Before launching new runs

Update yamls for late/OOD-sensitive ablations with higher threshold:

```bash
cd ~/ntm-frozen-gemma
# A4 has high baseline gnorm — set threshold to 20.0
python -c "
import yaml
for f in ['configs/A4.yaml']:  # add s1337, L54stats variants as needed
    c = yaml.safe_load(open(f))
    c['instrument']['spike_gnorm_threshold'] = 20.0
    c['instrument']['max_spikes'] = 50
    yaml.safe_dump(c, open(f, 'w'))
"
```

For A0/A1/A3/A5, the default 5.0 is fine (those runs hit very few spikes
naturally).

That's it. No scripts, no background jobs.
