"""Parses studies/lineage/MAP.md into data/map_data.json for the lineage dashboard."""
import re, json, pathlib
src = pathlib.Path(__file__).resolve().parents[2] / 'MAP.md'
txt = src.read_text()
units, cur = {}, None
for line in txt.splitlines():
    m = re.match(r'^### `([^`]+)`', line)
    if m: cur = m.group(1); units[cur] = {}; continue
    m = re.match(r'^\| `([^`]+)` \| (.) \| ([^|]+) \|', line)
    if m and cur:
        units[cur][m.group(1)] = {'s': m.group(2), 'v': m.group(3).strip()}
probes = sorted({p for u in units.values() for p in u})
json.dump({'units': units, 'probes': probes}, open(pathlib.Path(__file__).parent / 'data/map_data.json', 'w'))
print('units:', len(units), 'probes:', len(probes))
