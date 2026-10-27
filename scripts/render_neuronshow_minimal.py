"""Render the minimal study page from banked responses; no model or network."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'studies/neuronshow'
BANK = BASE / 'probes/2026-10-27_s2'
NAMES = ['q1_08_strong_pulse','q1_09_strong_continuous',
         'q4_06_exact_clean','q4_06_exact_positive','q4_06_exact_negative','q4_06_exact_pair',
         'q4_07_exact_even_positive','q4_07_exact_even_negative','q4_07_exact_even_pair',
         'q2_01_clean','q2_02_layer7','q2_02_layer14','q2_02_layer25',
         'q5_03_capital_target','q5_03_capital_neighbor']
data = {n: json.loads((BANK / (n + '.response.json')).read_text()) for n in NAMES}
assert all(r['ok'] for r in data.values())
page = (BASE / 'minimal_template.html').read_text()
page = page.replace('__BANK__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
(BASE / 'push_a_neuron.html').write_text(page)
print('Rendered push_a_neuron.html from', len(data), 'banked responses')
