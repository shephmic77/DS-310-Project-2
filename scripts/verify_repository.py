"""Verify portable files without retraining the models."""
import ast
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
hashes=json.loads((root/'results/input_sha256.json').read_text())
for name,expected in hashes.items():
    assert hashlib.sha256((root/'data'/name).read_bytes()).hexdigest()==expected,name
original=json.loads((root/'results/verification.json').read_text())
assert hashlib.sha256((root/'submissions/final_submission.csv').read_bytes()).hexdigest()==original['submission_sha256']
with (root/'submissions/final_submission.csv').open(newline='') as f:
    r=csv.DictReader(f);assert r.fieldnames==['Name','Class'];rows=list(r)
with (root/'data/sampleSubmission.csv').open(newline='') as f:
    sample=list(csv.DictReader(f))
assert len(rows)==1488
assert [r['Name'] for r in rows]==[r['Name'] for r in sample]
scores=[float(r['Class']) for r in rows]
assert all(0<=s<=1 for s in scores) and len(set(scores))>2
notebook=json.loads((root/'analysis/classification_analysis.ipynb').read_text(encoding='utf8'))
for c in notebook['cells']:
    if c['cell_type']=='code': ast.parse(''.join(c['source']))
for p in (root/'src').glob('*.py'): ast.parse(p.read_text(encoding='utf8'))
assert json.loads((root/'results/leaderboard_result.json').read_text())['public_roc_auc']==0.73972
print('PASS: data hashes, scored CSV hash, 1488 rows, official order, continuous scores, code syntax, and recorded public result.')
