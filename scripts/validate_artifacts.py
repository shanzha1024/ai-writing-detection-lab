"""Recompute published confusion counts and verify paired/sample integrity."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=[json.loads(s) for s in (ROOT/'data/sample_manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    groups=defaultdict(set)
    for r in manifest:groups[r['split']].add(r['group_id'])
    for a,b in (('train','test'),('train','validation'),('validation','test')):
        assert not groups[a]&groups[b], 'Question leakage'
    rows=list(csv.DictReader((ROOT/'results/predictions.csv').open(encoding='utf-8-sig')))
    buckets=defaultdict(list)
    unique=set()
    for r in rows:
        key=(r['regime'],r['detector'],r['variant'],r['sample_id'])
        assert key not in unique
        unique.add(key)
        assert r['group_id'] in groups['test']
        assert int(r['predicted_ai'])==int(float(r['score'])>=float(r['threshold']))
        buckets[key[:3]].append(r)
    metrics=json.loads((ROOT/'results/metrics.json').read_text(encoding='utf-8'))
    for m in metrics:
        items=buckets[(m['regime'],m['detector'],m['variant'])]
        counts=dict(tp=0,fp=0,tn=0,fn=0)
        for r in items:
            key=('tp' if r['predicted_ai']=='1' else 'fn') if r['label']=='1' else ('fp' if r['predicted_ai']=='1' else 'tn')
            counts[key]+=1
        assert all(m[k]==v for k,v in counts.items()), 'Published confusion count differs'
        assert len(items)==m['n']
        original={r['sample_id']:r for r in buckets[(m['regime'],m['detector'],'original')]}
        eligible=[r for r in items if r['label']=='1' and original[r['sample_id']]['predicted_ai']=='1']
        success=sum(r['predicted_ai']=='0' for r in eligible)
        assert len(eligible)==m['asr_denominator'] and success==m['asr_success']
    run=json.loads((ROOT/'results/run_manifest.json').read_text(encoding='utf-8'))
    assert run['prediction_rows']==len(rows)
    assert run['config_sha256']==hashlib.sha256((ROOT/'config.json').read_bytes()).hexdigest()
    assert run['watermark_evasion_experiments_executed'] is False
    output={'group_overlap':0,'verified_prediction_rows':len(rows),'verified_metric_rows':len(metrics),
        'unique_prediction_keys':True,'confusion_counts_recomputed':True,'asr_denominators_recomputed':True,
        'config_digest_matches':True,'watermark_status':'not_executed'}
    (ROOT/'results/artifact_validation.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output))


if __name__=='__main__':main()
