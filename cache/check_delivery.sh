#!/bin/bash
set -euo pipefail
source tools/runtime.sh
"$PY" - <<'PY'
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from PIL import Image

p=Path.cwd()
def jo(name):
    return json.loads((p/name).read_text())
def sha(name):
    return hashlib.sha256((p/name).read_bytes()).hexdigest()
def rows(name):
    with (p/name).open() as stream:
        return list(csv.DictReader(stream))

receipt=jo('results/final_receipt.json')
manifest=jo('configs/eval_manifest.json')
identity=sha('configs/eval_manifest.json')
assert identity==receipt['manifest_sha256']==jo('results/eval_manifest_receipt.json')['sha256']
assert receipt['report_sha256']==sha('report/REPORT.md')
assert (receipt['models'],receipt['episodes'],receipt['figures'])==(12,4800,7)
require_workspace=jo('configs/runtime_capacity.json')['rough_constraint_rows_per_env']
grid=Counter()
per_seed={}
for scene,task in manifest['scenes'].items():
    assert len(task['items'])==100
    for group in ('B0','B1','B2','B3'):
        for seed in (101,202,303):
            run=jo(f'logs/train/{group}/{seed}/receipt.json')
            assert sha(f'logs/train/{group}/{seed}/final.pt')==run['checkpoint_sha256']
            assert run['environment_steps']==98_304_000
            name=f'results/episodes/{group}_{seed}_{scene}'
            result=jo(name+'.json')
            assert result['checkpoint_sha256']==run['checkpoint_sha256']
            assert result['manifest_sha256']==identity
            if scene=='S3':
                assert result['constraint_workspace_rows']==require_workspace
            table=rows(name+'.csv')
            assert result['rows']==len(table)==100
            for item,case in zip(table,task['items']):
                assert int(item['episode'])==case['episode']
                assert int(item['speed_bin'])==case['speed_bin']
                assert float(item['vx'])==case['command'][0]
                assert math.isfinite(float(item['fixed_horizon_rmse']))
                assert int(item['steps'])<=1000
                if item['failed']=='True':
                    assert float(item['fixed_horizon_rmse'])>=float(item['survival_rmse'])
                if scene=='S2' and item['success']=='True':
                    assert item['actual_exposed']=='True' and item['failed_before_push']=='False'
                    assert int(item['push_end_tick'])+24 <= int(item['recovered_tick']) < int(item['push_end_tick'])+100
            grid[scene]+=len(table)
            metric='fixed_horizon_rmse' if scene=='S1' else 'success'
            vals={}
            for r in table:
                vals.setdefault(r['speed_bin'],[]).append(float(r[metric]) if scene=='S1' else float(r[metric]=='True'))
            per_seed[group,scene,seed]=mean(mean(v) for v in vals.values())

main={}
for row in rows('results/summary.csv'):
    g,s=row['group'],row['scene']
    if row['metric']!=('fixed_horizon_rmse' if s=='S1' else 'success'):
        continue
    val=mean(per_seed[g,s,seed] for seed in (101,202,303))
    assert math.isclose(float(row['mean']),val,rel_tol=1e-12,abs_tol=1e-14)
    main.setdefault(g,{})[s]=val
assert len(main)==4 and all(len(row)==4 for row in main.values())
for export in jo('policies/export_receipt.json'):
    assert export['max_abs_difference']==0 and sha('policies/'+export['file'])==export['sha256']
trace=jo('results/figure_trace_receipt.json')
for name in ('push_keyframes.png','rough_keyframes.png'):
    assert len(set(trace['images'][name]['rendered_ticks']))==4
files={}
for row in (p/'figures/FIGURE_INDEX.md').read_text().splitlines()[2:]:
    name=row.split('[',1)[1].split(']',1)[0]
    with Image.open(p/'figures'/name) as picture:
        assert picture.format=='PNG' and picture.width>=1280 and picture.height>=720
        files[name]=picture.size
        picture.verify()
assert len(files)==7
minimal=jo('results/minimal_B2_101_S2.json')
assert minimal['sha256']==sha('policies/B2_101.jit')
out={'models':12,'episodes':dict(grid),'main_metrics':main,'figure_sizes':files,
     'manifest_sha256':identity,'report_sha256':receipt['report_sha256'],
     's3_workspace':require_workspace,'minimal_steps':minimal['steps'],
     'report_page_blocks':(p/'report/REPORT.md').read_text().count('page-break-after')}
assert out['report_page_blocks']==12
(p/'results/verification_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
PY
