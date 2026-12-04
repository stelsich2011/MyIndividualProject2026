"""Validation error catalogue, grouped calibration and independent scoring fixtures."""
import html
import json
from pathlib import Path
import math
import numpy as np
from oge_checker.grading import task_points,grade_page
from oge_checker.evaluate import distance

root=Path(__file__).resolve().parents[2]
out=root/'data/processed/ml_stage2_20261203'
data=json.loads((out/'decode_validation.json').read_text(encoding='utf8'))
records=[r for r in data['records'] if r['expected']]
pages=sorted({r['page'] for r in records})
scores=[];truth=[]
for r in records:
    target=r['predictions']['answer_consensus']
    matching=[score for text,score in r['readings'] if text==target]
    scores.append(float(np.mean(matching)) if matching else 0.)
    truth.append(int(target==r['expected']))
scores=np.clip(scores,1e-5,1-1e-5);truth=np.array(truth)
logits=np.log(scores/(1-scores));calibrated=np.zeros(len(records));temperatures={}
for page in pages:
    train=np.array([r['page']!=page for r in records]);val=~train
    best=(np.inf,1.)
    for temperature in [.5,1,2,4,8,16]:
        probability=1/(1+np.exp(-logits[train]/temperature))
        loss=-np.mean(truth[train]*np.log(probability)+(1-truth[train])*np.log(1-probability))
        if loss<best[0]:best=(loss,temperature)
    temperatures[page]=best[1];calibrated[val]=1/(1+np.exp(-logits[val]/best[1]))
def assessment(probabilities):
    buckets=[]
    for low in np.arange(0,1,.1):
        mask=(probabilities>=low)&(probabilities<low+.1)
        if mask.any():buckets.append(dict(n=int(mask.sum()),confidence=float(probabilities[mask].mean()),accuracy=float(truth[mask].mean())))
    order=np.argsort(-probabilities);curve=[]
    for n in range(10,len(order)+1,10):
        error=int((1-truth[order[:n]]).sum())
        bound=1-.05**(1/n) if error==0 else None
        curve.append(dict(n=n,coverage=n/len(order),risk=error/n,zero_error_upper95=bound))
    return dict(brier=float(np.mean((probabilities-truth)**2)),ece=sum(b['n']*abs(b['accuracy']-b['confidence']) for b in buckets)/len(truth),bins=buckets,risk_coverage=curve)
calibration=dict(method='Leave-one-page-group-out binary temperature scaling of sequence-correctness score',temperatures=temperatures,
    raw=assessment(scores),crossfit=assessment(calibrated),note='Calibration is research validation, not an independent safety certification. Restored answers retain manual confirmation.')
(out/'calibration.json').write_text(json.dumps(calibration,indent=2),encoding='utf8')
cards=[];categories={}
for r in records:
    pred=r['predictions']['stage1'];target=r['expected']
    if pred==target:continue
    category='substitution_same_length' if len(pred)==len(target) else 'length_insertion' if len(pred)>len(target) else 'length_deletion'
    categories[category]=categories.get(category,0)+1
    if r['predictions']['greedy']==target:categories['model_correct_pipeline_wrong']=categories.get('model_correct_pipeline_wrong',0)+1
    text=html.escape(json.dumps({k:r[k] for k in ('id','expected','predictions','readings','alternatives')},ensure_ascii=False))
    cards.append('<section><pre>'+text+'</pre><img width="700" src="'+Path(r['original']).as_uri()+'"><img width="700" src="'+Path(r['cleaned']).as_uri()+'"></section>')
(out/'validation_errors.html').write_text('<meta charset="utf-8"><title>Validation errors and alternatives</title>'+''.join(cards),encoding='utf8')
(out/'error_categories.json').write_text(json.dumps(categories,indent=2),encoding='utf8')
# Plot empirical reliability and risk/coverage from the stored data; no network assets.
panels=[]
for label,key in [('Reliability','bins'),('Risk-Coverage','risk_coverage')]:
    lines=[]
    for name,color in [('raw','blue'),('crossfit','red')]:
        values=calibration[name][key]
        points=' '.join(f"{40+300*v['confidence' if key=='bins' else 'coverage']:.2f},{340-300*v['accuracy' if key=='bins' else 'risk']:.2f}" for v in values)
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}"/><text x="{50 if name=="raw" else 180}" y="370" fill="{color}">{name}</text>')
    panels.append(f'<svg width="400" height="400"><text x="40" y="20">{label}</text><path d="M40 40V340H340" fill="none" stroke="black"/>'+''.join(lines)+'</svg>')
(out/'calibration.html').write_text('<meta charset="utf-8">'+''.join(panels),encoding='utf8')
fixtures=0
for accepted in ['007','-0,5','АБВ','12']:
    task=dict(accepted=[accepted],points=2)
    for answer,expected in [(accepted,2),('',0),(accepted+'9',0)]:
        assert task_points(answer,task)==expected;fixtures+=1
for answer,expected in [('ABC',2),('ACB',2),('AB',1),('ABD',1),('ZZZ',0)]:
    assert task_points(answer,dict(accepted=['ABC'],points=2,scoring='set'))==expected;fixtures+=1
key=dict(schema_version=1,demo=False,default_variant='v',variants={'v':{'1':dict(accepted=['7'],points=1)}})
field=dict(name='answer_01',candidate='',status='recognized',transcription='7',transcription_requires_review=True)
page=dict(page=1,status='prepared',fields=[field])
assert grade_page(page,key)['total'] is None
field.update(corrected_text='7',reviewed=True,status='human_reviewed')
assert grade_page(page,key)['total']==1
(out/'scoring_fixtures.json').write_text(json.dumps(dict(assertions_passed=fixtures+2,real_exam_key_mapping_available=False,
    missing=['PDF/page to variant assignment','verified non-demo key for each actual variant','independent manually scored totals and rules for ambiguous replacements']),indent=2),encoding='utf8')
print(categories,calibration['raw']['brier'],calibration['crossfit']['brier'],fixtures+2)
