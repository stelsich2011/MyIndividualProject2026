"""Read-only field experiments, paired metrics and local error catalogue."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import html
import json
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

from oge_checker.answers import field_value
from oge_checker.evaluate import distance
from oge_checker.image_io import read_image
from oge_checker.recognize import LocalOCR, preprocess, recover_transcription, recognize


def metrics(records):
    nonempty = [r for r in records if r['expected']]
    blank = [r for r in records if not r['expected']]
    errors = sum(distance(r['expected'], r['predicted']) for r in nonempty)
    characters = sum(len(r['expected']) for r in nonempty)
    confident = [r for r in records if r['confidence'] >= .9]
    calibration = []
    calibration_records = [r for r in nonempty if r['confidence'] > 0]
    for lower in np.arange(0, 1, .1):
        bucket = [r for r in calibration_records if lower <= r['confidence'] < lower + .1 or lower > .89 and r['confidence'] == 1]
        if bucket:
            calibration.append(dict(n=len(bucket), confidence=float(np.mean([r['confidence'] for r in bucket])),
                accuracy=float(np.mean([r['expected'] == r['predicted'] for r in bucket]))))
    pages = defaultdict(list)
    for r in records:
        pages[r['page']].append(r['expected'] == r['predicted'])
    return dict(nonempty_total=len(nonempty), nonempty_correct=sum(r['expected'] == r['predicted'] for r in nonempty),
        cer=errors / characters if characters else None, character_errors=errors, characters=characters,
        blank_total=len(blank), blank_false_positive=sum(bool(r['predicted']) for r in blank),
        filled_missed=sum(not r['predicted'] for r in nonempty),
        confident_total=len(confident), confident_wrong=sum(r['expected'] != r['predicted'] for r in confident),
        fully_correct_pages=sum(all(v) for v in pages.values()), pages=len(pages),
        calibration=calibration, calibration_total=len(calibration_records),
        sequence_ece=sum(b['n'] * abs(b['confidence']-b['accuracy']) for b in calibration)/len(calibration_records) if calibration_records else None,
        per_kind={k:dict(n=sum(r['kind']==k for r in records), correct=sum(r['kind']==k and r['expected']==r['predicted'] for r in records)) for k in ('answer','fio','class')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['validation','test'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    data = root/'data/processed'
    annotation = data/'handwriting/annotations.jsonl'
    rows = [json.loads(line) for line in annotation.read_text(encoding='utf8').splitlines()]
    references = {(data/'handwriting'/r['image']).resolve():r for r in rows if r['kind']=='line'}
    cache = data/('validation_reference_20261203/candidate' if args.split=='validation' else 'neural_pipeline_20261201/candidate')
    recognition = json.loads((cache/'recognition.json').read_text(encoding='utf8'))
    if args.split=='test':
        # Older cached recognition omits subsequently annotated FIO/class fields.
        # Rebuild all current test fields before the final locked comparison.
        prepared=args.output/'prepared'; prepared.mkdir()
        from oge_checker.image_io import write_image
        write_image(prepared/'blank.png',np.full((150,1800,3),255,np.uint8))
        grouped=defaultdict(list)
        for r in rows:
            if r['split']=='test' and r['kind']=='line' and r['status'] in {'visual','reviewed','legacy_reviewed'} and isinstance(r.get('text'),str):
                grouped[r['page_id']].append(r)
        manifest=dict(template='oge_math_form1_v1',pages=[])
        for number,fields in enumerate(grouped.values(),1):
            manifest['pages'].append(dict(page=number,status='prepared',original=str((data/'handwriting'/fields[0]['image']).resolve()),
                fields={r['field']:dict(image=str((data/'handwriting'/r['image']).resolve())) for r in fields}|{'replacements':dict(image='blank.png')}))
        (prepared/'manifest.json').write_text(json.dumps(manifest),encoding='utf8')
        formats={n:dict(type='latin' if n==2 else 'cyrillic' if n in (7,12) else 'decimal',manual=True) for n in range(1,20)}
        key=dict(schema_version=1,demo=False,default_variant='benchmark',variants={'benchmark':{str(n):dict(accepted=['A'] if n==2 else ['А'] if n in (7,12) else ['0'],points=1,format=formats[n]) for n in range(1,20)}})
        cache=args.output/'fresh_recognition'
        recognition=recognize(prepared,cache,answer_key=key)
    selected = []
    for page in recognition['pages']:
        for field in page['fields']:
            r = references.get((cache/field['original']).resolve())
            if r and r['split']==args.split and r['status'] in {'visual','reviewed','legacy_reviewed'} and isinstance(r['text'],str):
                selected.append((r, field))
    model = root/'src/oge_checker/models/cyrillic_PP-OCRv5_rec_mobile.onnx'
    options=ort.SessionOptions(); options.intra_op_num_threads=2
    session=ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    decoder=CTCLabelDecode(character=Path(root/'build/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt').read_text(encoding='utf8').splitlines())
    engine=LocalOCR()
    variants = defaultdict(list)
    latencies = defaultdict(list)
    catalogue = []
    for index,(row,field) in enumerate(selected):
        image=read_image(cache/field['original'])
        cleaned,empty=preprocess(image)
        kind='answer' if row['field'].startswith('answer') else 'class' if row['field']=='class' else 'fio'
        base=dict(id=row['id'],page=row['page_id'],kind=kind,expected=row['text'],original=str((cache/field['original']).resolve()),
                  predicted=field['candidate'],confidence=field.get('confidence') or 0.)
        variants['baseline'].append(base)
        recovered=deepcopy(field)
        start=time.perf_counter(); recover_transcription(recovered,cleaned,empty,engine)
        latencies['E1_extra'].append(time.perf_counter()-start)
        assert field_value(field)==field_value(recovered), row['id']
        new=dict(base,predicted=recovered.get('transcription',field['candidate']),
                 confidence=recovered.get('transcription_confidence',base['confidence']) or 0.,
                 manual_review=bool(recovered.get('transcription_requires_review')))
        variants['E1'].append(new)
        if args.split=='validation':
            for name in ('raw_fixed','E2_dynamic','E3_gray'):
                start=time.perf_counter()
                source=cleaned
                if name=='E3_gray' and not empty:
                    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                    points=cv2.findNonZero((gray<200).astype('uint8'))
                    if points is not None:
                        x,y,w,h=cv2.boundingRect(points)
                        source=cv2.copyMakeBorder(gray[y:y+h,x:x+w],10,10,10,10,cv2.BORDER_CONSTANT,value=255)
                h,w=source.shape; width=320 if name=='raw_fixed' else max(320,int(48*w/h)); resized=min(width,int(np.ceil(48*w/h)))
                canvas=np.full((48,width),128,np.uint8);canvas[:,:resized]=cv2.resize(source,(resized,48))
                tensor=np.repeat(canvas[None,None],3,1).astype('float32')/127.5-1
                scores=session.run(None,{session.get_inputs()[0].name:tensor})[0]
                text,score=decoder(scores)[0][0]
                variants[name].append(dict(base,predicted=text,confidence=float(score)))
                latencies[name].append(time.perf_counter()-start)
        if base['predicted']!=row['text']:
            catalogue.append(dict(base,recovered=new['predicted']))
        if index%100==0:print(index,len(selected),flush=True)
    summary={name:metrics(values) for name,values in variants.items()}
    pairs=defaultdict(list)
    for before,after in zip(variants['baseline'],variants['E1']):
        if before['expected']:
            pairs[before['page']].append(int(after['expected']==after['predicted'])-int(before['expected']==before['predicted']))
    rng=np.random.default_rng(42); groups=list(pairs.values()); samples=[]
    for _ in range(5000):
        sample=[groups[i] for i in rng.integers(0,len(groups),len(groups))]
        samples.append(sum(sum(g) for g in sample)/sum(len(g) for g in sample))
    report=dict(split=args.split,seed=42,annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),metrics=summary,
        E1_page_bootstrap_delta_ci95=np.percentile(samples,[2.5,97.5]).tolist(),
        mean_latency_seconds={k:float(np.mean(v)) for k,v in latencies.items()},
        note='Cached pipeline fields; no fresh PDF alignment or real grading ground truth. E1 extra time is incremental only.',
        model_bytes=model.stat().st_size)
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    (args.output/'predictions.json').write_text(json.dumps(variants,ensure_ascii=False),encoding='utf8')
    (args.output/'errors.json').write_text(json.dumps(catalogue,ensure_ascii=False,indent=2),encoding='utf8')
    cards=[]
    for r in catalogue:
        cards.append('<section><p>'+html.escape(f"{r['id']} | true={r['expected']} | predicted={r['predicted']} | confidence={r['confidence']} | recovered={r['recovered']}")+ '</p><img style="max-width:95%" src="'+Path(r['original']).as_uri()+'"></section>')
    (args.output/'errors.html').write_text('<meta charset="utf-8"><title>Local OCR errors</title>'+''.join(cards),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
