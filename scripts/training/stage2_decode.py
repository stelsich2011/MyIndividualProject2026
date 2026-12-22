"""Validation-only ablations of raw reading, contrast TTA and prefix beams."""
from collections import Counter
import json
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode
from oge_checker.ctc_search import prefix_beam_search
from oge_checker.evaluate import distance
from oge_checker.recognize import preprocess
from oge_checker.image_io import read_image


root = Path(__file__).resolve().parents[2]
output = root/'data/processed/ml_stage2_20261203'
cache = root/'data/processed/validation_reference_20261203/candidate'
rows = [json.loads(line) for line in (root/'data/processed/handwriting/annotations.jsonl').read_text(encoding='utf8').splitlines()]
refs = {(root/'data/processed/handwriting'/r['image']).resolve():r for r in rows}
recognition = json.loads((cache/'recognition.json').read_text(encoding='utf8'))
stage1 = json.loads((root/'data/processed/ml_improvement_20261203/validation/predictions.json').read_text(encoding='utf8'))['E1']
old = {r['id']:r['predicted'] for r in stage1}
characters = [''] + (root/'build/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt').read_text(encoding='utf8').splitlines()+[' ']
decoder = CTCLabelDecode(character=characters[1:-1])
options = ort.SessionOptions(); options.intra_op_num_threads=2
session = ort.InferenceSession(str(root/'src/oge_checker/models/cyrillic_PP-OCRv5_rec_mobile.onnx'), options, providers=['CPUExecutionProvider'])
records = []
for page in recognition['pages']:
    for field in page['fields']:
        row = refs[(cache/field['original']).resolve()]
        cleaned, empty = preprocess(read_image(cache/field['original']))
        readings = []
        scores_list = []
        started = time.perf_counter()
        for contrast in (1., .8, .9):
            h,w = cleaned.shape; width=max(320,int(48*w/h)); resized=min(width,int(np.ceil(48*w/h)))
            image=np.clip((cleaned.astype(float)-128)*contrast+128,0,255).astype('uint8')
            canvas=np.full((48,width),128,np.uint8);canvas[:,:resized]=cv2.resize(image,(resized,48))
            tensor=np.repeat(canvas[None,None],3,1).astype('float32')/127.5-1
            scores=session.run(None,{session.get_inputs()[0].name:tensor})[0]
            readings.append(decoder(scores)[0][0])
            scores_list.append(scores[0])
        beam5=prefix_beam_search(scores_list[0],characters,5)
        beam10=prefix_beam_search(scores_list[0],characters,10)
        votes=Counter(text for text,score in readings)
        voted,count=votes.most_common(1)[0]
        predictions=dict(stage1=old[row['id']],greedy=readings[0][0],contrast=readings[1][0],beam5=beam5[0][0],beam10=beam10[0][0])
        predictions['consensus']=voted if count>=2 else old[row['id']]
        predictions['answer_consensus']=predictions['consensus'] if row['field'].startswith('answer') and not empty else old[row['id']]
        records.append(dict(id=row['id'],page=row['page_id'],field=row['field'],expected=row['text'],predictions=predictions,
            original=str((cache/field['original']).resolve()),cleaned=str((cache/field['cleaned']).resolve()),readings=readings,
            alternatives=beam10[:3],seconds=time.perf_counter()-started,empty=empty))
        print(len(records),flush=True) if len(records)%50==0 else None
summary={}
for name in records[0]['predictions']:
    selected=[r for r in records if r['expected']]
    summary[name]=dict(correct=sum(r['predictions'][name]==r['expected'] for r in selected),n=len(selected),
        cer=sum(distance(r['expected'],r['predictions'][name]) for r in selected)/sum(len(r['expected']) for r in selected),
        blank_false_positive=sum(bool(r['predictions'][name]) for r in records if not r['expected']))
(output/'decode_validation.json').write_text(json.dumps(dict(metrics=summary,records=records),ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(summary),flush=True)
