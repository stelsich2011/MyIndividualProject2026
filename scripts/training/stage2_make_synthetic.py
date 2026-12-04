"""Generate bounded digit-repeat training data from verified train cells only."""
import json
from pathlib import Path
import random
import cv2
import numpy as np
from handwriting_data import split_field
from oge_checker.image_io import read_image
from oge_checker.recognize import preprocess

root=Path(__file__).resolve().parents[2]
source=root/'data/processed/handwriting'
out=root/'data/processed/ml_stage2_20261203'
rows=[json.loads(line) for line in (source/'annotations.jsonl').read_text(encoding='utf8').splitlines()]
glyphs={str(i):[] for i in range(10)}
for row in rows:
    if row['split']!='train' or row['status'] not in {'visual','reviewed','legacy_reviewed'} or row['kind']!='line':continue
    labels=row.get('cells')
    if labels is None:
        if not row.get('text') or len(row['text'])!=len(row['symbols']):continue
        labels=list(row['text'])
    image=read_image(source/row['image'])
    current={tuple(s['box']):s for s in split_field(image,row['field'])}
    for label,meta in zip(labels,row['symbols']):
        symbol=current.get(tuple(meta['box']))
        if label in glyphs and symbol is not None:glyphs[label].append((symbol['image'],row['id'],row['group']))
rng=random.Random(42);images=[];labels=[];provenance=[]
for index in range(512):
    text=''.join(rng.choices(list(glyphs),k=rng.randint(2,6))) if index%2 else rng.choice(list(glyphs))*rng.randint(2,5)
    canvas=np.full((48,40*len(text)+20),255,np.uint8);sources=[]
    for position,char in enumerate(text):
        glyph,identifier,group=rng.choice(glyphs[char]);height,width=glyph.shape
        scaled_width=min(28,max(2,round(width*30/height)))
        ink=255-cv2.resize(glyph,(scaled_width,30))
        canvas[9:39,10+position*40:10+position*40+scaled_width]=ink
        sources.append(dict(id=identifier,group=group,split='train'))
    cleaned,_=preprocess(canvas);height,width=cleaned.shape;scaled_width=min(320,round(width*48/height))
    image=np.full((48,320),128,np.uint8);image[:,:scaled_width]=cv2.resize(cleaned,(scaled_width,48))
    images.append(np.repeat(image[None],3,0));labels.append(text);provenance.append(sources)
np.savez_compressed(out/'synthetic_train.npz',images=np.stack(images))
(out/'synthetic_train.json').write_text(json.dumps(dict(seed=42,labels=labels,provenance=provenance)),encoding='utf8')
print({key:len(value) for key,value in glyphs.items()})
