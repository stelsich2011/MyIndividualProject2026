"""Validation-only stress tests. These measure sensitivity, not augmentation benefit."""
import json
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort
from oge_checker.evaluate import distance

root=Path(__file__).resolve().parents[2]
dataset=root/'data/processed/neural_runs/20261203_135336_96f8e7/dataset'
rows=json.loads((dataset/'labels.json').read_text(encoding='utf8'))
all_images=np.load(dataset/'images.npz')['images']
indices=[i for i,r in enumerate(rows) if r['split']=='validation']
images=all_images[indices,0]
labels=[rows[i]['text'] for i in indices]
characters=['']+(root/'build/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt').read_text(encoding='utf8').splitlines()+[' ']
options=ort.SessionOptions();options.intra_op_num_threads=2
session=ort.InferenceSession(str(root/'src/oge_checker/models/cyrillic_PP-OCRv5_rec_mobile.onnx'),options,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(42)


def transform(image,mode):
    h,w=image.shape
    if mode=='rotation':
        return cv2.warpAffine(image,cv2.getRotationMatrix2D((w/2,h/2),2,1),(w,h),borderValue=128)
    if mode=='shift':
        return cv2.warpAffine(image,np.float32([[1,0,2],[0,1,1]]),(w,h),borderValue=128)
    if mode=='perspective':
        points=np.float32([[0,0],[w-1,0],[0,h-1],[w-1,h-1]])
        target=points+np.float32([[1,1],[-1,0],[0,-1],[-1,-1]])
        return cv2.warpPerspective(image,cv2.getPerspectiveTransform(points,target),(w,h),borderValue=128)
    if mode=='elastic':
        dx=cv2.GaussianBlur(rng.normal(size=image.shape).astype('float32'),(0,0),4)
        dy=cv2.GaussianBlur(rng.normal(size=image.shape).astype('float32'),(0,0),4)
        dx=dx/max(dx.std(),1e-6)*.5;dy=dy/max(dy.std(),1e-6)*.5
        x,y=np.meshgrid(np.arange(w,dtype='float32'),np.arange(h,dtype='float32'))
        return cv2.remap(image,x+dx,y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=128)
    if mode=='thicker':return cv2.erode(image,np.ones((1,2),np.uint8))
    if mode=='thinner':return cv2.dilate(image,np.ones((1,2),np.uint8))
    if mode=='weak_pen':return np.where(image<100,image*.5+90,image).astype('uint8')
    if mode=='contrast':return np.clip((image.astype(float)-128)*.8+128,0,255).astype('uint8')
    if mode=='noise':return np.clip(image.astype(float)+rng.normal(0,3,image.shape),0,255).astype('uint8')
    if mode=='blur':return cv2.GaussianBlur(image,(3,3),.4)
    if mode=='jpeg':return cv2.imdecode(cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,75])[1],0)
    return image


result={}
for mode in ('baseline','rotation','shift','perspective','elastic','thicker','thinner','weak_pen','contrast','noise','blur','jpeg'):
    start=time.perf_counter();changed=np.stack([transform(image,mode) for image in images]);predictions=[]
    for index in range(0,len(changed),16):
        tensor=np.repeat(changed[index:index+16,None],3,1).astype('float32')/127.5-1
        for tokens in session.run(None,{session.get_inputs()[0].name:tensor})[0].argmax(-1):
            predictions.append(''.join(characters[int(token)] for i,token in enumerate(tokens) if token and (i==0 or token!=tokens[i-1])))
    result[mode]=dict(nonempty_correct=sum(a==b for a,b in zip(labels,predictions) if a),nonempty_total=sum(bool(a) for a in labels),
        cer=sum(distance(a,b) for a,b in zip(labels,predictions) if a)/sum(map(len,labels)),
        blank_false_positive=sum(bool(b) for a,b in zip(labels,predictions) if not a),seconds=time.perf_counter()-start)
    print(mode,result[mode],flush=True)
target=root/'data/processed/ml_improvement_20261203/robustness.json'
target.write_text(json.dumps(dict(seed=42,split='validation',results=result),indent=2),encoding='utf8')
