"""Preserve aspect ratio in 320/640/960 buckets with original row identities."""
import json
from pathlib import Path
import cv2
import numpy as np
from handwriting_data import read_jsonl
from prepare_neural_recognizer import line_records
from oge_checker.recognize import preprocess

root=Path(__file__).resolve().parents[2]
source=root/'data/processed/handwriting'
out=root/'data/processed/ml_stage2_20261203'
buckets={320:[],640:[],960:[]};indices={320:[],640:[],960:[]}
for index,(row,image) in enumerate(line_records(read_jsonl(source/'annotations.jsonl'),source)):
    cleaned,_=preprocess(image);height,width=cleaned.shape;needed=int(np.ceil(width*48/height))
    bucket=320 if needed<=320 else 640 if needed<=640 else 960
    resized=min(bucket,needed);canvas=np.full((48,bucket),128,np.uint8)
    canvas[:,:resized]=cv2.resize(cleaned,(resized,48))
    buckets[bucket].append(np.repeat(canvas[None],3,0));indices[bucket].append(index)
for width,images in buckets.items():
    np.savez_compressed(out/f'wide_{width}.npz',images=np.stack(images),indices=np.array(indices[width]))
print({width:len(images) for width,images in buckets.items()})
