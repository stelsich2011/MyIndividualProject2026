"""Three-version fresh-PDF validation benchmark; no official grading labels invented."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['original','stage1','stage2']);args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];out=root/'data/processed/ml_stage2_20261203'
    if not args.worker:
        for variant,archive in [('original',root/'data/processed/ml_improvement_20261203/source_before.zip'),('stage1',out/'stage1_source.zip')]:
            target=out/f'{variant}_source'
            with ZipFile(archive) as source:
                for name in source.namelist():
                    if name.startswith('src/'):source.extract(name,target)
        for variant in ('original','stage1','stage2'):
            src=root/'src' if variant=='stage2' else out/f'{variant}_source/src'
            env=dict(os.environ,PYTHONPATH=str(src))
            with (out/f'pdf_{variant}.log').open('w',encoding='utf8') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',variant],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return
    import psutil
    from oge_checker.pipeline import prepare
    from oge_checker.recognize import recognize,LocalOCR
    from oge_checker.answers import field_value
    from oge_checker.evaluate import distance
    rows=[json.loads(line) for line in (root/'data/processed/handwriting/annotations.jsonl').read_text(encoding='utf8').splitlines()]
    pages=sorted({(r['pdf'],r['page']) for r in rows if r['split']=='validation'})
    started=time.perf_counter();engine=LocalOCR();cold=time.perf_counter()-started;result=[]
    for pdf,number in pages:
        path=out/f'pdf_{args.worker}_{Path(pdf).stem}_{number}'
        started=time.perf_counter();prepare(root/'data/raw'/pdf,path/'prepared',[number]);prep=time.perf_counter()-started
        started=time.perf_counter();data=recognize(path/'prepared',path/'ocr',engine=engine);ocr=time.perf_counter()-started
        labels={r['field']:r['text'] for r in rows if r['pdf']==pdf and r['page']==number and r['kind']=='line' and isinstance(r.get('text'),str)}
        fields=[f for f in data['pages'][0]['fields'] if f['name'] in labels]
        result.append(dict(pdf=pdf,page=number,preparation_seconds=prep,ocr_seconds=ocr,total_seconds=prep+ocr,
            rss=psutil.Process().memory_info().rss,peak_rss=psutil.Process().memory_info().peak_wset,
            fields=[dict(name=f['name'],expected=labels[f['name']],candidate=f['candidate'],transcription=f.get('transcription',f['candidate']),
                accepted=field_value(f),requires_review=bool(f.get('transcription_requires_review')),confidence=f.get('confidence')) for f in fields]))
    (out/f'pdf_{args.worker}.json').write_text(json.dumps(dict(cold_model_seconds=cold,pages=result),ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
