"""Fresh PDF comparison with the archived baseline source."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',choices=['baseline','candidate'])
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    out=root/'data/processed/ml_improvement_20261203'
    if not args.worker:
        source=out/'baseline_source'
        with ZipFile(out/'source_before.zip') as archive:
            for name in archive.namelist():
                if name.startswith('src/'):
                    archive.extract(name,source)
        for variant in ('baseline','candidate'):
            env=dict(os.environ,PYTHONPATH=str(source/'src' if variant=='baseline' else root/'src'))
            with (out/f'pdf_{variant}.log').open('w',encoding='utf8') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',variant],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return
    from oge_checker.pipeline import prepare
    from oge_checker.recognize import recognize,LocalOCR
    from oge_checker.evaluate import distance
    from oge_checker.answers import field_value
    import psutil
    rows=[json.loads(line) for line in (out.parent/'handwriting/annotations.jsonl').read_text(encoding='utf8').splitlines()]
    report=[]
    engine=LocalOCR()
    for pdf in ('full_pdf.pdf','full_pdf2.pdf'):
        number=min(r['page'] for r in rows if r['split']=='validation' and r['pdf']==pdf)
        folder=out/f'pdf_{args.worker}_{Path(pdf).stem}'
        start=time.perf_counter()
        prepare(root/'data/raw'/pdf,folder/'prepared',[number])
        recognized=recognize(folder/'prepared',folder/'ocr',engine=engine)
        elapsed=time.perf_counter()-start
        page=recognized['pages'][0]
        labels={r['field']:r['text'] for r in rows if r['pdf']==pdf and r['page']==number and isinstance(r.get('text'),str) and r['kind']=='line'}
        fields=[f for f in page['fields'] if f['name'] in labels]
        report.append(dict(pdf=pdf,page=number,seconds=elapsed,rss_bytes=psutil.Process().memory_info().rss,
            status=page['status'],n=len(fields),candidate_correct=sum(f['candidate']==labels[f['name']] for f in fields),
            transcription_correct=sum(f.get('transcription',f['candidate'])==labels[f['name']] for f in fields),
            fields=[dict(name=f['name'],candidate=f['candidate'],value=field_value(f),transcription=f.get('transcription',f['candidate'])) for f in fields],
            grade_ground_truth_available=False))
    (out/f'pdf_{args.worker}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':main()
