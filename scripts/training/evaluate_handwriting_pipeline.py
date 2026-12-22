import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from oge_checker.digits import NumericOCR
from oge_checker.image_io import write_image
from oge_checker.recognize import LocalOCR, recognize
from handwriting_data import VERIFIED, digest, read_jsonl, validate_rows


class CachedEngine:
    profile = 'v5'

    def __init__(self, base, numeric, cache):
        self.base, self.numeric, self.cache = base, numeric, cache

    def read_formatted(self, image, spec):
        key = (image.shape, image.dtype.str, hashlib.sha256(image.tobytes()).digest(), json.dumps(spec, sort_keys=True))
        if key not in self.cache:
            self.cache[key] = self.base.read_formatted(image, spec)
        return self.cache[key]

    def read(self, image):
        return self.base.read(image)


def main():
    parser = argparse.ArgumentParser(description='Сравнить две цифровые модели внутри текущего конвейера RapidOCR без обучения и подмены весов.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--image-root', type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('src/oge_checker/models'))
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Укажите новую пустую папку результатов')
    rows = read_jsonl(args.dataset)
    image_root = args.image_root or args.dataset.parent
    validate_rows(rows)
    baseline_metadata = json.loads((args.baseline / 'numeric_model.json').read_text(encoding='utf-8'))
    baseline_train = {r['group'] for r in rows if r['pdf'] == 'full_pdf.pdf' and r['page'] in baseline_metadata.get('training_pages', [])}
    import re
    selected = [r for r in rows if r['status'] in VERIFIED and r['group'] not in baseline_train
                and r['split'] in ('validation', 'test') and r['field'].startswith('answer_')
                and (r['text'] == '' or re.fullmatch(r'-?[0-9]+(?:,[0-9]+)?', r['text']))]
    if not selected:
        parser.error('Нет проверенных независимых числовых ответов')
    folder = args.output / 'prepared'
    folder.mkdir(parents=True)
    write_image(folder / 'blank.png', np.full((150, 1800, 3), 255, np.uint8))
    manifest = dict(template='oge_math_form1_v1', pages=[])
    by_page = defaultdict(list)
    for row in selected:
        by_page[row['page_id']].append(row)
    references = {}
    for number, (page_id, fields) in enumerate(sorted(by_page.items()), 1):
        manifest['pages'].append(dict(page=number, status='prepared', original=str((image_root / fields[0]['image']).resolve()),
            fields={r['field']:dict(image=str((image_root/r['image']).resolve())) for r in fields}
                   | {'replacements':dict(image='blank.png')}))
        for row in fields:
            references[f"{number}:{row['field']}"] = row
    (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    key = dict(schema_version=1, demo=False, subject='math', default_variant='benchmark', variants={'benchmark': {
        str(n):dict(accepted=['0'], points=1, format=dict(type='decimal', manual=True)) for n in range(1,20)}})
    base, cache = LocalOCR(numeric=False), {}
    report = dict(dataset_sha256=digest(args.dataset),
        method='Full recognize() pipeline on prepared verified independent numeric fields, including segmentation and blank fields; uniform decimal format, constant dummy key, no expected text passed to OCR; not fresh PDF alignment or grading accuracy',
        models={}, fields=[])
    candidates = {}
    for name, model_root in (('baseline', args.baseline), ('candidate', args.candidate)):
        print(name, flush=True)
        result = recognize(folder, args.output / name, engine=CachedEngine(base, NumericOCR(model_root), cache), answer_key=key)
        predictions = {f['id']: f['candidate'] for p in result['pages'] for f in p['fields']}
        candidates[name] = predictions
        metrics = {}
        for split in ('validation', 'test'):
            for kind in ('nonempty', 'blank'):
                identifiers = [i for i, r in references.items() if r['split'] == split and bool(r['text']) == (kind == 'nonempty')]
                correct = sum(predictions[i] == references[i]['text'] for i in identifiers)
                metrics[split + '_' + kind] = dict(total=len(identifiers), correct=correct, accuracy=correct/len(identifiers) if identifiers else None)
        report['models'][name] = dict(path=str(model_root), svm_sha256=digest(model_root/'digits_svm.xml'),
                                    neighbors_sha256=digest(model_root/'digits_neighbors.npz'), metrics=metrics)
    for identifier, row in references.items():
        old, new = candidates['baseline'][identifier], candidates['candidate'][identifier]
        if old != new:
            report['fields'].append(dict(id=row['id'], split=row['split'], expected=row['text'], baseline=old, candidate=new,
                                         improved=new == row['text'], regressed=old == row['text']))
    report['changes'] = dict(improved=sum(r['improved'] for r in report['fields']), regressed=sum(r['regressed'] for r in report['fields']))
    (args.output/'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(models=report['models'], changes=report['changes']), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
