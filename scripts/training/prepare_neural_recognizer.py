import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from handwriting_data import VERIFIED, read_jsonl, safe_path, validate_rows
from oge_checker.image_io import read_image
from oge_checker.recognize import preprocess


def line_records(rows, root):
    for row in rows:
        if row.get('kind') == 'line':
            if row['status'] in VERIFIED and isinstance(row.get('text'), str):
                yield row, read_image(safe_path(root, row['image']))
        elif row.get('kind') == 'block' and row.get('replacement_reviewed'):
            block = read_image(safe_path(root, row['image']))
            height, width = block.shape[:2]
            entries = {(entry['row'], entry['side']): entry for entry in row['replacement_labels']}
            for position in range(3):
                y1 = round((position / 3 + .015) * height)
                y2 = round(((position + 1) / 3 - .012) * height)
                if position == 2:
                    y2 = min(y2, round(.95 * height))
                for side in range(2):
                    left = 0 if side == 0 else 470 / 911
                    boxes = dict(number=(left + .006, left + (.051 if side == 0 else .048)),
                                 answer=(left + .073, left + .488 if side == 0 else .998))
                    entry = entries.get((position, side), dict(number='', answer=''))
                    for kind, (x1, x2) in boxes.items():
                        if entry[kind] is None:
                            continue
                        field = f'replacement_{position}_{side}_{kind}'
                        child = dict(row, id=row['id'] + ':' + field, field=field, text=entry[kind], status='visual')
                        yield child, block[y1:y2, round(x1 * width):round(x2 * width)]


def main():
    parser = argparse.ArgumentParser(description='Prepare verified line crops for a separate neural OCR experiment.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new output directory to preserve previous experiments')
    rows = read_jsonl(args.dataset)
    validate_rows(rows)
    pending = [row['id'] for row in rows if row['status'] in {'proposed', 'needs_review'}]
    if pending:
        raise ValueError(f'Complete annotation review before training: {len(pending)} pending fields')
    selected, images = [], []
    for row, crop in line_records(rows, args.dataset.parent):
        image, _ = preprocess(crop)
        width = min(320, max(1, int(np.ceil(image.shape[1] * 48 / image.shape[0]))))
        resized = cv2.resize(image, (width, 48))
        canvas = np.full((48, 320), 128, dtype=np.uint8)
        canvas[:, :width] = resized
        images.append(np.repeat(canvas[None], 3, axis=0))
        selected.append({key: row[key] for key in ('id', 'field', 'text', 'split', 'group', 'status')})
    if not images:
        raise ValueError('No verified images')
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / 'images.npz', images=np.stack(images))
    (args.output / 'labels.json').write_text(json.dumps(selected, ensure_ascii=False), encoding='utf-8')
    (args.output / 'annotations_snapshot.jsonl').write_bytes(args.dataset.read_bytes())
    metadata = dict(dataset=str(args.dataset.resolve()), dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                    count=len(selected), splits=dict(Counter(row['split'] for row in selected)),
                    statuses=dict(Counter(row['status'] for row in selected)),
                    preprocessing='oge_checker.recognize.preprocess; BGR grayscale; 3x48x320; aspect-preserving; neutral right padding')
    page_splits = {split: len({row['page_id'] for row in rows if row['split'] == split})
                   for split in ('train', 'validation', 'test')}
    metadata.update(page_splits=page_splits,
                    control_fraction=(page_splits['validation'] + page_splits['test']) / sum(page_splits.values()),
                    replacement_lines=sum(row['field'].startswith('replacement_') for row in selected),
                    excluded_fields=[dict(id=row['id'], status=row['status'],
                        reason=row.get('exclusion_reason', 'Неразборчивая или исправленная запись; надёжная расшифровка отсутствует'))
                        for row in rows if row['status'] not in VERIFIED])
    metadata['review_issues'] = metadata.pop('excluded_fields')
    line_ids = {row['id'] for row in rows if row['kind'] == 'line'}
    excluded = [issue for issue in metadata['review_issues'] if issue['id'] in line_ids]
    for row in rows:
        if row.get('replacement_reviewed'):
            for entry in row['replacement_labels']:
                for kind in ('number', 'answer'):
                    if entry[kind] is None:
                        excluded.append(dict(id=f"{row['id']}:replacement_{entry['row']}_{entry['side']}_{kind}",
                                             status='ambiguous', reason='Неразборчивое поле блока замен'))
    metadata['excluded_fields'] = excluded
    (args.output / 'dataset.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in metadata.items() if key not in {'excluded_fields', 'review_issues'}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
