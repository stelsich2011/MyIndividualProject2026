import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from oge_checker.image_io import read_image
from handwriting_data import assign_splits, read_jsonl, validate_rows, write_jsonl, split_field, safe_path


def main():
    parser = argparse.ArgumentParser(description='Применить визуальные расшифровки к датасету, сохранив последующие ручные правки.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--refresh-symbols', action='store_true')
    args = parser.parse_args()
    labels = args.labels or args.dataset.parent / 'visual_labels.json'
    manual = json.loads(labels.read_text(encoding='utf-8'))
    audit_path = args.audit or args.dataset.parent / 'visual_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.is_file() else {}
    rows = read_jsonl(args.dataset)
    for row in rows:
        if args.refresh_symbols and row['kind'] == 'line' and row['status'] != 'alignment_error':
            symbols = split_field(read_image(safe_path(args.dataset.parent, row['image'])), row['field'])
            row['symbols'] = [dict(cell=int(s['cell']), box=[int(v) for v in s['box']], geometry=[float(v) for v in s['geometry']]) for s in symbols]
        page = manual.get('pages', {}).get(row['pdf'], {}).get(str(row['page']), {})
        if row['status'] in {'reviewed', 'alignment_error'}:
            continue
        values = page.get('fields', {})
        if 'answers' in page:
            if len(page['answers']) != 19:
                raise ValueError('Нужно 19 ответов, включая пустые и null')
            values = dict(values) | {f'answer_{i:02}': value for i, value in enumerate(page['answers'], 1)}
        if row['field'] in values:
            value = values[row['field']]
            if value is not None and not isinstance(value, str):
                raise ValueError('Текст должен быть строкой или null')
            row.update(text=value, status='visual' if value is not None else 'ambiguous', label_source=str(labels))
            row['segmentation_issue'] = value is not None and len(value) != len(row['symbols'])
        if page.get('writer'):
            row['writer_group'] = page['writer']
        audited_page = audit.get(row['pdf'], {}).get(str(row['page']))
        if audited_page is not None and row['status'] == 'proposed':
            value = audited_page.get('overrides', {}).get(row['field'], row['text'])
            if value is not None and not isinstance(value, str):
                raise ValueError('Текст аудита должен быть строкой или null')
            row.update(text=value, status='visual' if value is not None else 'ambiguous', label_source=str(audit_path))
            row['segmentation_issue'] = value is not None and len(value) != len(row['symbols'])
    assign_splits(rows)
    validate_rows(rows)
    write_jsonl(args.dataset, rows)
    duplicates = defaultdict(set)
    for row in rows:
        duplicates[row['duplicate_group']].add(row['page_id'])
    summary = dict(pages=len({r['page_id'] for r in rows}), fields=len(rows),
        statuses=dict(Counter(r['status'] for r in rows)), splits=dict(Counter(r['split'] for r in rows)),
        exact_duplicates=[sorted(v) for v in duplicates.values() if len(v) > 1],
        segmentation_issues=sum(bool(r.get('segmentation_issue')) for r in rows),
        notice='proposed — автоматические догадки, не эталон; visual — визуальная разметка ассистента без независимой проверки учителем; legacy_reviewed — ранее сохранённая проверенная разметка. ФИО используются для приближённого разделения авторов.')
    (args.dataset.parent / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
