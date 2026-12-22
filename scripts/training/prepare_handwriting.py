import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from oge_checker.grid import refine_boxes, refine_recovered_boxes
from oge_checker.image_io import write_image
from oge_checker.pipeline import align_with_diagnostics
from oge_checker.recognize import LocalOCR, preprocess, normalize
from oge_checker.template import fields
from handwriting_data import assign_splits, digest, write_jsonl, read_jsonl, split_field


def legacy_labels():
    labels, heldout = {}, set()
    root = Path('data/processed')
    for name, protect in [('benchmark/transcription.json', False), ('accuracy_v2/transcription.json', True),
                          ('release_v050/validation/transcription.json', False)]:
        path = root / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        for page, values in data.get('answers', {}).items():
            for i, value in enumerate(values, 1):
                labels[(int(page), f'answer_{i:02}')] = (value, name)
            if protect or name.startswith('release_') and 47 <= int(page) <= 58:
                heldout.add(int(page))
        for page, values in data.get('personal', {}).items():
            for field, value in zip(('surname', 'first_name', 'patronymic', 'class'), values):
                labels[(int(page), field)] = (value, name)
        for identifier in data.get('exclusions', {}):
            page, field = identifier.split(':', 1)
            labels[(int(page), field)] = (None, name)
    path = root / 'recognition/corrections.json'
    if path.is_file():
        for row in json.loads(path.read_text(encoding='utf-8'))['fields']:
            if row.get('reviewed'):
                page, field = row['id'].split(':', 1)
                labels[(int(page), field)] = (row['corrected_text'], str(path))
    return labels, heldout


def main():
    parser = argparse.ArgumentParser(description='Вырезать все поля PDF, сохранить черновую OCR-разметку и импортировать проверенные расшифровки. Обучение не выполняется.')
    parser.add_argument('--raw', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/handwriting'))
    parser.add_argument('--manual', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    annotation_path = args.output / 'annotations.jsonl'
    old = {r['id']: r for r in read_jsonl(annotation_path)} if annotation_path.exists() else {}
    manual_path = args.manual or args.output / 'visual_labels.json'
    manual = json.loads(manual_path.read_text(encoding='utf-8')) if manual_path.is_file() else {}
    legacy, heldout = legacy_labels()
    ocr = LocalOCR(numeric=False)
    from rapidocr.ch_ppocr_rec import TextRecInput
    recognizer = ocr.engine._load_rec_model()
    recognizer.rec_batch_num = 12
    rows, pages = [], []
    for pdf in sorted(args.raw.glob('*.pdf')):
        source_hash = digest(pdf)
        doc = pymupdf.open(pdf)
        for number, page in enumerate(doc, 1):
            page_id = f'{pdf.stem}:{number:03}'
            saved_page = [r for r in old.values() if r['page_id'] == page_id]
            if saved_page:
                if any(r['source_sha256'] != source_hash for r in saved_page):
                    raise ValueError(f'Исходный PDF изменился: {pdf.name}. Используйте новую папку датасета.')
                rows.extend(saved_page)
                continue
            print(page_id, flush=True)
            pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
            image = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3), cv2.COLOR_RGB2BGR)
            page_hash = hashlib.sha256(image.tobytes()).hexdigest()
            folder = args.output / 'images' / pdf.stem / f'{number:03}'
            folder.mkdir(parents=True, exist_ok=True)
            info = manual.get('pages', {}).get(pdf.name, {}).get(str(number), {})
            try:
                aligned, _, diagnostic = align_with_diagnostics(image)
                refiner = refine_boxes if diagnostic['method'] == 'four_markers' else refine_recovered_boxes
                boxes, _ = refiner(aligned, fields())
            except (ValueError, OSError) as exc:
                write_image(folder / 'unaligned.png', image)
                pages.append(dict(page_id=page_id, error=str(exc)))
                for field in fields():
                    if field == 'barcode':
                        continue
                    rows.append(dict(id=page_id + ':' + field, page_id=page_id, pdf=pdf.name, page=number, field=field,
                        source_sha256=source_hash, duplicate_group=page_hash, writer_group=info.get('writer', page_id),
                        image=(folder / 'unaligned.png').relative_to(args.output).as_posix(), symbols=[],
                        text=None, proposal='', status='alignment_error', kind='block', reason=str(exc)))
                write_jsonl(annotation_path, rows)
                continue
            pending, page_rows = [], []
            for field, box in boxes.items():
                if field == 'barcode':
                    continue
                x1, y1, x2, y2 = box
                crop = aligned[y1:y2, x1:x2]
                target = folder / (field + '.png')
                write_image(target, crop)
                cleaned, blank = preprocess(crop)
                symbols = split_field(crop, field) if field != 'replacements' else []
                symbol_data = [dict(cell=int(s['cell']), box=[int(v) for v in s['box']], geometry=[float(v) for v in s['geometry']]) for s in symbols]
                row = dict(id=page_id + ':' + field, page_id=page_id, pdf=pdf.name, page=number, field=field,
                    source_sha256=source_hash, duplicate_group=page_hash, writer_group=info.get('writer', ''),
                    image=target.relative_to(args.output).as_posix(), symbols=symbol_data,
                    text='', proposal='', confidence=None, status='proposed', kind='block' if field == 'replacements' else 'line',
                    blank_candidate=blank, legacy_holdout=pdf.name == 'full_pdf.pdf' and number in heldout)
                page_rows.append(row)
                if field == 'replacements':
                    row.update(text=None, status='needs_review', reason='Блок замен: отдельная построчная разметка при наличии записей')
                elif not blank:
                    pending.append((row, cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)))
            if pending:
                result = recognizer(TextRecInput(img=[im for _, im in pending]))
                for (row, _), text, score in zip(pending, result.txts, result.scores):
                    row.update(text=normalize(text), proposal=normalize(text), confidence=float(score))
            for row in page_rows:
                field = row['field']
                if pdf.name == 'full_pdf.pdf' and (number, field) in legacy:
                    value, provenance = legacy[number, field]
                    row.update(text=value, status='legacy_reviewed' if value is not None else 'ambiguous', label_source=provenance)
                if field in info.get('fields', {}):
                    value = info['fields'][field]
                    row.update(text=value, status='visual' if value is not None else 'ambiguous', label_source=str(manual_path))
                if field.startswith('answer_') and 'answers' in info:
                    value = info['answers'][int(field[-2:]) - 1]
                    row.update(text=value, status='visual' if value is not None else 'ambiguous', label_source=str(manual_path))
                if row['text'] is not None and len(row['text']) != len(row['symbols']) and row['kind'] == 'line':
                    row['segmentation_issue'] = True
            if not info.get('writer'):
                person = ''.join(str(r.get('text') or r['proposal']) for r in page_rows if r['field'] in ('surname', 'first_name', 'patronymic'))
                person = ''.join(c for c in person.upper() if c.isalnum())
                writer = person if len(person) >= 8 else page_id
                for row in page_rows:
                    row['writer_group'] = writer
            rows.extend(page_rows)
            write_jsonl(annotation_path, rows)
        doc.close()
    writers = sorted({r['writer_group'] for r in rows}, key=len, reverse=True)
    aliases = {}
    for writer in writers:
        match = next((w for w in aliases.values() if SequenceMatcher(None, w, writer).ratio() >= .83), writer)
        aliases[writer] = match
    for row in rows:
        row['writer_group'] = aliases[row['writer_group']]
    assign_splits(rows)
    write_jsonl(annotation_path, rows)
    summary = dict(pages=len({r['page_id'] for r in rows}), fields=len(rows), statuses=dict(Counter(r['status'] for r in rows)),
        splits=dict(Counter(r['split'] for r in rows)), alignment_errors=pages,
        notice='proposed — автоматические догадки, не эталон; visual — визуальная разметка ассистента без независимой проверки учителем. Группы по ФИО являются приближением к автору почерка.')
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
