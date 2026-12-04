"""End-to-end grading check against the real answer key.

Runs preparation -> recognition -> grading for pages that belong to a key
variant and compares the application verdict with the annotated answers.

The page list is explicit. Pages 002/012/014/015/016/018/026/029 of
full_pdf2.pdf give the same key variant (variant 3); no validation or test
page belongs to that variant, so this is a functional check, not an
independent holdout.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from oge_checker.answer_formats import format_error
from oge_checker.grading import grade_data, task_points
from oge_checker.keys import load_key
from oge_checker.personal import russian
from oge_checker.pipeline import prepare
from oge_checker.recognize import normalize, recognize, LocalOCR


def parse_pages(value):
    return [int(part) for part in value.split(',') if part.strip()]


def truth_value(text, task):
    value = normalize(text)
    kind = (task.get('format') or {}).get('type', 'mixed')
    if kind in ('cyrillic', 'letters', 'letters_or_digits', 'cyrillic_digits'):
        value = russian(value)
    return value


def field_map(page):
    return {field['name']: field for field in page.get('fields', [])}


def markdown(report):
    summary = report['summary']
    lines = [
        '# Проверка начисления баллов по действительному ключу',
        '',
        f"Ключ: `{report['key']}`, SHA-256 `{report['key_sha256']}`.",
        f"Предмет: {report['subject']}, вариант {report['variant']}.",
        f"Эталоны: `data/processed/handwriting/annotations.jsonl`, "
        f"SHA-256 `{report['annotations_sha256']}`.",
        '',
        '## Ограничение',
        '',
        'Все страницы, относящиеся к варианту ключа, входят в train-часть '
        'исследовательского набора. Независимого validation/test для этого '
        'варианта нет, поэтому результат ниже — функциональная проверка '
        'сквозного начисления баллов, а не независимый holdout.',
        '',
        '## Итог',
        '',
        '| Показатель | Значение |',
        '| --- | ---: |',
        f"| Страниц | {summary['pages']} |",
        f"| Проверяемых заданий | {summary['tasks']} |",
        f"| Автоматически обработано | {summary['automatic']} ({summary['auto_coverage']:.1%}) |",
        f"| Отправлено на ручную проверку | {summary['review']} |",
        f"| Точность автоматических вердиктов | {summary['auto_verdict_accuracy']:.2%} |",
        f"| Ложноположительные (сказано «верно», ответ неверен) | {summary['false_positive']} ({summary['false_positive_rate']:.2%}) |",
        f"| Ложноотрицательные (сказано «неверно», ответ верен) | {summary['false_negative']} |",
        f"| Начислено автоматически | {summary['awarded_points']} из {summary['awarded_maximum']} |",
        f"| Истинные баллы на автоматических заданиях | {summary['truth_points_automatic']} |",
        f"| Истинные баллы по всем заданиям | {summary['truth_points_total']} из {summary['all_maximum']} |",
        '',
        '## Страницы',
        '',
        '| Страница | Статус | Авто | Истина |',
        '| --- | --- | ---: | ---: |',
    ]
    for page in report['pages']:
        automatic = sum(row['automatic'] for row in page['rows'])
        lines.append(f"| {page['page_id']} | {page['grading']['status']} | "
                     f"{automatic}/{len(page['rows'])} | "
                     f"{page['truth_points']}/{page['maximum']} |")
    lines += ['', '## Расхождения автоматических вердиктов', '',
              '| Страница | Задание | Эталон | Распознано | Вердикт |', '| --- | ---: | --- | --- | --- |']
    for page in report['pages']:
        for row in page['rows']:
            if not row['automatic'] or row['truth_correct'] is None:
                continue
            if (row['truth_correct'] and row['points'] == 0) or (row['truth_correct'] is False and row['points'] == row['maximum']):
                lines.append(f"| {page['page_id']} | {row['number']} | {row['label']} | "
                             f"{row['answer']} | {row['status']} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', type=Path, default=Path('keys.json'))
    parser.add_argument('--pdf', default='full_pdf2.pdf')
    parser.add_argument('--pages', default='2,12,14,15,16,18,26,29')
    parser.add_argument('--output', type=Path,
                        default=Path('data/processed/key_grading_20261204'))
    parser.add_argument('--reuse', action='store_true', default=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    key = load_key(args.key)
    variant = key.get('default_variant') or next(iter(key['variants']))
    tasks = key['variants'][variant]
    annotations_path = root / 'data/processed/handwriting/annotations.jsonl'
    annotations = [json.loads(line) for line in
                   annotations_path.read_text(encoding='utf-8').splitlines()]
    labels = {}
    for row in annotations:
        if row.get('pdf') != args.pdf or not row['field'].startswith('answer_'):
            continue
        labels.setdefault(row['page_id'], {})[row['field']] = row.get('text') or ''

    args.output.mkdir(parents=True, exist_ok=True)
    engine = LocalOCR()
    pages = []
    for number in parse_pages(args.pages):
        page_id = f"{Path(args.pdf).stem}:{number:03}"
        prepared = args.output / f"page_{number:03}" / 'prepared'
        recognized = args.output / f"page_{number:03}" / 'ocr'
        if not (prepared / 'manifest.json').is_file():
            prepare(root / 'data/raw' / args.pdf, prepared, [number])
        if args.reuse and (recognized / 'recognition.json').is_file():
            data = json.loads((recognized / 'recognition.json').read_text(encoding='utf-8'))
        else:
            data = recognize(prepared, recognized, engine=engine, answer_key=key)
        graded = grade_data(data, key)['pages'][0]['grading']
        fields = field_map(data['pages'][0])
        rows = []
        for number_text, task in sorted(tasks.items(), key=lambda item: int(item[0])):
            number = int(number_text)
            name = f'answer_{number:02}'
            label = labels.get(page_id, {}).get(name)
            if label is not None and not format_error(truth_value(label, task), task.get('format')):
                expected = task_points(truth_value(label, task), task)
                expected = expected == task['points']
            else:
                expected = None
            result = next(item for item in graded['tasks'] if item['number'] == number)
            reviewed = result['answer'] is None or result['points'] is None
            field = fields.get(name) or {}
            rows.append({
                'number': number,
                'label': label,
                'answer': result['answer'],
                'status': result['status'],
                'points': result['points'],
                'maximum': result['maximum'],
                'automatic': not reviewed,
                'truth_correct': expected,
                'candidate': field.get('candidate'),
                'transcription': field.get('transcription'),
                'confidence': field.get('confidence'),
            })
        pages.append({'page': number, 'page_id': page_id,
                      'grading': {k: graded[k] for k in
                                  ('variant', 'total', 'provisional', 'maximum', 'status', 'grade')},
                      'rows': rows,
                      'truth_points': sum(
                          (task['points'] if row['truth_correct'] else 0)
                          for row in rows for task in [tasks[str(row['number'])]]),
                      'maximum': sum(task['points'] for task in tasks.values())})

    automatic = [row for page in pages for row in page['rows'] if row['automatic']]
    review = [row for page in pages for row in page['rows'] if not row['automatic']]
    known = [row for row in automatic if row['truth_correct'] is not None]
    true_positive = sum(row['truth_correct'] and row['points'] == row['maximum'] for row in known)
    false_positive = sum(row['truth_correct'] is False and row['points'] == row['maximum'] for row in known)
    true_negative = sum(row['truth_correct'] is False and row['points'] == 0 for row in known)
    false_negative = sum(row['truth_correct'] is True and row['points'] == 0 for row in known)
    partial = sum(row['points'] not in (0, row['maximum']) for row in known)
    auto_points = sum(row['points'] or 0 for row in automatic)
    auto_maximum = sum(row['maximum'] for row in automatic)
    truth_auto = sum((task['points'] if row['truth_correct'] else 0)
                     for row in automatic for task in [tasks[str(row['number'])]])
    truth_total = sum((task['points'] if row['truth_correct'] else 0)
                      for row in automatic + review for task in [tasks[str(row['number'])]])
    report = {
        'key': str(args.key),
        'key_sha256': hashlib.sha256(args.key.read_bytes()).hexdigest(),
        'annotations_sha256': hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        'key_title': key.get('title'),
        'subject': key.get('subject'),
        'variant': variant,
        'pdf': args.pdf,
        'pages': pages,
        'summary': {
            'pages': len(pages),
            'tasks': len(pages) * len(tasks),
            'automatic': len(automatic),
            'review': len(review),
            'auto_coverage': round(len(automatic) / (len(pages) * len(tasks)), 4),
            'auto_known': len(known),
            'true_positive': true_positive,
            'false_positive': false_positive,
            'true_negative': true_negative,
            'false_negative': false_negative,
            'partial': partial,
            'auto_verdict_accuracy': round((true_positive + true_negative) / len(known), 4) if known else None,
            'false_positive_rate': round(false_positive / len(known), 4) if known else None,
            'awarded_points': auto_points,
            'awarded_maximum': auto_maximum,
            'truth_points_automatic': truth_auto,
            'truth_points_total': truth_total,
            'score_inflation': auto_points - truth_auto,
            'all_maximum': sum(page['maximum'] for page in pages),
            'review_task_statuses': dict(Counter(row['status'] for row in review)),
        },
    }
    (args.output / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))
    for page in pages:
        print(page['page_id'], page['grading']['status'],
              f"auto={sum(row['automatic'] for row in page['rows'])}/{len(page['rows'])}",
              f"truth={page['truth_points']}/{page['maximum']}")


if __name__ == '__main__':
    main()
