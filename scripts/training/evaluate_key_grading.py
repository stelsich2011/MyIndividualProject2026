"""End-to-end grading check against the real answer key.

Runs preparation -> recognition -> grading for pages that belong to a key
variant and compares the application verdict with the annotated answers.

The key may contain several variants. Each page is assigned to a variant by
matching its annotated answers against the accepted answers of every variant
(ground-truth labels are used only for the page -> variant mapping, never for
the recognition verdict). An explicit ``--variant-map`` overrides inference.

Validation/test pages form the holdout. Train pages are a functional check of
the same pipeline and are reported separately. The annotated replacement block
(``4=11`` per line) overrides the main answer for the truth value.

Examples::

    # Independent holdout: full_pdf2:009 -> variant 1, :024 -> variant 4.
    python scripts/training/evaluate_key_grading.py --pages 9,24

    # Full functional check on every full_pdf2 page.
    python scripts/training/evaluate_key_grading.py --pages 1,...,31 \
        --output data/processed/key_grading_all_20261204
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


def parse_variant_map(value):
    mapping = {}
    for part in value.split(','):
        if not part.strip():
            continue
        page, _, variant = part.partition(':')
        mapping[int(page)] = variant.strip()
    return mapping


ALPHABETIC = ('cyrillic', 'letters', 'letters_or_digits', 'cyrillic_digits')
DIGIT_LOOKALIKES = str.maketrans({'0': 'О', '3': 'З'})


def truth_value(text, task):
    """Canonical form used to decide whether the annotated answer is correct.

    Annotations record what a student wrote, including Latin lookalikes, the
    digit 3/0 instead of З/О and stray trailing punctuation. These are
    transcription conventions, not wrong answers, so they are normalised the
    same way for the label and for the key.
    """
    value = normalize(text)
    kind = (task.get('format') or {}).get('type', 'mixed')
    if kind in ALPHABETIC:
        value = russian(value)
        if any(character.isalpha() for character in value):
            value = value.translate(DIGIT_LOOKALIKES)
    return value.strip('.,;:-')


def field_map(page):
    return {field['name']: field for field in page.get('fields', [])}


def parse_replacements(text):
    """Parse the annotated replacement block: ``4=11\\n5=22112``."""
    result = {}
    for line in (text or '').splitlines():
        number, separator, value = line.partition('=')
        number = number.strip()
        if separator and number.isdecimal():
            result[number] = value.strip()
    return result


def matches_key(label, task):
    """Whether an annotated answer is accepted by the task key."""
    if label is None:
        return False
    value = truth_value(label, task)
    if format_error(value, task.get('format')):
        return False
    return any(value == truth_value(accepted, task)
               for accepted in task['accepted'])


def infer_variant(page_id, labels, key):
    scores = {}
    for variant, tasks in key['variants'].items():
        scores[variant] = sum(matches_key(labels.get(f'answer_{int(number):02}'), task)
                              for number, task in tasks.items())
    best = max(scores, key=scores.get)
    ordered = sorted(scores.values(), reverse=True)
    unique = len(ordered) == 1 or ordered[0] > ordered[1]
    return best, scores, unique


def markdown(report):
    summary = report['summary']
    holdout = report.get('holdout') or {}
    lines = [
        '# Проверка начисления баллов по действительным ключам',
        '',
        f"Ключ: `{report['key']}`, SHA-256 `{report['key_sha256']}`.",
        f"Предмет: {report['subject']}, варианты: "
        f"{', '.join(report['variants'])}.",
        f"Эталоны: `data/processed/handwriting/annotations.jsonl`, "
        f"SHA-256 `{report['annotations_sha256']}`.",
        '',
        '## Метод',
        '',
        'Вариант страницы определяется по совпадению размеченных ответов с '
        'вариантами ключа. Разметка используется только для привязки страницы '
        'к варианту, вердикт приложения с ней не смешивается. '
        'Страницы validation/test образуют независимый holdout.',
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
    ]
    if holdout:
        lines += [
            '## Holdout (validation/test)',
            '',
            '| Показатель | Значение |',
            '| --- | ---: |',
            f"| Страниц | {holdout['pages']} |",
            f"| Заданий | {holdout['tasks']} |",
            f"| Автоматически обработано | {holdout['automatic']} ({holdout['auto_coverage']:.1%}) |",
            f"| Точность автоматических вердиктов | {holdout['auto_verdict_accuracy']:.2%} |",
            f"| Ложноположительные | {holdout['false_positive']} |",
            f"| Ложноотрицательные | {holdout['false_negative']} |",
            f"| Начислено / истинно на автоматических | {holdout['awarded_points']} / {holdout['truth_points_automatic']} |",
            '',
        ]
    lines += [
        '## Страницы',
        '',
        '| Страница | Вариант | Часть | Статус | Авто | Истина |',
        '| --- | ---: | --- | --- | ---: | ---: |',
    ]
    for page in report['pages']:
        automatic = sum(row['automatic'] for row in page['rows'])
        lines.append(f"| {page['page_id']} | {page['variant']} | {page['split']} | "
                     f"{page['grading']['status']} | "
                     f"{automatic}/{len(page['rows'])} | "
                     f"{page['truth_points']}/{page['maximum']} |")
    lines += ['', '## Расхождения автоматических вердиктов', '',
              '| Страница | Задание | Эталон | Распознано | Вердикт |',
              '| --- | ---: | --- | --- | --- |']
    for page in report['pages']:
        for row in page['rows']:
            if not row['automatic'] or row['truth_correct'] is None:
                continue
            expected = row['truth_correct']
            awarded = row['points'] == row['maximum']
            if expected != awarded:
                lines.append(f"| {page['page_id']} | {row['number']} | "
                             f"{row['label']} | {row['answer']} | {row['status']} |")
    return '\n'.join(lines) + '\n'


def metrics(pages):
    automatic = [row for page in pages for row in page['rows'] if row['automatic']]
    review = [row for page in pages for row in page['rows'] if not row['automatic']]
    known = [row for row in automatic if row['truth_correct'] is not None]
    true_positive = sum(row['truth_correct'] and row['points'] == row['maximum'] for row in known)
    false_positive = sum(row['truth_correct'] is False and row['points'] == row['maximum'] for row in known)
    true_negative = sum(row['truth_correct'] is False and row['points'] == 0 for row in known)
    false_negative = sum(row['truth_correct'] is True and row['points'] == 0 for row in known)
    partial = sum(row['points'] not in (0, row['maximum']) for row in known)
    total = sum(len(page['rows']) for page in pages)
    return {
        'pages': len(pages),
        'tasks': total,
        'automatic': len(automatic),
        'review': len(review),
        'auto_coverage': round(len(automatic) / total, 4) if total else None,
        'auto_known': len(known),
        'true_positive': true_positive,
        'false_positive': false_positive,
        'true_negative': true_negative,
        'false_negative': false_negative,
        'partial': partial,
        'auto_verdict_accuracy': round((true_positive + true_negative) / len(known), 4) if known else None,
        'false_positive_rate': round(false_positive / len(known), 4) if known else None,
        'awarded_points': sum(row['points'] or 0 for row in automatic),
        'awarded_maximum': sum(row['maximum'] for row in automatic),
        'truth_points_automatic': sum((1 if row['truth_correct'] else 0) for row in automatic),
        'truth_points_total': sum((row['maximum'] if row['truth_correct'] else 0)
                                  for page in pages for row in page['rows']),
        'all_maximum': sum(page['maximum'] for page in pages),
        'review_task_statuses': dict(Counter(row['status'] for row in review)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', type=Path, default=Path('keys_var4.json'))
    parser.add_argument('--pdf', default='full_pdf2.pdf')
    parser.add_argument('--pages', default='9,24')
    parser.add_argument('--variant-map', default='',
                        help='Explicit page:variant pairs, e.g. "9:1,24:4".')
    parser.add_argument('--output', type=Path,
                        default=Path('data/processed/key_grading_holdout_20261204'))
    parser.add_argument('--reuse', action='store_true', default=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    key = load_key(args.key)
    annotations_path = root / 'data/processed/handwriting/annotations.jsonl'
    annotations = [json.loads(line) for line in
                   annotations_path.read_text(encoding='utf-8').splitlines()]
    labels = {}
    splits = {}
    replacements = {}
    for row in annotations:
        if row.get('pdf') != args.pdf:
            continue
        if row['field'] == 'replacements':
            replacements[row['page_id']] = parse_replacements(row.get('text'))
        elif row['field'].startswith('answer_'):
            labels.setdefault(row['page_id'], {})[row['field']] = row.get('text') or ''
        else:
            continue
        splits[row['page_id']] = row.get('split')

    explicit = parse_variant_map(args.variant_map)
    args.output.mkdir(parents=True, exist_ok=True)
    engine = LocalOCR()
    pages = []
    for number in parse_pages(args.pages):
        page_id = f"{Path(args.pdf).stem}:{number:03}"
        page_labels = labels.get(page_id, {})
        inferred, scores, unique = infer_variant(page_id, page_labels, key)
        variant = explicit.get(number) or inferred
        if not unique and number not in explicit:
            raise SystemExit(f'Неоднозначный вариант для {page_id}: {scores}')
        modal = key['variants'][variant]
        prepared = args.output / f"page_{number:03}" / 'prepared'
        recognized = args.output / f"page_{number:03}" / 'ocr'
        if not (prepared / 'manifest.json').is_file():
            prepare(root / 'data/raw' / args.pdf, prepared, [number])
        if args.reuse and (recognized / 'recognition.json').is_file():
            data = json.loads((recognized / 'recognition.json').read_text(encoding='utf-8'))
        else:
            data = recognize(prepared, recognized, engine=engine, answer_key=key)
        data['pages'][0]['variant'] = variant
        graded = grade_data(data, key)['pages'][0]['grading']
        fields = field_map(data['pages'][0])
        rows = []
        for number_text, task in sorted(modal.items(), key=lambda item: int(item[0])):
            task_number = int(number_text)
            name = f'answer_{task_number:02}'
            main_label = page_labels.get(name)
            replacement = (replacements.get(page_id) or {}).get(number_text)
            label = replacement if replacement is not None else main_label
            expected = matches_key(label, task) if label is not None else None
            result = next(item for item in graded['tasks'] if item['number'] == task_number)
            reviewed = result['answer'] is None or result['points'] is None
            field = fields.get(name) or {}
            rows.append({
                'number': task_number,
                'label': label,
                'main_label': main_label,
                'replacement': replacement,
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
        pages.append({'page': number, 'page_id': page_id, 'variant': variant,
                      'split': splits.get(page_id),
                      'variant_scores': scores,
                      'grading': {k: graded[k] for k in
                                  ('variant', 'total', 'provisional', 'maximum', 'status', 'grade')},
                      'rows': rows,
                      'truth_points': sum((task['points'] if row['truth_correct'] else 0)
                                          for row in rows for task in [modal[str(row['number'])]]),
                      'maximum': sum(task['points'] for task in modal.values())})

    summary = metrics(pages)
    holdout_pages = [page for page in pages if page['split'] in ('validation', 'test')]
    report = {
        'key': str(args.key),
        'key_sha256': hashlib.sha256(args.key.read_bytes()).hexdigest(),
        'annotations_sha256': hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        'key_title': key.get('title'),
        'subject': key.get('subject'),
        'variants': list(key['variants']),
        'pdf': args.pdf,
        'pages': pages,
        'holdout': metrics(holdout_pages) if holdout_pages else None,
        'summary': summary,
    }
    (args.output / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    print(json.dumps({'summary': summary, 'holdout': report['holdout']},
                     ensure_ascii=False, indent=2))
    for page in pages:
        print(page['page_id'], 'variant', page['variant'], page['split'],
              page['grading']['status'],
              f"auto={sum(row['automatic'] for row in page['rows'])}/{len(page['rows'])}",
              f"truth={page['truth_points']}/{page['maximum']}")


if __name__ == '__main__':
    main()
