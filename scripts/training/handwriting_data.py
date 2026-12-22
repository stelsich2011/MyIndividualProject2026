import hashlib
import json
from pathlib import Path
import random
import re

import cv2
import numpy as np

from oge_checker.digits import features, split_symbols
from oge_checker.image_io import read_image


VERIFIED = {'visual', 'legacy_reviewed', 'reviewed'}


def split_field(image, field):
    if field not in {'surname', 'first_name', 'patronymic', 'class'}:
        return split_symbols(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    columns = 3 if field == 'class' else 32
    pitch = gray.shape[1] / columns
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    groups = {}
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 12 or (w <= 6 and h <= 7):
            continue
        cell = max(0, int(centers[index][0] / pitch))
        groups.setdefault(cell, []).append((index, x, y, w, h))
    result = []
    for cell, shapes in sorted(groups.items()):
        x1, y1 = min(s[1] for s in shapes), min(s[2] for s in shapes)
        x2, y2 = max(s[1]+s[3] for s in shapes), max(s[2]+s[4] for s in shapes)
        patch = np.isin(labels[y1:y2, x1:x2], [s[0] for s in shapes]).astype(np.uint8) * 255
        result.append(dict(cell=cell, box=[x1, y1, x2-x1, y2-y1], image=patch))
    maximum = max((s['box'][3] for s in result), default=1)
    top = min((s['box'][1] for s in result if s['box'][3] >= .65 * maximum), default=0)
    for symbol in result:
        symbol['geometry'] = [symbol['box'][3] / maximum, (symbol['box'][1] - top) / maximum]
    return result


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe_path(root, value):
    path = (Path(root) / value).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError(f'Недоступный файл датасета: {value}')
    return path


def assign_splits(rows, seed=42, control_fraction=.15, test_fraction=.10):
    if not 0 < test_fraction < control_fraction < 1:
        raise ValueError('Нужно 0 < test_fraction < control_fraction < 1')
    parents = {}

    def find(value):
        parents.setdefault(value, value)
        if parents[value] != value:
            parents[value] = find(parents[value])
        return parents[value]

    def union(a, b):
        parents[find(a)] = find(b)

    for row in rows:
        page = row['page_id']
        union(page, 'writer:' + row['writer_group'])
        union(page, 'duplicate:' + row['duplicate_group'])
    groups = sorted({find(row['page_id']) for row in rows})
    random.Random(seed).shuffle(groups)
    protected = {find(r['page_id']) for r in rows if r.get('legacy_holdout')}
    pages = {}
    for row in rows:
        pages.setdefault(find(row['page_id']), set()).add(row['page_id'])
    sizes = {group: len(value) for group, value in pages.items()}
    total = sum(sizes.values())

    def choose(candidates, target):
        reachable = {0: ()}
        for group in candidates:
            for count, selected in list(reachable.items()):
                value = count + sizes[group]
                if value <= target and value not in reachable:
                    reachable[value] = selected + (group,)
        return set(reachable[max(reachable)])

    test = set(protected)
    target_test = max(1, round(total * test_fraction))
    test.update(choose([g for g in groups if g not in test], max(0, target_test - sum(sizes[g] for g in test))))
    target_control = max(2, int(total * control_fraction))
    available = [g for g in groups if g not in test]
    val = choose(available, max(1, target_control - sum(sizes[g] for g in test)))
    if not val and len(available) > 1:
        val.add(min(available, key=sizes.get))
    for row in rows:
        group = find(row['page_id'])
        row['group'] = hashlib.sha256(group.encode()).hexdigest()[:16]
        row['split'] = 'test' if group in test else 'validation' if group in val else 'train'


def validate_rows(rows):
    ids, pages, writers, duplicates = set(), {}, {}, {}
    for row in rows:
        if row['status'] not in VERIFIED | {'proposed', 'ambiguous', 'needs_review', 'alignment_error'}:
            raise ValueError('Неизвестный статус разметки: ' + row['id'])
        if row['id'] in ids:
            raise ValueError('Повторный идентификатор: ' + row['id'])
        ids.add(row['id'])
        if row['split'] not in {'train', 'validation', 'test'}:
            raise ValueError('Неизвестная часть датасета')
        for table, value in ((pages, row['page_id']), (writers, row['writer_group']), (duplicates, row['duplicate_group'])):
            if value in table and table[value] != row['split']:
                raise ValueError('Утечка между частями датасета: ' + value)
            table[value] = row['split']
        if row['status'] in VERIFIED and not isinstance(row.get('text'), str):
            raise ValueError('У проверенной записи нет дословной расшифровки: ' + row['id'])
        cells = row.get('cells')
        if cells is not None:
            if not isinstance(cells, list) or len(cells) != len(row['symbols']) or any(c is not None and (not isinstance(c, str) or len(c) != 1) for c in cells):
                raise ValueError('Неверная разметка отдельных символов: ' + row['id'])


def samples(rows, root, alphabet, include_proposed=False):
    alphabets = {'numeric': '0123456789,-', 'cyrillic': ''.join(chr(c) for c in range(ord('А'), ord('я')+1)) + 'Ёё-',
                 'latin': 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-'}
    allowed = set(alphabets[alphabet]) if alphabet in alphabets else None
    for row in rows:
        if row['status'] not in VERIFIED and not (include_proposed and row['status'] == 'proposed'):
            continue
        text = row.get('text')
        if not isinstance(text, str) or not text or row.get('kind') == 'block':
            continue
        if row.get('cells') is not None:
            labels = row['cells']
        elif len(text) == len(row['symbols']) and not re.search(r'\s', text):
            labels = list(text)
        else:
            continue
        image = read_image(safe_path(root, row['image']))
        current = {tuple(s['box']): s for s in split_field(image, row['field'])}
        for label, symbol in zip(labels, row['symbols']):
            if label is None or (allowed is not None and label not in allowed):
                continue
            x, y, w, h = symbol['box']
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > image.shape[1] or y + h > image.shape[0]:
                raise ValueError('Символ выходит за границы поля: ' + row['id'])
            if tuple(symbol['box']) not in current:
                raise ValueError('Нарезка изменилась; переподготовьте поле: ' + row['id'])
            patch = current[tuple(symbol['box'])]['image']
            yield dict(x=features(patch, symbol['geometry']), label=label, split=row['split'],
                       group=row['group'], field=row['id'], status=row['status'])
