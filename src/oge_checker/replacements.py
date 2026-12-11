
import cv2
import numpy as np

from .decimal_mark import restore_decimal
from .geometry import restore_strokes


AMBIGUOUS_DIGITS = {frozenset('56'), frozenset('38'), frozenset('17')}


def preprocess_number(image):
    """Preprocess a replacement-number crop without dropping thin stroke fragments.

    The shared ``preprocess`` removes every small component, which can erase thin
    strokes of a handwritten digit and make a confident but wrong reading such as
    ``5 -> 6``.  Here the largest component (the digit itself) is kept together
    with nearby fragments and other substantial strokes, while isolated speckles
    and printed grid dots are ignored.  A smaller padding than the shared
    preprocessor also gives the recognizer a cleaner crop.
    """
    if image is None or image.size == 0:
        raise ValueError('Пустое изображение поля')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1 or stats[1:, cv2.CC_STAT_AREA].max(initial=0) < 6:
        return np.full((48, 48), 255, dtype=np.uint8), True

    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x0, y0, width0, height0 = stats[main, :4]
    margin = 4
    keep = np.zeros(count, dtype=np.uint8)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        near = (x + width >= x0 - margin and x <= x0 + width0 + margin and
                y + height >= y0 - margin and y <= y0 + height0 + margin)
        if index == main or near or (width >= 5 and height >= 6) or area >= 12:
            keep[index] = 1

    cleaned = keep[labels] * 255
    points = cv2.findNonZero(cleaned)
    if points is None:
        return np.full((48, 48), 255, dtype=np.uint8), True
    x, y, width, height = cv2.boundingRect(points)
    cropped = 255 - cleaned[y:y + height, x:x + width]
    cropped = cv2.copyMakeBorder(cropped, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    scale = 56 / max(1, cropped.shape[0])
    resized = cv2.resize(cropped, (max(1, round(cropped.shape[1] * scale)), 56),
                         interpolation=cv2.INTER_CUBIC)
    return resized, False


def _normalize_number(text, image, normalize):
    value = normalize(text)
    value, _ = restore_strokes(value, image)
    return ''.join(ch for ch in value if ch.isdecimal())


def _valid_number(value, allowed_numbers):
    return value.isdecimal() and int(value) in allowed_numbers


def read_replacement_number(engine, number_crop, normalize, fallback_preprocess, allowed_numbers, number_preprocess=None):
    from .answer_formats import read_for_format

    spec = dict(type='digits', max_length=2)
    # Explicit number_preprocess means caller wants deterministic single-pass behavior (tests/compat).
    if number_preprocess is not None:
        passes = (('safe',) + number_preprocess(number_crop),)
    else:
        passes = (
            ('safe',) + preprocess_number(number_crop),
            ('fallback',) + fallback_preprocess(number_crop),
        )
    candidates = []
    seen = set()
    for name, image, empty in passes:
        if empty:
            candidates.append({'source': name, 'number': '', 'confidence': None, 'empty': True})
            continue
        raw, confidence = read_for_format(engine, image, spec)
        number = _normalize_number(raw, image, normalize)
        key = (name, number, confidence)
        if key in seen:
            continue
        seen.add(key)
        candidates.append({'source': name, 'number': number, 'confidence': confidence, 'empty': False})

    valid = [candidate for candidate in candidates
             if not candidate['empty'] and _valid_number(candidate['number'], allowed_numbers)]
    if not valid:
        raw = next((candidate['number'] for candidate in candidates if candidate.get('number')), '')
        return raw, None, 'invalid', candidates

    by_number = {}
    for candidate in valid:
        by_number.setdefault(candidate['number'], []).append(candidate)

    if len(by_number) == 1:
        number = next(iter(by_number))
        confidence = max((candidate['confidence'] for candidate in by_number[number]
                          if candidate['confidence'] is not None), default=None)
        status = 'ok' if confidence is not None else 'invalid'
        return number, confidence, status, candidates

    numbers = set(by_number)
    if len(numbers) == 2 and frozenset(numbers) in AMBIGUOUS_DIGITS:
        safe = [c for c in valid if c['source'] == 'safe']
        fallback = [c for c in valid if c['source'] == 'fallback']
        if len(safe) == 1 and len(fallback) == 1 and safe[0]['number'] != fallback[0]['number']:
            s_conf = safe[0]['confidence'] or 0.0
            f_conf = fallback[0]['confidence'] or 0.0
            # The safe crop preserves thin strokes.  If it is confident, trust it;
            # otherwise the two passes disagree and the number goes to review.
            if s_conf >= 0.90 and s_conf >= f_conf - 0.05:
                return safe[0]['number'], safe[0]['confidence'], 'ok', candidates
        return '', None, 'ambiguous', candidates

    # Prefer a candidate only when it is clearly stronger than alternatives.
    ranked = []
    for number, values in by_number.items():
        best = max((value['confidence'] for value in values if value['confidence'] is not None), default=-1.0)
        ranked.append((best, number))
    ranked.sort(reverse=True)
    best_score, best_number = ranked[0]
    second_score = ranked[1][0]
    if best_score >= 0.98 and best_score - second_score >= 0.08:
        return best_number, best_score, 'ok', candidates
    return '', None, 'ambiguous', candidates


def recognize_block(image, engine, preprocess, normalize, row_bounds=None, formats=None, allowed_numbers=None, number_preprocess=None):
    if image is None:
        return {}, ['Блок замен недоступен'], []
    height, width = image.shape[:2]
    entries, issues, grouped = [], [], {}
    allowed = {int(number) for number in (allowed_numbers or range(1, 20))}

    for row in range(3):
        for side in range(2):
            left = 0 if side == 0 else 470 / 911
            number_box = (left + .006, left + (.051 if side == 0 else .048))


            answer_box = (left + .073, left + .488) if side == 0 else (left + .073, .998)
            y1, y2 = round((row / 3 + .015) * height), round(((row + 1) / 3 - .012) * height)
            if row == 2:
                y2 = min(y2, round(.95 * height))
            if row_bounds is not None:
                y1,y2=row_bounds[side][row]
            def crop(box):
                return image[y1:y2, round(box[0] * width):round(box[1] * width)]
            try:
                number_crop, answer_crop = crop(number_box), crop(answer_box)
                if row_bounds is not None:
                    from .grid import clean_recovered_grid
                    number_crop, _ = clean_recovered_grid(number_crop)
                    answer_crop, _ = clean_recovered_grid(answer_crop)
                number_image, number_empty = preprocess_number(number_crop)
                answer_image, answer_empty = preprocess(answer_crop)
                if number_empty and answer_empty:
                    continue
                from .answer_formats import read_for_format
                number, number_score, number_status, number_candidates = ('', None, 'invalid', [])
                if not number_empty:
                    number, number_score, number_status, number_candidates = read_replacement_number(
                        engine, number_crop, normalize, preprocess, allowed,
                        number_preprocess=number_preprocess)
                if formats and not _valid_number(number, allowed):
                    entry = dict(row=row, side=side, number=number, text='',
                                 status='ocr_error', number_status=number_status)
                    if number_candidates:
                        entry['number_candidates'] = number_candidates
                    entries.append(entry)
                    if number_status == 'ambiguous':
                        issues.append(f'Неоднозначный номер замены (ряд {row + 1}, колонка {side + 1}); использован основной ответ')
                    else:
                        issues.append(f'Не удалось определить задание для замены: ряд {row + 1}, колонка {side + 1}')
                    continue
                spec = formats(int(number)) if formats else {}
                read = lambda crop: read_for_format(engine, crop, spec)
                raw_answer, score = ('', None) if answer_empty else read(answer_image)
                text = normalize(raw_answer)
                adjustments, decimals = [], []
                if spec.get('type', 'mixed') in ('digits', 'integer', 'decimal', 'mixed'):
                    text, adjustments = restore_strokes(text, answer_image)
                    text, decimals = restore_decimal(text, answer_image)
                item = {'row': row, 'side': side, 'number': number, 'text': text, 'confidence': score,
                        'number_confidence': number_score, 'number_status': number_status}
                if number_candidates:
                    item['number_candidates'] = number_candidates
                item['adjustments'] = adjustments + decimals
                entries.append(item)
                if not _valid_number(number, allowed) or answer_empty:
                    issues.append(f'Неоднозначная замена: ряд {row + 1}, колонка {side + 1}')
                    continue
                if number_score is None or number_score < .90:
                    issues.append(f'Неуверенный номер замены {number}; использован основной ответ')
                    continue
                if formats:
                    from .answer_formats import constrained_read, format_error
                    improved = constrained_read(text, answer_image, spec, read, retry_empty=not text and not answer_empty)
                    item.update(raw_text=raw_answer, text=improved, format_spec=spec)
                    if format_error(improved, spec):
                        item['rejected_candidate'] = improved
                        item['text'] = ''
                        item['status'] = 'format_error'
                        issues.append(f'Замена {number}: OCR не принят — {format_error(improved, spec)}')
                    elif not improved and not answer_empty:
                        item['status'] = 'ocr_error'
                        issues.append(f'Не удалось прочитать ответ замены {number} в заданном формате')
                if item.get('status') in ('format_error', 'ocr_error') or not item.get('text', ''):
                    continue
                grouped.setdefault(str(int(number)), []).append(item)
            except Exception as exc:
                issues.append(f'Ошибка чтения замены {row + 1}/{side + 1}: {exc}')
    changes = {}
    for number, values in grouped.items():
        if len({v['text'] for v in values}) == 1:
            changes[number] = values[-1]
        else:
            issues.append(f'Конфликт замен задания {number}; использован основной ответ')
    return changes, issues, entries
