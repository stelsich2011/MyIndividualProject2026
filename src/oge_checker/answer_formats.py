import re


TYPES = {
    'mixed': 'Любые символы', 'digits': 'Только цифры (0–9)',
    'integer': 'Целое число со знаком', 'decimal': 'Число с дробной частью',
    'cyrillic': 'Только кириллица', 'latin': 'Только латиница', 'letters': 'Только буквы',
    'cyrillic_digits': 'Кириллица и цифры', 'latin_digits': 'Латиница и цифры',
    'letters_or_digits': 'Буквы или цифры',
}
EXAMPLES = {
    'mixed': 'Любой ответ: 12, АБ, H2O, 1/2', 'digits': 'Например: 007, 1234. Без знака и запятой.',
    'integer': 'Например: 12, -7. Без дробной части.', 'decimal': 'Например: 12, -0,5, 3.14.',
    'cyrillic': 'Например: СЛОВО, АБВ. Включая Ё.', 'latin': 'Например: ABC, NaCl.',
    'letters': 'Кириллица и латиница, без цифр.', 'cyrillic_digits': 'Например: А12, 9Б. Без латиницы.',
    'latin_digits': 'Например: H2O, A12. Без кириллицы.',
    'letters_or_digits': 'Либо только буквы, либо последовательность цифр. Без смешивания и лишних символов.',
}
PATTERNS = {
    'digits': r'[0-9]+', 'integer': r'-?[0-9]+',
    'decimal': r'-?[0-9]+(?:[,.][0-9]+)?',
    'cyrillic': r'[А-Яа-яЁё]+', 'latin': r'[A-Za-z]+',
    'letters': r'[A-Za-zА-Яа-яЁё]+',
    'cyrillic_digits': r'[А-Яа-яЁё0-9]+', 'latin_digits': r'[A-Za-z0-9]+',
    'letters_or_digits': r'(?:[A-Za-zА-Яа-яЁё]+|[0-9]+)',
}


def field_format(name, key=None, variant=None, template_subject='math'):
    if name in ('surname', 'first_name', 'patronymic'):
        return {'type': 'cyrillic', 'allow_hyphen': True}
    if name == 'class':
        return {'type': 'cyrillic_digits', 'max_length': 3}
    if not name.startswith('answer_'):
        return {}
    from .subjects import task_defaults
    key = key or {}
    variant = variant or key.get('default_variant')
    number = str(int(name[7:]))
    task = key.get('variants', {}).get(variant, {}).get(number, {})
    explicit = task.get('format', {})
    profile = key.get('subject') or template_subject
    from .subjects import subject
    result = task_defaults(profile, number)['format']
    legacy_type = subject(profile).get('previous_format_types', {}).get(number, result['type'])
    if explicit.get('manual') or ('manual' not in explicit and explicit.get('type', 'mixed') not in ('mixed', legacy_type, result['type'])):
        return dict(explicit)
    result.update({k: v for k, v in explicit.items() if k in ('min_length', 'max_length') and v})
    values = task.get('accepted', [])
    if result['type'] in ('letters_or_digits', 'letters') and values:
        choices = ('digits', 'cyrillic', 'latin', 'letters') if result['type'] == 'letters_or_digits' else ('cyrillic', 'latin', 'letters')
        for kind in choices:
            if all(value.strip() and not format_error(value, dict(result, type=kind)) for value in values):
                result['type'] = kind
                break
    return result


def validate_format(spec):
    if not isinstance(spec, dict) or spec.get('type', 'mixed') not in TYPES:
        raise ValueError('Неизвестный тип ответа')
    for name in ('min_length', 'max_length'):
        if type(spec.get(name, 0)) is not int or not 0 <= spec.get(name, 0) <= 256:
            raise ValueError('Длина ответа должна быть от 0 до 256')
    if spec.get('max_length') and spec.get('min_length', 0) > spec['max_length']:
        raise ValueError('Минимальная длина больше максимальной')
    return spec


def format_error(text, spec=None):
    spec = spec or {}
    value = ''.join(text.split()).replace('−', '-').replace('‑', '-').replace('–', '-')
    if not value:
        return ''
    kind = spec.get('type', 'mixed')
    pattern = r'[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*' if kind == 'cyrillic' and spec.get('allow_hyphen') else PATTERNS.get(kind)
    if spec.get('allow_hyphen') and kind in ('latin', 'letters', 'letters_or_digits'):
        letters = 'A-Za-z' if kind == 'latin' else 'A-Za-zА-Яа-яЁё'
        pattern = f'[{letters}]+(?:-[{letters}]+)*'
        if kind == 'letters_or_digits':
            pattern = f'(?:{pattern}|[0-9]+)'
    if pattern and not re.fullmatch(pattern, value):
        return f'Ожидается: {TYPES[kind]}'
    if len(value) < spec.get('min_length', 0):
        return f"Минимальная длина: {spec['min_length']}"
    if spec.get('max_length') and len(value) > spec['max_length']:
        return f"Максимальная длина: {spec['max_length']}"
    return ''


def read_for_format(engine, image, spec):
    reader = getattr(engine, 'read_formatted', None)
    return reader(image, spec) if spec and callable(reader) else engine.read(image)


def constrained_read(base, cleaned, spec, read, numeric=None, restricted=None, retry_empty=False):
    if not spec or not format_error(base, spec) and not (retry_empty and not base):
        return base
    import cv2
    from collections import Counter
    values = []
    for image in (cleaned, cv2.resize(cleaned, None, fx=.7, fy=1),
                  cv2.erode(cleaned, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))):
        try:
            raw, _ = read(image)
        except Exception:
            continue
        value = ''.join(raw.split()).replace('−', '-')
        if spec.get('type') in ('cyrillic', 'cyrillic_digits'):
            from .personal import russian
            value = russian(value)
        if value and not format_error(value, spec):
            values.append(value)
    if numeric and spec.get('type') in ('digits', 'integer', 'decimal'):
        value = numeric.get('candidate', '')
        support = numeric.get('agreements', [])
        distances = numeric.get('distances', [])
        if value and len(support) == len(distances) == len(value) and all(a >= .8 and d <= 2 for a, d in zip(support, distances)) and not format_error(value, spec):
            values.append(value)
    if values:
        candidate, count = Counter(values).most_common(1)[0]
        if count >= 2 and len(set(values)) == 1:
            return candidate
    if restricted is not None:
        restricted_values = []
        for image in (cleaned, cv2.resize(cleaned, None, fx=.7, fy=1),
                      cv2.erode(cleaned, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))):
            try:
                raw, confidence = restricted(image, spec)
            except Exception:
                continue
            value = ''.join(raw.split()).replace('−', '-')
            if spec.get('type') in ('cyrillic', 'cyrillic_digits'):
                from .personal import russian
                value = russian(value)
            if value and confidence is not None and confidence >= .60 and not format_error(value, spec):
                restricted_values.append(value)
        if len(restricted_values) >= 2 and len(set(restricted_values)) == 1:
            return restricted_values[0]
    return base
