
import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .corrections import apply_corrections
from .decimal_mark import restore_decimal
from .geometry import restore_strokes
from .image_io import read_image, write_image
from .answer_formats import format_error as format_issue


RECOGNIZER_HEIGHT = 48
RECOGNIZER_MAX_WIDTH = 320
RECOGNIZER_PAD_VALUE = 255


def normalize(text):

    return ''.join(text.split()).replace('−', '-')


def preprocess(image, *, min_area=8, max_speck_width=3, max_speck_height=3, preserve_small_marks=True):
    if image is None or image.size == 0:
        raise ValueError('Пустое изображение поля')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.ones(count, dtype=np.uint8)
    keep[0] = 0
    comps = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        comps.append((index, x, y, width, height, area))

    def _is_tiny(w, h, area):
        return area <= 12 and w <= 4 and h <= 5 and max(w, h) <= 4

    if preserve_small_marks:
        # For answer/class fields: keep tiny marks near other ink (comma/minus/dot fragments),
        # but drop isolated speckles.
        main_boxes = [(x, y, w, h) for _, x, y, w, h, area in comps if not _is_tiny(w, h, area)]
        for index, x, y, width, height, area in comps:
            if not _is_tiny(width, height, area):
                continue
            near_other = False
            for mx, my, mw, mh in main_boxes:
                if (x + width >= mx - 6 and x <= mx + mw + 6 and
                        y + height >= my - 6 and y <= my + mh + 6):
                    near_other = True
                    break
            if not near_other:
                keep[index] = 0
    else:
        # For FIO: use conservative removal of small components to avoid noisy dots/strokes
        # that harm letter recognition (baseline-like behavior).
        for index, x, y, width, height, area in comps:
            if width <= 4 and height <= 5:
                keep[index] = 0

    cleaned = keep[labels] * 255
    points = cv2.findNonZero(cleaned)
    if points is None:
        return np.full((48, 48), 255, dtype=np.uint8), True
    x, y, width, height = cv2.boundingRect(points)
    cropped = 255 - cleaned[y:y + height, x:x + width]
    return cv2.copyMakeBorder(cropped, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255), False


def recognizer_canvas(image, *, max_width=RECOGNIZER_MAX_WIDTH, height=RECOGNIZER_HEIGHT, pad_value=RECOGNIZER_PAD_VALUE, preserve_small_marks=True):
    """Prepare uint8 recognizer input canvas (3xHxW), white background/padding.

    Normalization to float32 (x/127.5 - 1.0) is intentionally left to the model
    input path to keep stored datasets compact and loader-compatible.
    """
    cleaned, empty = preprocess(image, preserve_small_marks=preserve_small_marks)
    width = min(max_width, max(1, int(np.ceil(cleaned.shape[1] * height / cleaned.shape[0]))))
    resized = cv2.resize(cleaned, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, max_width), pad_value, dtype=np.uint8)
    canvas[:, :width] = resized
    return np.repeat(canvas[None], 3, axis=0), empty, width


class LocalOCR:
    def __init__(self, profile=None, numeric=None, model_path=None):
        try:
            import rapidocr
            from rapidocr import RapidOCR, LangRec, OCRVersion, ModelType
        except ImportError:
            raise ValueError('Установите OCR: .venv/bin/python -m pip install -e ".[ocr]"') from None
        cache_base = Path(os.environ.get('LOCALAPPDATA') or os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
        model_root = Path(os.environ.get('OGE_MODEL_DIR') or cache_base / 'OGEChecker' / 'models')
        configuration = json.loads(Path(__file__).with_name('ocr_profile.json').read_text(encoding='utf-8'))
        self.profile = profile or configuration['profile']
        self.recover_for_review = configuration.get('transcription_recovery', True)
        self.adaptive_review = configuration.get('adaptive_transcription', False)
        filename = 'cyrillic_PP-OCRv5_rec_mobile.onnx' if self.profile == 'v5' else 'PP-OCRv6_rec_small.onnx'
        parameters = {
            'Rec.lang_type': LangRec.CYRILLIC,
            'Rec.ocr_version': OCRVersion.PPOCRV5 if self.profile == 'v5' else OCRVersion.PPOCRV6,
            'Rec.model_type': ModelType.MOBILE if self.profile == 'v5' else ModelType.SMALL,
            'Global.use_det': False, 'Global.use_cls': False,
            'Global.text_score': 0.0,
            'EngineConfig.onnxruntime.intra_op_num_threads': 2,
            'Global.model_root_dir': str(model_root),
        }
        bundled = Path(__file__).with_name('models') / filename
        if not bundled.is_file():
            bundled = Path(rapidocr.__file__).parent / 'models' / filename
        if not bundled.is_file() and (model_root / filename).is_file():
            bundled = model_root / filename
        override = model_path or os.environ.get('OGE_RECOGNIZER_PATH')
        self.experimental_model = bool(override)
        if override:
            bundled = Path(override).resolve()
            if not bundled.is_file():
                raise ValueError(f'Файл экспериментальной модели не найден: {bundled}')
        if bundled.is_file():
            parameters['Rec.model_path'] = str(bundled)
        self.model_path = str(bundled) if bundled.is_file() else None
        self.engine = RapidOCR(params=parameters)
        if override:
            recognizer = self.engine._load_rec_model()
            session = recognizer.session.session
            dictionary = session.get_modelmeta().custom_metadata_map.get('character')
            if dictionary is None or dictionary.splitlines() != recognizer.postprocess_op.character[1:-1]:
                raise ValueError('Словарь экспериментальной модели не согласован с декодером')
            shape = session.get_inputs()[0].shape
            if len(shape) != 4 or shape[1:3] != [3, 48]:
                raise ValueError('Ожидается вход OCR N × 3 × 48 × width')
        self.numeric = None
        if self.profile=='v5' and (configuration.get('numeric',False) if numeric is None else numeric):
            from .digits import NumericOCR
            self.numeric=NumericOCR()

    def read(self, image):
        result = self.engine(image, use_det=False, use_cls=False)
        texts = result.txts or ()
        scores = result.scores or ()
        return ' '.join(texts), min(map(float, scores)) if scores else None

    def read_formatted(self, image, spec):
        from .constrained_ocr import AlphabetDecoder, alphabet
        from .answer_formats import format_error, threshold_for
        if alphabet(spec) is None:
            return self.read(image)
        recognizer = self.engine._load_rec_model()
        original = recognizer.postprocess_op
        recognizer.postprocess_op = AlphabetDecoder(original, spec)
        try:
            text, confidence = self.read(image)
        finally:
            recognizer.postprocess_op = original
        threshold = threshold_for(spec)
        return (text, confidence) if confidence is not None and confidence >= threshold and not format_error(text, spec) else ('', None)


def recognize_replacements(image, engine, row_bounds=None, answer_key=None, variant=None):
    from .replacements import recognize_block
    from .answer_formats import field_format
    tasks = (answer_key or {}).get('variants', {}).get(variant or (answer_key or {}).get('default_variant'), {})
    allowed_numbers = [int(number) for number in tasks.keys()] if tasks else None
    return recognize_block(image, engine, preprocess, normalize, row_bounds=row_bounds,
                           formats=lambda n: field_format(f'answer_{n:02}', answer_key, variant),
                           allowed_numbers=allowed_numbers)


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def recover_transcription(field, cleaned, empty, engine):
    """Keep a rejected reading visible for review without changing the scored candidate."""
    review_warning = 'Свободное чтение требует ручного подтверждения по скану'
    field['warnings'] = [warning for warning in field.get('warnings', []) if warning != review_warning]
    for key in ('transcription', 'transcription_confidence', 'transcription_requires_review', 'transcription_alternatives'):
        field.pop(key, None)
    adaptive = getattr(engine, 'adaptive_review', False) is True and field.get('name', '').startswith('answer_')
    if empty or not getattr(engine, 'recover_for_review', True):
        return
    if field['candidate'] and not (adaptive and field['warnings']):
        return
    try:
        text, confidence = engine.read(cleaned)
    except Exception as exc:
        field['warnings'].append(f'Свободное чтение недоступно: {exc}')
        return
    text = normalize(text)
    if adaptive:
        readings = [(text, confidence)]
        for contrast in (.8, .9):
            altered = np.clip((cleaned.astype(np.float32) - 128) * contrast + 128, 0, 255).astype(np.uint8)
            try:
                alternate, score = engine.read(altered)
                readings.append((normalize(alternate), score))
            except Exception as exc:
                field['warnings'].append(f'Повторное чтение недоступно: {exc}')
            from collections import Counter
            votes = Counter(value for value, score in readings if value)
            if votes and votes.most_common(1)[0][1] >= 2:
                break
        field['transcription_alternatives'] = [dict(text=value, confidence=score) for value, score in readings]
        if votes and votes.most_common(1)[0][1] >= 2:
            text = votes.most_common(1)[0][0]
            confidence = None
        elif field['candidate']:
            return
    if text == field['candidate']:
        return
    if text:
        field['transcription'] = text
        field['transcription_confidence'] = confidence
        field['transcription_requires_review'] = True
        field['warnings'].append(review_warning)


def write_review(output, data):
    sections = []
    for page in data['pages']:
        number = page['page']
        if page['status'] != 'prepared':
            sections.append(f'<section><h2>Страница {number}</h2><p>{html.escape(page.get("error", "Нужно проверить подготовку скана."))}</p>'
                            f'<a href="{html.escape(page.get("original", ""), quote=True)}">Исходный скан</a></section>')
            continue
        rows = []
        for field in page['fields']:
            original = html.escape(field['original'], quote=True)
            cleaned = html.escape(field['cleaned'], quote=True)
            rows.append(f'<tr data-id="{field["id"]}"><th>{html.escape(field["label"])}</th>'
                        f'<td><a href="{original}"><img loading="lazy" src="{original}"></a>'
                        f'<details><summary>После удаления точек</summary><img loading="lazy" src="{cleaned}"></details></td>'
                        f'<td class="ocr"></td><td><input class="value" aria-label="Исправленный текст">'
                        '<label><input type="checkbox" class="review-confirm">Подтверждено по скану</label>'
                        '<button type="button" class="use-ocr">Использовать OCR</button>'
                        '<button type="button" class="reject-ocr">Отклонить</button></td></tr>')
        replacement = html.escape(page['replacements'], quote=True)
        sections.append(f'<section><h2>Страница {number}</h2><p><a href="{html.escape(page["original"], quote=True)}">Исходный скан</a></p>'
                        f'<table><thead><tr><th>Поле</th><th>Скан</th><th>Пробное OCR</th><th>Ручная проверка</th></tr></thead>'
                        f'<tbody>{"".join(rows)}</tbody></table>'
                        f'<h3>Блок замены ответов</h3><a href="{replacement}"><img class="replacements" src="{replacement}"></a>'
                        '<p>Результат автоматического чтения замен и конфликты доступны в desktop-приложении.</p></section>')
    payload = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    script = Path(__file__).with_name('review.js').read_text(encoding='utf-8')
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Проверка распознавания ОГЭ</title><style>
body{font:16px system-ui;margin:24px;background:#f3f5f7;color:#17212b}
section{background:white;padding:20px;margin:24px 0;border-radius:10px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd3db;padding:10px;text-align:left}
td img{width:100%;max-width:640px;min-width:180px}td:nth-child(2){width:52%}
.replacements{max-width:100%}input.value{font:20px system-ui;width:180px}label{display:block}
button{padding:12px;font:inherit}header{position:sticky;top:0;background:#f3f5f7;padding:12px;border-bottom:1px solid #ccd3db}
.ocr{white-space:pre-wrap}tr:has(input.verified:checked){background:#edf9ef}
</style><h1>Распознанные ответы</h1>
<p>Распознанные ответы используются автоматически. Исправления добровольны.
Уверенность модели не означает вероятность правильного ответа.
Пустой результат тоже может быть ошибкой OCR. Баллы доступны в desktop-приложении.</p>
<p>При необходимости исправьте текст по исходному фрагменту.
Правки сохраняются только после нажатия «Скачать правки JSON». При закрытии вкладки несохранённые правки теряются.</p>
<header><button id="download">Скачать правки JSON</button> <label>Загрузить сохранённые правки: <input id="import" type="file" accept=".json"></label>
<span id="progress"></span></header>'''
    (output / 'review.html').write_text(document + ''.join(sections) +
        f'<script id="data" type="application/json">{payload}</script><script>{script}</script></html>', encoding='utf-8')


def recognize(prepared, output, engine=None, corrections=None, restore_decimals=True, answer_key=None, progress=None):
    prepared, output = prepared.resolve(), output.resolve()
    manifest_path = prepared / 'manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get('template') != 'oge_math_form1_v1':
        raise ValueError('Препроцессор настроен на шаблон oge_math_form1_v1')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Папка OCR должна быть пустой; укажите новую --output')
    engine = engine or LocalOCR()
    if answer_key is not None:
        from .grading import validate_key
        validate_key(answer_key)
    output.mkdir(parents=True, exist_ok=True)
    data = {'schema_version': 1, 'source_id': hashlib.sha256(manifest_bytes).hexdigest(),
            'source_manifest': str(manifest_path), 'engine': f'RapidOCR / {getattr(engine, "profile", "custom")}',
            'postprocessing': ('visible_strokes_v1+decimal_geometry_v2' if restore_decimals else 'none') + ('+cell_classifier_v1' if getattr(engine,'numeric',None) is not None else ''),
            'numeric_model': getattr(engine.numeric, 'model_id', 'custom_numeric') if getattr(engine,'numeric',None) is not None else None,
            'run_status': 'running', 'pages': []}
    if answer_key:
        from copy import deepcopy
        data['answer_key'] = deepcopy(answer_key)
    for page in manifest['pages']:
        number = page['page']
        result = {'page': number, 'status': page['status'], 'fields': [], 'field_alignment':page.get('field_alignment'),
                  'alignment':page.get('alignment')}
        if page.get('original'):
            result['original']=relative(prepared / page['original'], output)
        if page.get('error'):
            result['error']=page['error']
        variant = page.get('variant') or (answer_key or {}).get('default_variant')
        if variant:
            result['variant'] = variant
        tasks = (answer_key or {}).get('variants', {}).get(variant, {})
        if page['status'] == 'prepared':
            folder = output / f'page_{number:03}'
            folder.mkdir()
            result['original'] = relative(prepared / page['original'], output)
            result['replacements'] = relative(prepared / page['fields']['replacements']['image'], output)
            block = read_image(prepared / page['fields']['replacements']['image'])
            row_bounds=(page.get('field_alignment') or {}).get('replacement_rows')
            if row_bounds == []:
                result['automatic_replacements'], result['replacement_warnings'], result['replacement_entries'] = {}, ['Не удалось выделить строки блока замен'], []
            else:
                result['automatic_replacements'], result['replacement_warnings'], result['replacement_entries'] = recognize_replacements(block, engine, row_bounds, answer_key, variant)
            for name, field in page['fields'].items():
                if name not in ('surname', 'first_name', 'patronymic', 'class') and not name.startswith('answer_'):
                    continue
                from .answer_formats import field_format, read_for_format
                spec = field_format(name, answer_key, variant)
                read = lambda crop: read_for_format(engine, crop, spec)
                original = prepared / field['image']
                image = read_image(original)
                grid_removed = 0
                stretched = False
                if name.startswith('answer_'):
                    # Grid-line remnants can appear in any alignment mode.
                    from .grid import clean_grid_lines
                    image, grid_removed = clean_grid_lines(image)
                    if image.shape[0] > 75:
                        stretched = True
                        image = cv2.resize(image, (image.shape[1], 62), interpolation=cv2.INTER_AREA)
                is_fio = name in ('surname', 'first_name', 'patronymic')
                cleaned, empty = preprocess(image, preserve_small_marks=not is_fio)
                cleaned_path = folder / f'{name}.png'
                write_image(cleaned_path, cleaned)
                ocr_error = None
                try:
                    raw, confidence = ('', None) if empty else read(cleaned)
                    if not empty and not normalize(raw):
                        ocr_error = 'Текст на изображении есть, но OCR не вернул символов'
                except Exception as exc:
                    raw, confidence, ocr_error = '', None, str(exc)
                value = normalize(raw)
                base_candidate = value
                adjustments = []
                numeric_result = None
                field_warnings = []
                personal_result = None
                if not empty and not value and name in ('surname','first_name','patronymic') and field.get('alternate_image'):
                    from .personal import retry_name_grid
                    try:
                        recovered, recovered_confidence = retry_name_grid(read_image(prepared / field['alternate_image']), read, preprocess)
                        if recovered:
                            value, confidence, ocr_error = recovered, recovered_confidence, None
                            adjustments.append(dict(rule='name_grid_consensus_v1', before='', after=recovered))
                    except Exception as exc:
                        field_warnings.append(f'Повторное чтение ФИО недоступно: {exc}')
                if not empty and not ocr_error and name in ('surname','first_name','patronymic','class'):
                    from .personal import name_candidate, read_class, valid_class
                    try:
                        if name == 'class':
                            improved, readings = read_class(value, cleaned, read)
                            personal_result = {'readings': readings}
                            if not valid_class(improved):
                                field_warnings.append('Не удалось уверенно прочитать номер и букву класса')
                        else:
                            improved, lexical = name_candidate(value, name, confidence)
                            personal_result = {'language_hint': lexical}
                            if lexical:
                                field_warnings.append('Имя уточнено по словарю и похожим буквам; исходное OCR сохранено')


                        if stretched and improved != value:
                            field_warnings.append('Растянутая строка: использовано последовательное OCR')
                            improved=value
                        if improved != value:
                            adjustments.append({'rule':'personal_context_v1','before':value,'after':improved})
                            value = improved
                    except Exception as exc:
                        field_warnings.append(f'Уточнение ФИО/класса недоступно: {exc}')
                if restore_decimals and name.startswith('answer_') and spec.get('type', 'mixed') in ('digits', 'integer', 'decimal', 'mixed'):
                    value, adjustments = restore_strokes(value, cleaned)
                    value, decimal_adjustments = restore_decimal(value, cleaned)
                    adjustments += decimal_adjustments
                sequence_candidate = value
                text_readings = []
                if not empty and not ocr_error and name.startswith('answer_'):
                    from .text_answers import refine_text
                    try:
                        improved,text_readings=refine_text(value,cleaned,read)
                        if improved!=value:
                            adjustments.append({'rule':'text_consensus_v1','before':value,'after':improved})
                            value=improved
                    except Exception as exc:
                        field_warnings.append(f'Повторное чтение текста недоступно: {exc}')
                if not empty and getattr(engine,'numeric',None) is not None and name.startswith('answer_') and spec.get('type', 'mixed') in ('digits', 'integer', 'decimal', 'mixed'):
                    from .digits import combine_numeric
                    try:
                        numeric_result = engine.numeric.read(image)
                        if numeric_result['candidate'] != value:
                            field_warnings.append('Модели OCR расходятся')
                        improved = combine_numeric(value,numeric_result['candidate'],numeric_result['agreements'],numeric_result['distances'],allow_separator_deletion=numeric_result.get('allow_separator_deletion',False),boxes=numeric_result.get('boxes'),small_separators=numeric_result.get('small_separators'))
                        if improved != value:
                            adjustments.append({'rule':'cell_classifier_v1','before':value,'after':improved})
                            value = improved
                            ocr_error = None
                    except Exception as exc:
                        field_warnings.append(f'Клеточный OCR недоступен для поля: {exc}')
                if spec and not empty:
                    from .answer_formats import constrained_read, format_error
                    try:
                        improved = constrained_read(value, cleaned, spec, read, numeric_result, retry_empty=not value)
                        if improved != value:
                            adjustments.append(dict(rule='answer_format_consensus_v1', before=value, after=improved))
                            value = improved
                            if value and not format_error(value, spec):
                                ocr_error = None
                        issue = format_error(value, spec)
                        if issue:
                            field_warnings.append(issue)
                    except Exception as exc:
                        field_warnings.append(f'Проверка формата: {exc}')
                invalid = format_issue(value, spec)
                rejected = value if invalid else None
                if invalid:
                    value = ''
                result['fields'].append({
                    'id': f'{number}:{name}', 'name': name,
                    'label': f'Ответ {int(name[7:])}' if name.startswith('answer_') else
                             {'surname': 'Фамилия', 'first_name': 'Имя', 'patronymic': 'Отчество', 'class': 'Класс'}[name],
                    'original': relative(original, output), 'cleaned': relative(cleaned_path, output),
                    'raw_text': raw, 'candidate': value, 'confidence': confidence,
                    'rejected_candidate': rejected, 'format_policy': 'primary_alphabet_v1',
                    'base_candidate': base_candidate, 'adjustments': adjustments,
                    'sequence_candidate':sequence_candidate,'numeric_result':numeric_result,
                    'personal_result': personal_result,
                    'text_readings': text_readings,
                    'grid_components_removed': grid_removed,
                    'format_spec': spec,
                    'status': 'format_error' if invalid else 'ocr_error' if ocr_error else 'empty_candidate' if empty else 'recognized',
                    'warnings': ([f'Ошибка OCR: {ocr_error}'] if ocr_error else []) + field_warnings,
                    'reviewed': False, 'corrected_text': None,
                })
                recover_transcription(result['fields'][-1], cleaned, empty, engine)
                if getattr(engine, 'experimental_model', False) is True and name.startswith('answer_') and not empty:
                    reviewed_field = result['fields'][-1]
                    reviewed_field.setdefault('transcription', reviewed_field['candidate'])
                    reviewed_field['transcription_requires_review'] = True
                    reviewed_field['warnings'].append('Экспериментальная модель: подтвердите ответ по скану')
        data['pages'].append(result)
        (output / 'recognition.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Пробное OCR страницы {number} завершено', flush=True)
        if progress:
            progress(len(data['pages']), len(manifest['pages']))
    data['run_status'] = 'complete'
    data['processing_summary']={'pages':len(data['pages']),
        'prepared':sum(p['status']=='prepared' for p in data['pages']),
        'failed_pages':[p['page'] for p in data['pages'] if p['status']!='prepared']}
    if corrections is not None:
        data = apply_corrections(data, corrections)
    (output / 'recognition.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    write_review(output, data)
    return data


def main():
    parser = argparse.ArgumentParser(description='Пробное локальное OCR подготовленных полей')
    parser.add_argument('prepared', type=Path, help='Папка с manifest.json')
    parser.add_argument('--output', type=Path, default=Path('output/recognition'))
    parser.add_argument('--corrections', type=Path, help='Перенести ручную проверку из JSON этого же набора страниц')
    parser.add_argument('--no-restore-decimals', action='store_true', help='Отключить восстановление запятой по изображению')
    parser.add_argument('--profile', choices=['v5', 'v6'], help='Модель для сравнительной оценки')
    parser.add_argument('--no-numeric', action='store_true', help='Отключить клеточный классификатор для сравнительной оценки')
    args = parser.parse_args()
    try:
        corrections = json.loads(args.corrections.read_text(encoding='utf-8')) if args.corrections else None
        recognize(args.prepared, args.output, engine=LocalOCR(args.profile,numeric=False if args.no_numeric else None), corrections=corrections,
                  restore_decimals=not args.no_restore_decimals)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Ошибка: {exc}\n')
    print(f'Откройте {args.output / "review.html"}')


if __name__ == '__main__':
    main()
