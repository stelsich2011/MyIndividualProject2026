import argparse
from collections import defaultdict
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

from handwriting_data import VERIFIED, read_jsonl, validate_rows, safe_path
from oge_checker.image_io import write_image
from oge_checker.recognize import LocalOCR, recognize


def main():
    parser = argparse.ArgumentParser(description='Compare a neural ONNX candidate inside the unchanged application pipeline.')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline-model', type=Path)
    parser.add_argument('--numeric-only', action='store_true')
    parser.add_argument('--split', choices=('validation', 'test', 'all'), default='all',
                        help='Use validation while developing; inspect test only for the final comparison.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new comparison directory')
    rows = read_jsonl(args.dataset)
    validate_rows(rows)
    selected = [row for row in rows if row['status'] in VERIFIED and row['kind'] == 'line'
                and row['split'] in {'validation', 'test'} and row['text'] is not None]
    if args.split != 'all':
        selected = [row for row in selected if row['split'] == args.split]
    if args.numeric_only:
        metadata = json.loads(Path('src/oge_checker/models/numeric_model.json').read_text(encoding='utf-8'))
        excluded = {row['group'] for row in rows if row['pdf'] == 'full_pdf.pdf' and row['page'] in metadata.get('training_pages', [])}
        selected = [row for row in selected if row['field'].startswith('answer_') and row['group'] not in excluded
                    and (not row['text'] or re.fullmatch(r'-?[0-9]+(?:,[0-9]+)?', row['text']))]
    if not selected:
        raise ValueError('No verified holdout fields')
    prepared = args.output / 'prepared'
    prepared.mkdir(parents=True)
    write_image(prepared / 'blank.png', np.full((150, 1800, 3), 255, np.uint8))
    pages = defaultdict(list)
    for row in selected:
        pages[row['page_id']].append(row)
    manifest, references = dict(template='oge_math_form1_v1', pages=[]), {}
    for number, (page_id, fields) in enumerate(sorted(pages.items()), 1):
        manifest['pages'].append(dict(page=number, status='prepared', original=str(safe_path(args.image_root, fields[0]['image'])),
            fields={row['field']: dict(image=str(safe_path(args.image_root, row['image']))) for row in fields}
                   | {'replacements': dict(image='blank.png')}))
        for row in fields:
            references[f"{number}:{row['field']}"] = row
    (prepared / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    formats = {n: dict(type='letters_or_digits') if n in (2, 7, 12) else dict(type='decimal')
               for n in range(1, 20)}
    if args.numeric_only:
        formats = {n: dict(type='decimal') for n in range(1, 20)}
    key = dict(schema_version=1, demo=False, subject='math', default_variant='benchmark', variants={'benchmark': {
        str(n): dict(accepted=['A'] if spec['type'] == 'latin' else ['А'] if spec['type'] == 'cyrillic' else ['0'], points=1, format=spec | {'manual': True})
        for n, spec in formats.items()}})
    engines = {name: LocalOCR() for name in ('baseline', 'candidate')}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    if args.baseline_model:
        engines['baseline'].engine._load_rec_model().session.session = ort.InferenceSession(str(args.baseline_model), options, providers=['CPUExecutionProvider'])
    engines['candidate'].engine._load_rec_model().session.session = ort.InferenceSession(str(args.candidate), options, providers=['CPUExecutionProvider'])
    report = dict(dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        evaluated_split=args.split,
        candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256((args.baseline_model or Path(engines['baseline'].model_path)).read_bytes()).hexdigest(),
        method='Full recognize() on verified holdout crops; fixed synthetic answer formats by task number (2/7/12 letters_or_digits, others decimal), Cyrillic FIO. Expected labels never passed to OCR. Includes current numeric classifier; no fresh PDF alignment or grading.', models={}, changes=[])
    if args.numeric_only:
        report['method'] = 'Full recognize() on verified independent numeric holdout crops, uniform decimal format; original numeric classifier retained; expected labels never passed to OCR; not fresh PDF alignment or grading.'
    predictions = {}
    results = {}
    report['transcription_models'] = {}
    for name, engine in engines.items():
        print(name, flush=True)
        result = recognize(prepared, args.output / name, engine=engine, answer_key=key)
        results[name] = result
        from oge_checker.evaluate import distance
        from oge_checker.answers import field_value
        transcriptions = {field['id']: field.get('transcription', field['candidate']) for page in result['pages'] for field in page['fields']}
        accepted = {field['id']: field_value(field) for page in result['pages'] for field in page['fields']}
        nonempty_ids = [identifier for identifier, row in references.items() if row['text']]
        report['transcription_models'][name] = dict(
            correct=sum(transcriptions[i] == references[i]['text'] for i in nonempty_ids), n=len(nonempty_ids),
            cer=sum(distance(transcriptions[i], references[i]['text']) for i in nonempty_ids) / sum(len(references[i]['text']) for i in nonempty_ids),
            accepted=sum(isinstance(value, str) for value in accepted.values()),
            accepted_wrong=sum(isinstance(value, str) and value != references[i]['text'] for i, value in accepted.items()))
        values = {field['id']: field['candidate'] for page in result['pages'] for field in page['fields']}
        predictions[name] = values
        metrics = {}
        for split in ('validation', 'test'):
            for kind in ('nonempty', 'blank', 'fio', 'answers'):
                identifiers = [identifier for identifier, row in references.items() if row['split'] == split and
                    (bool(row['text']) if kind == 'nonempty' else not row['text'] if kind == 'blank' else
                     row['field'] in {'surname', 'first_name', 'patronymic'} if kind == 'fio' else row['field'].startswith('answer_'))]
                correct = sum(values[identifier] == references[identifier]['text'] for identifier in identifiers)
                metrics[f'{split}_{kind}'] = dict(correct=correct, total=len(identifiers), accuracy=correct / len(identifiers) if identifiers else None)
        report['models'][name] = metrics
        print(json.dumps({name: metrics}), flush=True)
    # diagnostics for cyrillic/latin answer fields
    diagnostics = []
    baseline_engine = engines['baseline']
    baseline_result = results['baseline']
    field_map = {field['id']: field for page in baseline_result['pages'] for field in page['fields']}
    from oge_checker.image_io import read_image
    from oge_checker.answer_formats import threshold_for, format_error
    from oge_checker.constrained_ocr import AlphabetDecoder, alphabet
    for identifier, row in references.items():
        name = row['field']
        if name not in ('answer_02', 'answer_07', 'answer_12'):
            continue
        field = field_map.get(identifier)
        if not field:
            continue
        cleaned_path = args.output / 'baseline' / field['cleaned']
        if not cleaned_path.exists():
            continue
        cleaned = read_image(cleaned_path)
        spec = field.get('format_spec') or {}
        raw_text, raw_conf = ('', None)
        constrained_text, constrained_conf = ('', None)
        decode_error = None
        try:
            raw_text, raw_conf = baseline_engine.read(cleaned)
        except Exception as exc:
            decode_error = f'raw:{exc}'
        try:
            if alphabet(spec) is not None:
                recognizer = baseline_engine.engine._load_rec_model()
                original = recognizer.postprocess_op
                recognizer.postprocess_op = AlphabetDecoder(original, spec)
                try:
                    constrained_text, constrained_conf = baseline_engine.read(cleaned)
                finally:
                    recognizer.postprocess_op = original
            else:
                constrained_text, constrained_conf = raw_text, raw_conf
        except Exception as exc:
            decode_error = f'{decode_error or ""} constrained:{exc}'.strip()
        reason = 'accepted'
        thr = threshold_for(spec)
        fmt_err = format_error(constrained_text, spec)
        if field.get('status') == 'empty_candidate':
            reason = 'empty_after_preprocess'
        elif field.get('candidate', '') == '':
            if not (constrained_text or '').strip():
                reason = 'empty_after_decode'
            elif constrained_conf is None or constrained_conf < thr:
                reason = f'low_confidence(conf={constrained_conf},thr={thr:.2f})'
            elif fmt_err:
                reason = f'format_error({fmt_err}; text={constrained_text!r})'
            else:
                reason = 'rejected_other'
        diagnostics.append({
            'id': row['id'], 'split': row['split'], 'field': name, 'expected': row['text'],
            'raw_text': raw_text, 'raw_conf': raw_conf,
            'constrained_text': constrained_text, 'constrained_conf': constrained_conf,
            'final_candidate': field['candidate'], 'status': field['status'], 'reason': reason,
            'warnings': field.get('warnings', []), 'decode_error': decode_error,
        })
    report['diagnostics_cyrillic_latin'] = diagnostics

    for identifier, row in references.items():
        before, after = [predictions[name][identifier] for name in ('baseline', 'candidate')]
        if before != after:
            report['changes'].append(dict(id=row['id'], split=row['split'], expected=row['text'], baseline=before, candidate=after,
                improved=after == row['text'], regressed=before == row['text']))
    report['counts'] = dict(improved=sum(row['improved'] for row in report['changes']), regressed=sum(row['regressed'] for row in report['changes']))
    (args.output / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['counts']), flush=True)


if __name__ == '__main__':
    main()
