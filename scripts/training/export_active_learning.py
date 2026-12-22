import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for candidate in (ROOT / 'src', ROOT / 'scripts' / 'training'):
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)

from oge_checker.answer_formats import field_format, threshold_for


def load_recognition(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'recognition.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    return path, data


def ink_ratio(image_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0.0
    ink = image < 245
    return float(ink.mean()) if image.size else 0.0


def normalize_reason(*parts):
    return [part for part in parts if part]


def field_reasons(field, cleaned_path=None, original_path=None, gray_margin=0.12):
    reasons = []
    name = field.get('name', '')
    candidate = field.get('candidate') or ''
    confidence = field.get('confidence')
    status = field.get('status')
    spec = field.get('format_spec') or field_format(name)
    threshold = threshold_for(spec)

    if status == 'ocr_error':
        reasons.append('ocr_error')

    if confidence is not None and confidence < threshold:
        reasons.append(f'low_confidence<{threshold:.2f}')
    elif confidence is not None and confidence < threshold + gray_margin:
        reasons.append('gray_zone_confidence')
    elif confidence is None and candidate:
        reasons.append('missing_confidence')

    if status == 'format_error' or field.get('rejected_candidate'):
        reasons.append('format_rejected')

    numeric = field.get('numeric_result') or {}
    numeric_candidate = (numeric.get('candidate') or '').strip()
    raw_text = (field.get('raw_text') or field.get('base_candidate') or '').strip()
    if numeric_candidate and raw_text and numeric_candidate != raw_text:
        reasons.append('neural_numeric_disagreement')
    elif numeric_candidate and candidate and numeric_candidate != candidate:
        reasons.append('neural_numeric_disagreement')
    elif numeric_candidate and not candidate and status != 'empty_candidate':
        reasons.append('numeric_only_candidate')

    adjustments = field.get('adjustments') or []
    if any(item.get('rule') == 'personal_context_v1' for item in adjustments):
        reasons.append('personal_correction')
    if any(item.get('rule') == 'answer_format_consensus_v1' for item in adjustments):
        reasons.append('format_correction')
    if any(item.get('rule') in {'cell_classifier_v1', 'decimal_geometry_v2', 'visible_strokes_v1'} for item in adjustments):
        reasons.append('numeric_correction')

    has_ink = False
    for path in (cleaned_path, original_path):
        if path is not None and Path(path).is_file():
            ratio = ink_ratio(path)
            has_ink = has_ink or ratio >= 0.002
            if status == 'empty_candidate' and ratio >= 0.002:
                reasons.append('blank_with_ink')
            if ratio > 0 and confidence is None and not candidate:
                reasons.append('no_prediction_with_ink')

    warnings = field.get('warnings') or []
    if any('расходятся' in warning.lower() for warning in warnings):
        if 'neural_numeric_disagreement' not in reasons:
            reasons.append('neural_numeric_disagreement')
    if any('не удалось уверенно прочитать' in warning.lower() for warning in warnings):
        reasons.append('uncertain_personal_read')

    # Never emit empty reason for a field that would be selected by caller mistake.
    return sorted(set(reasons)), has_ink


def should_select(reasons):
    return bool(reasons)


def candidate_row(field, page, recognition_path, output_root, cleaned_path=None, original_path=None, reasons=None):
    reasons = reasons or []
    field_name = field.get('name')
    candidate = field.get('candidate') or ''
    row_id = field.get('id') or f"{page.get('page')}:{field_name}"
    image_rel = None
    if cleaned_path is not None and Path(cleaned_path).is_file():
        target = output_root / 'crops' / f"{row_id.replace(':', '_')}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cleaned_path, target)
        image_rel = target.relative_to(output_root).as_posix()
    elif original_path is not None and Path(original_path).is_file():
        target = output_root / 'crops' / f"{row_id.replace(':', '_')}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original_path, target)
        image_rel = target.relative_to(output_root).as_posix()

    source_image = None
    for key in ('original', 'cleaned'):
        value = field.get(key)
        if value:
            source_image = value
            break

    page_key = str(page.get('source') or page.get('page') or row_id)
    group = hashlib.sha256(page_key.encode('utf-8')).hexdigest()[:16]
    return {
        # requested fields
        'id': row_id,
        'field_name': field_name,
        'predicted_text': candidate,
        'confidence': field.get('confidence'),
        'reason': reasons,
        'status': 'UNVERIFIED',
        # compatibility fields for quick review -> annotations.jsonl
        'field': field_name,
        'text': candidate,
        'kind': 'line',
        'split': 'train',
        'group': group,
        'writer_group': f'active:{group}',
        'duplicate_group': f'active:{row_id}',
        'page_id': f'active:{page_key}',
        'image': image_rel or source_image,
        'source_recognition': str(recognition_path),
        'source_page': page.get('page'),
        'source_field_status': field.get('status'),
        'warnings': field.get('warnings') or [],
        'adjustments': field.get('adjustments') or [],
        'numeric_result': field.get('numeric_result'),
        'format_spec': field.get('format_spec'),
    }


def collect_candidates(recognition_path, recognition_data, output_root, gray_margin=0.12, min_ink_ratio=0.002):
    del min_ink_ratio  # kept for CLI clarity; ink threshold is internal to field_reasons.
    recognition_path = Path(recognition_path)
    recognition_dir = recognition_path.parent
    candidates = []
    stats = {'pages': 0, 'fields': 0, 'selected': 0}
    for page in recognition_data.get('pages', []):
        stats['pages'] += 1
        for field in page.get('fields', []):
            stats['fields'] += 1
            name = field.get('name', '')
            if name not in {'surname', 'first_name', 'patronymic', 'class'} and not name.startswith('answer_'):
                continue
            cleaned = field.get('cleaned')
            original = field.get('original')
            cleaned_path = recognition_dir / cleaned if cleaned else None
            original_path = recognition_dir / original if original else None
            reasons, _ = field_reasons(field, cleaned_path=cleaned_path, original_path=original_path, gray_margin=gray_margin)
            if not should_select(reasons):
                continue
            candidates.append(candidate_row(field, page, recognition_path, output_root,
                                            cleaned_path=cleaned_path, original_path=original_path,
                                            reasons=reasons))
    stats['selected'] = len(candidates)
    return candidates, stats


def main():
    parser = argparse.ArgumentParser(description='Export difficult OCR fields for active learning / relabeling.')
    parser.add_argument('--recognition', type=Path, required=True,
                        help='Path to recognition.json or a directory containing it.')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output directory for candidates.jsonl and copied crops.')
    parser.add_argument('--gray-margin', type=float, default=0.12,
                        help='Confidence margin above threshold considered gray-zone.')
    args = parser.parse_args()

    if args.output.exists():
        raise ValueError('Choose a new output directory')
    args.output.mkdir(parents=True)

    recognition_path, data = load_recognition(args.recognition)
    candidates, stats = collect_candidates(recognition_path, data, args.output, gray_margin=args.gray_margin)

    out_jsonl = args.output / 'candidates.jsonl'
    with out_jsonl.open('w', encoding='utf-8') as handle:
        for row in candidates:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    manifest = {
        'source_recognition': str(recognition_path),
        'count': len(candidates),
        'stats': stats,
        'gray_margin': args.gray_margin,
        'schema': {
            'required': ['id', 'field_name', 'predicted_text', 'confidence', 'reason', 'status'],
            'status': 'UNVERIFIED',
            'compatible_with': 'data/processed/handwriting/annotations.jsonl (review then set status/text/split)',
        },
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
