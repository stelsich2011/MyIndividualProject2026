import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import numpy as np

from handwriting_data import digest, read_jsonl, samples, validate_rows


def main():
    parser = argparse.ArgumentParser(description='Обучить экспериментальный HOG/SVM на размеченных символах. Веса приложения не изменяются.')
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--alphabet', choices=['numeric', 'cyrillic', 'latin', 'all'], default='numeric')
    parser.add_argument('--include-proposed', action='store_true', help='Добавить непроверенные автоматические метки ТОЛЬКО в обучение; контроль остаётся проверенным')
    parser.add_argument('--c', type=float, default=12)
    parser.add_argument('--gamma', type=float, default=.5)
    parser.add_argument('--max-per-class', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-only', action='store_true', help='Проверить разметку и подсчитать пригодные символы, без обучения')
    args = parser.parse_args()
    rows = read_jsonl(args.dataset)
    validate_rows(rows)
    records = list(samples(rows, args.dataset.parent, args.alphabet, args.include_proposed))
    records = [r for r in records if r['status'] != 'proposed' or r['split'] == 'train']
    summary = {split: dict(Counter(r['label'] for r in records if r['split'] == split)) for split in ('train', 'validation', 'test')}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return
    if args.c <= 0 or args.gamma <= 0 or args.max_per_class < 1:
        parser.error('C, gamma и max-per-class должны быть положительными')
    out = args.output or Path('data/processed/handwriting_models') / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + args.alphabet)
    if out.exists() and any(out.iterdir()):
        parser.error('Папка результата должна быть новой или пустой')
    training = [r for r in records if r['split'] == 'train']
    classes = sorted({r['label'] for r in training})
    if len(classes) < 2:
        parser.error('Нужно минимум два класса проверенных символов в train')
    if not summary['validation'] or not summary['test']:
        parser.error('Нужны проверенные символы в validation и test')
    rng = np.random.default_rng(args.seed)
    selected = []
    for label in classes:
        indices = [i for i, row in enumerate(training) if row['label'] == label]
        selected.extend(rng.choice(indices, min(len(indices), args.max_per_class), replace=False).tolist())
    training = [training[i] for i in selected]
    numeric_encoding = {str(i): i for i in range(10)} | {',': 10, '-': 11}
    encoding = {label: numeric_encoding[label] if args.alphabet == 'numeric' else i for i, label in enumerate(classes)}
    decoding = {value: label for label, value in encoding.items()}
    x = np.asarray([r['x'] for r in training], np.float32)
    y = np.asarray([encoding[r['label']] for r in training], np.int32)
    weights = np.asarray([len(y) / (len(classes) * np.count_nonzero(y == encoding[label])) for label in sorted(classes, key=encoding.get)], np.float32)
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(args.c)
    svm.setGamma(args.gamma)
    svm.setClassWeights(weights)
    print(f'Обучение: {len(y)} символов, {len(classes)} классов…', flush=True)
    svm.train(x, cv2.ml.ROW_SAMPLE, y)
    out.mkdir(parents=True, exist_ok=True)
    prefix = 'digits' if args.alphabet == 'numeric' else 'characters'
    svm.save(str(out / (prefix + '_svm.xml')))
    np.savez_compressed(out / (prefix + '_neighbors.npz'), features=x, labels=y)
    report = dict(alphabet=classes, class_ids=encoding, counts=summary, training_counts=dict(Counter(r['label'] for r in training)),
                  dataset_sha256=digest(args.dataset), include_proposed=args.include_proposed,
                  c=args.c, gamma=args.gamma, seed=args.seed, created_at=datetime.now(timezone.utc).isoformat(),
                  opencv=cv2.__version__, feature='oge_checker.digits.features:HOG32+geometry', metrics={})
    for split in ('validation', 'test'):
        evaluation = [r for r in records if r['split'] == split]
        predictions = svm.predict(np.asarray([r['x'] for r in evaluation], np.float32))[1].ravel().astype(int)
        confusion, correct, fields = Counter(), 0, {}
        for row, value in zip(evaluation, predictions):
            predicted = decoding[value]
            hit = predicted == row['label']
            correct += hit
            confusion[(row['label'], predicted)] += 1
            fields.setdefault(row['field'], []).append(hit)
        report['metrics'][split] = dict(total=len(evaluation), correct=correct, accuracy=correct / len(evaluation),
            unknown_classes=sorted({r['label'] for r in evaluation} - set(classes)),
            fields_with_all_extracted_symbols_correct=sum(all(v) for v in fields.values()),
            fields=len(fields), confusion=[dict(expected=a, predicted=b, count=n) for (a, b), n in confusion.most_common()])
    (out / 'model.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['metrics'], ensure_ascii=False, indent=2), flush=True)
    print(f'Готово: {out}. Это экспериментальная модель; приложение использует прежние веса.')


if __name__ == '__main__':
    main()
