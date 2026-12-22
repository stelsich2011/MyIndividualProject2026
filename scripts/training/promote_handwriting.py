import argparse
import json
from pathlib import Path
import shutil

from handwriting_data import digest, read_jsonl


def main():
    parser = argparse.ArgumentParser(description='Подключить цифровую модель после успешного сравнения в полном конвейере. Прежние веса сохраняются.')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path('data/processed/handwriting/annotations.jsonl'))
    parser.add_argument('--destination', type=Path, default=Path('src/oge_checker/models'))
    args = parser.parse_args()
    evaluation = json.loads(args.evaluation.read_text(encoding='utf-8'))
    training = json.loads((args.candidate/'model.json').read_text(encoding='utf-8'))
    if training.get('include_proposed'):
        parser.error('Автоматическая установка модели с непроверенными метками отключена')
    if evaluation['dataset_sha256'] != training['dataset_sha256'] or training['dataset_sha256'] != digest(args.dataset):
        parser.error('Разметка обучения и проверки должна совпадать')
    old, new = evaluation['models']['baseline'], evaluation['models']['candidate']
    if new['svm_sha256'] != digest(args.candidate/'digits_svm.xml') or old['svm_sha256'] != digest(args.destination/'digits_svm.xml'):
        parser.error('Веса изменились после проверки')
    if new.get('neighbors_sha256') != digest(args.candidate/'digits_neighbors.npz') or old.get('neighbors_sha256') != digest(args.destination/'digits_neighbors.npz'):
        parser.error('Повторите сравнение: контрольные суммы соседей отсутствуют или изменились')
    for split in ('validation_nonempty', 'test_nonempty', 'validation_blank', 'test_blank'):
        before, after = old['metrics'][split], new['metrics'][split]
        if before['total'] != after['total'] or after['correct'] < before['correct']:
            parser.error('Не подтверждено отсутствие ухудшения: ' + split)
    if new['metrics']['test_nonempty']['correct'] <= old['metrics']['test_nonempty']['correct']:
        parser.error('Улучшение на полных ответах не подтверждено')
    if training.get('class_ids') != ({str(n):n for n in range(10)} | {',':10, '-':11}):
        parser.error('Коды классов несовместимы с NumericOCR')
    backup = Path('data/processed/model_backups') / ('numeric_' + old['svm_sha256'][:12])
    backup.mkdir(parents=True, exist_ok=True)
    names = ('digits_svm.xml', 'digits_neighbors.npz', 'numeric_model.json')
    for name in names:
        target = backup/name
        if target.exists() and digest(target) != digest(args.destination/name):
            parser.error('Резервная копия уже существует и отличается')
        shutil.copyfile(args.destination/name, target)
    profile = args.destination.parent/'ocr_profile.json'
    if profile.is_file():
        shutil.copyfile(profile, backup/'ocr_profile.json')
    rows = read_jsonl(args.dataset)
    metadata = dict(model_id='oge_digits_hog_svm_v2', features=training['feature'],
        svm=dict(C=training['c'], gamma=training['gamma']),
        training_characters=sum(training['training_counts'].values()), training_classes=training['training_counts'],
        training_pages=sorted({r['page'] for r in rows if r['pdf']=='full_pdf.pdf' and r['split']=='train'}),
        heldout_pages=sorted({r['page'] for r in rows if r['pdf']=='full_pdf.pdf' and r['split']=='test'}),
        dataset_sha256=training['dataset_sha256'], random_seed=training['seed'],
        split='Grouped by writer and exact duplicate; legacy heldout pages protected; visually annotated labels not independently teacher-verified',
        policy=json.loads((backup/'numeric_model.json').read_text(encoding='utf-8'))['policy'],
        evaluation=dict(method=evaluation['method'], baseline=old['metrics'], candidate=new['metrics']),
        files={name:digest(args.candidate/name) for name in names[:2]})
    try:
        for name in names[:2]:
            temporary = args.destination/(name + '.tmp')
            shutil.copyfile(args.candidate/name, temporary)
            temporary.replace(args.destination/name)
        (args.destination/'numeric_model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        if profile.is_file():
            configuration = json.loads(profile.read_text(encoding='utf-8'))
            configuration['numeric_model'] = metadata['model_id']
            profile.write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception:
        for name in names:
            shutil.copyfile(backup/name, args.destination/name)
        if (backup/'ocr_profile.json').is_file():
            shutil.copyfile(backup/'ocr_profile.json', profile)
        raise
    print(f"Подключена {metadata['model_id']}. Резервная копия: {backup}")


if __name__ == '__main__':
    main()
