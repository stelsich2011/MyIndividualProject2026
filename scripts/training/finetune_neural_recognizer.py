import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time


def validate_dataset(rows, image_count, encoding):
    if image_count != len(rows) or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Image/label mismatch or duplicate IDs')
    if any(row['status'] not in {'reviewed', 'visual', 'legacy_reviewed'} for row in rows):
        raise ValueError('Unverified labels are forbidden')
    group_splits = {}
    for row in rows:
        if row['split'] not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown dataset split')
        if not isinstance(row['text'], str):
            raise ValueError('Labels must be strings')
        if group_splits.setdefault(row['group'], row['split']) != row['split']:
            raise ValueError('Group leakage between training and holdout')
    unsupported = Counter(char for row in rows for char in row['text'] if char not in encoding)
    if unsupported:
        raise ValueError(f'Characters absent from pretrained dictionary: {unsupported}')


def build_recognizer(paddleocr, character_count):
    import paddle
    sys.path.insert(0, str(paddleocr.resolve()))
    from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
    from ppocr.modeling.necks.rnn import SequenceEncoder
    from ppocr.modeling.heads.rec_ctc_head import CTCHead

    class Recognizer(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.backbone = PPLCNetV3(scale=.95)
            self.head = paddle.nn.Layer()
            self.head.ctc_encoder = SequenceEncoder(in_channels=self.backbone.out_channels,
                encoder_type='svtr', dims=120, depth=2, hidden_dims=120,
                kernel_size=[1, 3], use_guide=False)
            self.head.ctc_head = CTCHead(in_channels=120, out_channels=character_count, fc_decay=.00001)

        def forward(self, image):
            return self.head.ctc_head(self.head.ctc_encoder(self.backbone(image)))

    return Recognizer()


def training_indices(rows, sequence_length):
    selected = [index for index, row in enumerate(rows) if row['split'] == 'train']
    incompatible = [rows[index]['id'] for index in selected
                    if len(rows[index]['text']) + sum(a == b for a, b in zip(rows[index]['text'], rows[index]['text'][1:])) > sequence_length]
    if incompatible:
        raise ValueError(f'CTC sequence too short for {len(incompatible)} labels; increase input width: {incompatible[:5]}')
    if not selected or not any(rows[index]['text'] for index in selected):
        raise ValueError('Nonempty training lines are required')
    return selected


def batch_loss(logits, sequences, loss_function, blank_weight=1.0):
    import numpy as np
    import paddle

    # Warp-CTC in the installed GPU runtime reads contiguous T x N x C storage.
    # A transpose view can yield a finite but incorrect loss and gradient.
    logits = logits.contiguous()
    nonempty = [i for i, sequence in enumerate(sequences) if sequence]
    blank = [i for i, sequence in enumerate(sequences) if not sequence]
    loss = None
    if nonempty:
        targets = [sequences[i] for i in nonempty]
        labels = np.zeros((len(targets), max(map(len, targets))), dtype='int32')
        for index, sequence in enumerate(targets):
            labels[index, :len(sequence)] = sequence
        lengths = paddle.to_tensor(list(map(len, targets)), dtype='int64')
        input_lengths = paddle.to_tensor([logits.shape[0]] * len(targets), dtype='int64', place=paddle.CPUPlace())
        loss = loss_function(logits[:, nonempty, :].contiguous(), paddle.to_tensor(labels), input_lengths, lengths) * len(targets)
    if blank:
        blank_loss = -paddle.nn.functional.log_softmax(logits[:, blank, :], axis=-1)[:, :, 0].mean() * len(blank) * blank_weight
        loss = blank_loss if loss is None else loss + blank_loss
    return loss / len(sequences)


def main():
    parser = argparse.ArgumentParser(description='CTC fine-tuning experiment; never replaces application weights.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--paddleocr', type=Path, default=Path('build/PaddleOCR'))
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--minutes', type=float, default=30)
    parser.add_argument('--device', default='gpu:0')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--blank-weight', type=float, default=1.0,
                        help='Weight of blank-line loss; all blank images remain in the dataset.')
    parser.add_argument('--freeze-batch-norm', action='store_true',
                        help='Keep pretrained BatchNorm running statistics during fine-tuning.')
    parser.add_argument('--max-steps', type=int, default=0, help='Diagnostic limit; zero means no step limit.')
    parser.add_argument('--validation-only', action='store_true', help='Do not inspect test during diagnostics.')
    parser.add_argument('--head-only', action='store_true', help='Freeze backbone and encoder; train CTC projection only.')
    parser.add_argument('--nonempty-train', action='store_true', help='Train on nonempty rows; evaluate blanks separately.')
    parser.add_argument('--augment-strokes', action='store_true', help='Mild train-only horizontal shift and stroke variation.')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new output directory')
    if args.minutes <= 0 or args.epochs < 1 or args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError('Training limits must be positive')
    if not 0 <= args.blank_weight <= 1 or args.max_steps < 0:
        raise ValueError('Blank weight must be in [0, 1]; max steps must be nonnegative')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError('Learning rate must be finite and positive')
    os.environ['OMP_NUM_THREADS'] = str(args.cpu_threads)
    os.environ['FLAGS_paddle_num_threads'] = str(args.cpu_threads)
    import numpy as np
    random.seed(20261127)
    np.random.seed(20261127)
    dictionary = args.paddleocr / 'ppocr/utils/dict/ppocrv5_cyrillic_dict.txt'
    characters = [''] + dictionary.read_text(encoding='utf-8').splitlines() + [' ']
    encoding = {value: index for index, value in enumerate(characters) if index}
    rows = json.loads((args.data / 'labels.json').read_text(encoding='utf-8'))
    images = np.load(args.data / 'images.npz')['images']
    validate_dataset(rows, len(images), encoding)
    if images.ndim != 4 or images.shape[1:3] != (3, 48) or images.shape[3] % 8:
        raise ValueError('Expected image tensor N x 3 x 48 x width, width divisible by 8')
    train = training_indices(rows, images.shape[3] // 8)
    if args.nonempty_train:
        train = [index for index in train if rows[index]['text']]
    metadata = json.loads((args.data / 'dataset.json').read_text(encoding='utf-8'))
    snapshot = args.data / 'annotations_snapshot.jsonl'
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != metadata['dataset_sha256']:
        raise ValueError('Dataset snapshot checksum mismatch')
    if not args.pretrained.is_file():
        raise ValueError('Pretrained checkpoint is missing')
    if args.check_only:
        print(json.dumps(dict(status='ready', training_lines=len(train),
            training_blanks=sum(not rows[index]['text'] for index in train),
            splits=dict(Counter(row['split'] for row in rows)),
            control_fraction=metadata.get('control_fraction')), ensure_ascii=False), flush=True)
        return
    import paddle

    paddle.set_device(args.device)
    paddle.seed(20261127)

    print('Building recognizer', flush=True)
    model = build_recognizer(args.paddleocr, len(characters))
    original = paddle.load(str(args.pretrained))
    missing = [name for name, value in model.state_dict().items()
               if name not in original or list(original[name].shape) != list(value.shape)]
    if missing:
        raise ValueError(f'Pretrained architecture mismatch: {missing[:12]}')
    model.set_state_dict({name: original[name] for name in model.state_dict()})
    if args.head_only:
        for layer in (model.backbone, model.head.ctc_encoder):
            for parameter in layer.parameters():
                parameter.stop_gradient = True
    args.output.mkdir(parents=True)
    optimizer = paddle.optimizer.Adam(learning_rate=args.learning_rate, parameters=[p for p in model.parameters() if not p.stop_gradient],
                                     grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0))
    loss_function = paddle.nn.CTCLoss(blank=0, reduction='mean')
    splits = {split: [i for i, row in enumerate(rows) if row['split'] == split]
              for split in ('train', 'validation', 'test')}
    if not all(splits.values()):
        raise ValueError('Training, validation and test splits are required')

    def tensor(indices, augment=False):
        batch_images = images[indices].copy()
        if augment and args.augment_strokes:
            for position in range(len(batch_images)):
                image = batch_images[position, 0].copy()
                shift = random.choice((-2, 0, 2))
                image = np.roll(image, shift, axis=1)
                if shift > 0:
                    image[:, :shift] = 128
                elif shift < 0:
                    image[:, shift:] = 128
                if random.random() < .25:
                    image[:, 1:] = np.minimum(image[:, 1:], image[:, :-1])
                batch_images[position] = image[None]
        return paddle.to_tensor(batch_images.astype('float32') / 127.5 - 1)

    def evaluate(indices):
        model.eval()
        groups = {'nonempty': [0, 0], 'blank': [0, 0], 'fio': [0, 0]}
        empty_predictions = 0
        with paddle.no_grad():
            for start in range(0, len(indices), args.batch_size):
                batch = indices[start:start + args.batch_size]
                predictions = model(tensor(batch)).argmax(axis=2).numpy()
                for index, prediction in zip(batch, predictions):
                    result, previous = [], -1
                    for token in prediction:
                        token = int(token)
                        if token and token != previous:
                            result.append(characters[token])
                        previous = token
                    correct = ''.join(result) == rows[index]['text']
                    empty_predictions += int(bool(rows[index]['text']) and not result)
                    names = ['nonempty' if rows[index]['text'] else 'blank']
                    if rows[index]['field'] in {'surname', 'first_name', 'patronymic'}:
                        names.append('fio')
                    for name in names:
                        groups[name][0] += int(correct)
                        groups[name][1] += 1
                if start % (args.batch_size * 10) == 0:
                    print(f'Evaluated {min(start + len(batch), len(indices))}/{len(indices)}', flush=True)
        metrics = {key: dict(correct=value[0], total=value[1], accuracy=value[0] / value[1] if value[1] else None)
                   for key, value in groups.items()}
        metrics['empty_on_nonempty'] = dict(count=empty_predictions, total=groups['nonempty'][1],
            rate=empty_predictions / groups['nonempty'][1] if groups['nonempty'][1] else None)
        return metrics

    evaluation_splits = ('validation',) if args.validation_only else ('validation', 'test')
    baseline = {split: evaluate(splits[split]) for split in evaluation_splits}
    report = dict(status='training', baseline=baseline, epochs=[], pretrained_sha256=hashlib.sha256(args.pretrained.read_bytes()).hexdigest(),
                  dataset=json.loads((args.data / 'dataset.json').read_text(encoding='utf-8')),
                  settings=dict(learning_rate=args.learning_rate, batch_size=args.batch_size, seed=20261127,
                                epochs_limit=args.epochs, minutes_limit=args.minutes,
                                blank_weight=args.blank_weight, freeze_batch_norm=args.freeze_batch_norm,
                                max_steps=args.max_steps, validation_only=args.validation_only),
                  note='Raw line CTC comparison; application pipeline and installer unchanged. No automatic deployment.')

    def save_report():
        (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    save_report()
    report['settings'].update(head_only=args.head_only, nonempty_train=args.nonempty_train,
                              augment_strokes=args.augment_strokes)
    print(json.dumps(dict(baseline=baseline)), flush=True)
    deadline = time.monotonic() + args.minutes * 60
    best_score = baseline['validation']['nonempty']['accuracy']
    best_state = None
    report['training_lines'] = len(train)
    report['training_blanks'] = sum(not rows[index]['text'] for index in train)
    report['training_coverage'] = 'All verified train lines are eligible; unique_training_lines_seen records actual coverage. Blank loss is scaled by settings.blank_weight. Holdout never trained.'
    steps = 0
    collapsed_epochs = 0
    seen = set()
    for epoch in range(args.epochs):
        random.shuffle(train)
        model.train()
        if args.head_only:
            model.backbone.eval()
            model.head.ctc_encoder.eval()
        if args.freeze_batch_norm:
            for layer in model.sublayers():
                if isinstance(layer, paddle.nn.BatchNorm2D):
                    layer.eval()
        losses = []
        for start in range(0, len(train), args.batch_size):
            if time.monotonic() >= deadline or args.max_steps and steps >= args.max_steps:
                break
            batch = train[start:start + args.batch_size]
            sequences = [[encoding[char] for char in rows[index]['text']] for index in batch]
            logits = model(tensor(batch, augment=True)).transpose([1, 0, 2])
            loss = batch_loss(logits, sequences, loss_function, args.blank_weight)
            if not bool(paddle.isfinite(loss).item()):
                raise ValueError('Non-finite CTC loss')
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            losses.append(float(loss.item()))
            steps += 1
            seen.update(batch)
            if len(losses) % 10 == 0:
                print(f'Epoch {epoch + 1}, batch {len(losses)}, loss {losses[-1]:.4f}', flush=True)
        validation = evaluate(splits['validation'])
        entry = dict(epoch=epoch + 1, batches=len(losses), loss=float(np.mean(losses)) if losses else None, validation=validation)
        report['epochs'].append(entry)
        report['steps'] = steps
        report['unique_training_lines_seen'] = len(seen)
        print(json.dumps(entry), flush=True)
        if validation['nonempty']['accuracy'] > best_score:
            best_score = validation['nonempty']['accuracy']
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
            checkpoint = dict(original)
            checkpoint.update(best_state)
            paddle.save(checkpoint, str(args.output / 'best.pdparams'))
        save_report()
        collapsed_epochs = collapsed_epochs + 1 if validation['empty_on_nonempty']['rate'] >= .95 else 0
        if collapsed_epochs >= 2:
            report['early_stop_reason'] = 'At least 95% of nonempty validation lines decoded empty for two epochs'
            break
        if time.monotonic() >= deadline or args.max_steps and steps >= args.max_steps:
            break
    if best_state is not None:
        model.set_state_dict(best_state)
        report['candidate'] = {split: evaluate(splits[split]) for split in evaluation_splits}
        report['status'] = 'diagnostic_validation_only' if args.validation_only else 'candidate_requires_pipeline_evaluation'
    elif any(entry['batches'] for entry in report['epochs']):
        report['status'] = 'no_validation_improvement'
    else:
        report['status'] = 'time_limit_before_training'
    save_report()
    print(json.dumps(dict(status=report['status'])), flush=True)


if __name__ == '__main__':
    main()
