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
    allowed = {'reviewed', 'visual', 'legacy_reviewed', 'synthetic'}
    if any(row['status'] not in allowed for row in rows):
        raise ValueError('Unverified labels are forbidden')
    group_splits = {}
    for row in rows:
        if row['split'] not in {'train', 'validation', 'test'}:
            raise ValueError('Unknown dataset split')
        if row.get('status') == 'synthetic' and row['split'] != 'train':
            raise ValueError('Synthetic rows must be in train split')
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


def _load_config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Config must be a JSON object')
    return data


def _apply_config_defaults(parser, config):
    """Set typed JSON config values as parser defaults; explicit CLI flags still win."""
    actions = {action.dest: action for action in parser._actions}
    defaults = {}
    for key, value in config.items():
        action = actions.get(key)
        if action is None or key == 'config':
            continue
        if isinstance(action, argparse._StoreTrueAction):
            value = bool(value)
        elif action.type is Path:
            value = Path(value)
        elif action.type in (int, float):
            value = action.type(value)
        defaults[key] = value
    parser.set_defaults(**defaults)


def freeze_batch_norm_layers(model):
    import paddle
    for layer in model.sublayers():
        if isinstance(layer, (paddle.nn.BatchNorm, paddle.nn.BatchNorm2D, paddle.nn.BatchNorm1D)):
            layer.eval()
            if getattr(layer, 'weight', None) is not None:
                layer.weight.stop_gradient = True
            if getattr(layer, 'bias', None) is not None:
                layer.bias.stop_gradient = True


def augment_canvas(canvas, rng, intensity):
    """Augment uint8 HxW canvas (white bg 255). Returns uint8 HxW."""
    import cv2
    import numpy as np
    img = canvas.copy()
    h, w = img.shape
    if intensity == 'off':
        return img
    cfg = {
        'light':  dict(shift=2, angle=1.0, scale_x=(0.97, 1.03), scale_y=(0.98, 1.02), noise=3.0, contrast=(0.95, 1.05), erode=0.10, dilate=0.10),
        'medium': dict(shift=4, angle=2.0, scale_x=(0.92, 1.08), scale_y=(0.96, 1.04), noise=6.0, contrast=(0.90, 1.10), erode=0.20, dilate=0.20),
    }[intensity]
    dx = int(rng.integers(-cfg['shift'], cfg['shift'] + 1))
    dy = int(rng.integers(-cfg['shift'], cfg['shift'] + 1))
    sx = float(rng.uniform(*cfg['scale_x']))
    sy = float(rng.uniform(*cfg['scale_y']))
    angle = float(rng.uniform(-cfg['angle'], cfg['angle']))
    center = (w / 2, h / 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    m[0, 0] *= sx
    m[0, 1] *= sx
    m[1, 0] *= sy
    m[1, 1] *= sy
    m[0, 2] += dx
    m[1, 2] += dy
    img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if rng.random() < cfg['erode']:
        img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    elif rng.random() < cfg['dilate']:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
    alpha = float(rng.uniform(*cfg['contrast']))
    beta = float(rng.uniform(-5, 5))
    img = np.clip(alpha * (img.astype(np.float32) - 255.0) + 255.0 + beta, 0, 255).astype(np.uint8)
    if cfg['noise'] > 0:
        noise = rng.normal(0, cfg['noise'], size=img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = np.where(img > 250, 255, img).astype(np.uint8)
    return img


def apply_train_stage(model, stage):
    """Freeze/unfreeze model parts.

    Stages:
      head-only: train CTC head only.
      partial:   train CTC head + SVTR encoder + top backbone blocks.
      full:      train all layers.
    """
    for param in model.parameters():
        param.stop_gradient = False
    if stage == 'full':
        return
    # freeze all first
    for param in model.parameters():
        param.stop_gradient = True
    # always train CTC head
    for param in model.head.ctc_head.parameters():
        param.stop_gradient = False
    if stage == 'head-only':
        return
    if stage == 'partial':
        # unfreeze SVTR encoder (neck)
        for param in model.head.ctc_encoder.parameters():
            param.stop_gradient = False
        # unfreeze top backbone blocks (last stages) if present
        backbone = model.backbone
        # PPLCNetV3 has stages/blocks; best-effort: unfreeze last 2 children blocks
        children = list(backbone.named_children())
        for name, child in children[-2:]:
            for param in child.parameters():
                param.stop_gradient = False
        # also unfreeze common late names
        for name, param in backbone.named_parameters():
            if any(token in name for token in ('stages.4', 'stages.5', 'stages.3', 'stage4', 'stage5', 'layer4', 'layer5')):
                param.stop_gradient = False
        return
    raise ValueError(f'Unknown train stage: {stage}')


def build_optimizer(model, args, total_steps=1000):
    import paddle
    trainable = [p for p in model.parameters() if not p.stop_gradient]
    if not trainable:
        raise ValueError('No trainable parameters')
    lr = args.learning_rate
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else lr
    head_lr = args.head_lr if args.head_lr is not None else lr
    encoder_lr = args.encoder_lr if args.encoder_lr is not None else lr

    # Differential defaults for unfrozen stages.
    if args.train_stage in ('partial', 'full') and args.backbone_lr is None and args.head_lr is None and args.encoder_lr is None:
        backbone_lr = lr * 0.1
        encoder_lr = lr * 0.5
        head_lr = lr

    # Single global scheduler (Paddle-compatible) + per-parameter LR multipliers.
    base = max(head_lr, encoder_lr, backbone_lr, lr)
    if args.cosine_decay:
        sched = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=base, T_max=max(1, total_steps))
    else:
        sched = base
    if args.warmup_steps > 0:
        if isinstance(sched, paddle.optimizer.lr.LRScheduler):
            sched = paddle.optimizer.lr.LinearWarmup(learning_rate=sched, warmup_steps=args.warmup_steps,
                                                     start_lr=base * 0.1, end_lr=base)
        else:
            sched = paddle.optimizer.lr.LinearWarmup(learning_rate=base, warmup_steps=args.warmup_steps,
                                                     start_lr=base * 0.1, end_lr=base)

    def mult(target):
        return float(target / base) if base else 1.0

    for name, p in model.named_parameters():
        if p.stop_gradient:
            continue
        if name.startswith('head.ctc_head'):
            p.optimize_attr['learning_rate'] = mult(head_lr)
        elif name.startswith('head.ctc_encoder'):
            p.optimize_attr['learning_rate'] = mult(encoder_lr)
        elif name.startswith('backbone'):
            p.optimize_attr['learning_rate'] = mult(backbone_lr)
        else:
            p.optimize_attr['learning_rate'] = mult(lr)

    parameters = [p for p in model.parameters() if not p.stop_gradient]
    clip = paddle.nn.ClipGradByGlobalNorm(args.grad_clip)
    optimizer = paddle.optimizer.AdamW(learning_rate=sched, parameters=parameters, weight_decay=args.weight_decay, grad_clip=clip)
    schedulers = [sched] if isinstance(sched, paddle.optimizer.lr.LRScheduler) else []
    return optimizer, schedulers


def main():
    parser = argparse.ArgumentParser(description='CTC fine-tuning experiment; never replaces application weights.')
    parser.add_argument('--config', type=Path, help='Optional JSON config with default args.')
    # Required arguments are validated after config defaults are applied.
    parser.add_argument('--data', type=Path)
    parser.add_argument('--paddleocr', type=Path, default=Path('build/PaddleOCR'))
    parser.add_argument('--pretrained', type=Path)
    parser.add_argument('--output', type=Path)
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
    parser.add_argument('--head-only', action='store_true', help='Freeze backbone and encoder; train CTC projection only. (compat)')
    parser.add_argument('--train-stage', choices=['head-only', 'partial', 'full'], default=None,
                        help='Training stage: head-only, partial, or full.')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--grad-clip', type=float, default=5.0)
    parser.add_argument('--warmup-steps', type=int, default=0)
    parser.add_argument('--cosine-decay', action='store_true')
    parser.add_argument('--backbone-lr', type=float, default=None)
    parser.add_argument('--encoder-lr', type=float, default=None)
    parser.add_argument('--head-lr', type=float, default=None)
    parser.add_argument('--early-stopping-patience', type=int, default=0,
                        help='Stop after N epochs without validation improvement (0 disables).')
    parser.add_argument('--augment', choices=['off', 'light', 'medium'], default='off',
                        help='Train-only domain augmentation intensity.')
    parser.add_argument('--augment-seed', type=int, default=20261127)
    parser.add_argument('--nonempty-train', action='store_true', help='Train on nonempty rows; evaluate blanks separately.')
    parser.add_argument('--augment-strokes', action='store_true', help='Mild train-only horizontal shift and stroke variation. (compat)')
    parser.add_argument('--synthetic-data', type=Path, help='Optional synthetic dataset dir (images.npz/labels.json) to add to train split.')
    parser.add_argument('--synthetic-ratio', type=float, default=0.0,
                        help='Synthetic samples per real train sample per epoch (0 disables).')
    parser.add_argument('--synthetic-only', action='store_true', help='Train only on synthetic rows (validation/test still from --data).')
    config_path = None
    if '--config' in sys.argv:
        pre = argparse.ArgumentParser(add_help=False)
        pre.add_argument('--config', type=Path)
        config_path = pre.parse_known_args()[0].config
    if config_path is not None:
        _apply_config_defaults(parser, _load_config(config_path))
    args = parser.parse_args()
    if args.train_stage is None:
        args.train_stage = 'head-only' if args.head_only else 'full'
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
    try:
        import cv2
    except Exception:
        cv2 = None
    import numpy as np
    random.seed(args.augment_seed)
    np.random.seed(args.augment_seed)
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

    synthetic_train = []
    report_extra = dict(synthetic_rows=0, synthetic_train=0, synthetic_data=None)
    if args.synthetic_data:
        synth_rows = json.loads((args.synthetic_data / 'labels.json').read_text(encoding='utf-8'))
        synth_images = np.load(args.synthetic_data / 'images.npz')['images']
        if synth_images.ndim != 4 or synth_images.shape[1:3] != (3, 48):
            raise ValueError('Synthetic images must be N x 3 x 48 x W')
        if synth_images.shape[3] != images.shape[3]:
            target_w = images.shape[3]
            fixed = np.full((synth_images.shape[0], 3, 48, target_w), 255, dtype=np.uint8)
            w = min(target_w, synth_images.shape[3])
            fixed[:, :, :, :w] = synth_images[:, :, :, :w]
            synth_images = fixed
        for row in synth_rows:
            if row.get('split') != 'train':
                row['split'] = 'train'
            text = row.get('text', '')
            if not isinstance(text, str) or any(ch not in encoding for ch in text):
                raise ValueError(f'Unsupported synthetic text: {row.get("id")}')
        offset = len(rows)
        rows.extend(synth_rows)
        images = np.concatenate([images, synth_images], axis=0)
        synthetic_train = [offset + i for i, r in enumerate(synth_rows) if r.get('split') == 'train' and (r.get('text') or not args.nonempty_train)]
        if args.nonempty_train:
            synthetic_train = [i for i in synthetic_train if rows[i]['text']]
        report_extra = dict(synthetic_rows=len(synth_rows), synthetic_train=len(synthetic_train), synthetic_data=str(args.synthetic_data))
    if args.synthetic_only:
        train = list(synthetic_train)
        if not train:
            raise ValueError('No synthetic training rows selected')

    splits = {split: [i for i, row in enumerate(rows) if row['split'] == split]
              for split in ('train', 'validation', 'test')}
    if not all(splits.values()):
        raise ValueError('Training, validation and test splits are required')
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
    paddle.seed(args.augment_seed)

    print('Building recognizer', flush=True)
    model = build_recognizer(args.paddleocr, len(characters))
    original = paddle.load(str(args.pretrained))
    missing = [name for name, value in model.state_dict().items()
               if name not in original or list(original[name].shape) != list(value.shape)]
    if missing:
        raise ValueError(f'Pretrained architecture mismatch: {missing[:12]}')
    model.set_state_dict({name: original[name] for name in model.state_dict()})
    initial_state = {name: value.clone() for name, value in model.state_dict().items()}
    apply_train_stage(model, args.train_stage)
    args.output.mkdir(parents=True)
    resolved = {key: (str(value) if isinstance(value, Path) else value)
                for key, value in sorted(vars(args).items())}
    (args.output / 'resolved_config.json').write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.freeze_batch_norm:
        freeze_batch_norm_layers(model)
    loss_function = paddle.nn.CTCLoss(blank=0, reduction='mean')
    def tensor(indices, augment=False):
        batch_images = images[indices].copy()
        if augment:
            intensity = args.augment
            if intensity == 'off' and args.augment_strokes:
                intensity = 'light'
            if intensity != 'off':
                for position in range(len(batch_images)):
                    # deterministic per sample index
                    sample_index = int(indices[position])
                    rng = np.random.default_rng(args.augment_seed + sample_index + steps * 1000003)
                    img = batch_images[position, 0]
                    img = augment_canvas(img, rng, intensity)
                    batch_images[position] = np.repeat(img[None], 3, axis=0)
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
                  synthetic=report_extra,
                  settings=dict(learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.augment_seed,
                                epochs_limit=args.epochs, minutes_limit=args.minutes,
                                blank_weight=args.blank_weight, freeze_batch_norm=args.freeze_batch_norm,
                                max_steps=args.max_steps, validation_only=args.validation_only),
                  note='Raw line CTC comparison; application pipeline and installer unchanged. No automatic deployment.')

    def save_report():
        (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    save_report()
    report['settings'].update(head_only=args.head_only, nonempty_train=args.nonempty_train,
                              augment_strokes=args.augment_strokes, train_stage=args.train_stage,
                              weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
                              cosine_decay=args.cosine_decay, early_stopping_patience=args.early_stopping_patience,
                              augment=args.augment, augment_seed=args.augment_seed,
                              backbone_lr=args.backbone_lr, encoder_lr=args.encoder_lr, head_lr=args.head_lr,
                              synthetic_ratio=args.synthetic_ratio, synthetic_only=args.synthetic_only,
                              grad_clip=args.grad_clip)
    print(json.dumps(dict(baseline=baseline)), flush=True)
    total_steps = max(1, math.ceil(len(train) / args.batch_size) * args.epochs)
    optimizer, schedulers = build_optimizer(model, args, total_steps=total_steps)
    deadline = time.monotonic() + args.minutes * 60
    best_score = (baseline['validation']['nonempty']['accuracy'] or 0.0)
    # Always keep a checkpoint: if nothing beats baseline, export the unchanged starting model.
    best_state = initial_state
    report['training_lines'] = len(train)
    report['training_blanks'] = sum(not rows[index]['text'] for index in train)
    report['training_coverage'] = 'All verified train lines are eligible; unique_training_lines_seen records actual coverage. Blank loss is scaled by settings.blank_weight. Holdout never trained.'
    steps = 0
    improved = False
    collapsed_epochs = 0
    no_improve_epochs = 0
    seen = set()
    for epoch in range(args.epochs):
        epoch_train = list(train)
        if synthetic_train and args.synthetic_ratio > 0 and not args.synthetic_only:
            k = int(len(train) * args.synthetic_ratio)
            if k > 0:
                if k <= len(synthetic_train):
                    epoch_train.extend(random.sample(synthetic_train, k))
                else:
                    epoch_train.extend([synthetic_train[i % len(synthetic_train)] for i in range(k)])
        random.shuffle(epoch_train)
        model.train()
        if args.train_stage == 'head-only':
            model.backbone.eval()
            model.head.ctc_encoder.eval()
        elif args.train_stage == 'partial':
            model.backbone.eval()  # keep BN/stats stable; unfrozen top blocks still updated by gradients
        if args.freeze_batch_norm:
            freeze_batch_norm_layers(model)
        losses = []
        for start in range(0, len(epoch_train), args.batch_size):
            if time.monotonic() >= deadline or args.max_steps and steps >= args.max_steps:
                break
            batch = epoch_train[start:start + args.batch_size]
            sequences = [[encoding[char] for char in rows[index]['text']] for index in batch]
            logits = model(tensor(batch, augment=True)).transpose([1, 0, 2])
            loss = batch_loss(logits, sequences, loss_function, args.blank_weight)
            if not bool(paddle.isfinite(loss).item()):
                raise ValueError('Non-finite CTC loss')
            loss.backward()
            optimizer.step()
            optimizer.clear_grad()
            for sched in schedulers:
                sched.step()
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
        score = validation['nonempty']['accuracy'] or 0.0
        if score > best_score:
            improved = True
            best_score = score
            best_state = {name: value.clone() for name, value in model.state_dict().items()}
            checkpoint = dict(original)
            checkpoint.update(best_state)
            paddle.save(checkpoint, str(args.output / 'best.pdparams'))
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        save_report()
        collapsed_epochs = collapsed_epochs + 1 if (validation['empty_on_nonempty']['rate'] or 0) >= .95 else 0
        if collapsed_epochs >= 2:
            report['early_stop_reason'] = 'At least 95% of nonempty validation lines decoded empty for two epochs'
            break
        if args.early_stopping_patience and no_improve_epochs >= args.early_stopping_patience:
            report['early_stop_reason'] = f'No validation improvement for {no_improve_epochs} epochs'
            break
        if time.monotonic() >= deadline or args.max_steps and steps >= args.max_steps:
            break
    if best_state is not None:
        model.set_state_dict(best_state)
        checkpoint = dict(original)
        checkpoint.update(best_state)
        paddle.save(checkpoint, str(args.output / 'best.pdparams'))
        report['best_validation_accuracy'] = best_score
        report['best_checkpoint'] = 'best.pdparams'
        report['candidate'] = {split: evaluate(splits[split]) for split in evaluation_splits}
        report['status'] = ('diagnostic_validation_only' if args.validation_only else
                            'candidate_requires_pipeline_evaluation' if improved else
                            'no_validation_improvement_checkpoint_is_starting_model')
    elif any(entry['batches'] for entry in report['epochs']):
        report['status'] = 'no_validation_improvement'
    else:
        report['status'] = 'time_limit_before_training'
    save_report()
    print(json.dumps(dict(status=report['status'])), flush=True)


if __name__ == '__main__':
    main()
