import argparse
import hashlib
import json
import os
from pathlib import Path

from finetune_neural_recognizer import build_recognizer


def main():
    parser = argparse.ArgumentParser(description='Export experimental CTC weights without changing the app model.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--paddleocr', type=Path, default=Path('build/PaddleOCR'))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new export directory')
    os.environ['OMP_NUM_THREADS'] = '1'
    import paddle
    import paddle2onnx
    import onnx
    paddle.set_device('cpu')
    dictionary = args.paddleocr / 'ppocr/utils/dict/ppocrv5_cyrillic_dict.txt'
    model = build_recognizer(args.paddleocr, len(dictionary.read_text(encoding='utf-8').splitlines()) + 2)
    weights = paddle.load(str(args.checkpoint))
    selected = {name: weights[name] for name in model.state_dict()}
    model.set_state_dict(selected)
    model.eval()
    args.output.mkdir(parents=True)
    prefix = args.output / 'inference'
    model = paddle.jit.to_static(model, input_spec=[paddle.static.InputSpec([None, 3, 48, None], 'float32', 'x')], full_graph=True)
    paddle.jit.save(model, str(prefix))
    model_path = prefix.with_suffix('.json')
    if not model_path.exists():
        model_path = prefix.with_suffix('.pdmodel')
    target = args.output / 'recognizer.onnx'
    paddle2onnx.export(str(model_path), str(prefix.with_suffix('.pdiparams')), save_file=str(target), opset_version=17)
    exported = onnx.load(str(target))
    onnx.helper.set_model_props(exported, {'character': dictionary.read_text(encoding='utf-8')})
    onnx.checker.check_model(exported)
    onnx.save(exported, str(target))
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    onnx_sha256=hashlib.sha256(target.read_bytes()).hexdigest(), paddle=paddle.__version__, paddle2onnx=paddle2onnx.__version__)
    (args.output / 'export.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
