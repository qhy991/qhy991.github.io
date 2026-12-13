"""Prepare an isolated Qwen4-35B-A3B-FP8 directory for ApxInf PR 283."""

import argparse
import json
from pathlib import Path


def prepare(raw: Path, model: Path) -> None:
    raw = raw.expanduser().resolve(strict=True)
    model = model.expanduser().resolve()
    if raw == model or raw in model.parents or model in raw.parents:
        raise ValueError('Use separate, non-nested source and runtime directories.')
    config = json.loads((raw / 'config.json').read_text())
    tower = config['text_config']
    if (config['model_type'], tower['num_hidden_layers'], tower['num_experts'],
            tower['num_experts_per_tok'], config['quantization_config']['quant_method']) != (
            'qwen4_moe', 40, 256, 8, 'fp8'):
        raise ValueError('Expected the original Qwen4-35B-A3B-FP8 configuration.')
    index = raw / 'model.safetensors.index.json'
    manifest = json.loads(index.read_text())
    shards = {f'model-{part:05d}-of-00033.safetensors' for part in range(1, 34)}
    if set(manifest['weight_map'].values()) != shards:
        raise ValueError('The weight index does not describe the expected 33 shards.')
    paths = [index, raw / 'generation_config.json', *(raw / name for name in sorted(shards))]
    paths.extend(raw / 'tokenizer-compat' / name for name in (
        'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'))
    missing = [path.name for path in paths if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError(f'Missing or empty files: {len(missing)}. First: {missing[0]}')
    if sum((raw / name).stat().st_size for name in shards) < manifest['metadata']['total_size']:
        raise ValueError('Weight files are smaller than the indexed tensor data. Resume the download.')

    config['model_type'] = 'qwen4_exp'
    output = model / 'config.json'
    if model.exists():
        if output.is_symlink() or not output.is_file() or json.loads(output.read_text()) != config:
            raise ValueError('Choose a new runtime directory. Existing configuration differs.')
        if any(not (model / path.name).is_symlink() or (model / path.name).resolve() != path.resolve()
               for path in paths):
            raise ValueError('Runtime links differ. Choose a new directory; existing files were not changed.')
    else:
        model.mkdir(parents=True)
        output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
        for path in paths:
            (model / path.name).symlink_to(path)
    print(f'Ready: {model} | 33 shards | qwen4_exp | tokenizer-compat')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    try:
        prepare(args.raw, args.model)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
