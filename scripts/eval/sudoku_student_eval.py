"""Evaluate a Sudoku checkpoint on the complete 2,000-board validation set."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import main  # noqa: F401 - registers OmegaConf resolvers used by checkpoints.
import algo
from checkpoint_compat import load_flow_checkpoint, normalize_flow_config
import dataloader


PROMPT_LEN = 91
CELL_OFFSETS = [index + index // 9 for index in range(81)]
PUZZLE_CELL_POS = [1 + offset for offset in CELL_OFFSETS]
SOLUTION_CELL_POS = [PROMPT_LEN + offset for offset in CELL_OFFSETS]


def _model_class(name):
    classes = {
        'aflm': algo.FLM,
        'afmlm': algo.AFMLM,
        'afmlm_prescribed': algo.PrescribedAFMLM,
    }
    if name not in classes:
        raise ValueError(f'Unsupported algo.name={name!r}')
    return classes[name]


def _load_ema_model(checkpoint_path, nfe):
    checkpoint = torch.load(
        checkpoint_path, map_location='cpu', weights_only=False)
    config = normalize_flow_config(checkpoint['hyper_parameters']['config'])
    # Older s-FLM checkpoints call the same 12-token Sudoku tokenizer by its dataset name.
    tokenizer = (dataloader.SflmSudokuTokenizer()
                 if config.data.tokenizer_name_or_path == 'sflm_sudoku'
                 else dataloader.get_tokenizer(config))
    if config.algo.name == 'aflm':
        model = load_flow_checkpoint(
            checkpoint_path, config=config, tokenizer=tokenizer,
            map_location='cpu')
    else:
        model = _model_class(str(config.algo.name))(config, tokenizer)
        incompatible = model.load_state_dict(checkpoint['state_dict'], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f'Checkpoint state mismatch: missing={incompatible.missing_keys}, '
                f'unexpected={incompatible.unexpected_keys}')
    model = model.cuda().eval().requires_grad_(False)
    params = list(model._get_parameters())
    shadows = checkpoint['ema']['shadow_params']
    if len(params) != len(shadows):
        raise RuntimeError(
            f'EMA length mismatch: model={len(params)}, checkpoint={len(shadows)}')
    with torch.no_grad():
        for param, shadow in zip(params, shadows):
            if param.shape != shadow.shape:
                raise RuntimeError(
                    f'EMA shape mismatch: {tuple(param.shape)} != '
                    f'{tuple(shadow.shape)}')
            param.copy_(shadow)
    return model, config, int(checkpoint['global_step'])


@torch.no_grad()
def evaluate(args):
    model, config, step = _load_ema_model(args.checkpoint, args.nfe)
    dataset = load_from_disk(args.data)
    if hasattr(dataset, 'keys'):
        dataset = dataset['validation']
    if len(dataset) != 2000:
        raise RuntimeError(f'Expected full validation size 2000, got {len(dataset)}')

    exact_correct = 0
    cell_correct = 0
    cell_total = 0
    unknown_correct = 0
    unknown_total = 0
    for start in range(0, len(dataset), args.batch_size):
        end = min(start + args.batch_size, len(dataset))
        gold = torch.tensor(
            dataset[start:end]['input_ids'], dtype=torch.long, device='cuda')
        prompt_lens = np.full((len(gold),), PROMPT_LEN, dtype=np.int64)
        torch.manual_seed(args.seed + start)
        torch.cuda.manual_seed_all(args.seed + start)
        prediction = model.generate_samples(
            num_samples=len(gold), num_steps=args.nfe,
            prompt_tokens=gold, prompt_lens=prompt_lens)
        if not torch.equal(prediction[:, :PROMPT_LEN], gold[:, :PROMPT_LEN]):
            raise RuntimeError('Sampler changed the conditioned puzzle prefix')
        exact_correct += int(
            (prediction[:, PROMPT_LEN:] == gold[:, PROMPT_LEN:])
            .all(dim=1).sum())
        predicted_cells = prediction[:, SOLUTION_CELL_POS]
        gold_cells = gold[:, SOLUTION_CELL_POS]
        correct = predicted_cells == gold_cells
        unknown = gold[:, PUZZLE_CELL_POS] == 0
        cell_correct += int(correct.sum())
        cell_total += correct.numel()
        unknown_correct += int(correct[unknown].sum())
        unknown_total += int(unknown.sum())
        print(f'progress {end}/{len(dataset)} exact={exact_correct}', flush=True)

    result = {
        'name': args.name,
        'checkpoint': args.checkpoint,
        'global_step': step,
        'algo': str(config.algo.name),
        'split': 'validation',
        'n': len(dataset),
        'nfe': args.nfe,
        'weights': 'EMA',
        'sampling_seed': args.seed,
        'exact_correct': exact_correct,
        'exact_accuracy': exact_correct / len(dataset),
        'cell_accuracy': cell_correct / cell_total,
        'unknown_cell_accuracy': unknown_correct / unknown_total,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print('RESULT ' + json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--nfe', type=int, default=1)
    evaluate(parser.parse_args())
