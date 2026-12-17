"""Evaluate a TinyGSM aFMLM student on GSM8K test.

The model is rebuilt from the checkpoint's own saved config (sampler and
clock) and samples with EMA weights.  Prompts are the natural-language
GSM8K test questions; the generated program is executed and its result is
compared with the gold ``#### N`` answer.  Initial noise is seeded by
``seed + batch start``, so results depend on the batch size.

``data/gsm8k_test.json`` is used when present; otherwise the loader downloads
the official ``openai/gsm8k`` test split into ``data/hf_cache``.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--steps', nargs='+', type=positive, default=[1, 2, 4, 8, 16, 32])
    p.add_argument('--batch-size', type=positive, default=8)
    p.add_argument('--num-examples', type=int, default=256,
                   help='problems after prompt-length filtering; 0 = whole test set')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=202)
    p.add_argument('--weights', choices=['ema', 'raw'], default='ema')
    p.add_argument('--gsm8k-json', default=str(ROOT / 'data/gsm8k_test.json'),
                   help='GSM8K test JSON; missing file falls back to the HF openai/gsm8k test split')
    p.add_argument('--max-prompt-frac', type=float, default=.5,
                   help='drop problems whose tokenized prompt exceeds this fraction of model.length')
    p.add_argument('--device', default='cuda:0', help='single device; select GPU with CUDA_VISIBLE_DEVICES')
    p.add_argument('--timeout', type=float, default=5.)
    p.add_argument('--output', help='new output directory; existing directory is not overwritten')
    return p


def run(args):
    if args.num_examples < 0 or args.offset < 0 or args.timeout <= 0:
        raise ValueError('num-examples/offset must be >= 0 and timeout must be > 0')
    if not 0 < args.max_prompt_frac < 1:
        raise ValueError('max-prompt-frac must be in (0, 1)')
    os.environ['WANDB_MODE'] = 'disabled'
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from omegaconf import OmegaConf, open_dict
    from algo import AFMLM
    from checkpoint_compat import normalize_flow_config
    from dataloader import get_tokenizer
    from data_utils.gsm8k_test_data import load_gsm8k_test_eval
    from utils_gsm8k import score_sample

    torch.set_num_threads(4)
    checkpoint = Path(args.checkpoint).resolve()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = normalize_flow_config(OmegaConf.create(saved['hyper_parameters']['config']))
    builders = {'afmlm': AFMLM}
    if cfg.algo.name not in builders or cfg.data.train != 'tinygsm':
        raise ValueError(f'expected a TinyGSM {"/".join(builders)} checkpoint, '
                         f'got algo={cfg.algo.name} data={cfg.data.train}')
    if args.weights == 'ema' and (not saved.get('ema') or cfg.training.ema <= 0):
        raise ValueError('EMA requested but checkpoint has no EMA; use --weights raw')
    with open_dict(cfg):
        cfg.wandb = None
        cfg.mode = 'sample_eval'
        cfg.eval.disable_ema = args.weights == 'raw'
        cfg.eval.compute_generative_perplexity = False
    tokenizer = get_tokenizer(cfg)
    # n=None keeps the full test set so --offset indexes the filtered list the
    # same way across runs; prompt-length filtering happens inside the loader.
    dataset, gold_answers, kept = load_gsm8k_test_eval(
        args.gsm8k_json, tokenizer, cfg.model.length, n=None,
        separator=cfg.data.get('separator', '\n'),
        max_prompt_frac=args.max_prompt_frac)
    if args.offset >= kept:
        raise ValueError(f'offset must be < {kept} retained problems')
    stop = kept if args.num_examples == 0 else min(kept, args.offset + args.num_examples)
    output = (Path(args.output) if args.output
              else ROOT / 'outputs/eval_results' / f'gsm8k_{cfg.algo.name}_{time.time_ns()}')
    output.mkdir(parents=True, exist_ok=False)
    prepared, skipped = [], []
    for index in range(args.offset, stop):
        gold = gold_answers[index]
        if gold is None:
            # No `#### N` marker to compare against; scoring would be undefined.
            skipped.append(index)
            continue
        plen = int(dataset.prompt_len[index])
        prepared.append((index, dataset.tokens[index].tolist(), plen, str(gold)))
    metadata = dict(checkpoint=str(checkpoint), checkpoint_step=saved.get('global_step'),
                    algo=cfg.algo.name,
                    dataset='actual GSM8K test; indices after prompt-length filtering',
                    gsm8k_json=args.gsm8k_json, retained_after_filter=kept,
                    max_prompt_frac=args.max_prompt_frac, weights=args.weights,
                    requested=args.num_examples, offset=args.offset,
                    selected=stop - args.offset, eligible=len(prepared),
                    missing_gold_indices=skipped, seed=args.seed, batch_size=args.batch_size,
                    steps=args.steps,
                    metric='gold `#### N` numeric answer accuracy over executed generated code',
                    noise='seed + batch start, reset for each NFE; batch-size dependent',
                    config=OmegaConf.to_container(cfg, resolve=True))
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'gsm8k_test: retained={kept}, selected={stop - args.offset}, '
          f'eligible={len(prepared)}, missing gold={len(skipped)}', flush=True)
    if not prepared:
        raise ValueError('no evaluable gold answers in selected problems')
    model = builders[cfg.algo.name](cfg, tokenizer=tokenizer)
    model.on_load_checkpoint(saved)
    # Frozen teacher weights are irrelevant to student-only inference, and a
    # distilled checkpoint may or may not carry them depending on the algo.
    state = {k: v for k, v in saved['state_dict'].items() if not k.startswith('teacher_model.')}
    incompatible = model.load_state_dict(state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [k for k in incompatible.missing_keys if not k.startswith('teacher_model.')]
    if unexpected or missing:
        raise RuntimeError(f'state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}')
    if args.weights == 'ema':
        expected = saved['ema']['shadow_params']
        actual = model.ema.shadow_params
        if len(expected) != len(actual) or any(not torch.equal(x, y) for x, y in zip(expected, actual)):
            raise RuntimeError('EMA did not restore exactly; refusing to report fallback RAW weights as EMA')
    del saved, state
    model.to(args.device)
    if hasattr(model, '_eval_mode'):
        model._eval_mode()
    model.eval().requires_grad_(False)
    results = []
    with torch.inference_mode():
        for steps in args.steps:
            correct_count, began = 0, time.monotonic()
            with (output / f'gsm8k_test_steps{steps}.jsonl').open('x') as stream:
                for start in range(0, len(prepared), args.batch_size):
                    batch = prepared[start:start + args.batch_size]
                    ids = torch.tensor([x[1] for x in batch], device=args.device)
                    lens = torch.tensor([x[2] for x in batch], device=args.device)
                    given = torch.arange(ids.shape[1], device=args.device)[None] < lens[:, None]
                    # Supply only prompt tokens; the loader already pads the rest.
                    prompts = torch.where(given, ids, tokenizer.pad_token_id)
                    torch.manual_seed(args.seed + start)
                    pred = model.generate_samples(len(batch), num_steps=steps,
                                                  prompt_tokens=prompts, prompt_lens=lens)
                    if not torch.equal(pred[given], ids[given]):
                        raise RuntimeError('sampler changed prompt tokens')
                    pred = pred.cpu()
                    for j, (index, _, plen, gold) in enumerate(batch):
                        completion = tokenizer.decode(pred[j, plen:])
                        with contextlib.redirect_stdout(io.StringIO()):
                            correct, answer = score_sample(completion, gold, timeout_s=args.timeout, return_answer=True)
                        correct_count += bool(correct)
                        answer = '<huge integer>' if isinstance(answer, int) and answer.bit_length() > 13000 else str(answer)
                        stream.write(json.dumps(dict(index=index, steps=steps, gold=gold, prediction=answer,
                                                     correct=bool(correct), prompt=tokenizer.decode(pred[j, :plen]),
                                                     completion=completion)) + '\n')
                    stream.flush()
            result = dict(steps=steps, correct=correct_count, total=len(prepared),
                          accuracy=correct_count / len(prepared), seconds=time.monotonic()-began)
            results.append(result)
            (output / 'results.json').write_text(json.dumps(results, indent=2))
            print(f'T={steps}: {correct_count}/{len(prepared)} = {100*result["accuracy"]:.2f}%', flush=True)
    print(f'Results: {output.resolve()}', flush=True)


if __name__ == '__main__':
    run(parser().parse_args())
