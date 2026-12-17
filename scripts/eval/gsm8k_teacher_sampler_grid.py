"""Shard a full-GSM8K DF-teacher sampler grid across GPUs.

Every sampler integrates the teacher's continuous policy clock and state on a
uniform grid of NFE intervals and decodes the final state by argmax.  Raw
predictions and a per-shard progress file are flushed after every global batch.

    prepare   --out DIR --checkpoint CKPT --plan PLAN.json [--steps ...]
    worker    --out DIR --checkpoint CKPT --shard i --shards n
    summarize --out DIR
"""
import argparse
from collections import defaultdict
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ['WANDB_MODE'] = 'disabled'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['DIT_USE_COMPILE'] = '0'

import torch
import torch.nn.functional as F
import hashlib
from schedulers import AdaptiveScheduler

DEFAULT_STEPS = [1, 2, 4, 8, 16, 32, 64, 128]


def digest(path):
    obj = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            obj.update(b)
    return obj.hexdigest()


def load_model(checkpoint):
    import main  # noqa: F401 - register project resolvers
    from dataloader import get_tokenizer
    from models.dit import DIT
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['hyper_parameters']['config']
    tok = get_tokenizer(cfg)
    model = DIT(cfg, len(tok))
    state = {k[9:].replace('._orig_mod.', '.'): v for k, v in saved['state_dict'].items()
             if k.startswith('backbone.')}
    model.load_state_dict(state, strict=True)
    params, shadows = list(model.parameters()), saved['ema']['shadow_params']
    assert len(params) == len(shadows)
    with torch.no_grad():
        for p, q in zip(params, shadows):
            assert p.shape == q.shape
            p.copy_(q)
    return model.cuda().eval().requires_grad_(False), tok, cfg, saved.get('global_step')


def prepare(args, out):
    import main  # noqa: F401
    from dataloader import get_tokenizer
    from data_utils.gsm8k_test_data import load_gsm8k_test_eval
    checkpoint = Path(args.checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = saved['hyper_parameters']['config']
    tok = get_tokenizer(cfg)
    ds, gold, n = load_gsm8k_test_eval(
        str(ROOT / 'data/gsm8k_test.json'), tok, cfg.model.length,
        separator=cfg.data.separator)
    assert n == 1319 and len(ds) == 1319 and all(g is not None for g in gold)
    examples = [dict(index=i, tokens=ds.tokens[i].tolist(),
                     plen=int(ds.prompt_len[i]), gold=gold[i]) for i in range(n)]
    if not args.plan:
        raise SystemExit('prepare requires --plan')
    plan = json.loads(Path(args.plan).read_text())
    if args.names:
        plan = {name: plan[name] for name in args.names}
    bad = [name for name, spec in plan.items() if spec.get('kind') != 'continuous']
    if bad:
        raise SystemExit(f'only continuous samplers are supported: {bad}')
    (out / 'examples.json').write_text(json.dumps(examples))
    (out / 'plan.json').write_text(json.dumps(plan, indent=2))
    metadata = dict(
        teacher=str(checkpoint), teacher_sha256=digest(checkpoint), weights='EMA',
        checkpoint_step=saved.get('global_step'), dataset='GSM8K test full set',
        n=1319, seed=args.seed, batch_size=args.batch, steps=args.steps,
        samplers=list(plan), shards=args.shards, code_timeout=args.timeout,
        continuous_integration='exponential clock; exact-affine state eps=0; final state argmax',
        initial_noise='seed + global batch start, reset for each sampler/NFE',
        initial_noise_scale=args.noise_scale,
        script_sha256=digest(Path(__file__)),
        source_plan=str(Path(args.plan).resolve()),
        date_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'Prepared {len(plan)} samplers x {len(args.steps)} NFEs on 1319 examples')


def continuous_sample(lp_at, x0, given, spec, steps):
    x, local = x0.clone(), given.float()
    scheduler = AdaptiveScheduler({k: v for k, v in spec.items() if k != 'kind'})
    for j in range(steps):
        s = torch.full((len(x),), j / steps, device=x.device)
        t = torch.full_like(s, (j + 1) / steps)
        lp = lp_at(x, local)
        x, new_local, ratio = scheduler.step(
            lp, x, local, s, t, given, 'exp', eps=0.)
        local = new_local
    assert bool((local == 1).all())
    return x.argmax(-1)


def worker(args, out):
    from utils_gsm8k import score_sample
    torch.set_num_threads(2)
    model, tok, cfg, _ = load_model(args.checkpoint)
    examples = json.loads((out / 'examples.json').read_text())
    plan = json.loads((out / 'plan.json').read_text())
    stream = (out / f'predictions_{args.shard}.jsonl').open('x')
    counts = defaultdict(lambda: [0, 0])
    began = time.monotonic()

    from models.dit import cap_logits

    def lp_at(x, local):
        return cap_logits(model(x, local).float()).log_softmax(-1)

    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(examples), args.batch)):
            if batch_index % args.shards != args.shard:
                continue
            batch = examples[start:start + args.batch]
            tokens = torch.tensor([row['tokens'] for row in batch], device='cuda')
            plen = torch.tensor([row['plen'] for row in batch], device='cuda')
            given = torch.arange(tokens.shape[1], device='cuda')[None] < plen[:, None]
            clean = F.one_hot(tokens, len(tok)).float()
            for name, spec in plan.items():
                for steps in args.steps:
                    torch.manual_seed(args.seed + start)
                    x0 = args.noise_scale * torch.randn(
                        len(batch), tokens.shape[1], len(tok),
                        device='cuda', dtype=torch.float32)
                    x0 = torch.where(given[..., None], clean, x0)
                    pred = continuous_sample(lp_at, x0, given, spec, steps)
                    assert torch.equal(pred[given], tokens[given])
                    for b, row in enumerate(batch):
                        completion = tok.decode(pred[b, row['plen']:].tolist())
                        with contextlib.redirect_stdout(io.StringIO()):
                            correct, answer = score_sample(
                                completion, row['gold'], timeout_s=args.timeout,
                                return_answer=True)
                        if isinstance(answer, int) and answer.bit_length() > 13000:
                            answer = '<huge integer>'
                        stream.write(json.dumps(dict(
                            index=row['index'], sampler=name, steps=steps,
                            correct=bool(correct), gold=row['gold'],
                            prediction=str(answer), completion=completion,
                            token_ids=pred[b].tolist(), batch_start=start)) + '\n')
                        counts[(name, steps)][0] += bool(correct)
                        counts[(name, steps)][1] += 1
            stream.flush()
            progress = [dict(sampler=k[0], steps=k[1], correct=v[0], n=v[1])
                        for k, v in counts.items()]
            (out / f'progress_{args.shard}.json').write_text(json.dumps(dict(
                batches=sum(v[1] for v in counts.values()) // (len(plan) * len(args.steps) * args.batch),
                seconds=time.monotonic() - began, results=progress), indent=2))
            print('BATCH', args.shard, start, 'seconds', round(time.monotonic() - began, 1), flush=True)
    stream.close()
    (out / f'done_{args.shard}.json').write_text(json.dumps(
        dict(seconds=time.monotonic() - began)))


def summarize(args, out):
    plan = json.loads((out / 'plan.json').read_text())
    records = {}
    for path in sorted(out.glob('predictions_*.jsonl')):
        for line in path.open():
            row = json.loads(line)
            key = row['sampler'], row['steps'], row['index']
            assert key not in records
            records[key] = row
    assert len(list(out.glob('done_*.json'))) == args.shards
    results = []
    for name in plan:
        for steps in args.steps:
            rows = [records[(name, steps, i)] for i in range(1319)]
            correct = sum(row['correct'] for row in rows)
            results.append(dict(sampler=name, steps=steps, correct=correct,
                                n=1319, accuracy=correct / 1319))
    expected = len(plan) * len(args.steps) * 1319
    assert len(records) == expected
    (out / 'summary.json').write_text(json.dumps(
        dict(results=results, validated_predictions=expected), indent=2))
    lines = ['| Sampler | ' + ' | '.join(map(str, args.steps)) + ' |',
             '|---|' + '|'.join('---:' for _ in args.steps) + '|']
    for name in plan:
        cells = [next(r for r in results if r['sampler'] == name and r['steps'] == step)
                 for step in args.steps]
        lines.append('| ' + name + ' | ' + ' | '.join(
            f"{r['correct']}/1319 ({100*r['accuracy']:.2f}%)" for r in cells) + ' |')
    (out / 'TABLE.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'worker', 'summarize'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--plan', help='prepare: JSON map of sampler name to sampler spec')
    parser.add_argument('--checkpoint', required=True, help='Teacher checkpoint')
    parser.add_argument('--names', nargs='+')
    parser.add_argument('--steps', nargs='+', type=int, default=DEFAULT_STEPS)
    parser.add_argument('--shards', type=int, default=8)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=5.)
    parser.add_argument('--noise-scale', type=float, default=1.,
                        help='Std of the initial Gaussian state (training uses 1)')
    args = parser.parse_args()
    if not args.steps or any(step < 1 for step in args.steps):
        parser.error('steps must be positive')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'prepare':
        prepare(args, out)
    elif args.mode == 'worker':
        worker(args, out)
    else:
        summarize(args, out)


if __name__ == '__main__':
    main()
