"""Datasets and tokenizers: TinyGSM (GPT-2 tokenizer) and 180-token Sudoku."""
import itertools
import math
import os
import typing
from typing import Optional

import datasets
import tokenizers
import torch
import transformers

import utils

LOGGER = utils.get_logger(__name__)


class SflmSudokuTokenizer:
    """Port of s-flm `SudokuTokenizer`.

    Vocabulary (12 tokens):
      0     - empty cell (in partial grids)
      1-9   - cell digits
      10    - row separator (also doubles as EOS in s-flm)
      11    - BOS

    Sequence layout:
      total_seq_len = 180  ([BOS] puzzle(89) [BOS] solution(89))
      prompt_len    = 91   ([BOS] + puzzle(89) + [BOS])
      seq_len       = 89   per grid (81 digits + 8 row separators)
    """

    def __init__(self):
        self.empty_token_id = 0
        self.row_separator_id = 10
        self.bos_token_id = 11
        self.vocab_size = 12
        self.eos_token_id = 10
        self.pad_token_id = None
        self.mask_token = None
        self.mask_token_id = None

        self.grid_size = 9
        self.num_cells = self.grid_size * self.grid_size
        self.num_separators = self.grid_size - 1
        self.seq_len = self.num_cells + self.num_separators
        self.prompt_len = 1 + self.seq_len + 1
        self.total_seq_len = 2 * self.seq_len + 2

        self._id_to_str = {
            0: '_', 1: '1', 2: '2', 3: '3', 4: '4',
            5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
            10: '|', 11: '<BOS>',
        }

    def __len__(self):
        return self.vocab_size

    def decode(self, token_ids):
        return ' '.join(self._id_to_str.get(int(t), '?')
                        for t in token_ids)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(seq) for seq in sequences]


def _sflm_get_sudoku_dataset(config, tokenizer):
    """Generate or load the s-flm sudoku dataset (HF DatasetDict).

    Each example is `[BOS] partial_grid(89) [BOS] solution(89)` (180 tokens),
    with attention_mask 0 on the prompt (first 91) and 1 on the solution
    (last 89). The cache directory is keyed on (difficulty, num_train,
    num_valid, seed) so changing those produces a fresh cache.
    """
    from data_utils import sudoku_generator

    assert isinstance(tokenizer, SflmSudokuTokenizer), (
        f'sflm_sudoku dataset requires SflmSudokuTokenizer, '
        f'got {type(tokenizer).__name__}')
    difficulty = config.data.difficulty
    num_train = config.data.num_train
    num_valid = config.data.num_valid
    data_seed = config.data.data_seed
    num_workers = config.data.sudoku_num_workers

    save_dir = (f'{config.data.cache_dir}/sflm_sudoku'
                f'_{difficulty}_train{num_train}'
                f'_valid{num_valid}_seed{data_seed}')
    split_names = ['train', 'validation']
    if not all([
        utils.fsspec_exists(os.path.join(save_dir, split))
        for split in split_names
    ]):
        LOGGER.info(
            f'Generating sflm_sudoku dataset: difficulty={difficulty}, '
            f'num_train={num_train}, num_valid={num_valid}, '
            f'seed={data_seed}.')
        raw = sudoku_generator.generate_sudoku_dataset(
            num_train=num_train,
            num_valid=num_valid,
            difficulty=difficulty,
            seed=data_seed,
            tokenizer=tokenizer,
            num_workers=num_workers)
        dataset = datasets.DatasetDict({
            'train': datasets.Dataset.from_dict({
                'input_ids': raw['train']['input_ids'],
                'attention_mask': raw['train']['attention_mask'],
            }),
            'validation': datasets.Dataset.from_dict({
                'input_ids': raw['validation']['input_ids'],
                'attention_mask': raw['validation']['attention_mask'],
            }),
        })
        dataset.save_to_disk(save_dir)
        LOGGER.info(f'sflm_sudoku dataset saved to {save_dir}.')
    else:
        LOGGER.info(f'Loading sflm_sudoku dataset from {save_dir}.')
        dataset = datasets.load_from_disk(save_dir)
    oracle_depth_path = getattr(config.data, 'oracle_depth_path', None)
    scheduler_mode = str(getattr(config.algo, 'scheduler_mode', ''))
    if oracle_depth_path and scheduler_mode in ('alg_order', 'oracle_depth'):
        oracle_depth_path = str(oracle_depth_path)
        if not utils.fsspec_exists(oracle_depth_path):
            raise FileNotFoundError(
                f'Precomputed Sudoku oracle depths not found: {oracle_depth_path}')
        LOGGER.info(f'Loading precomputed Sudoku oracle depths from {oracle_depth_path}.')
        oracle = datasets.load_from_disk(oracle_depth_path)
        dataset = datasets.DatasetDict({
            split: datasets.concatenate_datasets(
                [dataset[split], oracle[split]], axis=1)
            for split in split_names
        })
    return dataset


def _sflm_get_tiny_gsm_dataset(config, tokenizer):
    """Port of s-flm `get_tiny_gsm_dataset` (HF DatasetDict).

    Downloads `TinyGSM/TinyGSM`, tokenizes each example as
    `[BOS] question sep answer [EOS]`, then either wraps (concat+chunk to
    `block_size`) or pads to `block_size`. attention_mask layout matches
    s-flm: 1 on supervised positions (answer + EOS, plus prompt if
    `train_on_prompt`, plus pad if `train_on_pad`), 0 elsewhere.

    The on-disk cache key is identical to s-flm's so caches built by one
    repo can be reused by the other.
    """
    mask_tag = 'full' if config.data.train_on_prompt else 'answer_only'
    filter_tag = '_filtered' if config.data.filter_too_long else ''
    wrap_tag = '_wrapped' if config.data.wrap else ''
    train_on_pad = '_train_on_pad' if config.data.train_on_pad else ''
    tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
    save_dir = (f'{config.data.cache_dir}/tiny_gsm_bs{config.model.length}'
                f'_{mask_tag}{filter_tag}{wrap_tag}{train_on_pad}_{tokenizer_tag}')
    split_names = ['train', 'validation']
    if not all([
        utils.fsspec_exists(os.path.join(save_dir, split))
        for split in split_names
    ]):
        LOGGER.info('Preparing tinygsm dataset.')
        ds = datasets.load_dataset(
            'TinyGSM/TinyGSM', split='train',
            cache_dir=config.data.cache_dir)

        EOS = tokenizer.eos_token_id
        BOS = tokenizer.bos_token_id
        PAD = tokenizer.pad_token_id
        sep_ids = tokenizer(config.data.separator,
                            add_special_tokens=False).input_ids
        block_size = config.model.length
        train_on_prompt = config.data.train_on_prompt

        def tokenize_qa(example):
            q_ids = tokenizer(
                example['question'].strip(),
                add_special_tokens=False).input_ids
            a_ids = tokenizer(
                example['code'].strip(),
                add_special_tokens=False).input_ids
            ids = [BOS] + q_ids + sep_ids + a_ids + [EOS]
            prompt_len = 1 + len(q_ids) + len(sep_ids)
            return {'input_ids': ids, 'prompt_len': prompt_len}

        tokenized = ds.map(
            tokenize_qa,
            num_proc=config.loader.num_workers,
            remove_columns=ds.column_names,
            desc='Tokenizing tinygsm')

        if config.data.filter_too_long:
            assert not config.data.wrap
            before = len(tokenized)
            tokenized = tokenized.filter(
                lambda x: len(x['input_ids']) <= block_size,
                num_proc=config.loader.num_workers,
                desc='Filtering too-long examples')
            LOGGER.info(
                f'Filtered tinygsm: {before} -> {len(tokenized)} '
                f'({before - len(tokenized)} removed)')

        if config.data.wrap:
            tokenized = tokenized.remove_columns('prompt_len')

            def wrap_batch(examples):
                all_ids = list(itertools.chain.from_iterable(
                    examples['input_ids']))
                total = (len(all_ids) // block_size) * block_size
                chunks = [all_ids[i:i + block_size]
                          for i in range(0, total, block_size)]
                masks = [[1] * block_size] * len(chunks)
                return {'input_ids': chunks, 'attention_mask': masks}

            tokenized = tokenized.map(
                wrap_batch,
                batched=True,
                batch_size=1000,
                num_proc=config.loader.num_workers,
                remove_columns=tokenized.column_names,
                desc='Wrapping tinygsm')
        else:
            def pad_and_mask(example):
                ids = example['input_ids']
                n = len(ids)
                prompt_len = example['prompt_len']
                if n >= block_size:
                    ids = ids[:block_size - 1] + [EOS]
                else:
                    ids = ids + [PAD] * (block_size - n)
                mask_start = 0 if train_on_prompt \
                    else min(prompt_len, block_size)
                if config.data.train_on_pad:
                    mask_end = block_size
                else:
                    mask_end = min(n, block_size)
                mask = [0] * mask_start \
                    + [1] * (mask_end - mask_start) \
                    + [0] * (block_size - mask_end)
                return {'input_ids': ids, 'attention_mask': mask}
            tokenized = tokenized.map(
                pad_and_mask,
                num_proc=config.loader.num_workers,
                desc='Padding tinygsm')

        tmp = tokenized.train_test_split(
            test_size=config.data.val_ratio,
            seed=config.data.val_seed)
        dataset = datasets.DatasetDict({
            'train': tmp['train'],
            'validation': tmp['test']})
        dataset.save_to_disk(save_dir)
    else:
        LOGGER.info(f'Loading tinygsm dataset from {save_dir}.')
        dataset = datasets.load_from_disk(save_dir)
    return dataset


def get_dataset(dataset_name, tokenizer, wrap, mode, cache_dir,
                insert_eos=True, block_size=1024, num_proc=None,
                streaming=False, revision: Optional[str] = None, config=None):
    del num_proc, streaming, revision
    eos_tag = '' if insert_eos else '_eosFalse'
    wrap_tag = 'wrapped' if wrap else 'unwrapped'
    _path = os.path.join(cache_dir, f'{dataset_name}_{mode}_bs{block_size}_{wrap_tag}{eos_tag}.dat')
    if utils.fsspec_exists(_path):
        LOGGER.info(f'Loading data from: {_path}')
        return datasets.load_from_disk(_path).with_format('torch')
    split = 'train' if mode == 'train' else 'validation'
    if dataset_name == 'tinygsm':
        return _sflm_get_tiny_gsm_dataset(config, tokenizer)[split].with_format('torch')
    if dataset_name == 'sudoku':
        return _sflm_get_sudoku_dataset(config, tokenizer)[split].with_format('torch')
    raise ValueError(f'Unsupported dataset: {dataset_name}')


class VocabSizeTokenizerWrapper:
    """Tokenizer wrapper that reports ``vocab_size == len(tokenizer)`` (i.e.
    counting tokens added after construction, such as ``[PAD]``).

    Ported from the s-flm repo. This repo's ``get_tokenizer`` does not wrap
    tokenizers, but s-flm-trained checkpoints (e.g. the MDLM TinyGSM ckpt)
    pickled a reference to this class in their saved hyperparameters, so it must
    exist here for ``torch.load`` to unpickle them. ``algo.MDLM`` mirrors the
    wrapper's effect directly by sizing its vocab from ``len(tokenizer)``.
    """

    def __init__(self, tokenizer):
        object.__setattr__(self, '_tokenizer', tokenizer)

    def _wrapped(self):
        return object.__getattribute__(self, '_tokenizer')

    @property
    def vocab_size(self):
        return len(self._wrapped())

    def __len__(self):
        return len(self._wrapped())

    def __call__(self, *args, **kwargs):
        return self._wrapped()(*args, **kwargs)

    def __getattr__(self, name):
        if name == '_tokenizer':
            raise AttributeError(name)
        return getattr(self._wrapped(), name)

    def __setattr__(self, name, value):
        if name == '_tokenizer':
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped(), name, value)

    def __repr__(self):
        return f'Wrapped<{self._wrapped()}>'


def get_tokenizer(config):
    if config.data.tokenizer_name_or_path == 'sudoku':
        return SflmSudokuTokenizer()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.data.tokenizer_name_or_path)
    if isinstance(tokenizer, (transformers.GPT2TokenizerFast, transformers.GPT2Tokenizer)):
        tokenizer._tokenizer.post_processor = tokenizers.processors.BertProcessing(
            (tokenizer.bos_token, tokenizer.bos_token_id),
            (tokenizer.eos_token, tokenizer.eos_token_id))
    if tokenizer.bos_token is None:
        if tokenizer.cls_token is None:
            raise AttributeError(f'Tokenizer must have a bos_token or cls_token: {tokenizer}')
        tokenizer.bos_token = tokenizer.cls_token
    if tokenizer.eos_token is None:
        if tokenizer.sep_token is None:
            raise AttributeError(f'Tokenizer must have a eos_token or sep_token: {tokenizer}')
        tokenizer.eos_token = tokenizer.sep_token
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    return tokenizer


def get_dataloaders(config, tokenizer, skip_train=False,
                    skip_valid=False, valid_seed=None):
    num_gpus = torch.cuda.device_count()
    assert (config.loader.global_batch_size
            == (config.loader.batch_size
                * config.trainer.num_nodes
                * num_gpus
                * config.trainer.accumulate_grad_batches))
    if config.loader.global_batch_size % (
            num_gpus * config.trainer.accumulate_grad_batches) != 0:
        raise ValueError(
            f'Train Batch Size {config.training.batch_size}'
            f'not divisible by {num_gpus} gpus with accumulation '
            f'{config.trainer.accumulate_grad_batches}.')
    if config.loader.eval_global_batch_size % num_gpus != 0:
        raise ValueError(
            f'Eval Batch Size for {config.loader.eval_batch_size} '
            f'not divisible by {num_gpus}.')
    if skip_train:
        train_set = None
    else:
        train_set = get_dataset(
            config.data.train,
            tokenizer,
            mode='train',
            wrap=config.data.wrap,
            insert_eos=config.data.insert_train_eos,
            cache_dir=config.data.cache_dir,
            block_size=config.model.length,
            streaming=config.data.streaming,
            num_proc=config.loader.num_workers,
            revision=config.data.get("train_revision", None),
            config=config)

    validation_split = 'validation'
    if skip_valid:
        valid_set = None
    else:
        valid_set = get_dataset(
            config.data.valid,
            tokenizer,
            wrap=config.data.wrap,
            mode=validation_split,
            cache_dir=config.data.cache_dir,
            insert_eos=config.data.insert_valid_eos,
            block_size=config.model.length,
            streaming=config.data.streaming,
            num_proc=config.loader.num_workers,
            revision=config.data.get("valid_revision", None),
            config=config)

    if skip_train:
        train_loader = None
    else:
        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=config.loader.batch_size,
            num_workers=config.loader.num_workers,
            pin_memory=config.loader.pin_memory,
            shuffle=not config.data.streaming,
            persistent_workers=config.loader.num_workers > 0)
        train_loader.tokenizer = tokenizer
    if skip_valid:
        valid_loader = None
    else:
        if valid_seed is None:
            shuffle_valid = False
            generator = None
        else:
            shuffle_valid = True
            generator = torch.Generator().manual_seed(valid_seed)
        valid_loader = torch.utils.data.DataLoader(
            valid_set,
            batch_size=config.loader.eval_batch_size,
            num_workers=config.loader.num_workers,
            pin_memory=config.loader.pin_memory,
            shuffle=shuffle_valid,
            generator=generator)
        # Will be used in generative perplexity calculation
        valid_loader.tokenizer = tokenizer

    return train_loader, valid_loader


# Samplers adapted from: https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/fault_tolerant_sampler.py


class RandomFaultTolerantSampler(torch.utils.data.RandomSampler):

    def __init__(self, *args, generator=None, **kwargs):
        # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
        # which should be reproducible if pl.seed_everything was called beforehand.
        # This means that changing the seed of the experiment will also change the
        # sampling order.
        if generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)
        kwargs.pop('shuffle', None)
        super().__init__(*args, generator=generator, **kwargs)
        self.counter = 0
        self.restarting = False

    def state_dict(self):
        return {'random_state': self.generator.get_state(),
                'counter': self.counter}

    def load_state_dict(self, state_dict):
        self.generator.set_state(state_dict.get('random_state'))
        self.counter = state_dict['counter']
        # self.start_counter = self.counter
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.

    def __iter__(self) -> typing.Iterator[int]:
        n = len(self.data_source)

        self.state = self.generator.get_state()
        indices = torch.randperm(n, generator=self.generator).tolist()

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0


class FaultTolerantDistributedSampler(torch.utils.data.DistributedSampler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counter = 0
        self.restarting = False

    def state_dict(self):
        return {'epoch': self.epoch, 'counter': self.counter}

    def load_state_dict(self, state_dict):
        self.epoch = state_dict['epoch']
        self.counter = state_dict['counter']
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.
    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # type: ignore[arg-type]
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(
                    padding_size / len(indices)))[:padding_size]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0
