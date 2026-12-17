import itertools
import json
import os

from dataclasses import dataclass


import hydra.utils
import lightning as L
import numpy as np
import torch
import transformers
import dataloader
import metrics
import models
from omegaconf import ListConfig


@dataclass
class Loss:
    loss: torch.FloatTensor
    nlls: torch.FloatTensor
    prior_loss: torch.FloatTensor
    num_tokens: torch.FloatTensor


class LogLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-3  # To be consistent with SEDD: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/0605786da5ccb5747545e26d66fdf477187598b6/noise_lib.py#L56

    def forward(self, t):
        t = (1 - self.eps) * t
        alpha_t = 1 - t
        dalpha_t = - (1 - self.eps) + t * 0
        assert alpha_t.shape == dalpha_t.shape
        return dalpha_t, alpha_t


def sample_categorical(categorical_probs, temperature=1.0):
    if temperature != 1.0:
        categorical_probs = categorical_probs.pow(1.0 / temperature)
    gumbel_norm = (
        1e-10
        - (torch.rand_like(categorical_probs) + 1e-10).log())
    return (categorical_probs / gumbel_norm).argmax(dim=-1)


class TrainerBase(L.LightningModule):
    def __init__(
            self,
            config,
            tokenizer: transformers.PreTrainedTokenizer,
            vocab_size=None):
        super().__init__()
        self.save_hyperparameters()
        self.config = config
        if hasattr(self.config.algo, 'ignore_bos'):
            self.ignore_bos = config.algo.ignore_bos
        else:
            self.ignore_bos = False
        if hasattr(self.config.algo, 'loss_type'):
            self.loss_type = config.algo.loss_type
        self.tokenizer = tokenizer
        if vocab_size is None:
            self.vocab_size = len(self.tokenizer)
        else:
            self.vocab_size = vocab_size
        self.sampler = self.config.sampling.predictor
        self.antithetic_sampling = self.config.training.antithetic_sampling
        self.parameterization = self.config.algo.parameterization
        if self.config.algo.backbone != 'dit':
            raise ValueError(f'Unsupported backbone: {self.config.algo.backbone}')
        self.backbone = models.dit.DIT(self.config, vocab_size=self.vocab_size)

        self._pending_ema_state = None
        self.T = self.config.algo.T
        self.num_tokens = self.config.model.length
        self.softplus = torch.nn.Softplus()
        self.p_nucleus = self.config.sampling.p_nucleus
        # Noise Schedule
        self.noise = LogLinear()

        self.is_sflm_sudoku = getattr(self.config.data,
                                      'tokenizer_name_or_path', '') == 'sudoku'
        self.metrics = metrics.Metrics(
            gen_ppl_eval_model_name_or_path=self.config.eval.gen_ppl_eval_model_name_or_path,
            eval_ppl_batch_size=self.config.eval.perplexity_batch_size,
            is_sudoku=False)
        # Lazily populated on first sflm_sudoku validation.
        self._sflm_sudoku_eval_cache = None
        # Lazily populated on first sflm_sudoku train-set accuracy probe
        # (eval.sflm_sudoku_eval_train).
        self._sflm_sudoku_train_eval_cache = None
        # Lazily populated on first validation that needs the real GSM8K
        # test prompts (see gsm8k_test_data.load_gsm8k_test_eval).
        self._gsm8k_test_eval_cache = None

        if self.config.training.ema > 0:
            self.ema = models.ema.ExponentialMovingAverage(
            self._get_parameters(),
            decay=self.config.training.ema)
        else:
            self.ema = None


        self.lr = self.config.optim.lr
        self.sampling_eps = self.config.training.sampling_eps
        self.time_conditioning = self.config.algo.time_conditioning
        self.neg_infinity = -1000000.0
        self.fast_forward_epochs = None
        self.fast_forward_batches = None
        self.target_tokens = None

    def _apply_generation_constraints(self, log_probs, given_mask):
        """Apply an optional tokenizer-defined alphabet at generated positions."""
        token_ids = getattr(self.tokenizer, 'generation_token_ids', None)
        if token_ids is None:
            return log_probs
        if not token_ids or any(i < 0 or i >= self.vocab_size for i in token_ids):
            raise ValueError('generation_token_ids must contain valid vocabulary IDs')
        generated = ~given_mask.bool()
        allowed = torch.zeros(self.vocab_size, device=log_probs.device, dtype=torch.bool)
        allowed[list(token_ids)] = True
        invalid = ~allowed.view(1, 1, -1)
        masked = log_probs.masked_fill(generated.unsqueeze(-1) & invalid,
                                       self.neg_infinity)
        return torch.log_softmax(masked.float(), dim=-1).to(log_probs.dtype)


    def _validate_configuration(self):
        assert self.config.algo.backbone in {'dit', 'hf_dit'}
        if self.config.algo.parameterization == 'ar':
            assert not self.config.algo.time_conditioning
            assert self.config.prior.type == 'none'

        if self.parameterization in {'score', 'mean'}:
            assert self.time_conditioning
        if self.T > 0:
            assert self.parameterization != 'score'

    def to(self, *args, **kwargs):
        self = super().to(*args, **kwargs)
        self.metrics.to(*args, **kwargs)
        return self

    def q_xt(self, x, alpha_t):
        raise NotImplementedError

    def _get_parameters(self):
        return itertools.chain(self.backbone.parameters(),
                               self.noise.parameters())

    def _eval_mode(self):
        if self.ema and not self.config.eval.disable_ema:
            print('Copying EMA parameters to model')
            self.ema.store(self._get_parameters())
            self.ema.copy_to(self._get_parameters())
        else:
            print('No EMA parameters')
        self.backbone.eval()
        self.noise.eval()

    def _train_mode(self):
        if self.ema:
            self.ema.restore(self._get_parameters())
        self.backbone.train()
        self.noise.train()

    def load_state_dict(self, state_dict, strict=True):
        if any('_orig_mod' in k for k in state_dict.keys()):
            new_state_dict = {}
            for k, v in state_dict.items():
                new_key = k.replace('._orig_mod.', '.')
                new_state_dict[new_key] = v
            state_dict = new_state_dict
        
        if hasattr(self, 'teacher_model') and self.teacher_model is not None:
            filtered_state_dict = {}
            for k, v in state_dict.items():
                if not k.startswith('teacher_model.'):
                    filtered_state_dict[k] = v
            state_dict = filtered_state_dict

        ret = super().load_state_dict(state_dict, strict=strict)
        
        if self.ema:
            ema_sd = getattr(self, "_pending_ema_state", None)
            ema_loaded = False

            if ema_sd is not None:
                try:
                    self.ema.load_state_dict(ema_sd)
                    # Match EMA semantics: shadow_params only ever covers
                    # requires_grad params (models.ema filters on it), so
                    # compare against the same subset — otherwise a model
                    # with frozen parts (FLMHybrid train_stage=scheduler:
                    # frozen denoiser, scheduler-only shadow) always
                    # "count-mismatches" and silently loses its EMA.
                    current_params = [p for p in self._get_parameters()
                                      if p.requires_grad]

                    if len(self.ema.shadow_params) == len(current_params):
                        shapes_match = all(
                            s.shape == p.shape
                            for s, p in zip(self.ema.shadow_params, current_params)
                        )
                        if shapes_match:
                            ema_loaded = True
                        else:
                            print("[WARNING] EMA shape mismatch - will reinitialize from loaded weights")
                    else:
                        print("[WARNING] EMA count mismatch - will reinitialize from loaded weights")

                except Exception as e:
                    print(f"[WARNING] Failed to load EMA after weights load: {e}")

            if not ema_loaded:
                print("Initializing EMA from loaded model weights")
                import models.ema
                self.ema = models.ema.ExponentialMovingAverage(
                    list(self._get_parameters()),
                    decay=self.config.training.ema
                )

            self._pending_ema_state = None

        return ret

    def on_load_checkpoint(self, checkpoint):
        if self.ema:
            self._pending_ema_state = checkpoint.get('ema', None)
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py#L41
        self.fast_forward_epochs = checkpoint['loops'][
            'fit_loop']['epoch_progress']['current']['completed']
        self.fast_forward_batches = checkpoint['loops'][
            'fit_loop']['epoch_loop.batch_progress'][
            'current']['completed']

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            checkpoint['ema'] = self.ema.state_dict()
        # Copied from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/tasks/seq.py
        # ['epoch_loop.batch_progress']['total']['completed']
        # is 1 iteration behind, so we're using the optimizer's progress.
        checkpoint['loops']['fit_loop'][
            'epoch_loop.batch_progress']['total'][
            'completed'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['total'][
            'completed'] * self.trainer.accumulate_grad_batches
        checkpoint['loops']['fit_loop'][
            'epoch_loop.batch_progress']['current'][
            'completed'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['current'][
            'completed'] * self.trainer.accumulate_grad_batches
        # _batches_that_stepped tracks the number of global steps,
        # not the number of local steps, so we don't multiply with
        # self.trainer.accumulate_grad_batches here.
        checkpoint['loops']['fit_loop'][
            'epoch_loop.state_dict'][
            '_batches_that_stepped'] = checkpoint['loops']['fit_loop'][
            'epoch_loop.automatic_optimization.optim_progress'][
                'optimizer']['step']['total']['completed']
        if 'sampler' not in checkpoint.keys():
            checkpoint['sampler'] = {}
        if hasattr(self.trainer.train_dataloader.sampler,
                   'state_dict'):
            sampler_state_dict = self.trainer.\
                train_dataloader.sampler.state_dict()
            checkpoint['sampler'][
                'random_state'] = sampler_state_dict.get(
                'random_state', None)
        else:
            checkpoint['sampler']['random_state'] = None

    def on_train_start(self):
        if self.ema:
            self.ema.move_shadow_params_to_device(self.device)
        # Adapted from:
        # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py
        distributed = (
            self.trainer._accelerator_connector.use_distributed_sampler
            and self.trainer._accelerator_connector.is_distributed)
        if distributed:
            sampler_cls = dataloader.FaultTolerantDistributedSampler
        else:
            sampler_cls = dataloader.RandomFaultTolerantSampler
        updated_dls = []
        for dl in self.trainer.fit_loop._combined_loader.flattened:
            if hasattr(dl.sampler, 'shuffle'):
                dl_sampler = sampler_cls(dl.dataset, shuffle=dl.sampler.shuffle)
            else:
                dl_sampler = sampler_cls(dl.dataset)
            if (distributed
                and self.fast_forward_epochs is not None
                    and self.fast_forward_batches is not None):
                dl_sampler.load_state_dict({'epoch': self.fast_forward_epochs, 'counter': (self.fast_forward_batches * self.config.loader.batch_size)})
            updated_dls.append(
                torch.utils.data.DataLoader(
                    dl.dataset,
                    batch_size=self.config.loader.batch_size,
                    num_workers=self.config.loader.num_workers,
                    pin_memory=self.config.loader.pin_memory,
                    sampler=dl_sampler,
                    shuffle=False,
                    persistent_workers=self.config.loader.num_workers > 0))
        self.trainer.fit_loop._combined_loader.flattened = updated_dls

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if self.ema:
            self.ema.update(self._get_parameters())

    def _process_sigma(self, sigma):
        raise NotImplementedError

    def _process_model_output(self, model_output, xt, sigma):
        raise NotImplementedError

    def forward(self, xt, sigma, sigma_prime=None, use_jvp_attn=False, **kwargs):

        sigma = self._process_sigma(sigma)
        if sigma_prime is not None:
            sigma_prime = self._process_sigma(sigma_prime)
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
            model_output = self.backbone(xt, sigma, sigma_prime, use_jvp_attn=use_jvp_attn, **kwargs)
        
        return self._process_model_output(
            model_output=model_output, xt=xt, sigma=sigma)

    def on_train_epoch_start(self):
        self.metrics.reset()
        assert self.metrics.train_nlls.nll.mean_value == 0
        assert self.metrics.train_nlls.nll.weight == 0

    def training_step(self, batch, batch_idx):
        current_accumulation_step = (
            batch_idx % self.trainer.accumulate_grad_batches)

        losses = self._loss(batch['input_ids'],
                            batch['attention_mask'],
                            current_accumulation_step,
                            train_mode=True,
                            xT=None if 'xT' not in batch else batch['xT'],
                            given_t=batch['given_t'] if 'given_t' in batch else None,
                            not_sampling_t=self.config.training.not_sampling_t
                            )
        self.metrics.update_train(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        self.log(name='trainer/loss',
                 value=losses.loss.item(),
                 on_step=True,
                 on_epoch=False,
                 sync_dist=True)
        return losses.loss

    def on_train_epoch_end(self):
        # NOTE:
        # Originally, this method re-logged validation NLL metrics at the end
        # of every *training* epoch by iterating over `self.metrics.valid_nlls`
        # and calling `.compute()` again.
        #
        # That extra logging turned out to be a non-trivial bottleneck and also
        # caused `val/*` metrics to appear much more frequently in WandB than
        # actual validation runs (which already log in `on_validation_epoch_end`).
        #
        # We therefore keep this hook but make it a no-op to avoid the
        # unnecessary per-train-epoch metric computation/logging. All
        # validation-related metrics are still logged from
        # `on_validation_epoch_end`, which is called whenever validation runs.
        return

    def on_validation_epoch_start(self):
        self.metrics.reset()
        self._eval_mode()
        assert self.metrics.valid_nlls.nll.mean_value == 0
        assert self.metrics.valid_nlls.nll.weight == 0

    def validation_step(self, batch, batch_idx):
        del batch_idx
        if self.metrics.is_sudoku:
            return
        losses = self._loss(batch['input_ids'],
                            batch['attention_mask'],
                            xT=None if 'xT' not in batch else batch['xT']
                            )
        self.metrics.update_valid(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        return losses.loss

    def _run_tinygsm_pass(self, dataset, gold_answers, N, *,
                          log_tag, print_label,
                          gen_kwargs_extra=None, out_path=None,
                          row_extra=None):
        """One generation+scoring pass over the first ``N`` rows of
        ``dataset``. Resets and updates ``self.metrics.gsm8k_acc``; writes
        one JSONL row per sample to ``out_path`` (when not None); logs
        ``val/gsm8k_acc{log_tag}`` at epoch end; prints a rank-0 banner
        labelled ``print_label`` plus the first sample's preview. Returns
        the first sample's preview dict (or ``None`` if ``N == 0``).

        Args:
          log_tag: suffix appended to the wandb log key
            (e.g. ``'_T81_k1'`` or ``'_SPB1_BL01'``).
          print_label: short label used in the rank-0 print banner
            (e.g. ``'T81 k=1'`` or ``'SPB1_BL01'``).
          gen_kwargs_extra: kwargs passed through to
            :meth:`generate_samples` (e.g. ``num_steps``, ``keep_k``).
          row_extra: dict of extra fields embedded in each JSONL row
            (and in the preview dict). Used to stamp sweep coordinates
            (``keep_k``, ``block_length``, ``steps_per_block``) into the
            output.

        ``gold`` / ``pred`` are redacted when they're ints exceeding
        ~4000 digits (Python>=3.11 :func:`json.dumps` raises
        ``ValueError`` past that limit — the model can emit code like
        ``10**99999`` whose evaluated result blows past it).
        """
        import utils_gsm8k
        if N == 0:
            return None
        bsz = int(self.config.loader.eval_batch_size)
        timeout_s = float(self.config.eval.get('gsm8k_exec_timeout', 1.0) or 1.0)
        gen_kwargs_extra = dict(gen_kwargs_extra or {})
        row_extra = dict(row_extra or {})

        def _safe(v):
            if (isinstance(v, int) and not isinstance(v, bool)
                    and v.bit_length() > 13000):
                return f'<huge_int bits={v.bit_length()}>'
            return v

        self.metrics.gsm8k_acc.reset()
        is_rank_zero = (self.trainer.global_rank == 0)
        out_f = open(out_path, 'w') if (out_path is not None and is_rank_zero) else None
        first_preview = None
        try:
            for start in range(0, N, bsz):
                # Clamp to N so the final ragged batch doesn't index past the
                # dataset (N is rarely a multiple of eval_batch_size).
                batch_indices = list(range(start, min(start + bsz, N)))
                cur_bsz = len(batch_indices)
                prompt_tokens = np.stack(
                    [np.asarray(dataset.tokens[i], dtype=np.int64)
                     for i in batch_indices], axis=0)
                prompt_lens = np.array(
                    [int(dataset.prompt_len[i]) for i in batch_indices],
                    dtype=np.int64)

                gen_kwargs = dict(
                    num_samples=cur_bsz,
                    prompt_tokens=prompt_tokens,
                    prompt_lens=prompt_lens,
                    **gen_kwargs_extra,
                )
                if 'policy_seed' in gen_kwargs:
                    # Match the standalone policy benchmark's fixed seed per
                    # global batch without perturbing the training RNG.
                    gen_kwargs['policy_seed'] += start
                samples = self.generate_samples(**gen_kwargs)
                texts = self.tokenizer.batch_decode(samples)

                for j, text in enumerate(texts):
                    gold = gold_answers[start + j]
                    is_correct, pred = utils_gsm8k.score_sample(
                        text, gold, timeout_s=timeout_s, return_answer=True)
                    self.metrics.gsm8k_acc.update(float(bool(is_correct)))
                    plen = int(prompt_lens[j])
                    if out_f is not None:
                        prompt_text = self.tokenizer.decode(samples[j, :plen])
                        completion = self.tokenizer.decode(samples[j, plen:])
                        row = {'idx': start + j, **row_extra,
                               'prompt': prompt_text, 'completion': completion,
                               'gold': _safe(gold), 'pred': _safe(pred),
                               'correct': bool(is_correct)}
                        out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    if first_preview is None:
                        completion_p = self.tokenizer.decode(samples[j, plen:])
                        prompt_text_p = self.tokenizer.decode(samples[j, :plen])
                        first_preview = {
                            'prompt': prompt_text_p,
                            'completion': completion_p,
                            'gold': _safe(gold), 'pred': _safe(pred),
                            'correct': bool(is_correct),
                            **row_extra,
                        }
        finally:
            if out_f is not None:
                out_f.close()

        acc = self.metrics.gsm8k_acc.compute()
        self.log(f'val/gsm8k_acc{log_tag}', acc,
                 on_epoch=True, on_step=False, sync_dist=True)
        if is_rank_zero:
            print(f"[eval step={self.global_step} {print_label}] "
                  f"gsm8k_acc={float(acc):.4f} (N={N})")
            if out_path is not None:
                print(f"[eval] wrote {N} generations to {out_path}")
            if first_preview is not None:
                mark = '✓' if first_preview['correct'] else '✗'
                print(f"--- Sample gsm8k ({print_label}) [{mark} "
                      f"gold={first_preview['gold']} "
                      f"pred={first_preview['pred']}] ---")
                print('[PROMPT]')
                print(first_preview['prompt'])
                print('[COMPLETION]')
                print(first_preview['completion'])
                print('---')
        return first_preview

    def _load_gsm8k_test_eval_data(self, n):
        """Load (and cache) the first ``n`` records of the real GSM8K
        test set for in-training accuracy eval. The cache stores the
        widest ``n`` ever requested so subsequent smaller requests are
        served from memory by slicing.
        """
        from data_utils import gsm8k_test_data
        if self._gsm8k_test_eval_cache is not None:
            d, ga, cached_n = self._gsm8k_test_eval_cache
            if cached_n >= n:
                sub = gsm8k_test_data.GSM8KTestDataset(
                    d.tokens[:n], d.prompt_len[:n])
                return sub, ga[:n], n
        json_path = self.config.eval.get('gsm8k_test_json', None)
        if json_path is None:
            json_path = os.path.join(
                os.path.dirname(__file__),
                'data', 'gsm8k_test.json')
        dataset, gold, kept_n = gsm8k_test_data.load_gsm8k_test_eval(
            json_path=json_path,
            tokenizer=self.tokenizer,
            seq_len=self.num_tokens,
            n=n,
            # Match the prompt->code boundary the model was trained with.
            # The TinyGSM cache uses config.data.separator; e.g. the s-flm MDLM
            # checkpoint was trained with the *literal* two-char string "\n"
            # (YAML single-quoted '\n'), not a real newline. Falling back to a
            # real newline preserves the previous behaviour for FMLM+.
            separator=self.config.data.get('separator', '\n'),
        )
        self._gsm8k_test_eval_cache = (dataset, gold, kept_n)
        if self.trainer.global_rank == 0:
            print(f'[gsm8k_test] loaded {kept_n} eval prompts '
                  f'(requested n={n}) from {json_path}')
        return dataset, gold, kept_n

    def _evaluate_gsm8k_test(self, n):
        """Run real-GSM8K-test eval on the first ``n`` problems for
        every value in ``sampling.steps``. Logs ``val/gsm8k_test_acc_T{steps}``
        via the same ``_run_tinygsm_pass`` plumbing used for TinyGSM,
        so accuracy lands on the existing wandb metric path.
        """
        dataset, gold_answers, kept_n = self._load_gsm8k_test_eval_data(n)
        if kept_n == 0:
            if self.trainer.global_rank == 0:
                print('[gsm8k_test] kept_n=0 — nothing to evaluate.')
            return
        step_list = self.config.sampling.steps
        if isinstance(step_list, ListConfig):
            step_list = list(step_list)
        elif isinstance(step_list, int):
            step_list = [step_list]
        save_dir = self._gsm8k_save_dir()
        is_rank_zero = (self.trainer.global_rank == 0)
        step_tag = (f'_step{self.global_step}'
                    if self.global_step else '')

        import gc

        def _mem(when, tag):
            if is_rank_zero and torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                print(f'[gsm8k_test mem {tag} {when}] '
                      f'allocated={alloc:.2f}GB reserved={reserved:.2f}GB')

        def _pass(*, tag, gen_extra, out_name):
            out_path = (os.path.join(save_dir, out_name)
                        if is_rank_zero else None)
            self.metrics.gsm8k_acc.reset()
            _mem('before', tag)
            self._run_tinygsm_pass(
                dataset, gold_answers, kept_n,
                log_tag=f'_test_{tag}',
                print_label=f'gsm8k_test {tag}',
                gen_kwargs_extra=gen_extra,
                out_path=out_path,
            )
            # Sweep runs many passes in one process; release any cached/dead
            # blocks between them so a later round-count doesn't OOM on
            # fragmentation left by an earlier one.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _mem('after-cleanup', tag)

        for num_steps in step_list:
            _pass(
                tag=f'T{num_steps}',
                gen_extra={'num_steps': num_steps},
                out_name=f'gsm8k_test_T{num_steps}{step_tag}.jsonl',
            )

    def _gsm8k_save_dir(self):
        """Resolve the rank-0 directory where per-pass JSONL files are
        written. Non-rank-0 ranks get ``None``.
        """
        if self.trainer.global_rank != 0:
            return None
        save_dir = self.config.eval.get('gsm8k_samples_dir', None)
        if save_dir is None:
            save_dir = os.path.join(os.getcwd(), 'gsm8k_samples')
        os.makedirs(save_dir, exist_ok=True)
        return save_dir

    def on_validation_epoch_end(self):

        if not self.metrics.is_sudoku:
            for k, v in self.metrics.valid_nlls.items():
                self.log(name=k,  value=v.compute(), on_step=False,
                         on_epoch=True, sync_dist=True)

        # Real GSM8K test eval (first N problems). Decoupled from
        # eval.generate_samples / compute_generative_perplexity so it
        # can fire on its own; gated by eval.gsm8k_test_n > 0. The
        # sanity-check rule mirrors the one used by the gen-PPL path:
        # skip during sanity unless eval.compute_perplexity_on_sanity.
        gsm8k_test_n = int(self.config.eval.get('gsm8k_test_n', 0) or 0)
        if (gsm8k_test_n > 0
                and (self.config.eval.compute_perplexity_on_sanity
                     or not self.trainer.sanity_checking)):
            self._evaluate_gsm8k_test(n=gsm8k_test_n)

        self._train_mode()

    def configure_optimizers(self):
        from optimizers import build_optimizer
        optimizer = build_optimizer(self, self._get_parameters(), self.config.optim)

        scheduler = hydra.utils.instantiate(
            self.config.lr_scheduler, optimizer=optimizer)
        scheduler_dict = {'scheduler': scheduler,
                          'interval': 'step',
                          'monitor': 'val/loss',
                          'name': 'trainer/lr'}
        return [optimizer], [scheduler_dict]

    def generate_samples(self, num_samples, num_steps, eps, xT, given_t):
        raise NotImplementedError

    def _process_model_input(self, x0, valid_tokens):
        raise NotImplementedError

    def nll(self, input_tokens, output_tokens,
            current_accumulation_step=None, train_mode=False):
        raise NotImplementedError

    def _loss(self, x0, valid_tokens,
              current_accumulation_step=None,
              train_mode=False,
              xT=None, given_t=None, not_sampling_t=False):
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(
            x0, valid_tokens)
        loss = self.nll(input_tokens, output_tokens,
                        current_accumulation_step, train_mode)
            

        assert loss.ndim == 2
        if self.ignore_bos:
            loss[:, 1:] = loss[:, 1:]
            valid_tokens[:, 1:] = valid_tokens[:, 1:]

        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens

        return Loss(loss=token_nll,
                    nlls=nlls,
                    prior_loss=0.0,
                    num_tokens=num_tokens)
