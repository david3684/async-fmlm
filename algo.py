import os
import collections
from contextlib import contextmanager
import itertools
import math
from models.dit import DIT, cap_logits
from models.dit_flow_map import DITFlowMap
from models.ema import ExponentialMovingAverage
from schedulers import (
    AdaptiveScheduler,
    AlgorithmicOrderScheduler,
    HeuristicPowerScheduler,
    HeuristicSigmoidScheduler,
    advance_clock,
    advance_state,
    compose_log_speeds,
)

import numpy as np
import torch
import torch.nn.functional as F
import trainer_base
import utils
import models


@contextmanager
def eval_target(*modules):
    """Disable gradients and dropout while preserving each submodule's train flag."""
    modes = {m: m.training
             for mod in modules if mod is not None
             for m in mod.modules()}
    try:
        for mod in modules:
            if mod is not None:
                mod.eval()
        with torch.no_grad():
            yield
    finally:
        for m, training in modes.items():
            m.training = training


class FLMBase(trainer_base.TrainerBase):
    """Base class for FLM/FMLM.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.t_min = config.algo.t_min
        self.t_max = config.algo.t_max
        self.lut_a2g, self.lut_g2a = utils.build_luts(K=self.vocab_size)
        self._is_resuming = (
            config.checkpointing.resume_from_ckpt
            and config.checkpointing.resume_ckpt_path is not None
            and utils.fsspec_exists(config.checkpointing.resume_ckpt_path)
        )

    def _process_model_output(self, model_output, xt, sigma):
        """Tanh logit cap, then log-softmax over the vocabulary."""
        del xt, sigma
        return models.dit.cap_logits(model_output).log_softmax(dim=-1)

    def _sample_t_interval(self, n, accum_step, t_min=None, t_max=None):
        if t_min is None:
            t_min = self.t_min
        if t_max is None:
            t_max = self.t_max
        if accum_step is not None:
            batch_dim = n
            n = self.config.loader.global_batch_size
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
            perm = torch.randperm(n, device=self.device)
            _eps_t = _eps_t[perm]
        t = (t_max - t_min) * _eps_t + t_min
        if accum_step is not None:
            t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
            t = t.chunk(self.trainer.num_devices)[self.trainer.local_rank]
            t = t.chunk(self.trainer.accumulate_grad_batches)[accum_step]
            t = t[:batch_dim]
        return t

    def _tau_to_t(self, tau):
        """Convert alpha-space time tau to gamma-space time t.

        When ``algo.skip_time_reparam`` is True (FLM+/FMLM+ today), the
        reparam is the identity. Otherwise applies the LUT
        ``utils.alpha_to_gamma``.
        """
        if getattr(self.config.algo, 'skip_time_reparam', False):
            return tau
        if getattr(self, 'per_token_time', False):
            table = self._alpha_to_gamma_table
            pos = tau.clamp(0.0, 1.0) * (table.numel() - 1)
            lo = pos.floor().long()
            hi = (lo + 1).clamp_max(table.numel() - 1)
            frac = pos - lo.to(pos.dtype)
            return (table[lo] + frac * (table[hi] - table[lo])).to(tau.dtype)
        return utils.alpha_to_gamma(tau, self.lut_a2g)

    def corrupt_continuous(self, x0, t):
        """Corrupt data x0 at time t using linear interpolation with Gaussian noise."""
        if t.ndim == 1:
            t = t[:, None, None]
        elif t.ndim == 2:
            t = t[:, :, None]
        else:
            raise ValueError(
                'FLM corruption time must have shape (B,) or (B,L), '
                f'got {tuple(t.shape)}')
        target_data = F.one_hot(x0, self.vocab_size).float()
        noise = torch.randn_like(target_data, dtype=torch.float32)
        x_t = (1 - t) * noise + t * target_data
        return x_t, target_data

    def load_state_dict(self, state_dict, strict=True):
        return super().load_state_dict(state_dict, strict=False)

    def on_load_checkpoint(self, checkpoint):
        print("Resuming training from checkpoint...")
        self._is_resuming = True
        if 'state_dict' in checkpoint:
            checkpoint['state_dict'] = self._filter_checkpoint_state_dict(
                checkpoint['state_dict'])
        if self.config.mode == 'sample_eval':
            if getattr(self.backbone, 'learnable_loss_weighting', None) is not None:
                if not any(k.startswith('backbone.learnable_loss_weighting')
                           for k in checkpoint['state_dict'].keys()):
                    print("Learnable_loss_weighting not found in checkpoint. "
                          "Initializing from scratch for eval mode.")
                    for name, param in self.backbone.learnable_loss_weighting.named_parameters():
                        param_key = f'backbone.learnable_loss_weighting.{name}'
                        checkpoint['state_dict'][param_key] = param.data.clone()
        super().on_load_checkpoint(checkpoint)

    def on_save_checkpoint(self, checkpoint):
        checkpoint['state_dict'] = collections.OrderedDict(
            (k, v) for k, v in checkpoint['state_dict'].items()
            if not k.startswith(('teacher', 'diag_teacher')))
        super().on_save_checkpoint(checkpoint)

    def _filter_checkpoint_state_dict(self, state_dict):
        """Filter teacher keys and strip _orig_mod from checkpoint state_dict."""
        new_state_dict = collections.OrderedDict()
        for k, v in state_dict.items():
            if k.startswith(('teacher', 'diag_teacher')):
                continue
            new_key = k.replace('._orig_mod.', '.')
            new_state_dict[new_key] = v
        return new_state_dict

    def _extract_ema_state_dict(self, model, checkpoint):
        """Extract EMA parameters from checkpoint into a state_dict for model."""
        ema_state = checkpoint.get('ema', None)
        if not ema_state:
            print("Warning: No EMA found, using regular state_dict")
            return {k.replace('backbone.', '').replace('._orig_mod.', ''): v
                    for k, v in checkpoint['state_dict'].items()
                    if k.startswith('backbone.')}

        new_sd = collections.OrderedDict()
        shadow_params = ema_state['shadow_params']
        param_names = [n for n, p in model.named_parameters()
                       if p.requires_grad]
        print(f"EMA shadow_params: {len(shadow_params)}, "
              f"Model param_names: {len(param_names)}")
        min_len = min(len(shadow_params), len(param_names))
        for name, val in zip(param_names[:min_len],
                             shadow_params[:min_len]):
            new_sd[name] = val
        for k, v in checkpoint['state_dict'].items():
            clean_k = k.replace('backbone.', '').replace('._orig_mod.', '')
            if (clean_k not in new_sd
                    and clean_k in [n for n, _ in model.named_parameters()]):
                new_sd[clean_k] = v
                print(f"Loaded missing param from state_dict: {clean_k}")
        if len(shadow_params) != len(param_names):
            print(f"Warning: EMA param count mismatch. "
                  f"Loaded {min_len}/{len(param_names)} from EMA, "
                  f"rest from state_dict")
        return new_sd

    def _initialize_token_backbone(self):
        self.backbone = models.dit.DIT(
            self.config, vocab_size=self.vocab_size)
        alpha_grid = np.linspace(0.0, 1.0, 65537)
        gamma_grid = np.clip(self.lut_a2g(alpha_grid), 0.0, 1.0)
        self.register_buffer('_alpha_to_gamma_table',
                             torch.from_numpy(gamma_grid).float(), persistent=False)

    def _conditional_mask(self, batch):
        if 'given_mask' in batch:
            return batch['given_mask'].bool()
        if 'attention_mask' in batch:
            return batch['attention_mask'] == 0
        return torch.zeros_like(batch['input_ids'], dtype=torch.bool)

    def _condition_times(self, tau, given_mask):
        if tau.ndim == 1:
            tau = tau[:, None].expand_as(given_mask)
        return torch.where(given_mask, torch.ones_like(tau), tau)

    def _sampling_schedule(self, tokens, given_mask):
        # Shared FLM and DF use a shared inference clock by default.
        return lambda tau: torch.full(tokens.shape, tau, device=tokens.device)

    @torch.no_grad()
    def generate_samples_conditional(self, given_tokens, given_mask,
                                     num_steps=None, eps=1e-5):
        from omegaconf import ListConfig
        if num_steps is None:
            steps = self.config.sampling.steps
            num_steps = int(steps[0]) if isinstance(steps, (list, ListConfig)) else int(steps)
        K = int(num_steps)
        if K < 1:
            raise ValueError('num_steps must be >= 1')
        tokens = given_tokens.to(self.device, dtype=torch.long)
        given_mask = given_mask.to(self.device, dtype=torch.bool)
        schedule = self._sampling_schedule(tokens, given_mask)
        clean = F.one_hot(tokens, self.vocab_size).to(self.dtype)
        frozen = given_mask[..., None]
        z = torch.randn(*tokens.shape, self.vocab_size, device=self.device, dtype=self.dtype)
        z = torch.where(frozen, clean, z)
        temperature = float(self.config.sampling.get('temperature', 1.0))
        if temperature <= 0:
            raise ValueError('sampling.temperature must be > 0')
        for i in range(K):
            tau_in = self._condition_times(schedule(i / K), given_mask)
            tau_out = self._condition_times(schedule((i + 1) / K), given_mask)
            t_in, t_out = self._tau_to_t(tau_in), self._tau_to_t(tau_out)
            log_D = self.forward(z, tau_in)
            log_D = self._apply_generation_constraints(log_D, given_mask)
            D = (log_D.exp() if temperature == 1.0 else
                 torch.softmax(log_D.float() / temperature, dim=-1).to(log_D.dtype))
            if i == K - 1:
                z = D
            else:
                z = z + (t_out - t_in)[..., None] * (D - z) / (1 - t_in[..., None] + eps)
            z = torch.where(frozen, clean, z)
        return z.argmax(-1)


class FMLM(FLMBase):
    _distillation_methods = ('PSD', 'LSD', 'ESD')
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self._validate_configuration()
        self.teacher_model = None
        self.teacher_time_mode = None
        teacher_path = self.config.algo.get('teacher_path', '')
        requested_mode = self.config.algo.get('teacher_time_mode', None)
        if teacher_path and requested_mode == 'diffusion_forcing':
            self.teacher_time_mode = requested_mode
            self.backbone = models.dit.DIT(
                config, vocab_size=self.vocab_size)
            if self.config.training.ema > 0:
                self.ema = models.ema.ExponentialMovingAverage(
                    self._get_parameters(), decay=config.training.ema)
        elif teacher_path and requested_mode is not None:
            if requested_mode != 'shared':
                raise ValueError(
                    f'Unsupported FMLM teacher_time_mode: {requested_mode}')
            self.teacher_time_mode = requested_mode

    @property
    def _uses_token_time_conditioning(self):
        return self.teacher_time_mode == 'diffusion_forcing'

    def _validate_configuration(self):
        assert self.config.algo.double_temb == True, \
            "FMLM denoiser requires double time-emb conditioning to be True"

        assert type(self.config.algo.diagonal_fraction) == float, \
            "diagonal_fraction must be a float"
        assert 0 <= self.config.algo.diagonal_fraction <= 1, \
            "diagonal_fraction must be between 0 and 1"
        assert self.config.algo.distillation_method in self._distillation_methods, \
            "FMLM denoiser must distill using PSD, LSD, or ESD"
        if self.config.algo.distillation_method == "LSD":
            assert 2 >= self.config.algo.entmax_temp_lsd >= 1, \
                "entmax_temp_lsd must be in [1,2] for LSD distillation"
            assert not self.config.algo.backprop_entmax_temp_lsd, \
                "backprop_entmax_temp_lsd is not coded for LSD distillation"

    def training_step(self, batch, batch_idx):
        accumulation_step = (
            batch_idx % self.trainer.accumulate_grad_batches)
        losses = self._batch_loss(batch, accumulation_step, train_mode=True)
        self.metrics.update_train(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        self.log(name='trainer/loss', value=losses.loss.item(),
                 on_step=True, on_epoch=False, sync_dist=True)
        return losses.loss

    def validation_step(self, batch, batch_idx):
        del batch_idx
        losses = self._batch_loss(batch)
        self.metrics.update_valid(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        return losses.loss

    def _initial_noise(self, shape):
        scale = float(self.config.sampling.get('initial_noise_scale', 1.0))
        if scale < 0.0:
            raise ValueError('sampling.initial_noise_scale must be >= 0')
        return scale * torch.randn(
            shape, device=self.device, dtype=self.dtype)

    def _decode_endpoint(self, probs):
        if not bool(self.config.sampling.get('final_categorical', False)):
            return probs.argmax(dim=-1)
        temperature = float(self.config.sampling.get(
            'endpoint_temperature', 1.0))
        if temperature <= 0.0:
            raise ValueError('sampling.endpoint_temperature must be > 0')
        return trainer_base.sample_categorical(
            probs.float(), temperature=temperature)

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get('hyper_parameters', {}).get('config', {})
        saved_algo = saved.get('algo', {})
        if (self._uses_token_time_conditioning
                and saved_algo.get('name') == 'sudoku_fmlm'
                and saved_algo.get('student_time_conditioning') != 'teacher'):
            raise ValueError(
                'Legacy Sudoku DF scalar checkpoint cannot be loaded with '
                'token-time conditioning; use its original source.')
        return super().on_load_checkpoint(checkpoint)

    def _get_split_indices(self, n, accum_step, ratios):
        """Split batch indices into category sets"""
        assert sum(ratios) < 0.999, "Sum of ratios must be less than 1.0, leave one ratio out"

        batch_dim = n
        if accum_step is not None:
            n_total = self.config.loader.global_batch_size
            num_nodes = self.trainer.num_nodes
            num_devices = self.trainer.num_devices
            accum_batches = self.trainer.accumulate_grad_batches
            node_rank = self.trainer.node_rank
            local_rank = self.trainer.local_rank
            current_accum = accum_step
        else:
            n_total = n
            num_nodes = num_devices = accum_batches = 1
            node_rank = local_rank = current_accum = 0

        total_chunks = num_nodes * num_devices * accum_batches
        chunk_idx = (node_rank * num_devices * accum_batches
                     + local_rank * accum_batches
                     + current_accum)

        num_categories = len(ratios) + 1
        global_counts = [0] * num_categories
        net_ratio, prev_num = 0, 0
        for i, ratio in enumerate(ratios):
            net_ratio += ratio
            num_a = int(n_total * net_ratio)
            global_counts[i] = num_a - prev_num
            prev_num = num_a
        global_counts[-1] = n_total - prev_num

        # Carry remainder placement across categories. Restarting at rank zero
        # for each category creates oversized and undersized local splits;
        # truncating the former silently drops samples and boundary targets.
        local_counts = []
        remainder_offset = 0
        for cnt in global_counts:
            base, rem = divmod(cnt, total_chunks)
            relative_chunk = (chunk_idx - remainder_offset) % total_chunks
            local_counts.append(base + int(relative_chunk < rem))
            remainder_offset = (remainder_offset + rem) % total_chunks

        local_size = sum(local_counts)
        local_assignments = torch.empty(local_size, device=self.device, dtype=torch.long)
        offset = 0
        for i, cnt in enumerate(local_counts):
            local_assignments[offset:offset + cnt] = i
            offset += cnt

        seed = self.global_step * total_chunks + chunk_idx
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        perm = torch.randperm(local_size, device=self.device, generator=g)
        local_assignments = local_assignments[perm][:batch_dim]

        return [(local_assignments == i).nonzero(as_tuple=True)[0]
                for i in range(num_categories)]

    def _sample_flow_times(self, B, current_accumulation_step=None):
        from time_sampling import sample_flow_times
        return sample_flow_times(self, B, current_accumulation_step)


class FLM(FLMBase):
    """Flow Language Model / Asynchronous Flow Language Model (aFLM).

    Trains with tokenwise times tau_i ~ U[t_min, t_max]; a
    ``shared_time_fraction`` of rows share one synchronous clock across tokens
    (setting ``shared_time_fraction=1.0`` recovers synchronous FLM).  Given
    prompt tokens stay clean with tau = 1.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.per_token_time = True
        self._initialize_token_backbone()
        mdlm_init = config.algo.get('mdlm_init_path', '')
        if mdlm_init:
            self._initialize_mdlm_ema(mdlm_init)
        if str(config.algo.get('scheduler_mode', 'diffusion_forcing')) != 'diffusion_forcing':
            raise ValueError('Only algo.scheduler_mode=diffusion_forcing is supported')
        if str(config.algo.get('train_stage', 'joint')) != 'joint':
            raise ValueError('Only algo.train_stage=joint is supported')
        if not 0 <= float(config.algo.get('shared_time_fraction', 0.0)) <= 1:
            raise ValueError('shared_time_fraction must be in [0,1].')
        if config.algo.learnable_loss_weighting:
            raise ValueError('Token-time CE requires learnable_loss_weighting=False.')
        if config.algo.get('sample_clean', 'none') not in ('none', 'uniform'):
            raise ValueError('sample_clean must be none or uniform.')
        self.sched_mode = 'diffusion_forcing'
        if self.ema is not None:
            self.ema = models.ema.ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)
        self.is_sflm_sudoku = str(getattr(
            config.data, 'tokenizer_name_or_path', '')).startswith('sudoku')

    def setup(self, stage: str):
        path = self.config.algo.get('init_mdlm_ckpt_path', None)
        if (stage == 'fit' and path and not self._is_resuming
                and not getattr(self, '_mdlm_init_done', False)):
            self._init_backbone_from_mdlm(str(path))
            self._mdlm_init_done = True

    def _init_backbone_from_mdlm(self, path: str):
        """Initialize the DF backbone from a same-architecture MDLM EMA.

        MDLM appends one mask class to the tokenizer vocabulary.  All other
        backbone parameters must match; only the three vocabulary-axis
        tensors are sliced to remove that extra class.
        """
        from pathlib import Path
        if not Path(path).is_file():
            raise FileNotFoundError(f'MDLM initialization checkpoint: {path}')
        if self.config.algo.double_temb:
            raise ValueError('MDLM-initialized DF teacher needs one time embedding')
        teacher = models.dit.DIT(self.config, vocab_size=self.vocab_size + 1)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if checkpoint.get('ema') is None:
            raise ValueError('MDLM initialization requires EMA weights')
        teacher_sd = self._extract_ema_state_dict(teacher, checkpoint)
        del checkpoint, teacher
        student_sd = self.backbone.state_dict()
        copied = collections.OrderedDict()
        vocab_keys = {
            'vocab_embed.embedding',
            'output_layer.linear.weight',
            'output_layer.linear.bias',
        }
        for name, target in student_sd.items():
            if name not in teacher_sd:
                # Rotary frequencies are a deterministic, non-parameter buffer.
                if name == 'rotary_emb.inv_freq':
                    continue
                raise ValueError(f'MDLM checkpoint is missing backbone key {name}')
            source = teacher_sd[name]
            if name in vocab_keys:
                if (source.shape[0] != target.shape[0] + 1
                        or source.shape[1:] != target.shape[1:]):
                    raise ValueError(f'MDLM vocabulary shape mismatch: {name}')
                source = source[:target.shape[0]].contiguous()
            elif source.shape != target.shape:
                raise ValueError(f'MDLM backbone shape mismatch: {name}')
            copied[name] = source
        missing, unexpected = self.backbone.load_state_dict(copied, strict=False)
        if set(missing) != {'rotary_emb.inv_freq'} or unexpected:
            raise ValueError(f'MDLM initialization incomplete: {missing}, {unexpected}')
        if self.ema is not None:
            self.ema = models.ema.ExponentialMovingAverage(
                self._get_parameters(), decay=self.config.training.ema)
        print(f'[FLM] initialized {len(copied)} backbone tensors '
              f'from MDLM EMA: {path}', flush=True)

    def _initialize_mdlm_ema(self, path):
        import dataloader
        # s-flm pickles this tokenizer in metadata; only config/weights are used.
        if not hasattr(dataloader, 'SudokuTokenizer'):
            dataloader.SudokuTokenizer = dataloader.SflmSudokuTokenizer
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        source_config = checkpoint['hyper_parameters']['config']
        if source_config.algo.name != 'mdlm':
            raise ValueError('mdlm_init_path must contain an MDLM checkpoint')
        if source_config.data.difficulty != self.config.data.difficulty:
            raise ValueError('MDLM initialization difficulty mismatch')
        for key in ('hidden_size', 'cond_dim', 'n_blocks', 'n_heads', 'length'):
            if source_config.model[key] != self.config.model[key]:
                raise ValueError(f'MDLM architecture mismatch: {key}')
        source = models.dit.DIT(self.config, vocab_size=self.vocab_size + 1)
        raw = {k.removeprefix('backbone.').replace('._orig_mod.', '.'): v
               for k, v in checkpoint['state_dict'].items() if k.startswith('backbone.')}
        source.load_state_dict(raw, strict=True)
        shadows = checkpoint['ema']['shadow_params']
        parameters = list(source.named_parameters())
        if len(shadows) != len(parameters):
            raise ValueError('MDLM EMA parameter count mismatch')
        with torch.no_grad():
            for (name, parameter), shadow in zip(parameters, shadows):
                if parameter.shape != shadow.shape or not torch.isfinite(shadow).all():
                    raise ValueError(f'Invalid MDLM EMA tensor: {name}')
                parameter.copy_(shadow)
        state = source.state_dict()
        for name in ('vocab_embed.embedding', 'output_layer.linear.weight',
                     'output_layer.linear.bias'):
            state[name] = state[name][:self.vocab_size].contiguous()
        self.backbone.load_state_dict(state, strict=True)
        print(f'[MDLM init] strict EMA transfer from step {checkpoint["global_step"]}: {path}', flush=True)

    def _get_parameters(self):
        return itertools.chain(self.backbone.parameters(), self.noise.parameters())

    def _process_sigma(self, sigma):
        return sigma if self.config.algo.time_conditioning else torch.zeros_like(sigma)

    def _tau_to_t(self, tau):
        if getattr(self.config.algo, 'legacy_time_reparam', False):
            return tau if self.config.algo.skip_time_reparam else utils.alpha_to_gamma(tau, self.lut_a2g)
        return super()._tau_to_t(tau)

    def _loss(self, x1, given_mask, accumulation_step=None):
        del accumulation_step
        B, L = x1.shape
        given_mask = given_mask.clone()
        tau_t = torch.empty(B, L, device=self.device).uniform_(self.t_min, self.t_max)
        fraction = float(getattr(self.config.algo, 'shared_time_fraction', 0.0))
        if fraction > 0:
            shared_rows = torch.rand(B, device=self.device) < fraction
            shared_tau = torch.empty(B, 1, device=self.device).uniform_(self.t_min, self.t_max)
            tau_t = torch.where(shared_rows[:, None], shared_tau, tau_t)
        if getattr(self.config.algo, 'sample_clean', 'none') == 'uniform':
            # A uniform random fraction of each row is revealed clean.
            clean_fraction = torch.rand(B, 1, device=self.device)
            given_mask |= torch.rand(B, L, device=self.device) < clean_fraction
        tau_t = torch.where(given_mask, torch.ones_like(tau_t), tau_t)
        t = self._tau_to_t(tau_t)
        x_t, target_data = self.corrupt_continuous(x1, t)
        x_t = torch.where(given_mask.unsqueeze(-1), target_data, x_t)
        log_D = self.forward(x_t, tau_t)
        loss = -(target_data * log_D).sum(dim=-1)
        loss = loss.masked_fill(given_mask, 0)
        nlls = loss.sum()
        num_tokens = (~given_mask).sum()
        self.log('loss', nlls / num_tokens.clamp(min=1), prog_bar=True)
        return trainer_base.Loss(nlls / num_tokens.clamp(min=1), nlls, 0.0, num_tokens)

    def _batch_given_mask(self, batch):
        """Resolve positions that are clean context rather than targets.

        Sudoku-style datasets carry an explicit ``given_mask``. Text datasets
        use the FMLM+ convention ``given_mask = attention_mask == 0``: these
        are PAD positions for unconditional TinyStories and question/prompt
        positions for answer-only TinyGSM (whose PAD targets remain active
        when ``train_on_pad=True``).
        """
        return self._conditional_mask(batch)

    def training_step(self, batch, batch_idx):
        losses = self._loss(batch['input_ids'], self._batch_given_mask(batch),
                            batch_idx % self.trainer.accumulate_grad_batches)
        self.metrics.update_train(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        self.log('trainer/loss', losses.loss.item(), on_step=True,
                 on_epoch=False, sync_dist=True)
        return losses.loss

    def validation_step(self, batch, batch_idx):
        del batch_idx
        losses = self._loss(batch['input_ids'], self._batch_given_mask(batch))
        self.metrics.update_valid(losses.nlls, losses.prior_loss,
                                  losses.num_tokens)
        return losses.loss

    @torch.no_grad()
    def _evaluate_gsm8k_test(self, n):
        # Keep the shared-clock metric and also probe the configured scheduler
        # (e.g. EB) when specified.
        super()._evaluate_gsm8k_test(n)
        spec_cfg = self.config.eval.get(
            'gsm8k_scheduler_spec', self.config.eval.get('gsm8k_policy_spec', None))
        if spec_cfg is None:
            return
        from omegaconf import OmegaConf
        spec = OmegaConf.to_container(spec_cfg, resolve=True)
        if not isinstance(spec, dict):
            raise ValueError('eval.gsm8k_scheduler_spec must be a mapping')
        dataset, gold, kept_n = self._load_gsm8k_test_eval_data(n)
        steps_cfg = self.config.sampling.steps
        steps_list = ([int(steps_cfg)] if isinstance(steps_cfg, int)
                      else [int(v) for v in steps_cfg])
        save_dir = self._gsm8k_save_dir()
        for steps in steps_list:
            out_path = (os.path.join(
                save_dir, f'gsm8k_test_EB_T{steps}_step{self.global_step}.jsonl')
                if save_dir is not None else None)
            self._run_tinygsm_pass(
                dataset, gold, kept_n,
                log_tag=f'_test_EB_T{steps}',
                print_label=f'gsm8k_test EB T{steps}',
                gen_kwargs_extra={
                    'num_steps': steps, 'scheduler_spec': spec,
                    'scheduler_seed': int(self.config.seed),
                },
                out_path=out_path,
                row_extra={'scheduler': spec, 'seed': int(self.config.seed)},
            )

    @torch.no_grad()
    def generate_samples_conditional_scheduled(self, given_tokens, given_mask,
                                               num_steps, spec, seed):
        """Integrate the aFLM teacher under an AdaptiveScheduler (e.g. EB/Top-K)."""
        from schedulers import AdaptiveScheduler
        K = int(num_steps)
        if K < 1:
            raise ValueError('num_steps must be >= 1')
        tokens = given_tokens.to(self.device, dtype=torch.long)
        given = given_mask.to(self.device, dtype=torch.bool)
        B, L = tokens.shape
        clean = F.one_hot(tokens, self.vocab_size).float()
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        x = torch.randn(B, L, self.vocab_size, device=self.device,
                        dtype=torch.float32, generator=rng)
        x = torch.where(given[..., None], clean, x)
        local = given.float()
        scheduler = AdaptiveScheduler(spec)
        with torch.autocast(device_type=self.device.type, enabled=False):
            for j in range(K):
                s = torch.full((B,), j / K, device=self.device)
                t = torch.full_like(s, (j + 1) / K)
                log_probs = self.forward(x, local)
                x, local, _ = scheduler.step(
                    log_probs, x, local, s, t, given, 'exp', eps=0.)
        return x.argmax(-1)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5,
                         x0=None, prompt_mask=None,
                         prompt_tokens=None, prompt_lens=None, **kwargs):
        """Sample unconditionally or with a clean left prompt."""
        scheduler_spec = kwargs.pop('scheduler_spec', kwargs.pop('policy_spec', None))
        scheduler_seed = kwargs.pop('scheduler_seed', kwargs.pop('policy_seed', None))
        kwargs.pop('keep_k', None)
        kwargs.pop('rounds', None)
        kwargs.pop('temperature', None)
        if kwargs:
            print(f'[FLM.generate_samples] ignoring kwargs: {list(kwargs)}')

        if prompt_tokens is not None:
            if isinstance(prompt_tokens, np.ndarray):
                prompt_tokens = torch.from_numpy(prompt_tokens)
            given_tokens = prompt_tokens.to(self.device, dtype=torch.long)
            B, L = given_tokens.shape
            if prompt_lens is None:
                raise ValueError(
                    'prompt_lens is required when prompt_tokens is given.')
            if isinstance(prompt_lens, np.ndarray):
                prompt_lens = torch.from_numpy(prompt_lens)
            prompt_lens = prompt_lens.to(self.device, dtype=torch.long)
            if prompt_lens.ndim != 1 or prompt_lens.shape[0] != B:
                raise ValueError(
                    'prompt_lens must have shape (batch_size,), got '
                    f'{tuple(prompt_lens.shape)} for batch size {B}.')
            positions = torch.arange(L, device=self.device).unsqueeze(0)
            given_mask = positions < prompt_lens.unsqueeze(1)
        elif x0 is not None or prompt_mask is not None:
            if x0 is None or prompt_mask is None:
                raise ValueError('x0 and prompt_mask must be provided together.')
            given_tokens = torch.as_tensor(
                x0, device=self.device, dtype=torch.long)
            given_mask = torch.as_tensor(
                prompt_mask, device=self.device, dtype=torch.bool)
            if given_tokens.shape != given_mask.shape:
                raise ValueError(
                    'x0 and prompt_mask must have the same shape, got '
                    f'{tuple(given_tokens.shape)} and {tuple(given_mask.shape)}.')
        else:
            given_tokens = torch.zeros(
                (int(num_samples), self.num_tokens),
                device=self.device, dtype=torch.long)
            given_mask = torch.zeros_like(given_tokens, dtype=torch.bool)
        if scheduler_spec is not None:
            if scheduler_seed is None:
                raise ValueError('scheduler_seed is required for scheduled evaluation')
            return self.generate_samples_conditional_scheduled(
                given_tokens, given_mask, num_steps, scheduler_spec, scheduler_seed)
        return self.generate_samples_conditional(
            given_tokens, given_mask, num_steps=num_steps, eps=eps)



class MDLM(trainer_base.TrainerBase):
    """Masked Diffusion Language Model (absorbing-state discrete diffusion).

    Ported from the s-flm repo (``algo.MDLM`` + ``trainer_base.AbsorbingState``
    / ``Diffusion``) so the s-flm-trained TinyGSM checkpoint loads and evaluates
    here unchanged. It reuses this repo's DIT backbone, LogLinear noise, EMA,
    metrics, dataloader, and — crucially — the ``TrainerBase`` GSM8K eval
    harness (``on_validation_epoch_end`` -> ``_evaluate_gsm8k_test`` ->
    ``_run_tinygsm_pass`` -> ``self.generate_samples``). Only the MDLM-specific
    pieces live here: absorbing-state corruption (``q_xt``), the SUBS output
    parameterization, the ELBO weighting, and a prompt-conditioned ancestral
    sampler matching the FMLM+ ``generate_samples`` contract
    (``prompt_tokens``/``prompt_lens`` + ``num_steps`` -> ``(B, L)`` token ids).
    """

    def __init__(self, config, tokenizer):
        # Absorbing state appends a mask token to the vocab when the tokenizer
        # has none. This matches s-flm's AbsorbingState and the on-disk
        # checkpoint. s-flm sized the vocab from a VocabSizeTokenizerWrapper
        # whose `.vocab_size` is `len(tokenizer)` (incl. tokens added after
        # construction, e.g. [PAD]); this repo's tokenizer is unwrapped, so use
        # `len(tokenizer)` here to reproduce the checkpoint's DIT vocab size.
        vocab_size = len(tokenizer)
        if (not hasattr(tokenizer, 'mask_token')
                or tokenizer.mask_token is None):
            self.mask_index = vocab_size
            vocab_size += 1
        else:
            self.mask_index = tokenizer.mask_token_id
        super().__init__(config, tokenizer, vocab_size=vocab_size)
        self.diffusion_type = 'absorbing'
        self.post_process_mode = getattr(
            config.algo, 'post_process_mode', 'log_probs')
        assert self.parameterization == 'subs', (
            'MDLM expects algo.parameterization=subs, got '
            f'{self.parameterization!r}')
        assert self.post_process_mode in ('log_probs', 'logits'), \
            self.post_process_mode

    # -- corruption / parameterization ------------------------------------
    def _sigma_from_alphat(self, alpha_t):
        return -torch.log(alpha_t)

    def _process_sigma(self, sigma):
        # Diffusion-style: collapse a per-token sigma to one scalar per sample
        # and zero it out when the model is not time-conditioned (MDLM default).
        if sigma is None:
            return sigma
        if sigma.ndim > 1:
            sigma = sigma.reshape(sigma.shape[0], -1).mean(-1)
        sigma = sigma.squeeze()
        if sigma.ndim == 0:
            sigma = sigma.unsqueeze(0)
        if not self.time_conditioning:
            sigma = torch.zeros_like(sigma)
        return sigma

    def q_xt(self, x, alpha_t, valid_tokens=None):
        """Absorbing forward process: each token is replaced by ``mask_index``
        with probability ``1 - alpha_t``. Positions with ``valid_tokens == 0``
        (e.g. the prompt) are kept clean so the model conditions on them."""
        move_indices = torch.rand(*x.shape, device=x.device) < (1 - alpha_t)
        xt = torch.where(move_indices, self.mask_index, x)
        if valid_tokens is not None:
            xt = torch.where(valid_tokens.bool(), xt, x)
        return xt

    def _subs_parameterization(self, model_output, xt):
        # SUBS: forbid predicting the mask token, renormalize to log-probs, and
        # carry already-revealed tokens over deterministically.
        model_output[:, :, self.mask_index] += self.neg_infinity
        model_output = model_output - torch.logsumexp(
            model_output, dim=-1, keepdim=True)
        unmasked = (xt != self.mask_index)
        model_output[unmasked] = self.neg_infinity
        model_output[unmasked, xt[unmasked]] = 0
        return model_output

    def _process_model_output(self, model_output, xt, sigma):
        del sigma
        if self.post_process_mode == 'logits':
            # Sampling-only: leave masked-position logits unnormalized.
            model_output[..., self.mask_index] = self.neg_infinity
            unmasked = (xt != self.mask_index)[..., None]
            deterministic = model_output.new_full(
                model_output.shape, self.neg_infinity)
            deterministic.scatter_(-1, xt.unsqueeze(-1), 0.0)
            return torch.where(unmasked, deterministic, model_output)
        return self._subs_parameterization(model_output, xt)

    def _process_model_input(self, x0, valid_tokens):
        return x0, None, valid_tokens

    # -- training / eval loss ---------------------------------------------
    def _sample_t(self, n, accum_step=None):
        del accum_step
        _eps_t = torch.rand(n, device=self.device)
        if self.antithetic_sampling:
            offset = torch.arange(n, device=self.device) / n
            _eps_t = (_eps_t / n + offset) % 1
        return (1 - self.sampling_eps) * _eps_t + self.sampling_eps

    def nll_per_token(self, log_x_theta, x0, alpha_t, dalpha_t):
        log_p_theta = torch.gather(
            log_x_theta, -1, x0[:, :, None]).squeeze(-1)
        if getattr(self, 'loss_type', 'elbo') == 'low_var':
            coeff = -1.0
        else:
            coeff = dalpha_t / (1 - alpha_t)   # (B, 1) -> broadcasts over L
        return coeff * log_p_theta

    def nll(self, x0, output_tokens, valid_tokens=None,
            current_accumulation_step=None, train_mode=False):
        del output_tokens, train_mode
        if self.post_process_mode == 'logits':
            raise ValueError(
                'post_process_mode=logits is sampling-only; use log_probs '
                'for training/eval.')
        t = self._sample_t(x0.shape[0], current_accumulation_step)
        dalpha_t, alpha_t = self.noise(t)
        alpha_t = alpha_t.unsqueeze(-1)
        dalpha_t = dalpha_t.unsqueeze(-1)
        sigma = self._sigma_from_alphat(alpha_t)
        xt = self.q_xt(x0, alpha_t, valid_tokens=valid_tokens)
        log_x_theta = self.forward(xt, sigma)
        return self.nll_per_token(log_x_theta, x0, alpha_t, dalpha_t)

    def _loss(self, x0, valid_tokens, current_accumulation_step=None,
              train_mode=False, **kwargs):
        # Mirrors TrainerBase._loss but threads valid_tokens into nll (so the
        # prompt stays clean under q_xt). Extra FMLM kwargs (xT, given_t,
        # not_sampling_t) are accepted for call-site compatibility and ignored.
        del kwargs
        (input_tokens, output_tokens,
         valid_tokens) = self._process_model_input(x0, valid_tokens)
        loss = self.nll(input_tokens, output_tokens, valid_tokens,
                        current_accumulation_step, train_mode)
        assert loss.ndim == 2
        nlls = (loss * valid_tokens).sum()
        num_tokens = valid_tokens.sum()
        token_nll = nlls / num_tokens.clamp(min=1)
        return trainer_base.Loss(loss=token_nll, nlls=nlls,
                                 prior_loss=0.0, num_tokens=num_tokens)

    # -- sampling ---------------------------------------------------------
    # -- checkpoint loading ----------------------------------------------
    def load_state_dict(self, state_dict, strict=True):
        # The s-flm checkpoint may carry buffers (e.g. metrics.*) whose layout
        # differs from this repo's metrics module. Rename any compiled-backbone
        # keys, drop keys absent from this model, and load non-strictly so the
        # backbone + noise weights still load cleanly. EMA restore is handled by
        # TrainerBase.load_state_dict (from checkpoint['ema']).
        if any('._orig_mod.' in k for k in state_dict):
            state_dict = {k.replace('._orig_mod.', '.'): v
                          for k, v in state_dict.items()}
        own = set(self.state_dict().keys())
        dropped = [k for k in state_dict if k not in own]
        if dropped:
            print(f'[MDLM] dropping {len(dropped)} checkpoint key(s) absent '
                  f'from the model (e.g. {dropped[:3]})')
            state_dict = {k: v for k, v in state_dict.items() if k in own}
        return super().load_state_dict(state_dict, strict=False)


class AFMLM(FMLM):
    """aFMLM distilled from an aFLM teacher under a state-adaptive scheduler.

    Each example draws base times s <= u <= t.  Source states x_s come from a
    teacher (later student) rollout on [0, s] (``source_mode=rollout_self_distill``)
    or from per-token interpolation (``source_mode=interpolant``).  Diagonal
    examples (s = t) regress the aFLM teacher endpoint and scheduler speed;
    off-diagonal examples regress the stop-gradient 2-step composition s -> u -> t.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        algo = config.algo
        if algo.get('distillation_method', 'PSD') != 'PSD':
            raise ValueError('Only PSD distillation is supported')
        if algo.get('distillation_stage', 'joint') != 'joint':
            raise ValueError('Only joint distillation is supported')
        if algo.get('clock_parameterization', 'exp') != 'exp':
            raise ValueError('Only exponential clocks are supported')
        if not algo.skip_time_reparam:
            raise ValueError('aFMLM distillation requires physical clocks')
        if algo.learnable_loss_weighting or algo.causal_attention:
            raise ValueError('aFMLM requires a bidirectional DiT without loss weighting')
        if not 0 < algo.source_time_max < 1:
            raise ValueError('source_time_max must be strictly between zero and one')
        if not 0 <= algo.shared_time_fraction <= 1:
            raise ValueError('shared_time_fraction must be in [0,1]')
        if algo.boundary_prob < 1:
            raise ValueError('boundary_prob is the inverse probability, must be >= 1')
        if algo.get('diagonal_clock_loss_type', 'log_speed') != 'log_speed':
            raise ValueError('diagonal_clock_loss_type must be log_speed')
        if algo.get('offdiag_clock_loss_type', 'log_speed') not in ('log_speed', 'local_time'):
            raise ValueError('offdiag_clock_loss_type must be log_speed or local_time')
        self.source_mode = algo.get('source_mode', 'interpolant')
        if self.source_mode not in ('interpolant', 'rollout_self_distill'):
            raise ValueError('Unknown source_mode')
        source_interval = algo.get('source_rollout_stage_steps', 0)
        if (isinstance(source_interval, bool) or not isinstance(source_interval, int)
                or source_interval < 0):
            raise ValueError('source_rollout_stage_steps must be a nonnegative integer')
        aux_weight = float(algo.get('source_endpoint_aux_weight', 0.0))
        if not math.isfinite(aux_weight) or aux_weight < 0:
            raise ValueError('source_endpoint_aux_weight must be finite and nonnegative')
        if self.source_mode != 'rollout_self_distill' and (source_interval or aux_weight):
            raise ValueError('Source curriculum and source aux require rollout_self_distill')
        self.rollout_steps = int(algo.get('rollout_steps', 32))
        if self.source_mode == 'rollout_self_distill':
            if algo.clock_loss_weight != 1 or self.rollout_steps != 32:
                raise ValueError('Rollout sources require clock weight 1 and a 32-step teacher grid')
            floor = algo.get('source_rollout_min_steps', 1)
            if (isinstance(floor, bool) or not isinstance(floor, int) or floor < 1
                    or floor > self.rollout_steps or floor & (floor - 1)):
                raise ValueError('source_rollout_min_steps must be a power of two <= rollout_steps')
        if algo.clock_loss_weight <= 0:
            raise ValueError('clock_loss_weight must be positive')
        self._source_aux = None
        self.backbone = DITFlowMap(config, self.vocab_size)
        scheduler_cfg = algo.get('scheduler', algo.get('policy'))
        if scheduler_cfg is None:
            raise ValueError('algo.scheduler must be configured')
        self.scheduler = AdaptiveScheduler(scheduler_cfg)
        self.ema = (ExponentialMovingAverage(self._get_parameters(), config.training.ema)
                    if config.training.ema > 0 else None)

    def setup(self, stage):
        if stage == 'fit':
            self._initialize_teacher()
            if not self._is_resuming and self.config.algo.initialize_student_from_teacher:
                self._copy_teacher_weights_to_student(self.teacher_model.state_dict())
                if self.ema is not None:
                    self.ema = ExponentialMovingAverage(
                        self._get_parameters(), self.config.training.ema)

    @torch.no_grad()
    def _copy_teacher_weights_to_student(self, teacher_dict):
        own = self.backbone.state_dict()
        for key, value in teacher_dict.items():
            dest = ('local_time_map.' + key[len('sigma_map.'):]
                    if key.startswith('sigma_map.') else key)
            if dest in own:
                own[dest].copy_(value)
        for embed in (self.backbone.sigma_map, self.backbone.sigma_map_prime):
            embed.mlp[-1].weight.zero_()
            embed.mlp[-1].bias.zero_()

    def _initialize_teacher(self):
        if self.teacher_model is not None:
            return
        path = self.config.algo.teacher_path
        if not path:
            raise ValueError('algo.teacher_path must point to a frozen aFLM checkpoint')
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        cfg = ckpt['hyper_parameters']['config']
        from omegaconf import OmegaConf
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        is_df = ((cfg.algo.name == 'flm' and cfg.algo.get('time_mode') == 'diffusion_forcing')
                 or (cfg.algo.name in ('aflm', 'flm', 'flm_hybrid', 'hybrid_flm')
                     and cfg.algo.get('scheduler_mode', 'diffusion_forcing') == 'diffusion_forcing'))
        if not is_df or not cfg.algo.skip_time_reparam or cfg.algo.double_temb:
            raise ValueError('Teacher must be a physical-clock diffusion-forcing aFLM checkpoint')
        if cfg.data.tokenizer_name_or_path != self.config.data.tokenizer_name_or_path:
            raise ValueError('Teacher and student tokenizer must match')
        for key in ('hidden_size', 'cond_dim', 'n_blocks', 'n_heads', 'length'):
            if cfg.model[key] != self.config.model[key]:
                raise ValueError(f'Teacher/student model.{key} mismatch')
        teacher = DIT(cfg, self.vocab_size)
        sd = {k[len('backbone.'):].replace('._orig_mod.', '.'): v
              for k, v in ckpt['state_dict'].items() if k.startswith('backbone.')}
        teacher.load_state_dict(sd, strict=True)
        if self.config.algo.teacher_use_ema:
            shadows = ckpt.get('ema', {}).get('shadow_params')
            params = list(teacher.named_parameters())
            if shadows is None or len(shadows) != len(params):
                raise ValueError('Teacher EMA is missing or parameter count mismatches')
            with torch.no_grad():
                for (name, p), q in zip(params, shadows):
                    if p.shape != q.shape:
                        raise ValueError(f'Teacher EMA shape mismatch at {name}')
                    p.copy_(q)
        self.teacher_model = teacher.to(self.device).eval().requires_grad_(False)
        print(f'aFLM teacher loaded: EMA={self.config.algo.teacher_use_ema}', flush=True)

    def _teacher_log_probs(self, x, local):
        return cap_logits(self.teacher_model(x, local).float()).log_softmax(-1)

    def on_load_checkpoint(self, checkpoint):
        saved_algo = checkpoint.get('hyper_parameters', {}).get('config', {}).get('algo', {})
        saved_target = saved_algo.get(
            'policy_global_time_target', saved_algo.get('global_time_target', 'end'))
        self.backbone.set_global_time_target(saved_target)
        changed_parameters = self.backbone.set_clock_head_architecture(
            saved_algo.get('clock_head_norm', 'layernorm'),
            saved_algo.get('clock_head_activation', 'relu'),
            saved_algo.get('clock_output_parameterization', 'softplus'))
        if changed_parameters and self.ema is not None:
            self.ema = ExponentialMovingAverage(self._get_parameters(), self.config.training.ema)
        from omegaconf import open_dict
        with open_dict(self.config.algo):
            self.config.algo.policy_global_time_target = saved_target
            self.config.algo.clock_head_norm = self.backbone.clock_head_norm
            self.config.algo.clock_head_activation = self.backbone.clock_head_activation
            self.config.algo.clock_output_parameterization = self.backbone.clock_output_parameterization
        super().on_load_checkpoint(checkpoint)

    # ------------------------------------------------------------------
    # Source states

    def _source_aux_enabled(self):
        cfg = self.config.algo
        if cfg.get('source_endpoint_aux_weight', 0.) <= 0:
            return False
        interval = cfg.get('source_rollout_stage_steps', 0)
        return not interval or self.global_step < interval or self._source_student_steps() > 1

    @torch.no_grad()
    def _accumulate_source_endpoint(self, active, ratio, endpoint):
        if self._source_aux is None:
            return
        _, mass, weight = self._source_aux
        mass[active] = (1 - ratio[..., None]) * mass[active] + ratio[..., None] * endpoint
        weight[active] = (1 - ratio) * weight[active] + ratio

    @torch.no_grad()
    def _rollout_source(self, tokens, given, tau_s):
        B, L = tokens.shape
        x = self._initial_noise((B, L, self.vocab_size)).float()
        observed = torch.where(given, tokens, torch.zeros_like(tokens))
        clean = F.one_hot(observed, self.vocab_size).float()
        x = torch.where(given[..., None], clean, x)
        local = given.float()
        self._source_aux = None
        if self._source_aux_enabled():
            self._source_aux = (x.clone(), torch.zeros_like(x), torch.zeros_like(local))
        interval = self.config.algo.get('source_rollout_stage_steps', 0)
        if interval and self.global_step >= interval:
            return self._student_rollout_source(x, local, given, tau_s)
        self.teacher_model.eval()
        for j in range(self.rollout_steps):
            active = tau_s > 0
            if not active.any():
                break
            start = tau_s[active] * (j / self.rollout_steps)
            end = tau_s[active] * ((j + 1) / self.rollout_steps)
            xa, la, ga = x[active], local[active], given[active]
            logp = self._teacher_log_probs(xa, la)
            logp = self._apply_generation_constraints(logp, ga)
            next_x, nxt, ratio = self.scheduler.step(logp, xa, la, start, end, ga, 'exp', eps=0)
            x[active] = next_x
            if self._source_aux is not None:
                effective_endpoint = torch.where((ratio == 1)[..., None], next_x, logp.exp())
                self._accumulate_source_endpoint(active, ratio, effective_endpoint)
            local[active] = nxt
        return x, local

    def _source_student_steps(self):
        interval = self.config.algo.source_rollout_stage_steps
        stage = min(int(self.global_step) // interval, self.rollout_steps.bit_length() - 1)
        floor = self.config.algo.get('source_rollout_min_steps', 1)
        return max(floor, self.rollout_steps >> stage)

    @torch.no_grad()
    def _student_rollout_source(self, x, local, given, tau_s):
        steps = self._source_student_steps()
        active = tau_s > 0
        if not active.any():
            return x, local
        xa, la, ga, end = x[active], local[active], given[active], tau_s[active]
        device_type = x.device.type
        with torch.amp.autocast(
                device_type=device_type,
                dtype=torch.get_autocast_dtype(device_type),
                enabled=torch.is_autocast_enabled(device_type),
                cache_enabled=False), self._deterministic_backbone():
            for j in range(steps):
                xa, la, logp, _, ratio = self.flow_map(
                    xa, la, end * (j / steps), end * ((j + 1) / steps), ga)
                if self._source_aux is not None:
                    self._accumulate_source_endpoint(active, ratio, logp.exp())
        x[active], local[active] = xa, la
        return x, local

    @contextmanager
    def _deterministic_backbone(self):
        training = self.backbone.training
        self.backbone.eval()
        try:
            yield
        finally:
            self.backbone.train(training)

    # ------------------------------------------------------------------
    # Flow map

    def forward(self, x, local, s, t, given, target=False, return_log_speed=False):
        """Return endpoint log probabilities and tokenwise clock speeds."""
        del target
        kwargs = {'given': given}
        if return_log_speed:
            kwargs['return_log_speed'] = True
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            outputs = self.backbone(x, local, s, t, **kwargs)
        if return_log_speed:
            logits, speed, log_speed = outputs
        else:
            logits, speed = outputs
        logp = logits.float().log_softmax(-1)
        logp = self._apply_generation_constraints(logp, given)
        if return_log_speed:
            return logp, speed, log_speed
        return logp, speed

    def flow_map(self, x_s, tau_s, s, t, given, target=False):
        """Advance state and tokenwise clocks from base time s to t."""
        log_D_st_pred, k_st = self.forward(x_s, tau_s, s, t, given, target=target)
        D_st_pred = log_D_st_pred.exp()
        tau_t = advance_clock(tau_s, k_st, s, t, given, 'exp')
        x_t, r_st = advance_state(x_s, tau_s, tau_t, D_st_pred, given, 0.)
        x_t = torch.where((r_st == 1)[..., None], D_st_pred, x_t)
        return x_t, tau_t, log_D_st_pred, k_st, r_st

    # ------------------------------------------------------------------
    # Training

    def _batch_loss(self, batch, accumulation_step=None, train_mode=False):
        given = self._conditional_mask(batch)
        if given is None:
            given = torch.zeros_like(batch['input_ids'], dtype=torch.bool)
        else:
            given = given.clone()
        valid = batch['attention_mask'] * (~given).to(batch['attention_mask'].dtype)
        if self.ignore_bos:
            valid = valid.clone()
            valid[:, 0] = 0
        losses = self.loss(batch['input_ids'], None, accumulation_step,
                           train_mode, prompt_mask=given)
        nlls = (losses * valid).sum()
        count = valid.sum()
        return trainer_base.Loss(loss=nlls / count.clamp_min(1), nlls=nlls,
                                 prior_loss=0., num_tokens=count)

    def training_step(self, batch, batch_idx):
        result = super().training_step(batch, batch_idx)
        self.log_dict({name: value for name, value in self._distill_stats.items()
                       if name in ('afmlm/diag_clock', 'afmlm/psd_clock',
                                   'afmlm/source_aux_kl', 'afmlm/source_aux_enabled',
                                   'afmlm/source_aux_valid_fraction',
                                   'afmlm/source_is_student', 'afmlm/source_step_budget')},
                      on_step=True, on_epoch=False, sync_dist=True)
        self._log_fmlm_losses(result, training=True)
        return result

    def _log_fmlm_losses(self, total, training):
        for name, value in (
                ('diag_loss', self._distill_stats['afmlm/diag_endpoint']),
                ('offdiag_loss', self._distill_stats['afmlm/psd_endpoint']),
                ('loss', total.detach())):
            self.log(name, value, on_step=training, on_epoch=not training,
                     prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        result = super().validation_step(batch, batch_idx)
        self._log_fmlm_losses(result, training=False)
        return result

    def loss(self, x1, output_tokens=None, current_accumulation_step=None,
             train_mode=False, prompt_mask=None, **kwargs):
        del output_tokens, kwargs, train_mode
        self._initialize_teacher()
        B, L = x1.shape
        prompt_mask = (torch.zeros_like(x1, dtype=torch.bool)
                       if prompt_mask is None else prompt_mask.bool())
        cfg = self.config.algo
        rollout = self.source_mode == 'rollout_self_distill'
        tau_s, tau_u, tau_t, idx_diag, idx_offdiag = self._sample_flow_times(
            B, current_accumulation_step)
        has_diag = idx_diag.numel() > 0
        has_offdiag = idx_offdiag.numel() > 0
        if rollout:
            x_s, local_s = self._rollout_source(x1, prompt_mask, tau_s)
        else:
            local_s = torch.rand(B, L, device=x1.device) * cfg.source_time_max
            shared = torch.rand(B, 1, device=x1.device) < cfg.shared_time_fraction
            local_s = torch.where(shared, tau_s[:, None], local_s)
            local_s = torch.where((tau_s == 0)[:, None], torch.zeros_like(local_s), local_s)
            local_s = torch.where(prompt_mask, torch.ones_like(local_s), local_s)
            x_s, _ = self.corrupt_continuous(x1, local_s)
        with torch.amp.autocast(device_type=x1.device.type, enabled=False):
            log_D_st, speed_st, log_speed_st = self.forward(
                x_s, local_s, tau_s, tau_t, prompt_mask, return_log_speed=True)
            loss = torch.zeros_like(local_s)
            stats = {f'afmlm/{part}': x_s.new_zeros(()) for part in
                     ('diag_endpoint', 'psd_endpoint', 'diag_clock', 'psd_clock')}
            if rollout:
                interval = cfg.get('source_rollout_stage_steps', 0)
                student_source = bool(interval and self.global_step >= interval)
                stats['afmlm/source_is_student'] = x_s.new_tensor(float(student_source))
                stats['afmlm/source_step_budget'] = x_s.new_tensor(
                    self._source_student_steps() if student_source else self.rollout_steps)

            def record(name, value, mask):
                stats['afmlm/' + name] = ((value.detach() * mask).sum()
                                          / mask.sum().clamp_min(1))

            if has_diag:
                with torch.no_grad():
                    self.teacher_model.eval()
                    log_D_teacher = self._teacher_log_probs(x_s[idx_diag], local_s[idx_diag])
                    log_D_teacher = self._apply_generation_constraints(
                        log_D_teacher, prompt_mask[idx_diag])
                    on_diagonal_target = log_D_teacher.exp()
                    target_speed = self.scheduler.speed(
                        log_D_teacher, x_s[idx_diag], local_s[idx_diag],
                        tau_s[idx_diag], ~prompt_mask[idx_diag])
                diag_loss = -(on_diagonal_target * log_D_st[idx_diag]).sum(-1)
                loss[idx_diag] = diag_loss
                record('diag_endpoint', diag_loss, ~prompt_mask[idx_diag])
                diag_clock_loss = (log_speed_st[idx_diag]
                                   - target_speed.clamp_min(1e-4).log()).square()
                diag_clock_valid = ~prompt_mask[idx_diag]
                if rollout:
                    diag_clock_valid = (diag_clock_valid & (local_s[idx_diag] < 1)
                                        & (tau_t[idx_diag] != 1)[:, None])
                    diag_clock_loss = diag_clock_loss * diag_clock_valid
                loss[idx_diag] += cfg.clock_loss_weight * diag_clock_loss
                record('diag_clock', diag_clock_loss, diag_clock_valid)

            if has_offdiag:
                with torch.no_grad():
                    x_s_od = x_s[idx_offdiag]
                    local_s_od = local_s[idx_offdiag]
                    tau_s_od = tau_s[idx_offdiag]
                    tau_u_od = tau_u[idx_offdiag]
                    tau_t_od = tau_t[idx_offdiag]
                    prompt_od = prompt_mask[idx_offdiag]

                    log_D_su, speed_su, log_speed_su = self.forward(
                        x_s_od, local_s_od, tau_s_od, tau_u_od, prompt_od,
                        target=True, return_log_speed=True)
                    D_su_offdiag = log_D_su.exp()
                    local_u = advance_clock(local_s_od, speed_su, tau_s_od, tau_u_od,
                                            prompt_od, 'exp')
                    X_su, ratio_su = advance_state(
                        x_s_od, local_s_od, local_u, D_su_offdiag, prompt_od, 0.)

                    log_D_ut, speed_ut, log_speed_ut = self.forward(
                        X_su, local_u, tau_u_od, tau_t_od, prompt_od,
                        target=True, return_log_speed=True)
                    D_ut_offdiag = log_D_ut.exp()
                    local_t_target = advance_clock(local_u, speed_ut, tau_u_od, tau_t_od,
                                                   prompt_od, 'exp')

                    _, ratio_ut = advance_state(
                        X_su, local_u, local_t_target, D_ut_offdiag, prompt_od, 0.)
                    ratio_st = ratio_su + (1 - ratio_su) * ratio_ut
                    lambda_sut = 1 - ratio_ut / ratio_st.clamp_min(1e-12)
                    offdiag_target = (lambda_sut[..., None] * D_su_offdiag
                                      + (1 - lambda_sut)[..., None] * D_ut_offdiag)

                offdiag_loss = -(offdiag_target * log_D_st[idx_offdiag]).sum(-1)
                offdiag_loss = torch.where(ratio_st > 0, offdiag_loss, torch.zeros_like(offdiag_loss))
                loss[idx_offdiag] = offdiag_loss
                record('psd_endpoint', offdiag_loss, ~prompt_od)

                with torch.no_grad():
                    clock_identifiable = tau_t_od != 1
                    safe_tau_t = torch.where(clock_identifiable, tau_t_od, tau_u_od)
                    remaining_s = (1 - tau_s_od).clamp_min(torch.finfo(tau_s_od.dtype).tiny)
                    remaining_u = (1 - tau_u_od).clamp_min(torch.finfo(tau_u_od.dtype).tiny)
                    hazard_su = -torch.log1p(-((tau_u_od - tau_s_od) / remaining_s).clamp(0, 1))
                    hazard_ut = -torch.log1p(-((safe_tau_t - tau_u_od) / remaining_u).clamp(0, 1))
                if cfg.get('offdiag_clock_loss_type', 'log_speed') == 'log_speed':
                    offdiag_clock_log_target = compose_log_speeds(
                        log_speed_su, log_speed_ut, hazard_su, hazard_ut)
                    offdiag_clock_loss = (log_speed_st[idx_offdiag]
                                          - offdiag_clock_log_target).square()
                else:
                    predicted_local_t = advance_clock(
                        local_s_od, speed_st[idx_offdiag], tau_s_od, tau_t_od, prompt_od, 'exp')
                    offdiag_clock_loss = (predicted_local_t - local_t_target).square()
                loss[idx_offdiag] += (cfg.clock_loss_weight * offdiag_clock_loss
                                      * clock_identifiable[:, None])
                record('psd_clock', offdiag_clock_loss, (~prompt_od) & clock_identifiable[:, None])
                del log_D_su, log_D_ut, D_su_offdiag, D_ut_offdiag, X_su

            stats['afmlm/source_aux_kl'] = x_s.new_zeros(())
            stats['afmlm/source_aux_enabled'] = x_s.new_zeros(())
            stats['afmlm/source_aux_valid_fraction'] = x_s.new_zeros(())
            auxiliary = self._source_aux if rollout else None
            if auxiliary is not None:
                noise, mass, weight = auxiliary
                eligible = (tau_s > 0) & ((weight > 0) & ~prompt_mask).any(-1)
                stats['afmlm/source_aux_enabled'] = x_s.new_ones(())
                if eligible.any():
                    valid_aux = (~prompt_mask[eligible]) & (weight[eligible] > 0)
                    with torch.no_grad():
                        target = mass[eligible] / weight[eligible].clamp_min(1e-30)[..., None]
                        target = target / target.sum(-1, keepdim=True).clamp_min(1e-30)
                    log_aux, _ = self.forward(
                        noise[eligible], prompt_mask[eligible].float(),
                        torch.zeros_like(tau_s[eligible]), tau_s[eligible],
                        prompt_mask[eligible])
                    kl = (target * (target.clamp_min(1e-30).log() - log_aux)).sum(-1)
                    kl = torch.where(valid_aux, kl, torch.zeros_like(kl))
                    loss[eligible] += cfg.source_endpoint_aux_weight * kl
                    record('source_aux_kl', kl, valid_aux)
                    stats['afmlm/source_aux_valid_fraction'] = (
                        valid_aux.sum() / (~prompt_mask).sum().clamp_min(1))
                self._source_aux = None
            self._distill_stats = stats
        return torch.where(prompt_mask, torch.zeros_like(loss), loss)

    # ------------------------------------------------------------------
    # Sampling

    @torch.no_grad()
    def generate_samples_conditional(self, given_tokens, given_mask, num_steps=None,
                                     eps=1e-5):
        del eps
        if num_steps is None:
            steps = self.config.sampling.steps
            num_steps = steps[0] if not isinstance(steps, int) else steps
        if int(num_steps) < 1:
            raise ValueError('num_steps must be >= 1')
        tokens = given_tokens.to(device=self.device, dtype=torch.long)
        given = given_mask.to(device=self.device, dtype=torch.bool)
        b, length = tokens.shape
        x = self._initial_noise((b, length, self.vocab_size)).float()
        clean = F.one_hot(tokens, self.vocab_size).to(x.dtype)
        x = torch.where(given[..., None], clean, x)
        local = given.float()
        with self._deterministic_backbone():
            for step in range(int(num_steps)):
                s = torch.full((b,), step / num_steps, device=self.device)
                t = torch.full((b,), (step + 1) / num_steps, device=self.device)
                x, local, logp, _, _ = self.flow_map(x, local, s, t, given)
        ids = self._decode_endpoint(x if self.source_mode == 'rollout_self_distill' else logp.exp())
        return torch.where(given, tokens, ids)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5,
                         prompt_tokens=None, prompt_lens=None, **kwargs):
        del kwargs
        if prompt_tokens is None:
            tokens = torch.zeros(num_samples, self.num_tokens, device=self.device, dtype=torch.long)
            given = torch.zeros_like(tokens, dtype=torch.bool)
        else:
            if prompt_lens is None:
                raise ValueError('prompt_lens is required with prompt_tokens')
            tokens = torch.as_tensor(prompt_tokens, device=self.device, dtype=torch.long)
            lens = torch.as_tensor(prompt_lens, device=self.device)
            given = torch.arange(tokens.shape[1], device=self.device)[None] < lens[:, None]
        return self.generate_samples_conditional(tokens, given, num_steps, eps)


class PrescribedAFMLM(FMLM):
    """aFMLM trained directly from scratch under a prescribed tokenwise schedule.

    Used for Sudoku algorithmic order (``scheduler_mode=alg_order`` /
    ``oracle_depth``) and fixed position-curve schedules.
    """

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        assert config.algo.distillation_method == 'PSD', (
            'PrescribedAFMLM supports the PSD objective only.')
        assert not config.algo.learnable_loss_weighting

        alpha_grid = np.linspace(0.0, 1.0, 65537)
        gamma_grid = np.clip(self.lut_a2g(alpha_grid), 0.0, 1.0)
        self.register_buffer(
            '_alpha_to_gamma_table',
            torch.from_numpy(gamma_grid).float(), persistent=False)
        self.backbone = DIT(config, vocab_size=self.vocab_size)

        mode = str(getattr(config.algo, 'scheduler_mode', 'alg_order'))
        if mode == 'heuristic_power':
            self.scheduler = HeuristicPowerScheduler(config)
            self.sched_family = 'power'
        elif mode == 'heuristic_sigmoid':
            self.scheduler = HeuristicSigmoidScheduler(config)
            self.sched_family = 'phi'
        elif mode in ('alg_order', 'oracle_depth', 'oracle_depth_shuffled', 'random_power'):
            tokenizer_name = str(getattr(config.data, 'tokenizer_name_or_path', ''))
            if not (int(config.model.length) == 180 and tokenizer_name == 'sudoku'):
                raise ValueError(
                    'Sudoku algorithmic order requires the 180-token data=sudoku '
                    'representation.')
            self.scheduler = AlgorithmicOrderScheduler(config)
            self.sched_family = 'power'
        else:
            raise ValueError(
                'PrescribedAFMLM requires heuristic_power, heuristic_sigmoid, or '
                f'alg_order/oracle_depth, got {mode!r}')

        aux_weight = float(config.algo.get('source_endpoint_aux_weight', 0.0))
        aux_steps = config.algo.get('source_endpoint_aux_rollout_steps', 32)
        source_interval = config.algo.get('source_rollout_stage_steps', 0)
        source_floor = config.algo.get('source_rollout_min_steps', 1)
        aux_start = config.algo.get('source_endpoint_aux_start_steps', 0)
        aux_full_fraction = float(config.algo.get(
            'source_endpoint_aux_full_fraction', 0.0))
        student_only = bool(config.algo.get(
            'source_endpoint_aux_student_only', False))
        if not math.isfinite(aux_weight) or aux_weight < 0:
            raise ValueError('source_endpoint_aux_weight must be finite and nonnegative')
        if (isinstance(aux_steps, bool) or not isinstance(aux_steps, int)
                or aux_steps < 1):
            raise ValueError('source_endpoint_aux_rollout_steps must be a positive integer')
        if (isinstance(source_interval, bool) or not isinstance(source_interval, int)
                or source_interval < 0):
            raise ValueError('source_rollout_stage_steps must be a nonnegative integer')
        if (isinstance(source_floor, bool) or not isinstance(source_floor, int)
                or source_floor < 1 or source_floor > aux_steps
                or source_floor & (source_floor - 1)):
            raise ValueError(
                'source_rollout_min_steps must be a power of two no larger '
                'than source_endpoint_aux_rollout_steps')
        if source_interval and aux_steps & (aux_steps - 1):
            raise ValueError('source endpoint curriculum requires a power-of-two rollout')
        if (isinstance(aux_start, bool) or not isinstance(aux_start, int)
                or aux_start < 0):
            raise ValueError('source_endpoint_aux_start_steps must be a nonnegative integer')
        if (not math.isfinite(aux_full_fraction)
                or not 0.0 <= aux_full_fraction <= 1.0):
            raise ValueError('source_endpoint_aux_full_fraction must be in [0, 1]')
        if aux_weight:
            if (not student_only
                    and not (config.algo.get('teacher_path', '')
                             or config.algo.get('source_endpoint_aux_teacher_path', ''))):
                raise ValueError(
                    'source endpoint auxiliary requires a frozen teacher '
                    'unless source_endpoint_aux_student_only=true')
            if (getattr(config.algo, 'hybrid_time_conditioning',
                        getattr(config.algo, 'time_conditioning_mode', None))
                    != 'start_end_local'):
                raise ValueError(
                    'source endpoint auxiliary requires start_end_local conditioning')
        if self.ema is not None:
            self.ema = ExponentialMovingAverage(
                self._get_parameters(), decay=config.training.ema)

    def setup(self, stage: str):
        del stage
        if self.teacher_model is None:
            self._initialize_teacher()

    def _initialize_teacher(self):
        path = self.config.algo.get('teacher_path', '')
        aux_path = self.config.algo.get('source_endpoint_aux_teacher_path', '')
        if path:
            self.teacher_model = self._load_fixed_schedule_teacher(
                path, bool(self.config.algo.get('teacher_use_ema', True)))
        if aux_path:
            self.source_aux_teacher_model = self._load_fixed_schedule_teacher(
                aux_path, bool(self.config.algo.get(
                    'source_endpoint_aux_teacher_use_ema', True)))

    def _load_fixed_schedule_teacher(self, path, use_ema):
        from omegaconf import OmegaConf

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        cfg = checkpoint['hyper_parameters']['config']
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        if (cfg.algo.name not in ('aflm', 'flm', 'flm_hybrid', 'hybrid_flm')
                or cfg.algo.double_temb
                or cfg.algo.get('train_stage', 'joint') != 'joint'):
            raise ValueError('Teacher must be a single-time aFLM checkpoint.')
        if cfg.data.tokenizer_name_or_path != self.config.data.tokenizer_name_or_path:
            raise ValueError('Teacher and student tokenizer must match')
        for key in ('hidden_size', 'cond_dim', 'n_blocks', 'n_heads', 'length'):
            if cfg.model[key] != self.config.model[key]:
                raise ValueError(f'Teacher/student model.{key} mismatch')

        teacher = DIT(cfg, self.vocab_size)
        state = {k[len('backbone.'):].replace('._orig_mod.', '.'): v
                 for k, v in checkpoint['state_dict'].items()
                 if k.startswith('backbone.')}
        teacher.load_state_dict(state, strict=True)
        if use_ema:
            shadows = checkpoint.get('ema', {}).get('shadow_params')
            params = list(teacher.named_parameters())
            if shadows is None or len(shadows) < len(params):
                raise ValueError('Teacher backbone EMA is missing or incomplete')
            with torch.no_grad():
                for (name, param), shadow in zip(params, shadows):
                    if param.shape != shadow.shape:
                        raise ValueError(f'Teacher EMA shape mismatch at {name}')
                    param.copy_(shadow)
        return teacher.to(self.device).eval().requires_grad_(False)

    def _process_sigma(self, sigma):
        if not self.config.algo.time_conditioning:
            sigma = torch.zeros_like(sigma)
        return sigma

    def _process_model_output(self, model_output, xt, sigma):
        if (self._uses_token_time_conditioning
                or getattr(self.config.algo, 'hybrid_time_conditioning',
                           getattr(self.config.algo, 'time_conditioning_mode',
                                   'local_pair')) == 'start_end_local'):
            model_output = model_output.float()
        return super()._process_model_output(model_output, xt, sigma)

    def forward_with_ema(self, *args, **kwargs):
        assert self.ema is not None, 'EMA must be available'
        self.ema.store(self._get_parameters())
        self.ema.copy_to(self._get_parameters())
        try:
            with torch.no_grad():
                self.backbone.eval()
                return self.forward(*args, **kwargs)
        finally:
            self.ema.restore(self._get_parameters())
            self.backbone.train()

    def teacher_forward(self, xt, tau):
        self.teacher_model.eval()
        sigma = self._process_sigma(tau)
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float32):
                model_output = self.teacher_model(xt, sigma)
        return self._process_model_output(model_output=model_output, xt=xt, sigma=sigma)

    def corrupt_continuous(self, x1_ids, t):
        if t.ndim == 1:
            t = t[:, None, None]
        elif t.ndim == 2:
            t = t.unsqueeze(-1)
        else:
            raise ValueError(f'expected (B,) or (B,L) time, got {t.shape}')
        target = F.one_hot(x1_ids, self.vocab_size).to(self.dtype)
        noise = torch.randn_like(target, dtype=self.dtype)
        return (1.0 - t) * noise + t * target, target

    def _tau_to_t(self, alpha):
        if getattr(self.config.algo, 'skip_time_reparam', False):
            return alpha
        table = self._alpha_to_gamma_table
        pos = alpha.clamp(0.0, 1.0) * (table.numel() - 1)
        lo = pos.floor().long()
        hi = (lo + 1).clamp_max(table.numel() - 1)
        frac = pos - lo.to(pos.dtype)
        gamma = table[lo] + frac * (table[hi] - table[lo])
        return gamma.to(alpha.dtype)

    def _t_to_tau(self, t):
        if getattr(self.config.algo, 'skip_time_reparam', False):
            return t
        return utils.gamma_to_alpha(t, self.lut_g2a)

    @staticmethod
    def _flow_coef(value):
        if value.ndim == 1:
            return value[:, None, None]
        if value.ndim == 2:
            return value.unsqueeze(-1)
        raise ValueError(f'expected (B,) or (B,L) time, got {value.shape}')

    def _schedule_params(self, x_ids, given_mask, schedule_depth=None):
        if self.sched_family == 'phi':
            coef, _ = self.scheduler.predict_w(x_ids, given_mask)
        elif schedule_depth is not None:
            coef, _ = self.scheduler.predict_p_from_depth(schedule_depth, x_ids=x_ids)
        else:
            coef, _ = self.scheduler.predict_p(x_ids, given_mask)
        return coef

    def _scheduled_time(self, tau, coef, given_mask):
        if self.sched_family == 'phi':
            alpha = self.scheduler.phi(tau, coef)
        else:
            while tau.ndim < coef.ndim:
                tau = tau.unsqueeze(-1)
            alpha = tau ** coef
        return torch.where(given_mask, torch.ones_like(alpha), alpha)

    def _map_flow_times(self, x1, prompt_mask, tau_s, tau_u, tau_t,
                        schedule_depth=None):
        if prompt_mask is None:
            prompt_mask = torch.zeros_like(x1, dtype=torch.bool)
        else:
            prompt_mask = prompt_mask.bool()
        coef = self._schedule_params(x1, prompt_mask, schedule_depth=schedule_depth)
        return tuple(self._scheduled_time(tau, coef, prompt_mask)
                     for tau in (tau_s, tau_u, tau_t))

    @torch.no_grad()
    def _prescribed_source_endpoint_target(self, x1, given, global_s, schedule_depth):
        source_aux_teacher = getattr(self, 'source_aux_teacher_model', None)
        student_only = bool(self.config.algo.get(
            'source_endpoint_aux_student_only', False))
        if (not student_only and source_aux_teacher is None
                and self.teacher_model is None):
            raise RuntimeError('source endpoint auxiliary teacher was not initialized')
        B, L = x1.shape
        teacher_steps = int(self.config.algo.get(
            'source_endpoint_aux_rollout_steps', 32))
        interval = int(self.config.algo.get('source_rollout_stage_steps', 0))
        aux_start = int(self.config.algo.get('source_endpoint_aux_start_steps', 0))
        use_student = student_only or (interval > 0 and int(self.global_step) >= interval)
        if student_only:
            elapsed = max(0, int(self.global_step) - aux_start)
            stage = elapsed // interval if interval > 0 else 0
            stage = min(stage, teacher_steps.bit_length() - 1)
            floor = int(self.config.algo.get('source_rollout_min_steps', 1))
            steps = max(floor, teacher_steps >> stage)
        elif use_student:
            stage = min(int(self.global_step) // interval,
                        teacher_steps.bit_length() - 1)
            floor = int(self.config.algo.get('source_rollout_min_steps', 1))
            steps = max(floor, teacher_steps >> stage)
        else:
            steps = teacher_steps
        observed = torch.where(given, x1, torch.zeros_like(x1))
        coef = self._schedule_params(observed, given, schedule_depth=schedule_depth)
        clues = F.one_hot(observed, self.vocab_size).to(self.dtype)
        noise = self._initial_noise((B, L, self.vocab_size))
        x = torch.where(given.unsqueeze(-1), clues, noise)
        source = x.clone()
        mass = torch.zeros_like(x)
        weight = torch.zeros((B, L), device=x.device, dtype=x.dtype)
        tiny = torch.finfo(x.dtype).eps

        training = self.backbone.training
        if use_student:
            self.backbone.eval()
        try:
            for j in range(steps):
                tau_a = global_s * (j / steps)
                tau_b = global_s * ((j + 1) / steps)
                alpha_a = self._scheduled_time(tau_a, coef, given)
                alpha_b = self._scheduled_time(tau_b, coef, given)
                clock_a = self._tau_to_t(alpha_a)
                clock_b = self._tau_to_t(alpha_b)
                if use_student:
                    endpoint = self.forward(
                        x, alpha_a, alpha_b,
                        global_s=tau_a, global_t=tau_b,
                        given=given).exp()
                else:
                    endpoint = (
                        source_aux_teacher(x, alpha_a).exp()
                        if source_aux_teacher is not None else
                        self.teacher_forward(x, alpha_a).exp())
                ratio = ((clock_b - clock_a)
                         / (1 - clock_a).clamp_min(tiny)).clamp(0, 1)
                ratio = torch.where(
                    given | (clock_a >= 1), torch.zeros_like(ratio), ratio)
                x = ((1 - ratio.unsqueeze(-1)) * x
                     + ratio.unsqueeze(-1) * endpoint)
                x = torch.where(given.unsqueeze(-1), clues, x)
                mass = ((1 - ratio.unsqueeze(-1)) * mass
                        + ratio.unsqueeze(-1) * endpoint)
                weight = (1 - ratio) * weight + ratio
        finally:
            if use_student:
                self.backbone.train(training)

        target = mass / weight.clamp_min(tiny).unsqueeze(-1)
        target = target / target.sum(-1, keepdim=True).clamp_min(tiny)
        valid = (~given) & (weight > 0)
        return source, target, valid, use_student, steps

    def _source_endpoint_auxiliary(self, x1, prompt_mask, global_s,
                                   schedule_depth=None):
        weight = float(self.config.algo.get('source_endpoint_aux_weight', 0.0))
        if weight == 0:
            return None
        aux_start = int(self.config.algo.get('source_endpoint_aux_start_steps', 0))
        if int(self.global_step) < aux_start:
            return torch.zeros_like(x1, dtype=self.dtype)
        given = (torch.zeros_like(x1, dtype=torch.bool)
                 if prompt_mask is None else prompt_mask.bool())
        aux_t = global_s
        full_fraction = float(self.config.algo.get(
            'source_endpoint_aux_full_fraction', 0.0))
        full_count = int(round(full_fraction * aux_t.shape[0]))
        if full_count:
            aux_t = aux_t.clone()
            aux_t[:full_count] = 1.0
        eligible = aux_t > 0
        result = torch.zeros_like(x1, dtype=self.dtype)
        endpoint = None
        if weight and eligible.any():
            depth = (schedule_depth[eligible]
                     if schedule_depth is not None else None)
            endpoint = self._prescribed_source_endpoint_target(
                x1[eligible], given[eligible], aux_t[eligible], depth)

        if endpoint is not None:
            noise, target, valid, use_student, steps = endpoint
            local_zero = given[eligible].to(noise.dtype)
            zeros = torch.zeros_like(aux_t[eligible])
            log_direct = self.forward(
                noise, local_zero, local_zero,
                global_s=zeros, global_t=aux_t[eligible],
                given=given[eligible])
            target = target.detach()
            kl = (target * (
                target.clamp_min(torch.finfo(target.dtype).tiny).log()
                - log_direct)).sum(-1)
            kl = torch.where(valid, kl, torch.zeros_like(kl))
            result[eligible] += weight * kl
            self.log(
                'prescribed/source_aux_kl',
                kl.sum() / valid.sum().clamp_min(1),
                prog_bar=True, sync_dist=True)
            self.log('prescribed/source_is_student', float(use_student),
                     prog_bar=False, sync_dist=True)
            self.log('prescribed/source_step_budget', float(steps),
                     prog_bar=False, sync_dist=True)
            self.log('prescribed/source_full_endpoint_fraction', full_fraction,
                     prog_bar=False, sync_dist=True)
        elif weight:
            self.log('prescribed/source_aux_kl', result.new_zeros(()),
                     prog_bar=True, sync_dist=True)
        return result

    def loss(self, x1, output_tokens,
             current_accumulation_step=None, train_mode=False, xT=None,
             given_t=None, not_sampling_t=False, prompt_mask=None,
             schedule_depth=None):
        del output_tokens, train_mode, xT, given_t, not_sampling_t
        B, L = x1.shape

        tau_s, tau_u, tau_t, idx_diag, idx_offdiag = self._sample_flow_times(
            B, current_accumulation_step)
        has_diag = idx_diag.numel() > 0
        has_offdiag = idx_offdiag.numel() > 0
        global_s, global_u, global_t = tau_s, tau_u, tau_t
        global_conditioning = getattr(
            self.config.algo, 'hybrid_time_conditioning',
            getattr(self.config.algo, 'time_conditioning_mode',
                    'local_pair')) == 'start_end_local'
        tau_s, tau_u, tau_t = self._map_flow_times(
            x1, prompt_mask, tau_s, tau_u, tau_t,
            schedule_depth=schedule_depth)
        s = self._tau_to_t(tau_s)
        u = self._tau_to_t(tau_u)
        t = self._tau_to_t(tau_t)

        x_s, target_data = self.corrupt_continuous(x1, s)
        if prompt_mask is not None:
            x_s = torch.where(prompt_mask.unsqueeze(-1), target_data, x_s)

        if self.teacher_model is None or not has_diag:
            on_diagonal_target = target_data[idx_diag].detach()
        else:
            with eval_target(self.teacher_model):
                on_diagonal_target = self.teacher_forward(
                    x_s[idx_diag], tau_s[idx_diag]).exp().detach()

        time_kwargs = (dict(global_s=global_s, global_t=global_t, given=prompt_mask)
                       if global_conditioning else {})
        log_D_st = self.forward(x_s, tau_s, tau_t, **time_kwargs)
        _fwd = (self.forward_with_ema
                if getattr(self.config.algo, 'use_ema_for_psd_target', False)
                else self.forward)
        if has_offdiag:
            with eval_target(self.backbone):
                x_s_od = x_s[idx_offdiag]
                s_od = self._flow_coef(s[idx_offdiag])
                u_od = self._flow_coef(u[idx_offdiag])
                t_od = self._flow_coef(t[idx_offdiag])
                tau_s_od = tau_s[idx_offdiag]
                tau_u_od = tau_u[idx_offdiag]
                tau_t_od = tau_t[idx_offdiag]
                given_od = None if prompt_mask is None else prompt_mask[idx_offdiag]
                time_su = (dict(global_s=global_s[idx_offdiag],
                                global_t=global_u[idx_offdiag], given=given_od)
                           if global_conditioning else {})
                time_ut = (dict(global_s=global_u[idx_offdiag],
                                global_t=global_t[idx_offdiag], given=given_od)
                           if global_conditioning else {})
                D_su_offdiag = _fwd(x_s_od, tau_s_od, tau_u_od, **time_su).exp()
                X_su = (((1 - u_od) / (1 - s_od + 1e-8)) * x_s_od
                        + ((u_od - s_od) / (1 - s_od + 1e-8)) * D_su_offdiag)
                if prompt_mask is not None:
                    prompt_od = prompt_mask[idx_offdiag].unsqueeze(-1)
                    X_su = torch.where(prompt_od, target_data[idx_offdiag], X_su)
                D_ut_offdiag = _fwd(X_su, tau_u_od, tau_t_od, **time_ut).exp()
                lambda_sut = ((1 - t_od) * (u_od - s_od)
                              / ((1 - u_od) * (t_od - s_od) + 1e-8))
                offdiag_target = (
                    lambda_sut * D_su_offdiag + (1 - lambda_sut) * D_ut_offdiag
                ).detach()

            if not self.config.algo.get('use_mse_loss_psd', False):
                offdiag_loss = -(offdiag_target * log_D_st[idx_offdiag]).sum(dim=-1)
            else:
                offdiag_loss = F.mse_loss(
                    log_D_st[idx_offdiag].exp(), offdiag_target,
                    reduction='none').sum(dim=-1)
            if self.config.algo.get('rescale_offdiag_loss_psd', False):
                offdiag_loss = offdiag_loss * (
                    (t_od - s_od) / (1 - s_od + 1e-8)).view(-1, 1).pow(2)
        else:
            offdiag_loss = x_s.new_empty((0, L))

        if has_diag:
            if not self.config.algo.get('use_mse_loss_psd', False):
                diag_loss = -(on_diagonal_target * log_D_st[idx_diag]).sum(dim=-1)
            else:
                diag_loss = F.mse_loss(
                    log_D_st[idx_diag].exp(), on_diagonal_target,
                    reduction='none').sum(dim=-1)
        else:
            diag_loss = x_s.new_empty((0, L))

        loss = torch.zeros(B, L, device=self.device)
        if has_diag:
            loss[idx_diag] = diag_loss
            diag_active = (torch.ones_like(diag_loss, dtype=torch.bool)
                           if prompt_mask is None else ~prompt_mask[idx_diag])
            diag_loss_to_log = (diag_loss.masked_fill(~diag_active, 0).sum()
                                / diag_active.sum().clamp(min=1))
        else:
            diag_loss_to_log = loss.new_tensor(0.0)
        self.log('diag_loss', diag_loss_to_log, prog_bar=True, sync_dist=True)

        if has_offdiag:
            loss[idx_offdiag] = offdiag_loss
            offdiag_active = (torch.ones_like(offdiag_loss, dtype=torch.bool)
                              if prompt_mask is None else ~prompt_mask[idx_offdiag])
            offdiag_loss_to_log = (offdiag_loss.masked_fill(~offdiag_active, 0).sum()
                                   / offdiag_active.sum().clamp(min=1))
        else:
            offdiag_loss_to_log = loss.new_tensor(0.0)
        self.log('offdiag_loss', offdiag_loss_to_log, prog_bar=True, sync_dist=True)

        source_aux = self._source_endpoint_auxiliary(
            x1, prompt_mask, global_s, schedule_depth=schedule_depth)
        if source_aux is not None:
            if source_aux.shape != loss.shape:
                raise RuntimeError(
                    'source endpoint auxiliary must have shape '
                    f'{tuple(loss.shape)}, got {tuple(source_aux.shape)}')
            loss = loss + source_aux
        if prompt_mask is not None:
            loss = loss.masked_fill(prompt_mask, 0)
        active = torch.ones_like(loss, dtype=torch.bool) if prompt_mask is None else ~prompt_mask
        self.log('loss', loss.sum() / active.sum().clamp(min=1), prog_bar=True, sync_dist=True)
        return loss

    @staticmethod
    def _batch_given_mask(batch):
        if 'given_mask' in batch:
            return batch['given_mask'].bool()
        if 'attention_mask' in batch:
            return batch['attention_mask'] == 0
        return torch.zeros_like(batch['input_ids'], dtype=torch.bool)

    def _batch_loss(self, batch, accumulation_step=None, train_mode=False):
        given = self._batch_given_mask(batch)
        valid = batch['attention_mask'].bool() & ~given
        loss = self.loss(
            batch['input_ids'], None, accumulation_step, train_mode,
            prompt_mask=given, schedule_depth=batch.get('oracle_depth'))
        nlls = (loss * valid).sum()
        num_tokens = valid.sum()
        return trainer_base.Loss(
            loss=nlls / num_tokens.clamp(min=1), nlls=nlls,
            prior_loss=0.0, num_tokens=num_tokens)

    @torch.no_grad()
    def generate_samples_conditional(self, given_tokens, given_mask,
                                     num_steps=None, eps=1e-5):
        from omegaconf import ListConfig

        if num_steps is None:
            steps = self.config.sampling.steps
            num_steps = int(steps[0]) if isinstance(
                steps, (list, ListConfig)) else int(steps)
        K = int(num_steps)
        given_tokens = given_tokens.to(self.device, dtype=torch.long)
        given_mask = given_mask.to(self.device, dtype=torch.bool)
        B, L = given_tokens.shape
        # At one step the schedule cancels because every token moves 0 -> 1.
        if K == 1:
            coef = torch.ones((B, L), device=self.device)
        else:
            coef = self._schedule_params(given_tokens, given_mask)
        clues = F.one_hot(given_tokens, self.vocab_size).to(self.dtype)
        frozen = given_mask.unsqueeze(-1)
        z = self._initial_noise((B, L, self.vocab_size))
        z = torch.where(frozen, clues, z)
        gamma_noise = float(getattr(self.config.sampling, 'gamma', 0.0))
        global_conditioning = getattr(
            self.config.algo, 'hybrid_time_conditioning',
            getattr(self.config.algo, 'time_conditioning_mode',
                    'local_pair')) == 'start_end_local'
        if global_conditioning and gamma_noise != 0:
            raise ValueError('Global-time hybrid conditioning requires sampling.gamma=0')

        for i in range(K):
            tau_s = torch.full((B,), i / K, device=self.device)
            tau_next = torch.full((B,), (i + 1) / K, device=self.device)
            alpha_s = self._scheduled_time(tau_s, coef, given_mask)
            alpha_next = self._scheduled_time(tau_next, coef, given_mask)

            s = self._tau_to_t(alpha_s)
            t_next = self._tau_to_t(alpha_next)
            if gamma_noise > 0.0:
                sigma_target = 1.0 - t_next
                sigma_tilde = sigma_target * math.sqrt(1.0 - gamma_noise ** 2)
                t_tilde = 1.0 - sigma_tilde
                alpha_tilde = self._t_to_tau(t_tilde)
            else:
                t_tilde = t_next
                alpha_tilde = alpha_next

            time_kwargs = (dict(
                global_s=tau_s, global_t=tau_next, given=given_mask)
                if global_conditioning else {})
            pred = self.forward(
                z, alpha_s, alpha_tilde, **time_kwargs).exp()
            if i == K - 1:
                z = pred
            else:
                s_c = s.unsqueeze(-1)
                t_c = t_tilde.unsqueeze(-1)
                z_tilde = (((1.0 - t_c) / (1.0 - s_c + eps)) * z
                           + ((t_c - s_c) / (1.0 - s_c + eps)) * pred)
                if gamma_noise > 0.0:
                    sigma_target_c = sigma_target.unsqueeze(-1)
                    sigma_tilde_c = sigma_tilde.unsqueeze(-1)
                    z = (z_tilde
                         + (sigma_tilde_c - sigma_target_c) * pred
                         + gamma_noise * sigma_target_c * torch.randn_like(z))
                else:
                    z = z_tilde
            z = torch.where(frozen, clues, z)
        return self._decode_endpoint(z)

    @torch.no_grad()
    def generate_samples(self, num_samples, num_steps=None, eps=1e-5,
                         x0=None, prompt_mask=None,
                         prompt_tokens=None, prompt_lens=None, **kwargs):
        del kwargs
        if prompt_tokens is not None:
            tokens = torch.as_tensor(
                prompt_tokens, device=self.device, dtype=torch.long)
            if prompt_lens is None:
                raise ValueError('prompt_lens is required when prompt_tokens is given.')
            lens = torch.as_tensor(
                prompt_lens, device=self.device, dtype=torch.long)
            if lens.ndim != 1 or lens.shape[0] != tokens.shape[0]:
                raise ValueError(
                    f'prompt_lens must have shape (batch_size,), got {tuple(lens.shape)}.')
            positions = torch.arange(tokens.shape[1], device=self.device).unsqueeze(0)
            given = positions < lens.unsqueeze(1)
        elif x0 is not None or prompt_mask is not None:
            if x0 is None or prompt_mask is None:
                raise ValueError('x0 and prompt_mask must be provided together.')
            tokens = torch.as_tensor(x0, device=self.device, dtype=torch.long)
            given = torch.as_tensor(prompt_mask, device=self.device, dtype=torch.bool)
            if tokens.shape != given.shape:
                raise ValueError(
                    f'x0 and prompt_mask shape mismatch: {tuple(tokens.shape)} vs {tuple(given.shape)}.')
        else:
            tokens = torch.zeros(
                (int(num_samples), self.num_tokens), device=self.device,
                dtype=torch.long)
            given = torch.zeros_like(tokens, dtype=torch.bool)
        if int(num_samples) != tokens.shape[0]:
            raise ValueError(
                f'num_samples={num_samples} does not match prompt batch size {tokens.shape[0]}.')
        return self.generate_samples_conditional(
            tokens, given, num_steps=num_steps, eps=eps)
