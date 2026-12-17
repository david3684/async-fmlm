"""DiT flow-map backbone with global/local time embeddings and a tokenwise clock head."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dit import DIT, cap_logits


class DITFlowMap(DIT):
    """DIT backbone extended with a tokenwise clock-speed head for aFMLM."""

    def __init__(self, config, vocab_size):
        super().__init__(config, vocab_size)
        self.time_conditioning = 'legacy_local_start_gap'
        self.interval_map = copy.deepcopy(self.sigma_map_prime)
        for embed in (self.sigma_map_prime, self.interval_map):
            nn.init.zeros_(embed.mlp[-1].weight)
            nn.init.zeros_(embed.mlp[-1].bias)
        self.set_time_conditioning(config.algo.get(
            'policy_time_conditioning', config.algo.get(
                'time_conditioning_mode', 'start_end_local')))
        self.set_global_time_target(config.algo.get(
            'policy_global_time_target', config.algo.get(
                'global_time_target', 'end')))
        hidden_size = config.model.hidden_size
        self.clock_head_detach = config.algo.get('clock_head_detach', False)
        clock_hidden = config.algo.get('clock_head_hidden_dim', 0)
        if not isinstance(clock_hidden, int) or clock_hidden < 0:
            raise ValueError('clock_head_hidden_dim must be a nonnegative integer')
        # Missing keys identify checkpoints saved before these options existed.
        self.clock_head_norm = config.algo.get('clock_head_norm', 'layernorm')
        self.clock_head_activation = config.algo.get('clock_head_activation', 'relu')
        self.clock_output_parameterization = config.algo.get(
            'clock_output_parameterization', 'softplus')
        if self.clock_head_norm not in ('none', 'layernorm'):
            raise ValueError('clock_head_norm must be none or layernorm')
        if self.clock_head_activation not in ('relu', 'silu'):
            raise ValueError('clock_head_activation must be relu or silu')
        if self.clock_output_parameterization not in ('softplus', 'log_exp'):
            raise ValueError('clock_output_parameterization must be softplus or log_exp')
        norm = (nn.LayerNorm(hidden_size) if self.clock_head_norm == 'layernorm'
                else nn.Identity())
        if clock_hidden == 0:
            self.clock_head = nn.Sequential(norm, nn.Linear(hidden_size, 1))
        else:
            self.clock_head = nn.Sequential(
                norm, nn.Linear(hidden_size, clock_hidden),
                nn.SiLU() if self.clock_head_activation == 'silu' else nn.ReLU(),
                nn.Linear(clock_hidden, 1))
        nn.init.zeros_(self.clock_head[-1].weight)
        self.reset_clock_rate_to_one()
        if config.algo.get('clock_target_standardization', False):
            raise ValueError('clock_target_standardization is not supported')
        if config.algo.get('clock_mode', 'learned') != 'learned':
            raise ValueError('Only learned clocks are supported')

    @torch.no_grad()
    def reset_clock_rate_to_one(self):
        """A zero last layer starts either rate parameterization at k=1."""
        bias = (0.0 if self.clock_output_parameterization == 'log_exp'
                else torch.log(torch.expm1(torch.tensor(1. - 1e-4))).item())
        self.clock_head[-1].bias.fill_(bias)

    def set_clock_head_architecture(self, norm, activation, output):
        """Restore the saved clock interpretation before loading checkpoint weights."""
        if norm not in ('none', 'layernorm') or activation not in ('relu', 'silu') \
                or output not in ('softplus', 'log_exp'):
            raise ValueError('Invalid saved clock-head architecture')
        changed_parameters = norm != self.clock_head_norm
        if changed_parameters:
            hidden_size = self.clock_head[1].in_features
            replacement = (nn.LayerNorm(hidden_size) if norm == 'layernorm'
                           else nn.Identity())
            param = self.clock_head[1].weight
            self.clock_head[0] = replacement.to(device=param.device, dtype=param.dtype)
        if len(self.clock_head) == 4 and activation != self.clock_head_activation:
            self.clock_head[2] = nn.SiLU() if activation == 'silu' else nn.ReLU()
        self.clock_head_norm = norm
        self.clock_head_activation = activation
        self.clock_output_parameterization = output
        return changed_parameters

    def set_time_conditioning(self, mode):
        """Switch checkpoint layout without replacing or reordering parameters."""
        if mode not in ('start_end_local', 'legacy_local_start_gap'):
            raise ValueError(f'Unknown time conditioning mode: {mode}')
        if mode != self.time_conditioning:
            old, new = (('interval_map', 'local_time_map') if mode == 'start_end_local'
                        else ('local_time_map', 'interval_map'))
            self._modules = {new if key == old else key: value
                             for key, value in self._modules.items()}
        self.time_conditioning = mode

    def set_global_time_target(self, target):
        """Select destination time (end) or interval (gap) for sigma_map_prime."""
        if target not in ('end', 'gap'):
            raise ValueError('global_time_target must be end or gap')
        self.global_time_target = target

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if any(key.startswith(prefix + 'interval_map.') for key in state_dict):
            self.set_time_conditioning('legacy_local_start_gap')
        elif any(key.startswith(prefix + 'local_time_map.') for key in state_dict):
            self.set_time_conditioning('start_end_local')
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, local, s, t, use_jvp_attn=False, given=None,
                return_log_speed=False):
        x = self.vocab_embed(x)
        b, length = local.shape
        if self.time_conditioning == 'legacy_local_start_gap':
            emb = self.sigma_map(local.reshape(-1)).reshape(b, length, -1)
            emb = emb + self.sigma_map_prime(s)[:, None] + self.interval_map(t - s)[:, None]
        else:
            s_tokens = s[:, None].expand(b, length)
            t_tokens = t[:, None].expand(b, length)
            if given is not None:
                s_tokens = torch.where(given, torch.ones_like(s_tokens), s_tokens)
                t_tokens = torch.where(given, torch.ones_like(t_tokens), t_tokens)
            emb = self.sigma_map(s_tokens.reshape(-1)).reshape(b, length, -1)
            prime_tokens = (t_tokens - s_tokens
                            if self.global_time_target == 'gap' else t_tokens)
            emb = emb + self.sigma_map_prime(prime_tokens.reshape(-1)).reshape(b, length, -1)
            emb = emb + self.local_time_map(local.reshape(-1)).reshape(b, length, -1)
        c = F.silu(emb)
        rotary = self.rotary_emb(x)
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                enabled=not use_jvp_attn):
            for block in self.blocks:
                x = block(x, rotary, c=c, seqlens=None,
                          exclude_last_token=self.is_di4c, use_jvp_attn=use_jvp_attn)
            logits = self.output_layer(x, c=c)
            clock_features = (x.detach() if self.clock_head_detach
                              and torch.is_grad_enabled() else x)
            rate_logits = self.clock_head(clock_features).float().squeeze(-1)
            if self.clock_output_parameterization == 'log_exp':
                log_speed = rate_logits
                speed = rate_logits.clamp(-80., 80.).exp()
            else:
                speed = F.softplus(rate_logits) + 1e-4
                log_speed = speed.log()
        logits = cap_logits(logits.float())
        if return_log_speed:
            return logits, speed, log_speed
        return logits, speed
