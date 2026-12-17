"""Tokenwise time schedulers for asynchronous flows (state-adaptive and prescribed).

Clock convention: base time u and tokenwise local time tau both run from noise
(0) to clean data (1).

1. State-adaptive schedulers (``AdaptiveScheduler``):
   Supply positive clock speeds k with d(tau)/du = k * (1 - tau) / (1 - u):
   - ``shared``               synchronous clock (k = 1)
   - ``static_rank``          initial-entropy/confidence static rank power curves
   - ``adaptive_confidence``  soft cosine Top-K confidence scheduler
   - ``soft_eb``              soft entropy-bounded (EB) scheduler

2. Prescribed schedulers (for teacher-free ``PrescribedAFMLM``):
   - ``AlgorithmicOrderScheduler``  Sudoku singles-propagation reasoning-depth order
   - ``HeuristicPowerScheduler``    fixed left-to-right power curves
   - ``HeuristicSigmoidScheduler``  fixed left-to-right logistic ramps
"""
import math
import zlib

import numpy as np
import torch


# ======================================================================
# State-adaptive / learned schedulers and clock algebra
# ======================================================================

def entropy_bounded_gate(log_probs, active, gamma=.1, temperature=.01,
                         error_proxy='entropy'):
    """Soft relaxation of EB-Sampler's adaptive prefix selection."""
    gamma = float(gamma)
    temperature = float(temperature)
    if gamma < 0:
        raise ValueError('EB gamma must be nonnegative')
    if temperature <= 0:
        raise ValueError('EB temperature must be positive')
    if error_proxy not in ('entropy', 'confidence', 'margin'):
        raise ValueError(f'Unsupported EB error proxy: {error_proxy}')

    probs = log_probs.float().exp()
    entropy = -torch.where(
        probs > 0, probs * log_probs.float(), torch.zeros_like(probs)
    ).sum(-1)
    if error_proxy == 'entropy':
        error = entropy
    elif error_proxy == 'confidence':
        error = 1 - probs.max(-1).values
    else:
        top2 = probs.topk(2, dim=-1).values
        error = -(top2[..., 0] - top2[..., 1])

    gate = torch.zeros_like(entropy)
    for row in range(entropy.shape[0]):
        indices = active[row].nonzero(as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        order = torch.argsort(error[row, indices], stable=True)
        ordered = indices[order]
        ordered_entropy = entropy[row, ordered]
        prefix_bound = (ordered_entropy.cumsum(0)
                        - ordered_entropy.cummax(0).values)
        ordered_gate = torch.sigmoid(
            (gamma - prefix_bound) / temperature)
        gate[row, ordered] = ordered_gate
    return gate


def hazard_interval(s, t):
    """Integrated 1/(1-u); infinite for a terminal interval, zero on diagonal."""
    return -torch.log1p(
        -((t - s) / (1 - s).clamp_min(torch.finfo(s.dtype).tiny)).clamp(0, 1))


def compose_log_speeds(log_k_su, log_k_ut, hazard_su, hazard_ut):
    """Compose interval rates directly in log space."""
    neg_inf = torch.full_like(hazard_su, float('-inf'))
    log_h_su = torch.where(hazard_su > 0, hazard_su.log(), neg_inf)
    log_h_ut = torch.where(hazard_ut > 0, hazard_ut.log(), neg_inf)
    log_numerator = torch.logaddexp(
        log_h_su[:, None] + log_k_su,
        log_h_ut[:, None] + log_k_ut)
    total = hazard_su + hazard_ut
    composed = log_numerator - total.clamp_min(
        torch.finfo(total.dtype).tiny).log()[:, None]
    only_su_inf = torch.isinf(hazard_su) & torch.isfinite(hazard_ut)
    only_ut_inf = torch.isinf(hazard_ut) & torch.isfinite(hazard_su)
    both_inf = torch.isinf(hazard_su) & torch.isinf(hazard_ut)
    composed = torch.where(only_su_inf[:, None], log_k_su, composed)
    composed = torch.where(only_ut_inf[:, None], log_k_ut, composed)
    equal_inf_limit = torch.logaddexp(log_k_su, log_k_ut) - torch.log(
        log_k_su.new_tensor(2.))
    composed = torch.where(both_inf[:, None], equal_inf_limit, composed)
    return torch.where(total[:, None] > 0, composed, torch.zeros_like(composed))


def advance_clock(tau_s, k_st, s, t, given, parameterization='exp'):
    """Recover tau_t from the effective rate k_st over base times s -> t."""
    terminal = (t == 1) & (t > s)
    safe_t = torch.where(terminal, s, t)
    if parameterization != 'exp':
        raise ValueError(f'Unknown clock parameterization: {parameterization}')
    h_st = hazard_interval(s, safe_t)[:, None]
    r_st = -torch.expm1(-k_st * h_st)
    r_st = torch.where(terminal[:, None], torch.ones_like(r_st), r_st)
    r_st = torch.where((t == s)[:, None], torch.zeros_like(r_st), r_st)
    tau_t = tau_s + (1 - tau_s) * r_st
    return torch.where(given, torch.ones_like(tau_t), tau_t)


def advance_state(x_s, tau_s, tau_t, D_st_pred, given, eps=1e-5):
    """Recover x_t from the endpoint distribution D_st_pred and clock tau_t."""
    if eps == 0:
        r_st = (tau_t - tau_s) / torch.where(
            (1 - tau_s) > 0, 1 - tau_s, torch.ones_like(tau_s))
    else:
        r_st = (tau_t - tau_s) / (1 - tau_s + eps).clamp_min(1e-12)
    x_t = x_s + r_st[..., None] * (D_st_pred - x_s)
    return torch.where(given[..., None], x_s, x_t), r_st


def masked_row_quantile(values, active, q):
    """Per-row linear quantile of finite active values; empty rows return zero."""
    count = active.sum(-1)
    ordered = values.masked_fill(~active, float('inf')).sort(dim=-1).values
    position = q.clamp(0, 1).to(values.dtype) * (count - 1).clamp_min(0)
    lower = position.floor().long()
    upper = position.ceil().long()
    lo = ordered.gather(1, lower[:, None]).squeeze(1)
    hi = ordered.gather(1, upper[:, None]).squeeze(1)
    lo = torch.where(count > 0, lo, torch.zeros_like(lo))
    hi = torch.where(count > 0, hi, torch.zeros_like(hi))
    return torch.lerp(lo, hi, position - lower)


class AdaptiveScheduler:
    """State-adaptive tokenwise clock scheduler (Sync, Init. ent., Top-K, EB)."""

    _ignored = {'sigmoid_sharpness', 'sigmoid_center_range', 'commit', 'threshold'}
    _allowed = {
        'order', 'beta', 'soft_budget', 'budget', 'gate_width', 'gate_speed',
        'eb_gamma', 'eb_temperature', 'eb_error_proxy', 'speed_floor',
        'eb_rank_temperature', 'power_log_range', 'static_rank_signal',
        'static_rank_curve',
    } | _ignored

    def __init__(self, spec):
        self.spec = dict(spec)
        self._static_rank_position = None
        self._static_rank_active = None
        unknown = set(self.spec) - self._allowed
        if unknown:
            raise ValueError(f'Unsupported scheduler options: {sorted(unknown)}')
        order = self.spec.get('order', 'adaptive_confidence')
        if order not in ('shared', 'static_rank', 'adaptive_confidence', 'soft_eb'):
            raise ValueError(f'Unsupported scheduler order: {order}')
        if self.spec.get('commit', 'none') != 'none':
            raise ValueError('Hard-commit schedulers are not supported')
        if self.spec.get('budget', 'cosine') not in ('linear', 'cosine'):
            raise ValueError('budget must be linear or cosine')
        if float(self.spec.get('gate_width', .5)) <= 0:
            raise ValueError('gate_width must be positive')
        if float(self.spec.get('gate_speed', 12.)) < 0:
            raise ValueError('gate_speed must be nonnegative')
        if float(self.spec.get('speed_floor', .1)) < 0:
            raise ValueError('speed_floor must be nonnegative')
        if float(self.spec.get('eb_gamma', .1)) < 0:
            raise ValueError('eb_gamma must be nonnegative')
        if float(self.spec.get('eb_temperature', .01)) <= 0:
            raise ValueError('eb_temperature must be positive')
        if float(self.spec.get('eb_rank_temperature', 0.)) != 0:
            raise ValueError('eb_rank_temperature must be zero (hard EB ranks)')
        power_range = float(self.spec.get('power_log_range', math.log(3.0)))
        if not math.isfinite(power_range) or power_range < 0:
            raise ValueError('power_log_range must be finite and nonnegative')
        if self.spec.get('static_rank_signal', 'confidence') not in ('confidence', 'entropy'):
            raise ValueError('static_rank_signal must be confidence or entropy')
        if order == 'static_rank' and self.spec.get('static_rank_curve') != 'power':
            raise ValueError('static_rank requires static_rank_curve=power')

    def reset(self):
        """Forget trajectory-local state, including the first-forward ranking."""
        self._static_rank_position = None
        self._static_rank_active = None

    def _ranked_position(self, log_probs, active):
        if self._static_rank_position is not None:
            if (self._static_rank_position.shape != active.shape
                    or self._static_rank_position.device != active.device
                    or not torch.equal(self._static_rank_active, active)):
                raise ValueError(
                    'static_rank scheduler reused for a new trajectory; call reset() first')
            return self._static_rank_position, active.bool()
        if log_probs is None:
            raise ValueError('static_rank requires first-forward log probabilities')
        probs = log_probs.detach().float().exp()
        if self.spec.get('static_rank_signal', 'confidence') == 'confidence':
            score = probs.max(-1).values
        else:
            entropy = -torch.where(
                probs > 0, probs * log_probs.detach().float(),
                torch.zeros_like(probs)).sum(-1)
            score = -entropy
        score = score.masked_fill(~active, float('-inf'))
        order = torch.argsort(score, dim=-1, descending=True, stable=True)
        rank = torch.empty_like(order)
        indices = torch.arange(score.shape[-1], device=score.device).expand_as(order)
        rank.scatter_(1, order, indices)
        count = active.sum(-1, keepdim=True).clamp_min(2)
        position = (rank.to(log_probs.dtype) / (count - 1)).clamp(0, 1)
        position = torch.where(active, position, torch.zeros_like(position))
        self._static_rank_position = position
        self._static_rank_active = active.detach().clone()
        return position, active.bool()

    def _power_exponent(self, log_probs, active, dtype):
        position, gen = self._ranked_position(log_probs, active)
        log_range = float(self.spec.get('power_log_range', math.log(3.0)))
        return torch.exp(log_range * (2 * position.to(dtype) - 1)), gen

    def _fixed_local_time(self, u, active, like, log_probs=None):
        if self.spec.get('order') != 'static_rank':
            return None
        exponent, gen = self._power_exponent(log_probs, active, like.dtype)
        global_u = u.to(dtype=like.dtype, device=like.device)[:, None]
        local = global_u.clamp(0, 1).pow(exponent)
        local = torch.where(global_u <= 0, torch.zeros_like(local), local)
        local = torch.where(global_u >= 1, torch.ones_like(local), local)
        return torch.where(gen, local, torch.ones_like(local))

    def advance(self, log_probs, x, local, s, t, given, parameterization='exp'):
        """Advance tokenwise clocks from base time s to t."""
        active = ~given
        fixed_s = self._fixed_local_time(s, active, local, log_probs)
        if fixed_s is None:
            speed = self.speed(log_probs, x, local, s, active)
            return advance_clock(local, speed, s, t, given, parameterization)
        fixed_t = self._fixed_local_time(t, active, local, log_probs)
        remaining_s = (1 - fixed_s).clamp_min(torch.finfo(local.dtype).tiny)
        remaining_ratio = (1 - fixed_t) / remaining_s
        advanced = 1 - (1 - local) * remaining_ratio
        advanced = torch.where((t == s)[:, None], local, advanced)
        return torch.where(given, torch.ones_like(advanced), advanced.clamp(0, 1))

    def step(self, log_probs, x, local, s, t, given, parameterization='exp', eps=0.):
        """One aFLM integration step: advance tokenwise clocks, then state."""
        new_local = self.advance(log_probs, x, local, s, t, given, parameterization)
        new_x, ratio = advance_state(x, local, new_local, log_probs.exp(), given, eps=eps)
        return new_x, new_local, ratio

    def speed(self, log_probs, x, local, u, active):
        del x
        order = self.spec.get('order', 'adaptive_confidence')
        if order == 'shared':
            return torch.ones_like(local)
        if order == 'static_rank':
            exponent, gen = self._power_exponent(log_probs, active, local.dtype)
            global_u = u.to(dtype=local.dtype, device=local.device)[:, None]
            safe_u = global_u.clamp_min(torch.finfo(local.dtype).eps)
            remaining = -torch.expm1(exponent * safe_u.log())
            numerator = exponent * safe_u.pow(exponent - 1) * (1 - global_u)
            near_terminal = global_u >= 1 - 1e-6
            safe_remaining = torch.where(
                near_terminal, torch.ones_like(remaining),
                remaining.clamp_min(torch.finfo(local.dtype).tiny))
            speed = torch.where(near_terminal, torch.ones_like(numerator),
                                numerator / safe_remaining)
            return torch.where(gen, speed, torch.ones_like(speed))
        if order == 'soft_eb':
            gate = entropy_bounded_gate(
                log_probs, active,
                gamma=self.spec.get('eb_gamma', .1),
                temperature=self.spec.get('eb_temperature', .01),
                error_proxy=self.spec.get('eb_error_proxy', 'entropy'))
            speed = (float(self.spec.get('speed_floor', .1))
                     + float(self.spec.get('gate_speed', 12.)) * gate)
            return torch.where(active, speed, torch.ones_like(speed))
        # adaptive_confidence (Top-K)
        score = log_probs.float().exp().max(-1).values
        count = active.sum(-1, keepdim=True).clamp_min(1)
        mean = (score * active).sum(-1, keepdim=True) / count
        var = ((score - mean).square() * active).sum(-1, keepdim=True) / count
        score = (score - mean) / var.clamp_min(.05 ** 2).sqrt()
        raw = torch.exp((float(self.spec.get('beta', .55)) * score).clamp(-3, 3))
        avg = (raw * active).sum(-1, keepdim=True) / count
        speed = .1 + .9 * raw / avg.clamp_min(1e-12)
        if self.spec.get('soft_budget', False):
            frac = (u if self.spec.get('budget', 'cosine') == 'linear'
                    else 1 - torch.cos(math.pi * u / 2))
            threshold = masked_row_quantile(score, active, 1 - frac)[:, None]
            gate = torch.sigmoid((score - threshold) / float(self.spec.get('gate_width', .5)))
            speed = .1 + float(self.spec.get('gate_speed', 12.)) * gate
        return torch.where(active, speed, torch.ones_like(speed))


# ======================================================================
# Prescribed schedules (Sudoku algorithmic order & position curves)
# ======================================================================

SFLM_SUDOKU_TOTAL_LEN = 180
SFLM_SUDOKU_PROMPT_LEN = 91
SUDOKU_DEPTH_UNRESOLVED = 255
SFLM_SUDOKU_PUZZLE_CELL_POS = tuple(
    1 + 10 * row + col for row in range(9) for col in range(9))
SFLM_SUDOKU_SOLUTION_CELL_POS = tuple(
    91 + 10 * row + col for row in range(9) for col in range(9))


def _sudoku_units():
    rows = [[r * 9 + c for c in range(9)] for r in range(9)]
    cols = [[r * 9 + c for r in range(9)] for c in range(9)]
    boxes = [[(br * 3 + r) * 9 + bc * 3 + c
              for r in range(3) for c in range(3)]
             for br in range(3) for bc in range(3)]
    return rows + cols + boxes


SUDOKU_UNITS = _sudoku_units()
SUDOKU_PEERS = [sorted({j for u in SUDOKU_UNITS if i in u for j in u} - {i})
                for i in range(81)]


def compute_reasoning_depth(clues):
    """Singles-only constraint propagation depth for an 81-cell Sudoku puzzle.

    Returns an (81,) array: 0 for given clues, k >= 1 for cells determined at
    propagation round k (naked/hidden singles), and np.inf for cells requiring
    search beyond singles.
    """
    grid = np.asarray(clues, dtype=np.int64).copy()
    depth = np.zeros(81)
    depth[grid == 0] = np.inf
    rnd = 0
    while True:
        rnd += 1
        cand = {}
        for i in range(81):
            if grid[i] == 0:
                used = {int(grid[j]) for j in SUDOKU_PEERS[i]} - {0}
                cand[i] = set(range(1, 10)) - used
        fills = {}
        for i, cs in cand.items():
            if len(cs) == 1:
                fills[i] = next(iter(cs))
        for unit in SUDOKU_UNITS:
            empty = [i for i in unit if grid[i] == 0]
            for d in range(1, 10):
                if any(grid[i] == d for i in unit):
                    continue
                spots = [i for i in empty if d in cand[i]]
                if len(spots) == 1:
                    fills[spots[0]] = d
        if not fills:
            break
        for i, d in fills.items():
            grid[i] = d
            depth[i] = rnd
    return depth


class AlgorithmicOrderScheduler:
    """Prescribed power schedule from Sudoku singles-propagation depth (Alg. order).

    Maps cell depth d to exponent p_i = exp(beta * (d_i - N/2) / (N/2)) with
    beta = algo.hyper_p_log_range (default ln 3, exponents in [1/3, 3]).
    """

    def __init__(self, config):
        self.p_log_range = float(getattr(
            config.algo, 'hyper_p_log_range', math.log(3.0)))
        self.randomization = str(getattr(
            config.algo, 'scheduler_mode', 'alg_order'))
        if self.randomization == 'alg_order':
            self.randomization = 'oracle_depth'
        if self.randomization not in (
                'oracle_depth', 'oracle_depth_shuffled', 'random_power'):
            raise ValueError(
                f'Unsupported depth scheduler mode {self.randomization!r}')
        self.random_seed = int(getattr(config.algo, 'random_power_seed', 1))
        self.sflm_180 = (
            int(config.model.length) == SFLM_SUDOKU_TOTAL_LEN
            and str(getattr(config.data, 'tokenizer_name_or_path', '')) == 'sudoku')
        self._cache = {}

    def _randomize(self, p, depth, active=None, seed_bytes=None):
        if self.randomization == 'oracle_depth':
            return p
        active = (np.ones(len(p), dtype=bool)
                  if active is None else np.asarray(active, dtype=bool))
        encoded = np.where(np.isfinite(depth), depth, 255).astype(np.uint8)
        seed = (zlib.crc32(
            encoded.tobytes() if seed_bytes is None else seed_bytes)
            ^ self.random_seed) & 0xffffffff
        rng = np.random.RandomState(seed)
        out = p.copy()
        if self.randomization == 'oracle_depth_shuffled':
            out[active] = rng.permutation(out[active])
        else:
            out[active] = np.exp(rng.uniform(
                -self.p_log_range, self.p_log_range, active.sum()))
        return out.astype(np.float32)

    def parameters(self):
        return iter(())

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def _p_for_sflm(self, clues):
        clues = np.asarray(clues, dtype=np.int64)
        if clues.shape != (81,):
            raise ValueError(
                f'180-token Sudoku expected 81 puzzle cells, got {clues.shape}.')
        if np.any((clues < 0) | (clues > 9)):
            raise ValueError('180-token Sudoku clues must use token values 0..9.')
        key = ('sflm180', clues.tobytes())
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        depth = compute_reasoning_depth(clues)
        blank = clues == 0
        finite_blank = np.isfinite(depth) & blank
        N = float(depth[finite_blank].max()) if finite_blank.any() else 1.0
        half = max(N / 2.0, 0.5)
        score = np.where(np.isfinite(depth), (depth - N / 2.0) / half, 1.0)
        score = np.clip(score, -1.0, 1.0)
        cell_p = np.exp(self.p_log_range * score).astype(np.float32)
        cell_p = self._randomize(
            cell_p, depth, seed_bytes=clues.astype(np.uint8).tobytes())

        sequence_p = np.ones(SFLM_SUDOKU_TOTAL_LEN, dtype=np.float32)
        sequence_p[list(SFLM_SUDOKU_SOLUTION_CELL_POS)] = cell_p
        self._cache[key] = sequence_p
        return sequence_p

    @torch.no_grad()
    def predict_p_from_depth(self, depth, x_ids=None):
        """Build the 180-token clock from precomputed 81-cell uint8 depths."""
        if not self.sflm_180:
            raise ValueError(
                'Precomputed depths require the 180-token Sudoku representation.')
        if depth.ndim != 2 or depth.shape[1] != 81:
            raise ValueError(
                f'Precomputed Sudoku depth must have shape (B, 81), got {tuple(depth.shape)}.')
        depth = depth.to(dtype=torch.float32)
        finite = depth < float(SUDOKU_DEPTH_UNRESOLVED)
        finite_blank = finite & (depth > 0)
        round_depth = torch.where(
            finite_blank, depth, torch.zeros_like(depth)).amax(
                dim=1, keepdim=True).clamp_min_(1.0)
        half = (round_depth / 2.0).clamp_min_(0.5)
        score = torch.where(
            finite, (depth - round_depth / 2.0) / half,
            torch.ones_like(depth)).clamp_(-1.0, 1.0)
        cell_p = torch.exp(self.p_log_range * score)
        if self.randomization != 'oracle_depth':
            keys = (depth.detach().cpu().numpy() if x_ids is None else
                    x_ids[:, list(SFLM_SUDOKU_PUZZLE_CELL_POS)]
                    .detach().cpu().numpy())
            randomized = [self._randomize(
                p, d, seed_bytes=k.astype(np.uint8).tobytes())
                for p, d, k in zip(
                    cell_p.detach().cpu().numpy(),
                    depth.detach().cpu().numpy(), keys)]
            cell_p = torch.from_numpy(np.stack(randomized)).to(depth.device)

        sequence_p = torch.ones(
            (depth.shape[0], SFLM_SUDOKU_TOTAL_LEN),
            device=depth.device, dtype=cell_p.dtype)
        sequence_p[:, list(SFLM_SUDOKU_SOLUTION_CELL_POS)] = cell_p
        return sequence_p, torch.zeros_like(sequence_p)

    @torch.no_grad()
    def predict_p(self, x_ids, prompt_mask):
        if not self.sflm_180:
            raise ValueError(
                'AlgorithmicOrderScheduler requires the 180-token Sudoku '
                'representation (data=sudoku, model.length=180).')
        if x_ids.ndim != 2 or x_ids.shape[1] != SFLM_SUDOKU_TOTAL_LEN:
            raise ValueError(
                f'180-token Sudoku requires x_ids of shape (B, 180), got {tuple(x_ids.shape)}.')
        if prompt_mask.shape != x_ids.shape:
            raise ValueError('prompt_mask must have the same shape as x_ids.')
        expected = (
            torch.arange(x_ids.shape[1], device=x_ids.device).unsqueeze(0)
            < SFLM_SUDOKU_PROMPT_LEN)
        if not torch.equal(
                prompt_mask.bool(), expected.expand_as(prompt_mask)):
            raise ValueError(
                'data=sudoku prompt_mask must pin exactly the first 91 tokens.')
        clues = x_ids[:, list(SFLM_SUDOKU_PUZZLE_CELL_POS)]
        p = np.stack([
            self._p_for_sflm(row)
            for row in clues.detach().cpu().numpy()
        ])
        pt = torch.from_numpy(p).to(x_ids.device)
        return pt, torch.zeros_like(pt)


def _generated_position_rank(prompt_mask):
    """Normalized left-to-right rank u in [0, 1] over generated positions."""
    gen = ~prompt_mask.bool()
    genf = gen.float()
    rank = genf.cumsum(dim=1) - 1.0
    n = genf.sum(dim=1, keepdim=True).clamp(min=2.0)
    u = (rank / (n - 1.0)).clamp(0.0, 1.0)
    return torch.where(gen, u, torch.zeros_like(u)), gen


class HeuristicPowerScheduler:
    """Fixed left-to-right ``tau**p`` schedule (``heuristic_power``)."""

    def __init__(self, config):
        self.p_log_range = float(getattr(
            config.algo, 'hyper_p_log_range', math.log(3.0)))

    def parameters(self):
        return iter(())

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    @torch.no_grad()
    def predict_p(self, x_ids, prompt_mask):
        del x_ids
        u, gen = _generated_position_rank(prompt_mask)
        p = torch.exp(self.p_log_range * (2.0 * u - 1.0))
        p = torch.where(gen, p, torch.ones_like(p))
        return p, torch.zeros_like(p)


class HeuristicSigmoidScheduler:
    """Fixed left-to-right normalized logistic ramp (``heuristic_sigmoid``)."""

    def __init__(self, config):
        self.sharpness = float(getattr(
            config.algo, 'sigmoid_sharpness', 8.0))
        lo, hi = [float(v) for v in getattr(
            config.algo, 'sigmoid_center_range', (0.1, 0.9))]
        assert 0.0 <= lo <= hi <= 1.0, (lo, hi)
        self.c_lo, self.c_hi = lo, hi

    def parameters(self):
        return iter(())

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    @torch.no_grad()
    def predict_w(self, x_ids, prompt_mask):
        del x_ids
        u, gen = _generated_position_rank(prompt_mask)
        c = self.c_lo + (self.c_hi - self.c_lo) * u
        c = torch.where(gen, c, torch.zeros_like(c))
        return c.float(), torch.zeros_like(c)

    def _tau_like(self, tau, like):
        if not torch.is_tensor(tau):
            tau = torch.tensor(float(tau), dtype=like.dtype,
                               device=like.device)
        else:
            tau = tau.to(dtype=like.dtype, device=like.device)
        while tau.dim() < like.dim():
            tau = tau.unsqueeze(-1)
        return tau

    def phi(self, tau, c):
        a = self.sharpness
        t = self._tau_like(tau, c)
        lo = torch.sigmoid(-a * c)
        hi = torch.sigmoid(a * (1.0 - c))
        return ((torch.sigmoid(a * (t - c)) - lo)
                / (hi - lo).clamp_min(1e-8))
