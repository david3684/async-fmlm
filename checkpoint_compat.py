"""Configuration and loader compatibility for checkpoints across naming revisions."""
from pathlib import Path
import fsspec
import torch
from omegaconf import OmegaConf, open_dict


LEGACY_ALGO_ALIASES = {
    'hybrid_flm': 'aflm',
    'flm_hybrid': 'aflm',
    'fmlm_policy': 'afmlm',
    'fmlm_hybrid': 'afmlm_prescribed',
}


def normalize_flow_config(config):
    """Map historical algo names (flm_hybrid, fmlm_policy, fmlm_hybrid) to canonical names."""
    config = OmegaConf.create(config) if isinstance(config, dict) else config
    old = config.algo
    name = str(old.name)
    if name in LEGACY_ALGO_ALIASES:
        config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
        with open_dict(config.algo):
            config.algo.name = LEGACY_ALGO_ALIASES[name]
        return config
    if name != 'flm':
        return config
    independent = old.get('time_mode', 'shared') == 'diffusion_forcing'
    if not independent and not old.get('per_token_time', False):
        return config
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    defaults = OmegaConf.load(Path(__file__).parent / 'configs/algo/aflm.yaml')
    with open_dict(config):
        config.algo = OmegaConf.merge(defaults, config.algo)
        config.algo.name = 'aflm'
        config.algo.scheduler_mode = 'diffusion_forcing' if independent else 'shared'
        config.algo.train_stage = 'joint'
        config.algo.schedule_loss_weighting = False
        config.algo.hyper_kin_lambda = 0.0
        config.algo.legacy_time_reparam = not bool(old.get('per_token_time', False))
    return config


def load_flow_checkpoint(path, *, tokenizer, config=None, **kwargs):
    from algo import FLM
    if config is None:
        with fsspec.open(path, 'rb') as stream:
            checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
        config = checkpoint['hyper_parameters']['config']
        del checkpoint
    config = normalize_flow_config(config)
    if config.algo.name != 'aflm':
        raise ValueError(f'Expected an aFLM checkpoint, got {config.algo.name}')
    kwargs.setdefault('weights_only', False)
    return FLM.load_from_checkpoint(path, tokenizer=tokenizer, config=config, **kwargs)
