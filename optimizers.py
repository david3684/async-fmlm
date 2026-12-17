"""Optimizer construction."""
import torch


def build_optimizer(model, params, config, weight_decay=None):
    del model
    name = getattr(config, 'name', 'adamw').lower()
    if name != 'adamw':
        raise ValueError(f'Unknown optimizer: {name}')
    return torch.optim.AdamW(
        params, lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps,
        weight_decay=config.weight_decay if weight_decay is None else weight_decay)
