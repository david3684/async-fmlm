import os
import functools
import inspect
import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch
import torch.multiprocessing as _torch_mp
try:
    _torch_mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass
torch.load = functools.partial(torch.load, weights_only=False)
import algo
import dataloader
import utils


import uuid

# Allow torch.load(weights_only=True) to safely unpickle Hydra configs stored in checkpoints
torch.serialization.add_safe_globals([omegaconf.dictconfig.DictConfig, omegaconf.base.ContainerMetadata, omegaconf.base.Metadata])

omegaconf.OmegaConf.register_new_resolver(
    'cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
    'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver(
    'eval', eval)
omegaconf.OmegaConf.register_new_resolver(
    'div_up', lambda x, y: (x + y - 1) // y)


def _reapply_cli_algo_overrides(config):
    """Re-apply explicit command-line ``algo.*`` overrides after the FLM path
    replaced ``config.algo`` with a checkpoint's saved algo config.

    Without this, explicit ``algo.*`` overrides are silently
    dropped when resuming a legacy checkpoint whose saved config lacks them.
    """
    try:
        from hydra.core.hydra_config import HydraConfig
        task = list(HydraConfig.get().overrides.task)
    except ValueError:
        return config
    dotlist = []
    for item in task:
        key, sep, _ = item.lstrip('+~').partition('=')
        if sep and key.startswith('algo.'):
            dotlist.append(item.lstrip('+~')[len('algo.'):])
    if not dotlist:
        return config
    with omegaconf.open_dict(config):
        config.algo = omegaconf.OmegaConf.merge(
            config.algo, omegaconf.OmegaConf.from_dotlist(dotlist))
    print(f'[resume] re-applied CLI algo overrides: {dotlist}', flush=True)
    return config


@L.pytorch.utilities.rank_zero_only
def _print_config(
        config: omegaconf.DictConfig,
        resolve: bool = True,
        save_cfg: bool = True) -> None:
    """Prints content of DictConfig using Rich library and its tree structure.

    Args:
      config (DictConfig): Configuration composed by Hydra.
      resolve (bool): Whether to resolve reference fields of DictConfig.
      save_cfg (bool): Whether to save the configuration tree to a file.
    """

    style = 'dim'
    tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)

    fields = config.keys()
    for field in fields:
        branch = tree.add(field, style=style, guide_style=style)

        config_section = config.get(field)
        branch_content = str(config_section)
        if isinstance(config_section, omegaconf.DictConfig):
            branch_content = omegaconf.OmegaConf.to_yaml(
                config_section, resolve=resolve)

        branch.add(rich.syntax.Syntax(branch_content, 'yaml'))
    rich.print(tree)
    if save_cfg:
        with fsspec.open(
            '{}/config_tree.txt'.format(
                config.checkpointing.save_dir), 'w') as fp:
            rich.print(tree, file=fp)


@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=64):
    for dl_type, dl in [
            ('train', train_ds), ('valid', valid_ds)]:
        print(f'Printing {dl_type} dataloader batch.')
        batch = next(iter(dl))
        print('Batch input_ids.shape', batch['input_ids'].shape)
        first = batch['input_ids'][0, :k]
        last = batch['input_ids'][0, -k:]
        print(f'First {k} tokens:', tokenizer.decode(first))
        print('ids:', first)
        print(f'Last {k} tokens:', tokenizer.decode(last))
        print('ids:', last)




def _train(diffusion_model, config, logger, tokenizer):
    logger.info('Starting Training.')
    wandb_logger = None
    if config.get('wandb', None) is not None:
        wid = config.wandb.get('id')
        if not wid or len(str(wid)) > 16:
            wid = str(uuid.uuid4().hex[:8])
        config.wandb.id = wid
        if config.wandb.get('name'):
            config.wandb.name = f"{config.wandb.name}_{wid}"
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=omegaconf.OmegaConf.to_object(config),
            ** config.wandb)

    if (config.checkpointing.resume_from_ckpt
        and config.checkpointing.resume_ckpt_path is not None
        and utils.fsspec_exists(
            config.checkpointing.resume_ckpt_path)):
        ckpt_path = config.checkpointing.resume_ckpt_path
    else:
        ckpt_path = None

    # Lightning callbacks
    callbacks = []
    if 'callbacks' in config:
        for _, callback in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(callback))

    train_ds, valid_ds = dataloader.get_dataloaders(
        config, tokenizer)
    _print_batch(train_ds, valid_ds, tokenizer)

    if config.training.finetune_path != '':
        assert utils.fsspec_exists(config.training.finetune_path)
        model = diffusion_model.load_from_checkpoint(
            config.training.finetune_path,
            tokenizer=tokenizer,
            config=config,
            weights_only=False)
    else:
        model = diffusion_model(config, tokenizer=valid_ds.tokenizer)

    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=wandb_logger)
    # Force weights_only=False to allow full checkpoint restore (PyTorch 2.6
    # defaults torch.load to weights_only=True). Lightning >=2.6 threads a
    # `weights_only` arg through fit() -> torch.load, overriding the module-level
    # torch.load monkeypatch above; older Lightning (<2.6) lacks the arg and
    # relies on that monkeypatch, so only pass it when the signature supports it.
    fit_kwargs = {}
    if 'weights_only' in inspect.signature(trainer.fit).parameters:
        fit_kwargs['weights_only'] = False
    trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path, **fit_kwargs)


@hydra.main(version_base=None, config_path='configs',
            config_name='config')
def main(config):
    """Main entry point for training."""
    L.seed_everything(config.seed)
    from checkpoint_compat import normalize_flow_config
    if config.algo.name in ('aflm', 'flm', 'flm_hybrid', 'hybrid_flm'):
        saved_path = None
        if config.mode != 'train':
            saved_path = config.eval.checkpoint_path
        elif config.checkpointing.resume_from_ckpt:
            saved_path = config.checkpointing.resume_ckpt_path
        elif config.training.finetune_path:
            saved_path = config.training.finetune_path
        if saved_path and utils.fsspec_exists(saved_path):
            with fsspec.open(saved_path, 'rb') as checkpoint_file:
                saved = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
            saved_algo = saved.get('hyper_parameters', {}).get('config', {}).get('algo', {})
            if saved_algo.get('name') in ('aflm', 'flm', 'flm_hybrid', 'hybrid_flm'):
                with omegaconf.open_dict(config):
                    config.algo = omegaconf.OmegaConf.create(saved_algo)
            del saved
        config = normalize_flow_config(config)
        if saved_path:
            config = _reapply_cli_algo_overrides(config)
    else:
        config = normalize_flow_config(config)
    # Standalone evaluations must never create or upload W&B runs. Training
    # validation remains part of the training run because mode is still
    # ``train`` in that case.
    if config.mode != 'train':
        os.environ['WANDB_MODE'] = 'disabled'
        config.wandb = None
    _print_config(config, resolve=True, save_cfg=True)

    logger = utils.get_logger(__name__)
    tokenizer = dataloader.get_tokenizer(config)
    if config.algo.name == 'afmlm':
        diffusion_model = algo.AFMLM
    elif config.algo.name == 'afmlm_prescribed':
        diffusion_model = algo.PrescribedAFMLM
    elif config.algo.name in ('aflm', 'flm'):
        diffusion_model = algo.FLM
    elif config.algo.name == 'mdlm':
        diffusion_model = algo.MDLM
    else:
        raise ValueError(
            f'Invalid algorithm name: {config.algo.name}')
    kwargs = {'diffusion_model': diffusion_model,
              'config': config,
              'tokenizer': tokenizer,
              'logger': logger}
    if config.mode != 'train':
        raise ValueError('main.py only trains; use scripts/eval for evaluation')
    _train(**kwargs)


if __name__ == '__main__':
    # allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    main()
