<h1 align="center">Asynchronous Flow Map Language Models</h1>

<div align="center">

**[Chanhyuk Lee](https://david3684.github.io)**<sup>1</sup>, **[Wonjung Kim](https://wjhjkim.github.io/)**<sup>1</sup>, **[Patrick Pynadath](https://patrickpynadath1.github.io/)**<sup>2</sup>, **[Jaehoon Yoo](https://sites.google.com/view/jaehoon-yoo/홈)**<sup>1</sup>, \
**[Satoshi Hayakawa](https://satoshi-hayakawa.github.io/)**<sup>3</sup>, **[Ruqi Zhang](https://ruqizhang.github.io/)**<sup>2</sup>, **[Jinwoo Kim](https://jw9730.github.io/)**<sup>†1</sup>, **[Seunghoon Hong](https://maga33.github.io/)**<sup>†1</sup>

<sup>1</sup>KAIST &nbsp; <sup>2</sup>Purdue University &nbsp; <sup>3</sup>The University of Tokyo &nbsp; <sup>†</sup>Equal advising

**ICLR 2027**

</div>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2610.42018-b31b1b?style=flat&logo=arxiv)](https://arxiv.org/abs/2610.42018)
<!-- TODO: uncomment after HuggingFace upload
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FF9D00?style=flat&logoColor=white)](https://huggingface.co/TODO)
-->

</div>

<p align="center">
  <img src="figures/overview.png" width="100%">
</p>

## Abstract

The order in which tokens are predicted in language modeling has a profound impact on the quality of generated sequences. Autoregressive and masked diffusion models iteratively fill in tokens and can exploit such orderings across generation steps, but how to leverage an ordering for one-step parallel language modeling is unclear. We introduce asynchronous flow map language models (aFMLMs), which incorporate prediction order into one-step modeling by learning the flow maps of asynchronous flows. These flows specify an ordering through a tokenwise time schedule that controls the relative denoising progress of tokens. We formulate a general class of asynchronous flows that admit both prescribed and learned, state-adaptive schedules, show that they define valid flow maps, and develop new methods for their flow map distillation. The resulting models can generate all tokens in a single forward pass by internalizing the ordering encoded in the flow into their hidden computations. On Sudoku solving and code generation for GSM8K math word problems, aFMLM establishes new state-of-the-art one-step performance.

## How to Run

### Install Dependencies

```bash
pip install torch==2.8.0
pip install -r requirements.txt
# Install flash-attn matching your python / torch version (see https://github.com/Dao-AILab/flash-attention/releases)
pip install flash-attn==2.8.3 --no-build-isolation
```

To enable `torch.compile` on the DiT backbone, set `export DIT_USE_COMPILE=TRUE`. Set `WANDB_MODE=disabled` to turn off W&B logging.

### Training

Datasets are downloaded or generated automatically under `data/` on first run. Exact distillation configs live in `configs/recipes/`, and extra Hydra overrides can be appended to any script.

| Stage | TinyGSM | Sudoku |
| ----- | ------- | ------ |
| 1. MDLM | [`jdeschena/s-flm`](https://huggingface.co/jdeschena/s-flm) (`tinygsm/mdlm.ckpt`) | [scripts/train/sudoku_mdlm.sh](scripts/train/sudoku_mdlm.sh) |
| 2. aFLM (teacher) | [scripts/train/tinygsm_aflm.sh](scripts/train/tinygsm_aflm.sh) | [scripts/train/sudoku_aflm.sh](scripts/train/sudoku_aflm.sh) |
| 3. aFMLM (EB / Top-K / Sync) | [scripts/train/tinygsm_afmlm.sh](scripts/train/tinygsm_afmlm.sh) | [scripts/train/sudoku_afmlm.sh](scripts/train/sudoku_afmlm.sh) |
| 3'. aFMLM (Alg. order, teacher-free) | — | [scripts/train/sudoku_afmlm_alg.sh](scripts/train/sudoku_afmlm_alg.sh) |

```bash
# TinyGSM
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('jdeschena/s-flm', 'tinygsm/mdlm.ckpt', local_dir='checkpoints')"
mv checkpoints/tinygsm/mdlm.ckpt checkpoints/tinygsm_mdlm.ckpt
NGPU=4 bash scripts/train/tinygsm_aflm.sh
TEACHER=outputs/tinygsm_aflm/checkpoints/<epoch>-80000.ckpt NGPU=4 ORDER=eb NOISE=0.1 bash scripts/train/tinygsm_afmlm.sh

# Sudoku (easy | medium | hard)
export DIFFICULTY=hard
NGPU=2 bash scripts/train/sudoku_mdlm.sh
MDLM=outputs/sudoku_${DIFFICULTY}_mdlm/checkpoints/<epoch>-20000.ckpt NGPU=2 bash scripts/train/sudoku_aflm.sh
TEACHER=outputs/sudoku_${DIFFICULTY}_aflm/checkpoints/<epoch>-20000.ckpt NGPU=2 bash scripts/train/sudoku_afmlm.sh
NGPU=4 bash scripts/train/sudoku_afmlm_alg.sh
```

### Evaluation

| Model | Dataset | Script |
| ----- | ------- | ------ |
| aFMLM | GSM8K (1,319 test) | [scripts/eval/gsm8k_eval.py](scripts/eval/gsm8k_eval.py) |
| aFLM schedulers | GSM8K (1,319 test) | [scripts/eval/gsm8k_teacher_sampler_grid.py](scripts/eval/gsm8k_teacher_sampler_grid.py) |
| aFMLM (EB / Top-K / Alg. order) | Sudoku (2,000 val) | [scripts/eval/sudoku_student_eval.py](scripts/eval/sudoku_student_eval.py) |

```bash
# GSM8K (aFMLM)
python scripts/eval/gsm8k_eval.py --checkpoint <ckpt> --steps 1 2 4 8 16 32 --num-examples 0 --batch-size 8 --seed 1 --output outputs/eval/<name>

# Sudoku (exact board match)
python scripts/eval/sudoku_student_eval.py --name <name> --checkpoint <ckpt> \
  --data data/sudoku_hard/sflm_sudoku_hard_train48000_valid2000_seed42 \
  --output outputs/eval/<name>_nfe1.json --batch-size 64 --seed 1 --nfe 1
```

## Checkpoints

Pretrained aFLM teachers and aFMLM students will be released on HuggingFace soon. The TinyGSM MDLM initializer is from [`jdeschena/s-flm`](https://huggingface.co/jdeschena/s-flm) (`tinygsm/mdlm.ckpt`).

| Dataset | Model | Checkpoint | 1-step Acc. |
| ------- | ----- | ---------- | ----------: |
| **GSM8K** | aFLM teacher (80k / 240k) | `tinygsm/teachers/df_{80k,240k}.ckpt` | — |
| | aFMLM (EB / Top-K) | `tinygsm/students/{eb,topk}.ckpt` | 11.45% / 10.46% |
| **Sudoku (Easy)** | aFLM teacher | `sudoku/teachers/df_easy.ckpt` | — |
| | aFMLM (EB / Top-K / Alg. order) | `sudoku/students/{eb,topk,alg}_easy.ckpt` | 78.85% / 83.30% / 84.45% |
| **Sudoku (Medium)** | aFLM teacher | `sudoku/teachers/df_medium.ckpt` | — |
| | aFMLM (EB / Top-K / Alg. order) | `sudoku/students/{eb,topk,alg}_medium.ckpt` | 62.45% / 55.90% / 49.75% |
| **Sudoku (Hard)** | aFLM teacher | `sudoku/teachers/df_hard.ckpt` | — |
| | aFMLM (EB / Top-K / Alg. order) | `sudoku/students/{eb,topk,alg}_hard.ckpt` | 14.40% / 18.10% / 11.00% |

## BibTeX

```bibtex
@inproceedings{lee2027asynchronous,
    title={Asynchronous Flow Map Language Models},
    author={Chanhyuk Lee and Wonjung Kim and Patrick Pynadath
            and Jaehoon Yoo and Satoshi Hayakawa and Ruqi Zhang
            and Jinwoo Kim and Seunghoon Hong},
    booktitle={The Fifteenth International Conference on Learning Representations},
    year={2027},
}
```

---

## Acknowledgements

This repository builds on [FLM/FMLM](https://github.com/david3684/flm), [s-flm](https://github.com/jdeschena/s-flm), and [Duo](https://github.com/s-sahoo/duo).

## License

Apache 2.0. See [LICENSE](LICENSE).
