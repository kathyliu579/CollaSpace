# CollaSpace

**Accepted at AAAI 2027.** [Read the paper on arXiv](https://arxiv.org/abs/2612.22630) · [BibTeX](#citation).

*CollaSpace: Consistency-Aware Space Collaboration for Contrastive Semi-Supervised Medical Image Segmentation*  
Qianying Liu, Zhuo He, Nanqing Guo, Zhongfei Qing, Wanxuan Ru, Xiaojian Yuan, Yiran Guo, Yu Lu, and Paul Henderson

## Motivation

In semi-supervised medical image segmentation, noisy pseudo-labels are especially problematic early in training with very few annotations. The top panels illustrate two instantaneous selection strategies: FixMatch uses a fixed confidence threshold, while SaEn additionally requires classifier and prototype predictions to agree at the current step. Such selection ignores how predictions evolve during training, favoring easy pixels and discarding potentially informative but uncertain regions, such as anatomical boundaries. CollaSpace instead uses **Consistency Count (CC)** to track cross-space agreement over time. As illustrated in the bottom panel, **Dual-space Fine-grained Selection (DFS)** combines CC with current confidence to retain easy pixels, discard hard pixels, and identify low-confidence pixels with high temporal consistency as ambiguous. **Dual-space Adaptive Refinement (DARE)** then refines their pseudo-labels by weighting predictions from both spaces according to current confidence and temporal reliability. This allows more informative unlabeled pixels to contribute to training while improving pseudo-label quality.

<p align="center">
  <img src="assets/motivation.png" width="60%" alt="FixMatch filters pixels by confidence, SaEn checks agreement at the current step, and CollaSpace uses agreement over time to identify ambiguous pixels for refinement.">
</p>


## Code structure

```text
code/
├── train_collaspace.py   # Training entry point
├── test_collaspace.py    # Ensemble evaluation
├── model_mix.py         # Two students and dual-space predictions
├── dsc.py               # Pixel history and temporal reliability
├── ema_threshold.py     # Adaptive selection thresholds
├── utils/losses.py      # Segmentation and contrastive losses
├── dataloaders/         # Dataset loading and spatial augmentation
├── networks/            # U-Net and Swin-UNet
└── configs/             # Swin configuration
```

## Installation

Use Linux with an NVIDIA GPU and a CUDA 11.8-compatible driver. From the repository root:

```bash
git clone https://github.com/kathyliu579/CollaSpace.git
cd CollaSpace
conda create -n collaspace python=3.8 -y
conda activate collaspace
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is required'"
```

The U-Net trains from scratch. For the Swin-UNet student, download `swin_tiny_patch4_window7_224.pth` from the [pretrained weights folder](https://drive.google.com/drive/folders/1UC3XOoezeum0uck4KBVGa8osahs6rKUY) and put it in `code/pretrained_ckpt/`. This is an initialization checkpoint, not a trained CollaSpace model. Training also uses host RAM for history queues: the two students' queues alone use about 19 MiB per unlabeled slice at the default resolution and history length.

## Prepare the data

Use the processed data linked in [MCSC](https://github.com/kathyliu579/MCSC). Preserve the case and slice order in the split lists: the trainer treats the first entries as labeled slices.

| Dataset | Download | Task | Supported labeled cases |
| --- | --- | --- | --- |
| ACDC | [SSL4MIS HDF5 data and split lists](https://github.com/HiLab-git/SSL4MIS/tree/master/data/ACDC) · [MCSC data link](https://drive.google.com/drive/folders/1KQcrci7aKsYZi1hQoZ3T3QUtcy7b--n4) | 3 structures + background | 1, 3, 7 |
| Synapse / BTCV | [Processed abdominal CT](https://drive.google.com/drive/folders/1ACJEoTp-uqfFJ73qS3eUObQh52nGuzCd) | 8 organs + background | 2, 4 |

Arrange the files as follows. Both HDF5 and NPZ files must contain the `image` and `label` arrays. List entries are file stems, one per line.

```text
data/
├── ACDC/
│   ├── train_slices.list
│   ├── val.list
│   ├── test.list
│   └── data/
│       ├── slices/<slice_id>.h5
│       └── <volume_id>.h5
└── Synapse/
    ├── train.txt
    ├── test_vol.txt
    ├── train_npz/<slice_id>.npz
    └── test_vol_h5/<volume_id>.npy.h5
```

For ACDC, the 1/3/7-case settings use the first 23/68/136 slices of `train_slices.list`. For Synapse, 2/4 cases use the first 219/476 slices of `train.txt`; the [TransUNet split lists](https://github.com/Beckschen/TransUNet/tree/main/lists/lists_Synapse) contain `train.txt` and `test_vol.txt`. Check that the prefixes correspond to complete patients in your copy.

**Evaluation splits:** ACDC uses `val.list` for checkpoint selection and `test.list` for evaluation. The supplied Synapse implementation uses `test_vol.txt` for both, so its evaluation is not an independent held-out test. Report this distinction when using the supplied protocol.

## Train and evaluate

Run these commands from the repository root. The dataset and labeled-case count must match between training and testing.

```bash
# ACDC, 3 labeled cases
bash train.sh ACDC 3
bash test.sh ACDC 3

# Synapse, 4 labeled cases
bash train.sh Synapse 4
bash test.sh Synapse 4
```

The default dataset parent is `data/` inside the repository. For data elsewhere, set `export DATA_DIR=/absolute/path/to/data` before running either command. Select a GPU with `export CUDA_VISIBLE_DEVICES=0`.

- **Training:** [`train.sh`](train.sh) runs [`train_collaspace.py`](code/train_collaspace.py) for 40,000 iterations, with 4 labeled + 4 unlabeled slices per batch for ACDC and 12 + 12 for Synapse. Logs and validation-selected checkpoints go to `model/<dataset>/proto5_<labeled_cases>_labeled/unet/`.
- **Testing:** [`test.sh`](test.sh) runs [`test_collaspace.py`](code/test_collaspace.py) and loads `unet_best_model1.pth`, `unet_best_classifier1.pth`, `unet_best_model2.pth`, and `unet_best_classifier2.pth` from that directory. It averages the two students' classifier **logits** before predicting labels. The evaluation log (`evaluation.log`) reports Dice, HD95, and ASD. The evaluator uses voxel units for distance metrics.
- **Predictions:** NIfTI files are written to `model/<dataset>/proto5_<labeled_cases>/unet_predictions_mean/`. Re-running evaluation replaces that predictions directory.

## References

- [MCSC (BMVC 2023)](https://github.com/kathyliu579/MCSC): medical segmentation baseline and processed data links.
- [SSL4MIS](https://github.com/HiLab-git/SSL4MIS): semi-supervised medical image segmentation and ACDC data preparation.
- [Swin-Unet](https://github.com/HuCaoFighting/Swin-Unet): Swin-UNet architecture and pretrained initialization.
- [TransUNet](https://github.com/Beckschen/TransUNet): Synapse preprocessing and dataset conventions.

## Citation

If you find CollaSpace useful in your research, please cite our paper. You can also [download the BibTeX file](CITATION.bib).

```bibtex
@misc{liu2026collaspace,
  title         = {CollaSpace: Consistency-Aware Space Collaboration for Contrastive Semi-Supervised Medical Image Segmentation},
  author        = {Qianying Liu and Zhuo He and Nanqing Guo and Zhongfei Qing and Wanxuan Ru and Xiaojian Yuan and Yiran Guo and Yu Lu and Paul Henderson},
  year          = {2026},
  eprint        = {2612.22630},
  archivePrefix = {arXiv},
  note          = {Accepted at AAAI 2027},
  url           = {https://arxiv.org/abs/2612.22630}
}
```
