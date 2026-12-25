# Policy_Uncertainty_FlowEnsemble

**Phase 2 item `UncertaintyAwarePolicy` - S-verification (works + converges on simple data) on LeRobot PushT**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| UncertaintyAwarePolicy | M08 control.action_policy | imitation | from_scratch | pass | 0.995 mean over 8 seeds (range 0.994 - 0.996) |

## Method

Five rectified-flow chunk policies (MLP 3 x 256) trained on independent bootstrap batches; uncertainty = variance of the members' 10-step samples. Value = AUROC of the uncertainty for 2,000 held-out observations vs the same observations with N(0, 0.5) noise (normalised units); the ensemble-mean chunk skill and the Spearman correlation between uncertainty and error are in the details.

Paper: Lakshminarayanan et al., Deep Ensembles (arXiv:1612.01474); Lipman et al., Flow Matching (arXiv:2210.02747)

## Results (LeRobot PushT (low-dimensional observations), 90 / 10 episode split)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| w3_uncert | 777 | pass | auroc_ood_by_uncertainty | 0.995 | 0.152 -> 0.076 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s778 | 778 | pass | auroc_ood_by_uncertainty | 0.995 | 0.153 -> 0.075 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s779 | 779 | pass | auroc_ood_by_uncertainty | 0.994 | 0.152 -> 0.075 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s780 | 780 | pass | auroc_ood_by_uncertainty | 0.994 | 0.152 -> 0.075 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s781 | 781 | pass | auroc_ood_by_uncertainty | 0.995 | 0.152 -> 0.076 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s782 | 782 | pass | auroc_ood_by_uncertainty | 0.995 | 0.152 -> 0.076 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s783 | 783 | pass | auroc_ood_by_uncertainty | 0.996 | 0.153 -> 0.076 | 0.21 | steps=200000, peak_vram_gb=0.050 |
| w3_uncert_s784 | 784 | pass | auroc_ood_by_uncertainty | 0.994 | 0.152 -> 0.076 | 0.21 | steps=200000, peak_vram_gb=0.050 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| w3_uncert_model.pth | w3_uncert | `5a68e88b23525d1b19845620b8ae307a110d4a927466467f1d2dee468c51154d` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python p2_w3.py --method uncert --name w3_uncert --minutes 40
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
