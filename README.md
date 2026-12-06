# Disagreement-Aware Sensitivity Pruning with Teacher–Assistant Distillation

This repository implements structured channel pruning for a compact image classifier. The teacher and assistant supply soft targets when their predictions agree with the training label. The proposed DASP rule scores channels separately on examples where exactly one mentor is correct and on the remaining examples. The matched pooled Taylor control uses the same fitted student, per-example gradients, compact widths, and recovery schedule.

## What the pilot found

The CIFAR-100 pilot used 50 fitting images per class, 10 calibration images per class and 10 validation images per class. Its 10,000 unmodified official test cases were evaluated for seven methods with training seeds 11, 22 and 33. Both compact models had 45,736 parameters and 5,644,992 convolutional and linear multiply–accumulates per image. These represent reductions of 41.96% and 42.90% relative to the dense student.

| Pruning rule | Seed 11 accuracy (%) | Seed 22 | Seed 33 | Mean ± sample SD (%) |
| --- | ---: | ---: | ---: | ---: |
| Class-balanced pooled Taylor | 16.62 | 16.70 | 15.56 | 16.29 ± 0.64 |
| DASP conditional pruning | 16.41 | 16.61 | 15.56 | 16.19 ± 0.56 |

The mean paired DASP-minus-pooled difference was −0.10 percentage points. On seed 33 both rules produced the same mask. Latency records describe batch-one inference on a shared server CPU. Physical edge-device measurements and Tiny ImageNet experiments are outside the measured pilot.

## Repository contents

| Path | Contents |
| --- | --- |
| `dasp/`, `configs/`, `scripts/` | Model, distillation and pruning code, pilot configuration, training, timing and validation scripts |
| `results/cifar100_pilot/` | Complete pilot protocol, split and calibration indices, aggregate and per-seed results, channel selections, training histories and latency records |
| `results/cifar100_pilot/prediction_audit/` | True labels and every model's per-image top-1 predictions, plus a key-to-model index |
| `analysis/source/` | Table and figure builders |
| `analysis/tables/`, `analysis/evidence/` | Six CSV tables, provenance of cross-study comparison values and literature records |
| `analysis/figures/figure2_sample_indices.json` | CIFAR-100 training indices and class names used for the image panel |

## Rebuild the tables and figures

For analysis alone, install NumPy and Matplotlib. Run the following commands from the repository root.

```sh
python -m pip install 'numpy>=1.26,<3' 'matplotlib>=3.8,<4'
python analysis/source/build_tables.py
python analysis/source/make_figures.py --data-root ./data
```

The table builder verifies all 21 top-1 accuracies against the packed predictions before writing Tables 1–6 and Figure 3. The figure builder draws Figure 1 directly from code. To reproduce Figure 2, provide the extracted CIFAR-100 Python distribution at `./data/cifar-100-python/`. The panel uses the first official training image for each of 12 named classes. Without the image archive, the script draws Figure 1 and identifies the missing input for Figure 2. The literature comparison in Table 6 uses source-reported accuracies from a different training protocol. Provenance appears in `analysis/tables/table6_source_provenance.json`.

## Rerun the training experiment

The original run used Python 3.12, CPU PyTorch 2.6.0 and torchvision 0.21.0. In a suitable Python environment, execute the following from the repository root. The fresh `runs/` directory keeps new runs separate from the recorded pilot and avoids loading completed seed records.

```sh
python -m pip install -r requirements.txt
python scripts/run_pilot.py --data ./data --output ./runs/cifar100_pilot --seeds 11,22,33 --threads 4
python scripts/reprofile.py ./runs/cifar100_pilot
python scripts/summarize_pilot.py ./runs/cifar100_pilot
python scripts/compact_audit.py ./runs/cifar100_pilot --output ./runs/cifar100_pilot/prediction_audit
python analysis/source/build_tables.py --results ./runs/cifar100_pilot
```

Training downloads CIFAR-100 through torchvision when necessary. The original split seed was 2026. Each dense run used 20 fitting epochs, followed by 10 recovery epochs for each compact model. A fresh run generates checkpoints and full prediction arrays. The checked-in prediction package preserves all individual top-1 predictions across seeds, enabling table reproduction without retraining. Wall-clock latency depends on the runtime, CPU and workload.

## Public datasets

- CIFAR-100 is the measured dataset. The University of Toronto hosts the [dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) and [Python archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz). The archive MD5 is `eb9058c3a382ffc7106e4002c42a8d85`. The public [torchvision GitHub loader](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/datasets/cifar.py) downloads and checks it.
- The optional Tiny ImageNet loader accepts the extracted Stanford directory containing `train/` and `val/`. Public access is documented in the [Stanford archive](https://cs231n.stanford.edu/tiny-imagenet-200.zip) and a [GitHub dataset-use example](https://github.com/tjmoon0104/pytorch-tiny-imagenet). The code uses the labeled validation partition as the evaluation set.
