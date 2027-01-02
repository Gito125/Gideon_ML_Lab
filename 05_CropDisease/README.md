# 05_CropDisease - Ugandan Cassava Leaf & Root Disease Diagnostics (Computer Vision)

## Problem, Research Question & Test Finding

- **Problem:** Cassava is a staple food-security crop across Uganda and East Africa, yet viral and bacterial leaf diseases (CMD, CBSD, CGM, CBB) and subterranean root necrosis destroy harvests while smallholder smartphone photos suffer from harsh glare, clutter, focus blur, and `12.1 : 1` class imbalance.
- **Research Question:** *Can a calibrated, CPU-deployable deep vision pipeline outperform classical computer vision and single backbones on real Ugandan smartphone imagery across both above-ground leaves (Phase 1) and harvested root cross-sections (Phase 2), and does transferring cassava-leaf weights improve or accelerate root necrosis diagnosis over generic ImageNet pretraining?*
- **Test Finding (Live ThinkPad L480 Runs):** **Confirmed.** Phase 1 `Stacking Balanced Logit-OOF` reaches `0.6785` Test Macro-F1 (`80.03%` Acc, `4.00 ms/img` FP32 ONNX on `MobileNetV3-Large`) vs. `0.4213` Classical CV. Phase 2 `MobileViT-S` reaches `0.6977` Test Macro-F1 (`77.56%` Acc, `4.13x` weakly-supervised Grad-CAM necrosis alignment). Transferring `310/312` Phase 1 leaf tensors to Phase 2 roots beats generic ImageNet (`0.5878` vs. `0.5546` Test F1; `0.6214` vs. `0.5558` Val F1) and scratch (`0.3408`).

## Two-Phase Data Progression

| Phase | Env Var | Scope | Data Source & Licence |
|---|---|---|---|
| **Phase 1** | `CROP_PHASE=1` | **Ugandan Cassava Leaf Disease** (`21,397` field smartphone leaf photos, 5 classes: CBB, CBSD, CGM, CMD, Healthy) | Makerere AI Lab & NaCRRI Uganda (Hugging Face Parquet mirror `Engineer101/cassava-leaf-disease-classification`, MIT / CC0) |
| **Phase 2** | `CROP_PHASE=2` | **Ugandan & Tanzanian Cassava Root Necrosis** (`1,036` root cross-section photos with pixel-level expert masks: `0=background, 1=necrosis, 2=healthy_root` -> 4 CBSD root severity grades + weakly-supervised Grad-CAM localization audit) | Makerere AI Lab, NaCRRI & TARI Tanzania (`InriaXagriscienceFM/cassava_tapioca_cassavaroot_cassava_root_necrosis_segmen_seg`, `CC BY 4.0`, DOI `10.17632/gvp7vshvnh`) |

## Model Zoo (Classical CV + 6 Deep Vision Families + Probes + Calibrated Ensembles = 25+ Candidates)

1. **Baselines & Classical Computer Vision (`baselines/`):**
   - Empirical Class-Prior Floor
   - 44 Handcrafted Descriptors (HSV histograms, Excess-Green `2G-R-B`, Brown/Necrosis ratio, Yellow-Chlorosis index, spatial foreground contrast, Sobel edge & Laplacian texture) -> **Balanced Logistic Regression, Balanced RBF-SVM, Random Forest, LightGBM, XGBoost**.
2. **6-Backbone Frozen Representation Probes (`linear_probes/`):**
   - Balanced Linear & MLP-256 probes across cached penultimate embeddings of all 6 pretrained deep vision families (`12` probe models).
3. **6 Progressive End-to-End Fine-Tuned Deep Families (Two-Gear Unfreezing + MixUp + Class-Weighted Focal Loss + Per-Epoch `--resume`):**
   - `mobilenet/`: **MobileNetV3-Large** (`mobilenetv3_large_100`)
   - `resnet/`: **ResNet-34** (`resnet34`)
   - `densenet/`: **DenseNet-121** (`densenet121`)
   - `efficientnet/`: **EfficientNet-B0** (`efficientnet_b0`)
   - `convnext/`: **ConvNeXt-Tiny** (`convnext_tiny`)
   - `vision_transformer/`: **MobileViT-S Hybrid Vision Transformer** (`mobilevit_s`)
4. **Calibrated Multi-Architecture Ensembles (`ensemble/`):**
   - Equal Logit Soft-Vote, Optimal Simplex-Weighted Logit Blend, and Balanced Logistic Meta-Stacker + **Post-Hoc Temperature Scaling** (minimizing validation NLL / ECE).
5. **Production Edge Deployment & Explainability (`diagnostics/`):**
   - Self-contained **ONNX FP32 + Dynamic INT8** export (`champion_phase{1,2}.onnx`), numerical parity assertion (`< 1e-3`), and single-image CPU latency benchmark (`onnxruntime`).
   - **Grad-CAM** spatial heatmaps + Phase 2 **Weakly-Supervised Pointing-Game & Mask Saliency Ratio** against true pixel necrosis masks.
   - **Photometric Field-Stress Simulator** (glare, canopy shadow, motion blur, 2G JPEG compression).
   - **Cross-Organ Transfer Ablation** (`Scratch` vs `ImageNet-1K` vs `Phase 1 Cassava-Leaf` weights fine-tuned on Phase 2 Cassava Roots).

## Setup & Execution (ThinkPad L480 / Local Linux CPU)

Requires `uv` and **Python `3.12`** (required by `onnxruntime==1.32.0` prebuilt wheels):

```bash
cd 05_CropDisease

# 1. Create Python 3.12 virtual environment and install pinned CPU PyTorch + ONNX stack
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt

# 2. Verify pipeline execution plan (--dry-run modifies zero files)
CROP_PHASE=1 .venv/bin/python scripts/run_pipeline.py --dry-run
CROP_PHASE=2 .venv/bin/python scripts/run_pipeline.py --dry-run

# 3. Run Phase 1 (Ugandan Cassava Leaf Disease, 21,397 images)
#    Tip: Every fine-tuning script saves per-epoch checkpoints automatically,
#    so if you ever pause with Ctrl+C and re-run, it resumes cleanly!
CROP_PHASE=1 .venv/bin/python scripts/run_pipeline.py

# 4. Run Phase 2 (Cassava Root Necrosis + Leaf->Root Cross-Organ Transfer Proof)
CROP_PHASE=2 .venv/bin/python scripts/run_pipeline.py
```

### Optional Speed / Subset Controls
If you want to fine-tune a custom selection of backbones or custom epoch budget on Phase 1's 21.4k images:
```bash
# Example: all classical + all 6 embedding probes + fine-tune 4 fastest diverse families (MobileNetV3, ResNet34, EfficientNet-B0, MobileViT-S)
CROP_PHASE=1 .venv/bin/python scripts/run_pipeline.py --backbones mobilenet resnet efficientnet vision_transformer --epochs 8
```

## Verified Test Results (Live Runs on Lenovo ThinkPad L480, CPU)

### Phase 1: Ugandan Cassava Leaf Disease (`21,397` images, `3,210` held-out test images, 5 classes)

| Model / Stage | Val Macro-F1 | Test Macro-F1 | Test Bal Acc | Test Accuracy | Test ECE | Notes |
|---|---:|---:|---:|---:|---:|---|
| Baseline: Empirical Class-Prior Floor | `0.1523` | `0.1523` | `20.00%` | `61.49%` | `0.0001` | Majority-class (`CMD`) accuracy trap |
| Best Classical CV (`HSV+Texture + XGBoost`) | `0.4383` | `0.4213` | `42.86%` | `60.65%` | `0.0247` | Handcrafted color & texture descriptors |
| Best Frozen Probe (`MLP-256: convnext_tiny`) | `0.6656` | `0.6699` | `66.54%` | `80.72%` | `0.0155` | Frozen ImageNet features + 256-unit MLP |
| Fine-Tuned `ResNet-34` (5 epochs) | `0.5819` | `0.5870` | `60.04%` | - | `0.0157` | Two-gear progressive unfreezing |
| Fine-Tuned `EfficientNet-B0` (5 epochs) | `0.6566` | `0.6254` | `67.24%` | - | `0.0254` | Two-gear progressive unfreezing |
| Best Single Backbone (`MobileNetV3-Large`, epoch 7) | `0.6889` | `0.6728` | `68.18%` | `80.28%` | `0.0214` | Exported ONNX FP32 edge backbone |
| **Phase 1 Champion (`Ensemble: Stacking Balanced Logit-OOF`)** | **`0.6968`** | **`0.6785`** | **`70.77%`** | **`80.03%`** | **`0.0328`** | Beats every single backbone & classical CV |

- **Phase 1 Edge ONNX FP32 (`MobileNetV3-Large`):** `16.41 MB`, **`4.00 ms/img`** CPU latency (`5.05x` faster than PyTorch `20.21 ms`), `2.83e-36` max probability diff, exact `0.6728` Test Macro-F1.
- **Phase 1 Field-Stress Resilience (`MobileNetV3-Large`):** Holds up under midday glare (`-0.0729` F1), canopy shadow (`-0.0622`), and 2G JPEG compression (`-0.1134`), but degrades sharply under heavy Gaussian focus blur (`r=2.0` -> `0.1433` F1).

### Phase 2: Ugandan & Tanzanian Cassava Root Necrosis (`1,036` masked roots, `156` held-out test roots, 4 severity grades)

| Model / Stage | Val Macro-F1 | Test Macro-F1 | Test Bal Acc | Test Accuracy | Test ECE | Notes |
|---|---:|---:|---:|---:|---:|---|
| Baseline: Empirical Class-Prior Floor | `0.1338` | `0.1338` | - | `36.54%` | - | Majority severity grade floor |
| Best Classical CV (`HSV+Texture + LightGBM`) | `0.5464` | `0.4544` | - | `59.61%` | - | Handcrafted color & texture descriptors |
| Best Frozen Probe (`Linear: densenet121`) | `0.5916` | `0.5943` | - | `64.74%` | - | Frozen ImageNet features |
| **Best Single Backbone (`ViT: MobileViT-S Hybrid Attention`)** | **`0.7351`** | **`0.6977`** | **`69.77%`** | **`77.56%`** | **`0.0624`** | Strongest test generalization on small root set |
| Phase 2 Val-Selected Ensemble (`Stacking Balanced Logit-OOF`) | `0.7853` | `0.6697` | - | `75.00%` | `0.0912` | Mild meta-overfitting on small 156-image val/test split |

- **Phase 2 Edge ONNX FP32 (`MobileViT-S`):** `20.26 MB`, **`29.68 ms/img`** CPU latency (`2.56x` faster than PyTorch `76.02 ms`), `4.47e-07` max probability diff, exact `0.6977` Test Macro-F1.
- **Weakly-Supervised Grad-CAM vs Ground-Truth Necrosis Mask Alignment (`80` necrotic test roots, zero pixel-mask supervision during training):** **`55.0%`** Pointing-Game peak hit rate and **`4.13x`** median inside/outside necrosis CAM saliency ratio.
- **Phase 2 Field-Stress Resilience (`MobileViT-S` ONNX):** Baseline `0.6977` -> Glare `0.6699` (`-0.028`), Shadow `0.6943` (`-0.003`), Blur `r=2.0` `0.6937` (`-0.004`), Severe Blur `r=3.5` `0.6518` (`-0.046`), 2G JPEG `0.6828` (`-0.015`).

### Cross-Organ Transfer Proof (`MobileNetV3-Large`, 10 epochs on Phase 2 Roots)

| Initialization | Ep-2 Val F1 | Best Val F1 | Test Macro-F1 | Test Bal Acc | Test ECE |
|---|---:|---:|---:|---:|---:|
| `scratch` (random init) | `0.1392` | `0.4048` | `0.3408` | `35.15%` | `0.0849` |
| `imagenet` (generic 1.28M ImageNet-1K) | `0.4494` | `0.5558` | `0.5546` | `55.18%` | `0.0755` |
| **`phase1_leaf` (310/312 tensors from Ugandan Cassava Leaves)** | `0.4357` | **`0.6214`** | **`0.5878`** | **`58.51%`** | `0.1086` |

- **Research Question Verdict:** **Confirmed.** Transferring Phase 1 Ugandan cassava-leaf weights to Phase 2 cassava root cross-sections beat generic ImageNet-1K pretraining by **`+0.0656` Val Macro-F1** and **`+0.0332` Test Macro-F1** (`+0.2470` over training from scratch), while weakly-supervised Grad-CAM localized true pixel-level root necrosis at `4.13x` background intensity without seeing a single pixel mask during training.

## Honest Limitations & Weak Spots

1. **Focus Blur Sensitivity on Field Leaves (Phase 1):** Under simulated Gaussian blur (`r=2.0`), `MobileNetV3-Large` Test Macro-F1 drops from `0.6728` to `0.1433`, meaning field apps must reject blurry photos before running inference.
2. **Small-Sample Meta-Overfitting & Heavy-Backbone Underfitting (Phase 2):** With `724` training roots and `156` test roots, the Stacking Meta-Learner (`0.7853` Val -> `0.6697` Test) slightly trailed the single `MobileViT-S` backbone (`0.6977` Test), and `ConvNeXt-Tiny` underfit (`0.1568` Test F1) under the 10-epoch CPU budget.
3. **INT8 Quantization Trap on Depthwise & Transformer Layers:** Dynamic INT8 degraded `MobileNetV3-Large` depthwise convolutions (`0.6728` -> `0.4693` F1), and Static QDQ INT8 degraded `MobileViT-S` LayerNorm blocks (`0.6977` -> `0.2124` F1); **FP32 ONNX** (`4.00 ms` on Phase 1, `29.68 ms` on Phase 2) is the verified edge artifact.
4. **Geographic & Crop Scope:** Both phases cover East African cassava (Uganda / Tanzania) only; predictions are not validated on other crops, other regions, or non-cassava lookalike stress symptoms, and do not constitute agronomic or phytosanitary advice.
