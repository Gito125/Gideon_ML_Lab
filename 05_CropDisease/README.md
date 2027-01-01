# 05_CropDisease - Ugandan Cassava Leaf & Root Disease Diagnostics (Computer Vision)

## Problem & Research Question

- **Problem:** Cassava is a staple food-security crop across Uganda and East Africa, yet viral and bacterial leaf diseases (CMD, CBSD, CGM, CBB) and subterranean root necrosis destroy harvests while smallholder smartphone photos suffer from harsh glare, clutter, focus blur, and `12.1 : 1` class imbalance.
- **Research Question:** *Can a calibrated, CPU-deployable deep vision pipeline outperform classical computer vision and single backbones on real Ugandan smartphone imagery across both above-ground leaves (Phase 1) and harvested root cross-sections (Phase 2), and does transferring cassava-leaf weights improve or accelerate root necrosis diagnosis over generic ImageNet pretraining?*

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

*(Verified test metrics and honest limitations will be synced from `reports/generated/test_finalists_summary_phase{1,2}.json` after Phase 1 and Phase 2 training runs complete.)*
