import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import { CropCharts } from "../../../components/CropCharts";
import { CropScopeNotice } from "../../../components/CropScopeNotice";
import { DossierShell } from "../../../components/DossierShell";
import { DocumentationGlossary } from "../../../components/GlossaryBlocks";
import { ModelLimitationsBlock, ResearchBriefCard } from "../../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../../lib/seo";
import type {
  CropCrossOrganTransferChart,
  CropFieldStressChart,
  CropModelComparisonChart,
  CropOnnxBenchmarkChart,
  CropPerClassF1Chart,
  CropRobustnessSlicesChart,
  CropSummaryFile,
} from "../../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Model Card, ONNX & Grad-CAM - Cassava Disease Diagnostics",
  description:
    "Model card, 6-architecture CNN/ViT benchmark, FP32 vs INT8 ONNX CPU latency, 4.13x weakly-supervised Grad-CAM necrosis alignment, and Leaf-to-Root transfer proof.",
  path: "/crop/documentation",
  ogSlug: "crop-documentation",
});

function readJson<T>(relPath: string): T {
  const full = path.join(process.cwd(), "public/data/crop", relPath);
  return JSON.parse(fs.readFileSync(full, "utf-8")) as T;
}

export default function CropDocumentationPage() {
  const summary = readJson<CropSummaryFile>("summary.json");
  const modelComparison = readJson<CropModelComparisonChart>("charts/model_comparison.json");
  const perClassF1 = readJson<CropPerClassF1Chart>("charts/per_class_f1.json");
  const fieldStress = readJson<CropFieldStressChart>("charts/field_stress.json");
  const robustnessSlices = readJson<CropRobustnessSlicesChart>("charts/robustness_slices.json");
  const onnxBenchmark = readJson<CropOnnxBenchmarkChart>("charts/onnx_benchmark.json");
  const crossOrganTransfer = readJson<CropCrossOrganTransferChart>(
    "charts/cross_organ_transfer.json"
  );

  const lf = summary.datasets.leaf;
  const rt = summary.datasets.root;

  return (
    <DossierShell project="crop" activeTab="documentation">
      <div className="space-y-6">
        <CropScopeNotice />

        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 05 / DOCUMENTATION</p>
          <h1 className="type-verdict text-ink">MODEL CARD, ONNX BENCHMARK AND TRANSFER</h1>
          <p className="text-ink-muted">
            Generated from locked perceptual-hash test splits (
            {summary.meta.generated_at_utc.slice(0, 10)}, commit {summary.meta.git_commit}). Source
            pipeline lives in{" "}
            <a
              href="https://github.com/Gito125/Gideon_ML_Lab/tree/main/05_CropDisease"
              target="_blank"
              rel="noreferrer"
              className="underline text-ink"
            >
              05_CropDisease
            </a>
            .
          </p>
        </section>

        <ResearchBriefCard research={summary.research} />

        {/* Model card */}
        <section className="space-y-3">
          <h2 className="type-label-lg text-ink">Model card</h2>
          <dl className="border border-ink divide-y divide-ink">
            {[
              [
                "Question answered",
                "Given a field smartphone photo of a cassava leaf or harvested root cross-section, what are the calibrated probabilities across disease / severity classes, and which spatial tissue regions drove the prediction?",
              ],
              [
                "Data sources, size & licences",
                `Cassava leaves: 21,397 Ugandan field smartphone images across 5 classes (CBB, CBSD, CGM, CMD, Healthy; Makerere AI Lab & NaCRRI, MIT/CC0). Cassava roots: 1,036 Ugandan & Tanzanian root cross-sections with pixel necrosis masks (Makerere, NaCRRI & TARI, CC BY 4.0, DOI 10.17632/gvp7vshvnh).`,
              ],
              [
                "Leak-free split",
                `64-bit DCT perceptual-hash (pHash) cluster grouping before Stratified 70/15/15 split (Leaf test n=${lf.n_test.toLocaleString()}; Root test n=${rt.n_test.toLocaleString()}; zero hash overlap).`,
              ],
              [
                "Models compared",
                "Empirical Prior Floor, 5 Classical CV models on 44 HSV/color-ratio/Sobel/Laplacian features, 12 Frozen Representation Probes (Linear & MLP-256 across 6 pretrained backbones), 6 end-to-end fine-tuned deep architectures (MobileNetV3-Large, ResNet-34, DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny, MobileViT-S), and temperature-scaled logit ensembles.",
              ],
              [
                "Locked test metrics",
                `Leaves: ${lf.headline_model_name} Macro-F1 ${lf.test_macro_f1.toFixed(4)} (Acc ${(lf.test_accuracy * 100).toFixed(1)}%, Brier ${lf.test_brier.toFixed(4)}, ECE ${lf.test_ece.toFixed(4)}). Roots: ${rt.headline_model_name} Macro-F1 ${rt.test_macro_f1.toFixed(4)} (Acc ${(rt.test_accuracy * 100).toFixed(1)}%, Brier ${rt.test_brier.toFixed(4)}, ECE ${rt.test_ece.toFixed(4)}; Val-selected stacking ensemble scored ${rt.ensemble_test_macro_f1.toFixed(4)}).`,
              ],
              [
                "Edge ONNX runtime",
                `Leaves (MobileNetV3-Large FP32 ONNX): ${lf.onnx.fp32_size_mb} MB, ${lf.onnx.fp32_ms} ms/img (${lf.onnx.speedup}x faster than PyTorch). Roots (MobileViT-S FP32 ONNX): ${rt.onnx.fp32_size_mb} MB, ${rt.onnx.fp32_ms} ms/img (${rt.onnx.speedup}x faster than PyTorch).`,
              ],
              [
                "Must not be used for",
                "Automated crop destruction, pesticide application, or phytosanitary certification without inspection by a trained agricultural extension officer.",
              ],
            ].map(([term, desc]) => (
              <div key={term} className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
                <dt className="type-label-md text-ink">{term}</dt>
                <dd className="text-ink">{desc}</dd>
              </div>
            ))}
          </dl>
        </section>

        <ModelLimitationsBlock limitations={summary.research.limitations} />

        {/* Decisions and reasons */}
        <section className="space-y-3 border-t border-ink pt-4">
          <h2 className="type-label-lg text-ink">Decisions and reasons</h2>
          <dl className="border border-ink divide-y divide-ink">
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why Macro-F1 instead of Accuracy?</dt>
              <dd className="text-ink">
                Cassava Mosaic Disease (CMD) accounts for 61.5% of Ugandan leaf photos while
                Bacterial Blight (CBB) is only 5.1%. Macro-F1 weights all classes equally so a model
                cannot hide poor minority-disease recall behind CMD accuracy.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why perceptual hashing (pHash)?</dt>
              <dd className="text-ink">
                Field enumerators often snap multiple burst photos of the same leaf or root.
                Grouping identical 64-bit visual frequency hashes before splitting prevents
                near-duplicate data leakage between train and test.
              </dd>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-[220px_1fr] gap-2 p-3">
              <dt className="type-label-md text-ink">Why ship FP32 ONNX over INT8?</dt>
              <dd className="text-ink">
                Both Dynamic and Static QDQ INT8 quantization degraded depthwise separable
                convolutions (MobileNetV3 F1 0.6728 -&gt; 0.5713) and Vision Transformer LayerNorm
                blocks (MobileViT-S F1 0.6977 -&gt; 0.2124), whereas FP32 ONNX delivered 2.56x-4.78x
                CPU speedups with zero accuracy drop.
              </dd>
            </div>
          </dl>
        </section>

        <DocumentationGlossary project="crop" />

        <CropCharts
          modelComparison={modelComparison}
          perClassF1={perClassF1}
          fieldStress={fieldStress}
          robustnessSlices={robustnessSlices}
          onnxBenchmark={onnxBenchmark}
          crossOrganTransfer={crossOrganTransfer}
        />

        <p className="type-label-sm text-ink-muted border-t border-ink pt-3">
          {summary.attribution}
        </p>
      </div>
    </DossierShell>
  );
}
