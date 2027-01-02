import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import Link from "next/link";
import { CropScopeNotice } from "../../components/CropScopeNotice";
import { DossierShell } from "../../components/DossierShell";
import { ResearchBriefCard } from "../../components/ResearchBriefBlock";
import { buildPageMetadata } from "../../lib/seo";
import type { CropSummaryFile } from "../../lib/types";

export const metadata: Metadata = buildPageMetadata({
  title: "Cassava Leaf & Root Disease Diagnostics",
  description:
    "Calibrated CPU-deployable ONNX vision diagnostics, Grad-CAM necrosis localization, and Leaf-to-Root transfer across 21.4k Ugandan cassava leaves and 1,036 masked roots.",
  path: "/crop",
  ogSlug: "crop-overview",
});

function readSummary(): CropSummaryFile {
  const p = path.join(process.cwd(), "public/data/crop/summary.json");
  return JSON.parse(fs.readFileSync(p, "utf-8")) as CropSummaryFile;
}

export default function CropOverviewPage() {
  const data = readSummary();
  const lf = data.datasets.leaf;
  const rt = data.datasets.root;

  return (
    <DossierShell project="crop" activeTab="overview">
      <div className="space-y-6">
        <CropScopeNotice />

        <section className="border-b border-ink pb-4 space-y-2">
          <p className="type-label-sm text-ink-muted">PROJECT 05 / OVERVIEW</p>
          <h1 className="type-team text-ink">CASSAVA DISEASE DIAGNOSTICS</h1>
          <p className="max-w-[68ch] text-ink">
            Diagnose 5 Ugandan cassava leaf conditions and 4 root necrosis severity grades from
            real smallholder smartphone photos, export sub-30ms FP32 ONNX edge models, verify
            weakly-supervised Grad-CAM localization against pixel masks, and test Leaf-to-Root
            cross-organ transfer learning.
          </p>
        </section>

        {/* Two organ datasets + Cross-organ transfer proof */}
        <section className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">
              UGANDAN LEAVES (21,397 PHOTOS | 5 CLASSES)
            </p>
            <p className="type-stat text-ink">
              Macro-F1 {lf.test_macro_f1.toFixed(4)} | Acc {(lf.test_accuracy * 100).toFixed(1)}%
            </p>
            <p className="type-label-md text-ink">
              ONNX FP32 {lf.onnx.fp32_ms.toFixed(2)} ms/img ({lf.onnx.speedup.toFixed(2)}x PyTorch)
            </p>
            <p className="text-ink-muted">
              {lf.headline_model_name} vs Classical CV {lf.best_classical_test_macro_f1.toFixed(4)}
            </p>
          </div>

          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">
              MASKED ROOTS (1,036 PHOTOS | 4 GRADES)
            </p>
            <p className="type-stat text-ink">
              Macro-F1 {rt.test_macro_f1.toFixed(4)} | Acc {(rt.test_accuracy * 100).toFixed(1)}%
            </p>
            <p className="type-label-md text-ink">
              Grad-CAM {data.gradcam_mask_audit.median_cam_ratio.toFixed(2)}x necrosis focus (
              {data.gradcam_mask_audit.pointing_game_hit_rate_pct.toFixed(0)}% hit)
            </p>
            <p className="text-ink-muted">
              {rt.headline_model_name} ({rt.onnx.fp32_ms.toFixed(2)} ms ONNX) vs Classical{" "}
              {rt.best_classical_test_macro_f1.toFixed(4)}
            </p>
          </div>

          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">
              CROSS-ORGAN TRANSFER (LEAF -&gt; ROOT)
            </p>
            <p className="type-stat text-ink">Test F1 0.5878 vs 0.5546 ImageNet</p>
            <p className="type-label-md text-ink">
              Val F1 0.6214 (+0.0656) | Scratch 0.3408
            </p>
            <p className="text-ink-muted">
              310/312 cassava-leaf tensors transferred on MobileNetV3-Large
            </p>
          </div>
        </section>

        {/* Research brief */}
        <ResearchBriefCard research={data.research} />

        {/* Data & Architecture summary */}
        <section className="grid grid-cols-1 md:grid-cols-2 gap-6 border-t border-ink pt-4">
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">The data</h2>
            <p className="text-ink">
              Field smartphone photos collected in Uganda and Tanzania by Makerere University AI
              Lab, NaCRRI Uganda, and TARI Tanzania (CC BY 4.0). Deduplicated via 64-bit perceptual
              hashing (pHash) before 70/15/15 stratified splitting so near-identical burst photos
              never leak across train and test.
            </p>
          </div>
          <div className="space-y-2">
            <h2 className="type-label-lg text-ink">What was built</h2>
            <p className="text-ink">
              25+ vision candidates per organ: 44 handcrafted HSV/texture descriptors (LogReg,
              RBF-SVM, RF, LightGBM, XGBoost), 12 frozen representation probes across 6 pretrained
              backbones (MobileNetV3, ResNet-34, DenseNet-121, EfficientNet-B0, ConvNeXt-Tiny,
              MobileViT-S), progressive two-gear fine-tuning on CPU, temperature-calibrated logit
              stacking, and ONNXRuntime deployment audits.
            </p>
          </div>
        </section>

        {/* Pipeline */}
        <section className="border-t border-ink pt-4 space-y-3">
          <h2 className="type-label-lg text-ink">Pipeline</h2>
          <ol className="grid grid-cols-1 md:grid-cols-7 gap-2">
            {data.pipeline_steps.map((step, idx) => (
              <li
                key={step.id}
                className="border border-ink p-2.5 flex flex-col justify-between gap-2 bg-paper"
              >
                <div className="flex items-center justify-between gap-1 border-b border-ink/40 pb-1">
                  <span className="type-label-sm text-ink-muted">{step.id}</span>
                  {idx < data.pipeline_steps.length - 1 && (
                    <span className="type-label-sm text-ink" aria-hidden="true">
                      -&gt;
                    </span>
                  )}
                </div>
                <p className="type-label-md text-ink">{step.label}</p>
                <p className="text-ink-muted">{step.detail}</p>
              </li>
            ))}
          </ol>
        </section>

        <p className="type-label-sm text-ink-muted">{data.attribution}</p>

        {/* Actions */}
        <section className="border-t border-ink pt-4 flex flex-wrap gap-3">
          <Link
            href="/crop/simulate?mode=challenge"
            className="min-h-[44px] px-5 bg-ink text-paper type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/85"
          >
            Challenge the model
          </Link>
          <Link
            href="/crop/simulate"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Open Simulate
          </Link>
          <Link
            href="/crop/documentation"
            className="min-h-[44px] px-5 bg-paper text-ink type-label-md inline-flex items-center justify-center border border-ink hover:bg-ink/10"
          >
            Read documentation
          </Link>
        </section>
      </div>
    </DossierShell>
  );
}
