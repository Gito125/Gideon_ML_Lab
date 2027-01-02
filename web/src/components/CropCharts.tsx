"use client";

import { useState } from "react";
import type {
  CropCrossOrganTransferChart,
  CropDatasetKey,
  CropFieldStressChart,
  CropModelComparisonChart,
  CropOnnxBenchmarkChart,
  CropPerClassF1Chart,
  CropRobustnessSlicesChart,
} from "../lib/types";

interface CropChartsProps {
  modelComparison: CropModelComparisonChart;
  perClassF1: CropPerClassF1Chart;
  fieldStress: CropFieldStressChart;
  robustnessSlices: CropRobustnessSlicesChart;
  onnxBenchmark: CropOnnxBenchmarkChart;
  crossOrganTransfer: CropCrossOrganTransferChart;
}

function BarRow({
  label,
  value,
  max,
  formatted,
  emphasis = false,
}: {
  label: string;
  value: number;
  max: number;
  formatted: string;
  emphasis?: boolean;
}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0;
  return (
    <div className="space-y-0.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className={emphasis ? "type-label-md text-ink" : "type-label-sm text-ink"}>
          {label}
        </span>
        <span className="type-label-sm text-ink tabular-nums shrink-0">{formatted}</span>
      </div>
      <div className="w-full h-3 border border-ink bg-paper">
        <div
          className={emphasis ? "h-full bg-home bar-fill" : "h-full bg-ink bar-fill"}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export function CropCharts({
  modelComparison,
  perClassF1,
  fieldStress,
  robustnessSlices,
  onnxBenchmark,
  crossOrganTransfer,
}: CropChartsProps) {
  const [ds, setDs] = useState<CropDatasetKey>("leaf");

  const compRows = modelComparison[ds];
  const classRows = perClassF1[ds];
  const stressRows = fieldStress[ds];
  const robustRows = robustnessSlices[ds];
  const ob = onnxBenchmark[ds];

  return (
    <div className="space-y-6">
      {/* Dataset selector */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-ink pt-4">
        <span className="type-label-lg text-ink">Interactive evidence charts</span>
        <div className="inline-flex border border-ink" role="tablist" aria-label="Chart organ">
          {(
            [
              { id: "leaf", label: "Cassava leaves (21.4k)" },
              { id: "root", label: "Root necrosis (1,036)" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={ds === tab.id}
              onClick={() => setDs(tab.id)}
              className={`min-h-[44px] px-3 type-label-sm border-r last:border-r-0 border-ink cursor-pointer ${
                ds === tab.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* 1. Model comparison */}
      <section className="space-y-3">
        <div>
          <h2 className="type-label-lg text-ink">
            1. Classical CV vs frozen probes vs fine-tuned CNN/ViT vs ensembles (Test Macro-F1, higher is better)
          </h2>
          <p className="text-ink-muted">
            Selected by Macro-F1 rather than raw Top-1 accuracy because predicting CMD everywhere on
            leaves already scores 61.5% accuracy while missing minority diseases.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {compRows.slice(0, 10).map((r, idx) => (
            <BarRow
              key={r.name}
              label={r.name}
              value={r.test_macro_f1}
              max={1.0}
              formatted={`F1 ${r.test_macro_f1.toFixed(4)} | Acc ${(r.test_accuracy * 100).toFixed(1)}%`}
              emphasis={idx === 0}
            />
          ))}
        </div>
        <details className="border border-ink p-3">
          <summary className="type-label-md cursor-pointer min-h-[44px] flex items-center">
            Data table: all {compRows.length} evaluated vision models
          </summary>
          <div className="overflow-x-auto pt-2">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-ink">
                  <th className="py-1 pr-2 type-label-md">Model</th>
                  <th className="py-1 px-2 type-label-md">Family</th>
                  <th className="py-1 px-2 type-label-md text-right">Val F1</th>
                  <th className="py-1 px-2 type-label-md text-right">Test F1</th>
                  <th className="py-1 px-2 type-label-md text-right">Acc</th>
                  <th className="py-1 pl-2 type-label-md text-right">ECE</th>
                </tr>
              </thead>
              <tbody>
                {compRows.map((r) => (
                  <tr key={r.name} className="border-b border-ink/30">
                    <td className="py-1 pr-2">{r.name}</td>
                    <td className="py-1 px-2">{r.family}</td>
                    <td className="py-1 px-2 text-right tabular-nums">
                      {r.val_macro_f1.toFixed(4)}
                    </td>
                    <td className="py-1 px-2 text-right tabular-nums">
                      {r.test_macro_f1.toFixed(4)}
                    </td>
                    <td className="py-1 px-2 text-right tabular-nums">
                      {(r.test_accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-1 pl-2 text-right tabular-nums">{r.test_ece.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>

      {/* 2. Per-class Precision / Recall / F1 */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            2. Per-class precision, recall and F1 on held-out test photos
          </h2>
          <p className="text-ink-muted">
            Exposes minority-class recall directly alongside class support counts.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {classRows.map((c) => (
            <BarRow
              key={c.class_label}
              label={`${c.class_label} (n=${c.support})`}
              value={c.f1}
              max={1.0}
              formatted={`F1 ${c.f1.toFixed(3)} | Rec ${(c.recall * 100).toFixed(1)}% | Prec ${(c.precision * 100).toFixed(1)}%`}
              emphasis={c.f1 >= 0.7}
            />
          ))}
        </div>
      </section>

      {/* 3. Photometric field-stress resilience */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            3. Photometric field-stress simulator (glare, canopy shadow, focus blur, 2G JPEG)
          </h2>
          <p className="text-ink-muted">
            Held-out test Macro-F1 when clean field photos are degraded before ONNX inference.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {stressRows.map((s, idx) => (
            <BarRow
              key={s.scenario}
              label={s.scenario}
              value={s.macro_f1}
              max={1.0}
              formatted={`F1 ${s.macro_f1.toFixed(4)} (${s.delta_macro_f1 >= 0 ? `+${s.delta_macro_f1.toFixed(3)}` : s.delta_macro_f1.toFixed(3)})`}
              emphasis={idx === 0}
            />
          ))}
        </div>
      </section>

      {/* 4. Natural brightness & sharpness quartiles */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            4. Subgroup audit across natural smartphone lighting and sharpness quartiles
          </h2>
          <p className="text-ink-muted">
            Performance across dark canopy shadows, bright glare, and soft-focus captures in the
            unmodified test split.
          </p>
        </div>
        <div className="overflow-x-auto border border-ink p-3">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-ink">
                <th className="py-1 pr-2 type-label-md">Axis / Quartile</th>
                <th className="py-1 px-2 type-label-md text-right">Images</th>
                <th className="py-1 px-2 type-label-md text-right">Macro-F1</th>
                <th className="py-1 px-2 type-label-md text-right">Accuracy</th>
                <th className="py-1 pl-2 type-label-md text-right">ECE</th>
              </tr>
            </thead>
            <tbody>
              {robustRows.map((r) => (
                <tr key={`${r.group}-${r.slice}`} className="border-b border-ink/30">
                  <td className="py-1 pr-2">
                    {r.group}: {r.slice}
                  </td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.n_images}</td>
                  <td className="py-1 px-2 text-right tabular-nums">{r.macro_f1.toFixed(4)}</td>
                  <td className="py-1 px-2 text-right tabular-nums">
                    {(r.accuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-1 pl-2 text-right tabular-nums">{r.ece.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5. Edge ONNX FP32 vs Static INT8 vs PyTorch CPU benchmark */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            5. Edge CPU runtime benchmark ({ob.backbone_name})
          </h2>
          <p className="text-ink-muted">
            Empirical proof of why FP32 ONNX ({ob.speedup.toFixed(2)}x faster than PyTorch with zero
            F1 loss) is shipped instead of INT8 quantization on depthwise CNN and ViT layers.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">PYTORCH FP32 CPU</p>
            <p className="type-stat text-ink">{ob.pytorch_ms.toFixed(2)} ms / img</p>
            <p className="type-label-sm text-ink">Test Macro-F1 {ob.fp32_macro_f1.toFixed(4)}</p>
          </div>
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">ONNX FP32 CPU (RECOMMENDED)</p>
            <p className="type-stat text-ink">
              {ob.fp32_ms.toFixed(2)} ms / img ({ob.speedup.toFixed(2)}x)
            </p>
            <p className="type-label-sm text-ink">
              {ob.fp32_size_mb.toFixed(2)} MB | Exact F1 {ob.fp32_macro_f1.toFixed(4)}
            </p>
          </div>
          <div className="border border-ink p-3 space-y-1">
            <p className="type-label-sm text-ink-muted">ONNX STATIC INT8 (DEGRADED)</p>
            <p className="type-stat text-ink">{ob.int8_ms.toFixed(2)} ms / img</p>
            <p className="type-label-sm text-ink">
              {ob.int8_size_mb.toFixed(2)} MB | F1 drops to {ob.int8_macro_f1.toFixed(4)}
            </p>
          </div>
        </div>
      </section>

      {/* 6. Cross-organ Leaf -> Root transfer & Weakly-Supervised Grad-CAM */}
      <section className="space-y-3 border-t border-ink pt-4">
        <div>
          <h2 className="type-label-lg text-ink">
            6. Cross-organ transfer proof (Cassava Leaf -&gt; Root) &amp; weakly-supervised Grad-CAM alignment
          </h2>
          <p className="text-ink-muted">
            MobileNetV3-Large trained 10 epochs on root cross-sections from three initializations,
            plus weakly-supervised Grad-CAM evaluated against {crossOrganTransfer.gradcam_mask_audit.n_necrotic_roots} expert pixel necrosis masks.
          </p>
        </div>
        <div className="border border-ink p-3 space-y-2">
          {crossOrganTransfer.rows.map((r) => (
            <BarRow
              key={r.init_mode}
              label={r.label}
              value={r.test_macro_f1}
              max={0.75}
              formatted={`Val ${r.best_val_f1.toFixed(4)} | Test F1 ${r.test_macro_f1.toFixed(4)}`}
              emphasis={r.init_mode === "phase1_leaf"}
            />
          ))}
        </div>
        <div className="border border-ink p-3 grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <p className="type-label-sm text-ink-muted">
              WEAKLY-SUPERVISED POINTING-GAME HIT RATE (0 PIXEL MASKS IN TRAINING)
            </p>
            <p className="type-stat text-ink">
              {crossOrganTransfer.gradcam_mask_audit.pointing_game_hit_rate_pct.toFixed(1)}% across{" "}
              {crossOrganTransfer.gradcam_mask_audit.n_necrotic_roots} necrotic test roots
            </p>
          </div>
          <div>
            <p className="type-label-sm text-ink-muted">
              MEDIAN INSIDE VS OUTSIDE NECROSIS SALIENCY RATIO
            </p>
            <p className="type-stat text-ink">
              {crossOrganTransfer.gradcam_mask_audit.median_cam_ratio.toFixed(2)}x stronger on true
              necrotic tissue
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
