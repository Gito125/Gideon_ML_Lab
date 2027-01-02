"use client";

import { useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import { postCropDiagnose, type ApiMode } from "../lib/api";
import type {
  CropCase,
  CropDatasetKey,
  CropDiagnoseResult,
  CropExamplesFile,
  CropSummaryFile,
} from "../lib/types";
import { CropChallenge, tokensForCropDataset } from "./CropChallenge";
import { CropScopeNotice } from "./CropScopeNotice";
import { DossierShell } from "./DossierShell";
import { DotField, type DotSegment } from "./DotField";
import { SimulateQuickGuide } from "./GlossaryBlocks";

interface CropSimulateClientProps {
  summary: CropSummaryFile;
  examples: CropExamplesFile;
}

export function CropSimulateClient({ summary, examples }: CropSimulateClientProps) {
  const searchParams = useSearchParams();
  const [apiMode, setApiMode] = useState<ApiMode>("saved");
  const [inChallenge, setInChallenge] = useState(
    () => searchParams.get("mode") === "challenge"
  );
  const [dataset, setDataset] = useState<CropDatasetKey>("leaf");

  const [selectedExId, setSelectedExId] = useState<Record<CropDatasetKey, string>>({
    leaf: examples.leaf[0]?.id ?? "clean-a",
    root: examples.root[0]?.id ?? "clean-a",
  });

  // Live ONNX controls
  const [liveSampleId, setLiveSampleId] = useState<Record<CropDatasetKey, string>>({
    leaf: examples.leaf[0]?.sample.sample_id ?? "leaf_001",
    root: examples.root[0]?.sample.sample_id ?? "root_001",
  });
  const [uploadedBase64, setUploadedBase64] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState<string | null>(null);
  const [brightness, setBrightness] = useState<number>(1.0);
  const [blurRadius, setBlurRadius] = useState<number>(0.0);
  const [jpegQuality, setJpegQuality] = useState<number>(100);
  const [useTta, setUseTta] = useState<boolean>(false);
  const [showGradCam, setShowGradCam] = useState<boolean>(false);

  const [liveResult, setLiveResult] = useState<CropDiagnoseResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleModeResolved = useCallback((mode: ApiMode) => {
    setApiMode(mode);
  }, []);

  const isLive = apiMode === "live";
  const dsExamples = examples[dataset];
  const activeSaved =
    dsExamples.find((e) => e.id === selectedExId[dataset]) ?? dsExamples[0];

  const displayedResult: CropDiagnoseResult =
    isLive && liveResult && liveResult.dataset === dataset ? liveResult : activeSaved.result;

  const sampleLookup: CropCase | null =
    !uploadedBase64
      ? dsExamples.find(
          (e) =>
            e.sample.sample_id ===
            (isLive ? liveSampleId[dataset] : activeSaved.sample.sample_id)
        )?.sample ?? activeSaved.sample
      : null;

  const classes = summary.datasets[dataset].classes;
  const tokens = tokensForCropDataset(dataset);

  const baseSegments: DotSegment[] = classes.map((cls, idx) => ({
    key: cls.code,
    label: cls.code,
    prob: displayedResult.baseline.probs[idx] ?? 0,
    token: tokens[idx] ?? "home",
  }));

  const stressedSegments: DotSegment[] = classes.map((cls, idx) => ({
    key: cls.code,
    label: cls.code,
    prob: displayedResult.stressed.probs[idx] ?? 0,
    token: tokens[idx] ?? "home",
  }));

  async function runLiveDiagnose(
    ds: CropDatasetKey,
    opts?: {
      sampleId?: string;
      imgB64?: string | null;
      br?: number;
      bl?: number;
      jq?: number;
      tta?: boolean;
    }
  ) {
    if (!isLive) return;
    const b64 = opts && "imgB64" in opts ? opts.imgB64 : uploadedBase64;
    const sid = opts?.sampleId ?? liveSampleId[ds];
    setLoading(true);
    setError(null);
    try {
      const res = await postCropDiagnose({
        dataset: ds,
        sample_id: b64 ? undefined : sid,
        image_base64: b64 ?? undefined,
        brightness_factor: opts?.br ?? brightness,
        blur_radius: opts?.bl ?? blurRadius,
        jpeg_quality: opts?.jq ?? jpegQuality,
        use_tta: opts?.tta ?? useTta,
      });
      setLiveResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "ONNX diagnosis failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    const first = dsExamples[0];
    setSelectedExId((prev) => ({ ...prev, [dataset]: first.id }));
    setLiveSampleId((prev) => ({ ...prev, [dataset]: first.sample.sample_id }));
    setUploadedBase64(null);
    setUploadedName(null);
    setBrightness(1.0);
    setBlurRadius(0.0);
    setJpegQuality(100);
    setUseTta(false);
    setShowGradCam(false);
    setLiveResult(null);
    setError(null);
  }

  function handleFileUpload(file: File | undefined) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const b64 = typeof reader.result === "string" ? reader.result : null;
      setUploadedBase64(b64);
      setUploadedName(file.name);
      setShowGradCam(false);
      if (b64 && isLive) {
        void runLiveDiagnose(dataset, { imgB64: b64 });
      }
    };
    reader.readAsDataURL(file);
  }

  function handleExitChallenge(prefill?: { dataset: CropDatasetKey; sample_id: string }) {
    setInChallenge(false);
    if (prefill) {
      setDataset(prefill.dataset);
      setUploadedBase64(null);
      setUploadedName(null);
      setLiveSampleId((prev) => ({ ...prev, [prefill.dataset]: prefill.sample_id }));
      setBrightness(1.0);
      setBlurRadius(0.0);
      setJpegQuality(100);
      setLiveResult(null);
      if (isLive) {
        void runLiveDiagnose(prefill.dataset, {
          sampleId: prefill.sample_id,
          imgB64: null,
          br: 1.0,
          bl: 0.0,
          jq: 100,
          tta: false,
        });
      }
    }
  }

  return (
    <DossierShell
      project="crop"
      activeTab="simulate"
      showModeBanner={!inChallenge}
      onModeResolved={handleModeResolved}
    >
      <div className="space-y-4">
        <CropScopeNotice />

        {inChallenge ? (
          <CropChallenge
            dataset={dataset}
            onChangeDataset={setDataset}
            summary={summary}
            onExitToSimulate={handleExitChallenge}
          />
        ) : (
          <div className="space-y-5">
            {/* Header + Challenge CTA */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-ink pb-3">
              <div>
                <p className="type-label-sm text-ink-muted">PROJECT 05 / SIMULATE &amp; CHALLENGE</p>
                <h1 className="type-verdict text-ink">ONNX FIELD-STRESS &amp; GRAD-CAM LAB</h1>
              </div>
              <button
                type="button"
                onClick={() => setInChallenge(true)}
                className="min-h-[44px] px-5 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
              >
                Challenge the model
              </button>
            </div>

            {/* Dataset switch + Reset */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex border border-ink" role="tablist" aria-label="Organ dataset">
                {(
                  [
                    { id: "leaf", label: "Cassava leaves (5 classes)" },
                    { id: "root", label: "Root necrosis (4 grades)" },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={dataset === tab.id}
                    onClick={() => {
                      setDataset(tab.id);
                      setUploadedBase64(null);
                      setUploadedName(null);
                      setLiveResult(null);
                      setError(null);
                    }}
                    className={`min-h-[44px] px-3 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                      dataset === tab.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={handleReset}
                className="min-h-[44px] px-4 border border-ink type-label-md cursor-pointer hover:bg-ink/10"
              >
                Reset
              </button>
            </div>

            {/* Left controls vs Right diagnostic readout */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5 items-start">
              <div className="border border-ink p-4 space-y-4">
                {!isLive ? (
                  <div className="space-y-2">
                    <p className="type-label-md text-ink">Prepared ONNX field-stress runs</p>
                    <p className="text-ink-muted">
                      Inspect how glare, canopy shadow, focus blur, 2G compression, and 4-view TTA
                      affect calibrated ONNX CPU probabilities, or run <code>pnpm dev:all</code>{" "}
                      locally to upload photos and test custom sliders live.
                    </p>
                    <div className="space-y-1.5 pt-1">
                      {dsExamples.map((ex) => {
                        const active = ex.id === activeSaved.id;
                        return (
                          <button
                            key={ex.id}
                            type="button"
                            onClick={() =>
                              setSelectedExId((prev) => ({ ...prev, [dataset]: ex.id }))
                            }
                            className={`w-full min-h-[44px] px-3 py-2 text-left border border-ink type-label-sm cursor-pointer ${
                              active ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                            }`}
                          >
                            {ex.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="space-y-1">
                      <label htmlFor="crop-sample-select" className="type-label-md text-ink block">
                        Held-out field sample (or upload below)
                      </label>
                      <select
                        id="crop-sample-select"
                        value={liveSampleId[dataset]}
                        onChange={(e) => {
                          const sid = e.target.value;
                          setUploadedBase64(null);
                          setUploadedName(null);
                          setLiveSampleId((prev) => ({ ...prev, [dataset]: sid }));
                          void runLiveDiagnose(dataset, { sampleId: sid, imgB64: null });
                        }}
                        className="w-full min-h-[44px] px-2.5 border border-ink bg-paper text-ink type-label-sm"
                      >
                        {dsExamples.map((ex) => (
                          <option key={ex.sample.sample_id} value={ex.sample.sample_id}>
                            {ex.sample.sample_id} - True: {ex.sample.actual_label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="border border-ink p-2.5 space-y-1">
                      <label htmlFor="crop-upload" className="type-label-sm text-ink block">
                        Optional: test your own leaf or root photo (local ONNX CPU, never uploaded externally)
                      </label>
                      <input
                        id="crop-upload"
                        type="file"
                        accept="image/jpeg,image/png,image/webp"
                        onChange={(e) => handleFileUpload(e.target.files?.[0])}
                        className="w-full type-label-sm text-ink"
                      />
                      {uploadedName && (
                        <p className="type-label-sm text-ink-muted">Loaded: {uploadedName}</p>
                      )}
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="crop-brightness" className="type-label-sm text-ink">
                          Photo brightness (glare / shadow)
                        </label>
                        <span className="type-label-md text-ink tabular-nums">
                          {brightness.toFixed(2)}x
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Above 1.0x mimics harsh midday sun glare; below 1.0x mimics dark canopy shade.
                      </p>
                      <input
                        id="crop-brightness"
                        type="range"
                        min={0.45}
                        max={1.65}
                        step={0.05}
                        value={brightness}
                        onChange={(e) => setBrightness(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="crop-blur" className="type-label-sm text-ink">
                          Camera focus blur
                        </label>
                        <span className="type-label-md text-ink tabular-nums">
                          r={blurRadius.toFixed(1)}
                        </span>
                      </div>
                      <p className="text-ink-muted">
                        Simulates a shaky or out-of-focus phone camera (leaf accuracy drops fast above r=1.5).
                      </p>
                      <input
                        id="crop-blur"
                        type="range"
                        min={0}
                        max={3.5}
                        step={0.5}
                        value={blurRadius}
                        onChange={(e) => setBlurRadius(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <div className="space-y-1">
                      <div className="flex justify-between">
                        <label htmlFor="crop-jpeg" className="type-label-sm text-ink">
                          WhatsApp / 2G photo compression
                        </label>
                        <span className="type-label-md text-ink tabular-nums">q={jpegQuality}</span>
                      </div>
                      <p className="text-ink-muted">
                        Lower quality mimics heavy file compression on slow rural networks.
                      </p>
                      <input
                        id="crop-jpeg"
                        type="range"
                        min={15}
                        max={100}
                        step={5}
                        value={jpegQuality}
                        onChange={(e) => setJpegQuality(Number(e.target.value))}
                        className="dossier-slider"
                      />
                    </div>

                    <label className="min-h-[44px] flex items-center gap-2 cursor-pointer type-label-sm text-ink">
                      <input
                        type="checkbox"
                        checked={useTta}
                        onChange={(e) => setUseTta(e.target.checked)}
                        className="w-4 h-4 accent-ink"
                      />
                      <span>
                        4-angle accuracy boost (TTA){" "}
                        <span className="text-ink-muted">(checks 4 flips/rotations and averages)</span>
                      </span>
                    </label>

                    <button
                      type="button"
                      disabled={loading}
                      onClick={() => void runLiveDiagnose(dataset)}
                      className="w-full min-h-[44px] px-4 bg-ink text-paper border border-ink type-label-md cursor-pointer hover:bg-ink/85"
                    >
                      {loading ? "Running ONNX CPU..." : "Run live ONNX diagnosis"}
                    </button>
                  </div>
                )}
              </div>

              {/* Right: Photo + Grad-CAM toggle + Baseline vs Stressed 100-dot comparison */}
              <div className="border border-ink p-4 space-y-4">
                {error ? (
                  <div className="border border-ink p-3 space-y-2">
                    <p className="type-label-md text-ink">{error}</p>
                    <button
                      type="button"
                      onClick={() => void runLiveDiagnose(dataset)}
                      className="min-h-[44px] px-4 border border-ink type-label-sm cursor-pointer"
                    >
                      Retry
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink/40 pb-2">
                      <div>
                        <p className="type-label-sm text-ink-muted">
                          {displayedResult.model_name.toUpperCase()} |{" "}
                          {displayedResult.stressed.latency_ms.toFixed(1)} MS CPU
                        </p>
                        <h2 className="type-label-lg text-ink">
                          {displayedResult.stressed.pred_label} (
                          {(displayedResult.stressed.confidence * 100).toFixed(1)}%)
                        </h2>
                      </div>

                      {sampleLookup && (
                        <button
                          type="button"
                          onClick={() => setShowGradCam((v) => !v)}
                          className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer bg-paper text-ink hover:bg-ink/10"
                        >
                          {showGradCam ? "Show raw photo" : "Show Grad-CAM"}
                        </button>
                      )}
                    </div>

                    {displayedResult.stressed.needs_human_review && (
                      <div className="border border-ink p-2.5 bg-paper type-label-sm text-ink">
                        LOW CONFIDENCE (&lt;55%): Flagged for human agronomist inspection or clean
                        re-capture.
                      </div>
                    )}

                    <div className="flex flex-col sm:flex-row gap-4 items-start">
                      {uploadedBase64 ? (
                        // eslint-disable-next-line @next/next/no-img-element
                        <img
                          src={uploadedBase64}
                          alt="Uploaded crop sample"
                          width={192}
                          height={192}
                          className="w-full max-w-[192px] h-auto border border-ink"
                        />
                      ) : (
                        sampleLookup && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={showGradCam ? sampleLookup.gradcam_url : sampleLookup.image_url}
                            alt={`Cassava sample ${sampleLookup.sample_id}`}
                            width={192}
                            height={192}
                            className="w-full max-w-[192px] h-auto border border-ink"
                          />
                        )
                      )}

                      <div className="space-y-1.5 type-label-sm text-ink">
                        {sampleLookup && (
                          <p>
                            Ground truth: <strong>{sampleLookup.actual_label}</strong>
                          </p>
                        )}
                        <p>
                          Clean baseline: <strong>{displayedResult.baseline.pred_code}</strong> (
                          {(displayedResult.baseline.confidence * 100).toFixed(1)}%)
                        </p>
                        <p>
                          Under stress: <strong>{displayedResult.stressed.pred_code}</strong> (
                          {(displayedResult.stressed.confidence * 100).toFixed(1)}%)
                        </p>
                        <p className="text-ink-muted">
                          Brightness {displayedResult.stress.brightness_factor.toFixed(2)}x | Blur
                          r={displayedResult.stress.blur_radius.toFixed(1)} | JPEG q=
                          {displayedResult.stress.jpeg_quality}
                        </p>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 border-t border-ink pt-3">
                      <DotField
                        compact
                        caption="CLEAN CAPTURE (100 DOTS)"
                        segments={baseSegments}
                      />
                      <DotField
                        compact
                        caption="STRESSED CAPTURE (100 DOTS)"
                        segments={stressedSegments}
                      />
                    </div>
                  </>
                )}
              </div>
            </div>

            <SimulateQuickGuide project="crop" />
          </div>
        )}
      </div>
    </DossierShell>
  );
}
