"use client";

import { useCallback, useState } from "react";
import { useSearchParams } from "next/navigation";
import { postShopRecommend, type ApiMode } from "../lib/api";
import type {
  ShopCatalogItem,
  ShopDatasetKey,
  ShopExamplesFile,
  ShopRecommendResult,
  ShopSummaryFile,
} from "../lib/types";
import { DossierShell } from "./DossierShell";
import { SimulateQuickGuide } from "./GlossaryBlocks";
import { ShopChallenge } from "./ShopChallenge";

interface ShopSimulateClientProps {
  summary: ShopSummaryFile;
  examples: ShopExamplesFile;
}

const DS_LABELS: Record<ShopDatasetKey, string> = {
  retail: "Online retail",
  beauty: "Beauty",
  appliances: "Appliances",
};

export function ShopSimulateClient({ summary, examples }: ShopSimulateClientProps) {
  const searchParams = useSearchParams();
  const [apiMode, setApiMode] = useState<ApiMode>("saved");
  const [inChallenge, setInChallenge] = useState(
    () => searchParams.get("mode") === "challenge"
  );
  const [dataset, setDataset] = useState<ShopDatasetKey>("retail");

  // Saved mode selected prepared cart id (null = empty cart)
  const [selectedCartId, setSelectedCartId] = useState<Record<ShopDatasetKey, string | null>>({
    retail: examples.retail.carts[0]?.id ?? null,
    beauty: examples.beauty.carts[0]?.id ?? null,
    appliances: examples.appliances.carts[0]?.id ?? null,
  });

  // Live mode cart items
  const [liveCart, setLiveCart] = useState<Record<ShopDatasetKey, ShopCatalogItem[]>>({
    retail: examples.retail.carts[0]?.cart_items ?? [],
    beauty: examples.beauty.carts[0]?.cart_items ?? [],
    appliances: examples.appliances.carts[0]?.cart_items ?? [],
  });
  const [liveRec, setLiveRec] = useState<ShopRecommendResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");

  const handleModeResolved = useCallback((mode: ApiMode) => {
    setApiMode(mode);
  }, []);

  const isLive = apiMode === "live";
  const dsData = examples[dataset];
  const savedCart =
    selectedCartId[dataset] === null
      ? null
      : dsData.carts.find((c) => c.id === selectedCartId[dataset]) ?? dsData.carts[0];

  const currentLiveCart = liveCart[dataset];
  const filteredCatalog = dsData.catalog.filter((item) =>
    query.trim()
      ? item.title.toLowerCase().includes(query.trim().toLowerCase())
      : true
  );

  async function fetchLiveForCart(ds: ShopDatasetKey, items: ShopCatalogItem[]) {
    if (!isLive || items.length === 0) {
      setLiveRec(null);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await postShopRecommend({
        dataset: ds,
        item_indices: items.map((i) => i.item_idx),
        k: 8,
      });
      setLiveRec(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Live recommendation request failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleAddToCart(item: ShopCatalogItem) {
    if (currentLiveCart.some((c) => c.item_idx === item.item_idx)) return;
    const next = [...currentLiveCart, item];
    setLiveCart((prev) => ({ ...prev, [dataset]: next }));
    void fetchLiveForCart(dataset, next);
  }

  function handleRemoveFromCart(itemIdx: number) {
    const next = currentLiveCart.filter((c) => c.item_idx !== itemIdx);
    setLiveCart((prev) => ({ ...prev, [dataset]: next }));
    void fetchLiveForCart(dataset, next);
  }

  function handleReset() {
    if (isLive) {
      setLiveCart((prev) => ({ ...prev, [dataset]: [] }));
      setLiveRec(null);
      setError(null);
    } else {
      setSelectedCartId((prev) => ({ ...prev, [dataset]: null }));
    }
  }

  function handleExitChallenge(prefill?: { dataset: ShopDatasetKey; item: ShopCatalogItem }) {
    setInChallenge(false);
    if (prefill) {
      setDataset(prefill.dataset);
      if (isLive) {
        const nextCart = [prefill.item];
        setLiveCart((prev) => ({ ...prev, [prefill.dataset]: nextCart }));
        void fetchLiveForCart(prefill.dataset, nextCart);
      }
    }
  }

  // Only fall back to savedCart.result in live mode when the cart still matches that saved cart
  const liveMatchesSavedCart =
    savedCart !== null &&
    currentLiveCart.length === savedCart.cart_items.length &&
    currentLiveCart.every((item, idx) => item.item_idx === savedCart.cart_items[idx]?.item_idx);

  const displayedRecs = isLive
    ? currentLiveCart.length === 0
      ? null
      : liveRec && liveRec.dataset === dataset
        ? liveRec
        : liveMatchesSavedCart
          ? savedCart.result
          : null
    : savedCart?.result ?? null;

  return (
    <DossierShell
      project="shop"
      activeTab="simulate"
      showModeBanner={!inChallenge}
      onModeResolved={handleModeResolved}
    >
      {inChallenge ? (
        <ShopChallenge
          dataset={dataset}
          onChangeDataset={setDataset}
          summary={summary}
          onExitToSimulate={handleExitChallenge}
        />
      ) : (
        <div className="space-y-5">
          {/* Header + Challenge button */}
          <div className="border-b border-ink pb-4 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-1">
              <p className="type-label-sm text-ink-muted">PROJECT 03 / SIMULATE</p>
              <h1 className="type-verdict text-ink">SHOPPING CART RECOMMENDER</h1>
            </div>
            <button
              type="button"
              onClick={() => setInChallenge(true)}
              className="min-h-[48px] px-5 bg-ink text-paper border border-ink type-label-lg cursor-pointer hover:bg-ink/85 shrink-0"
            >
              Challenge the model
            </button>
          </div>

          {/* Dataset switch */}
          <div className="inline-flex border border-ink" role="tablist" aria-label="Marketplace">
            {(["retail", "beauty", "appliances"] as const).map((k) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={dataset === k}
                onClick={() => {
                  setDataset(k);
                  setLiveRec(null);
                  setError(null);
                }}
                className={`min-h-[44px] px-4 type-label-md border-r last:border-r-0 border-ink cursor-pointer ${
                  dataset === k ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-ink/10"
                }`}
              >
                {DS_LABELS[k]}
              </button>
            ))}
          </div>

          {/* 2-column cart & recommendations */}
          <div className="grid grid-cols-1 md:grid-cols-[1fr_1fr] gap-6 items-start">
            {/* Left: Cart / Catalogue */}
            <div className="border border-ink p-4 space-y-4">
              <div className="flex items-center justify-between border-b border-ink pb-2">
                <p className="type-label-md text-ink">
                  {isLive ? `CART (${currentLiveCart.length}) & CATALOGUE` : "PREPARED CARTS"}
                </p>
                <button
                  type="button"
                  onClick={handleReset}
                  className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer hover:bg-ink/10"
                >
                  Reset
                </button>
              </div>

              {isLive ? (
                <>
                  {/* Current cart */}
                  <div className="space-y-1.5">
                    {currentLiveCart.length === 0 ? (
                      <p className="type-label-sm text-ink-muted">Cart is empty.</p>
                    ) : (
                      currentLiveCart.map((c) => (
                        <div
                          key={c.item_idx}
                          className="flex items-center justify-between gap-2 border border-ink px-2.5 py-1.5 bg-paper"
                        >
                          <span className="type-label-sm text-ink">{c.title}</span>
                          <button
                            type="button"
                            onClick={() => handleRemoveFromCart(c.item_idx)}
                            className="min-h-[44px] px-2 underline type-label-sm cursor-pointer shrink-0"
                          >
                            Remove
                          </button>
                        </div>
                      ))
                    )}
                  </div>

                  {/* Browse catalogue */}
                  <div className="border-t border-ink pt-3 space-y-2">
                    <p className="text-ink-muted">
                      Adding or removing items re-scores the full catalogue for new-item
                      discoveries (items already in your cart are excluded).
                    </p>
                    <label className="block space-y-1">
                      <span className="type-label-sm block">Filter catalogue ({dsData.catalog.length} items)</span>
                      <input
                        type="text"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder="Search products..."
                        className="w-full min-h-[44px] border border-ink bg-paper px-2.5"
                      />
                    </label>
                    <div className="max-h-72 overflow-y-auto border border-ink divide-y divide-ink/30">
                      {filteredCatalog.map((item) => {
                        const inCart = currentLiveCart.some((c) => c.item_idx === item.item_idx);
                        return (
                          <div
                            key={item.item_idx}
                            className="flex items-center justify-between gap-2 px-2.5 py-1.5"
                          >
                            <div className="min-w-0">
                              <p className="type-label-sm text-ink truncate">{item.title}</p>
                              <p className="text-ink-muted">
                                {item.category}
                                {item.price !== null ? ` · $${item.price.toFixed(2)}` : ""}
                              </p>
                            </div>
                            <button
                              type="button"
                              disabled={inCart}
                              onClick={() => handleAddToCart(item)}
                              className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer shrink-0 disabled:opacity-40 hover:bg-ink/10"
                            >
                              {inCart ? "In cart" : "Add"}
                            </button>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </>
              ) : (
                <div className="space-y-3">
                  <p className="text-ink-muted">
                    Saved on {examples.meta.generated_at_utc.slice(0, 10)}. Run the local API to
                    browse the catalogue and build custom carts live.
                  </p>
                  <div className="space-y-2">
                    {dsData.carts.map((cart) => (
                      <button
                        key={cart.id}
                        type="button"
                        onClick={() =>
                          setSelectedCartId((prev) => ({ ...prev, [dataset]: cart.id }))
                        }
                        className={`w-full text-left min-h-[44px] px-3 py-2 border border-ink type-label-sm cursor-pointer ${
                          selectedCartId[dataset] === cart.id
                            ? "bg-ink text-paper"
                            : "bg-paper text-ink hover:bg-ink/10"
                        }`}
                      >
                        {cart.label} ({cart.cart_items.length}{" "}
                        {cart.cart_items.length === 1 ? "item" : "items"})
                      </button>
                    ))}
                  </div>
                  {savedCart && (
                    <div className="border-t border-ink pt-2 space-y-1">
                      <p className="type-label-sm text-ink-muted">ITEMS IN THIS CART</p>
                      <ul className="space-y-0.5">
                        {savedCart.cart_items.map((ci) => (
                          <li key={ci.item_idx} className="type-label-sm text-ink">
                            · {ci.title}
                            {ci.price !== null ? ` ($${ci.price.toFixed(2)})` : ""}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Right: Recommendations */}
            <div className="border border-ink p-4 space-y-3">
              <div className="border-b border-ink pb-2">
                <p className="type-label-sm text-ink-muted">
                  {isLive && liveRec && liveRec.dataset === dataset
                    ? "LIVE RANKER OUTPUT"
                    : `SAVED EXAMPLE (${examples.meta.generated_at_utc.slice(0, 10)})`}
                </p>
                <p className="type-label-lg text-ink">TOP RECOMMENDATIONS</p>
                <p className="text-ink-muted">
                  Numbers on the right are Stage-2 XGBoost relevance scores (higher ranks first;
                  not a probability).
                </p>
              </div>

              {loading && (
                <div className="space-y-2" aria-busy="true">
                  <div className="h-10 border border-ink bg-ink/10" />
                  <div className="h-10 border border-ink bg-ink/10" />
                </div>
              )}

              {error && (
                <div role="alert" className="border border-ink p-2.5 space-y-2">
                  <p className="type-label-sm">Live request failed: {error}</p>
                  <button
                    type="button"
                    onClick={() => void fetchLiveForCart(dataset, currentLiveCart)}
                    className="min-h-[44px] px-3 border border-ink type-label-sm cursor-pointer"
                  >
                    Retry
                  </button>
                </div>
              )}

              {!displayedRecs ? (
                loading ? null : (
                  <p className="type-label-md text-ink-muted py-6">
                    Add a product to see recommendations.
                  </p>
                )
              ) : (
                <ol className="divide-y divide-ink/30 border border-ink">
                  {displayedRecs.recommendations.map((rec) => (
                    <li
                      key={rec.item_idx}
                      className="px-3 py-2 flex items-baseline justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <p className="type-label-md text-ink">
                          #{rec.rank} {rec.title}
                        </p>
                        <p className="text-ink-muted">
                          {rec.category}
                          {rec.price !== null ? ` · $${rec.price.toFixed(2)}` : ""}
                        </p>
                      </div>
                      <span className="type-label-sm text-ink tabular-nums shrink-0">
                        {rec.score.toFixed(2)}
                      </span>
                    </li>
                  ))}
                </ol>
              )}
            </div>
          </div>

          <SimulateQuickGuide project="shop" />
        </div>
      )}
    </DossierShell>
  );
}
