import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, Radio } from "lucide-react";
import {
  advanceStreamTick,
  fetchBenchmarks,
  fetchPresets,
  fetchStateAtStep,
  loadPreset,
  reanalyzeDataset,
} from "./api/client";
import { AnalyticsDashboard } from "./components/AnalyticsCharts";
import { DataStudio } from "./components/DataStudio";
import { HeaderBar, type ActiveTab } from "./components/HeaderBar";
import { LandingPage } from "./components/LandingPage";
import { LeftRail } from "./components/LeftRail";
import { buildPresenterSteps, PresenterOverlay } from "./components/PresenterOverlay";
import { ProductTour } from "./components/ProductTour";
import { SixStageLoader } from "./components/SixStageLoader";
import { TwinWorkspace } from "./components/TwinWorkspace";
import { WhiteBoxPipeline } from "./components/WhiteBoxPipeline";
import type {
  AnalysisOptions,
  BenchmarkResponse,
  FullAnalysisResponse,
  PresetItem,
  RecommendationResponse,
} from "./types/causal";

export interface AnalysisHistoryEntry {
  datasetId: string;
  name: string;
  kind: string;
  rows: number;
  causalEdges: number;
  prunedEdges: number;
  failureProb: number;
  analyzedAt: string;
}

const DEFAULT_OPTIONS: AnalysisOptions = {
  alpha: 0.05,
  max_lag: 2,
  use_nonlinear: true,
  n_bootstrap: 25,
  respect_domain_tiers: true,
};

const TOUR_STORAGE_KEY = "causaltwin_workspace_tour_seen_v1";

interface RouteState {
  showLanding: boolean;
  tab: ActiveTab;
  presenter: boolean;
}

function parsePathname(pathname: string): RouteState {
  const clean = pathname.replace(/\/+$/, "") || "/";
  if (clean === "/twin") return { showLanding: false, tab: "twin", presenter: false };
  if (clean === "/presenter") return { showLanding: false, tab: "twin", presenter: true };
  if (clean === "/charts") return { showLanding: false, tab: "analytics", presenter: false };
  if (clean === "/data") return { showLanding: false, tab: "studio", presenter: false };
  if (clean === "/how-it-works") return { showLanding: false, tab: "whitebox", presenter: false };
  return { showLanding: true, tab: "twin", presenter: false };
}

function tabToPath(tab: ActiveTab, presenter = false): string {
  if (presenter && tab === "twin") return "/presenter";
  if (tab === "analytics") return "/charts";
  if (tab === "studio") return "/data";
  if (tab === "whitebox") return "/how-it-works";
  return "/twin";
}

export function App() {
  const initialRoute = parsePathname(window.location.pathname);

  const [showLanding, setShowLanding] = useState<boolean>(initialRoute.showLanding);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResponse | null>(null);
  const [activePresetId, setActivePresetId] = useState<string>("cnc_turbine");
  const [analysis, setAnalysis] = useState<FullAnalysisResponse | null>(null);
  const [activeRecResult, setActiveRecResult] = useState<RecommendationResponse | null>(null);
  const [options, setOptions] = useState<AnalysisOptions>(DEFAULT_OPTIONS);
  const [activeTab, setActiveTab] = useState<ActiveTab>(initialRoute.tab);
  const [baselineIndex, setBaselineIndex] = useState<number>(0);

  const [presenterActive, setPresenterActive] = useState<boolean>(initialRoute.presenter);
  const [presenterStep, setPresenterStep] = useState<number>(0);

  const [tourOpen, setTourOpen] = useState<boolean>(false);
  const [tourStep, setTourStep] = useState<number>(0);

  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [emergingKeys, setEmergingKeys] = useState<string[]>([]);
  const [streamBanner, setStreamBanner] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadingLabel, setLoadingLabel] = useState<string>("Constructing Structural Causal Twin…");
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<AnalysisHistoryEntry[]>([]);
  const loadSeqRef = useRef<number>(0);
  const lastShockAtRef = useRef<number>(0);

  const markTourSeen = () => {
    try {
      window.localStorage.setItem(TOUR_STORAGE_KEY, "1");
    } catch {
      // ignore storage failure in private browsing
    }
  };

  const maybeAutoStartTour = useCallback((isPresenter: boolean, tab: ActiveTab) => {
    if (isPresenter || tab !== "twin") return;
    try {
      if (!window.localStorage.getItem(TOUR_STORAGE_KEY)) {
        setTourStep(0);
        setTourOpen(true);
        window.localStorage.setItem(TOUR_STORAGE_KEY, "1");
      }
    } catch {
      // ignore
    }
  }, []);

  const navigateRoute = useCallback(
    (landing: boolean, tab: ActiveTab = "twin", presenter = false) => {
      setShowLanding(landing);
      setActiveTab(tab);
      setPresenterActive(presenter);
      const nextPath = landing ? "/" : tabToPath(tab, presenter);
      if (window.location.pathname !== nextPath) {
        window.history.pushState({}, "", nextPath);
      }
      if (!landing) {
        if (presenter && tab === "whitebox") {
          setPresenterStep(6);
        } else if (presenter && tab === "twin" && presenterStep === 6) {
          setPresenterStep(0);
        }
      }
    },
    [presenterStep]
  );

  useEffect(() => {
    const onPop = () => {
      const r = parsePathname(window.location.pathname);
      setShowLanding(r.showLanding);
      setActiveTab(r.tab);
      setPresenterActive(r.presenter);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Auto-open interactive spotlight guide once workspace data & dataset list finish rendering
  useEffect(() => {
    if (!showLanding && analysis && !loading && presets.length > 0) {
      maybeAutoStartTour(presenterActive, activeTab);
    }
  }, [showLanding, analysis, loading, presets.length, presenterActive, activeTab, maybeAutoStartTour]);

  const applyNewAnalysis = (res: FullAnalysisResponse) => {
    setAnalysis(res);
    setBaselineIndex(res.overview.baseline_incident_index);
    setEmergingKeys([]);
    setStreamBanner(null);
    const stamp = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    setHistory((prev) => {
      const entry: AnalysisHistoryEntry = {
        datasetId: res.overview.dataset_id,
        name: res.overview.name,
        kind: res.overview.kind,
        rows: res.overview.rows,
        causalEdges: res.causal_edges.length,
        prunedEdges: res.pruned_edges.length,
        failureProb: res.overview.current_failure_prob,
        analyzedAt: stamp,
      };
      return [entry, ...prev.filter((h) => h.datasetId !== entry.datasetId)].slice(0, 6);
    });
  };

  useEffect(() => {
    let mounted = true;
    Promise.all([
      fetchPresets(),
      loadPreset({ preset_id: "cnc_turbine", options: DEFAULT_OPTIONS }),
      fetchBenchmarks().catch(() => null),
    ])
      .then(([pList, initial, bench]) => {
        if (!mounted) return;
        setPresets(pList);
        applyNewAnalysis(initial);
        if (bench) setBenchmarks(bench);
      })
      .catch((e) => {
        if (mounted) setError(e.message || "Failed to connect to CausalTwin backend.");
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!isStreaming || !analysis || analysis.overview.kind !== "simulation") return;
    const timer = window.setInterval(async () => {
      if (Date.now() - lastShockAtRef.current < 6500) return;
      try {
        const tick = await advanceStreamTick(analysis.overview.dataset_id, false);
        setEmergingKeys(tick.emerging_edge_keys);
        setAnalysis((prev) =>
          prev
            ? {
                ...prev,
                causal_edges: tick.updated_edges,
                telemetry_sample: [...prev.telemetry_sample.slice(-205), ...tick.new_points],
                events: [...prev.events, ...tick.new_events],
                structural_health: tick.structural_health ?? prev.structural_health,
                overview: {
                  ...prev.overview,
                  rows: prev.overview.rows + tick.new_points.length,
                  event_count: prev.overview.event_count + tick.new_events.length,
                  current_failure_prob: tick.latest_failure_prob,
                },
              }
            : prev
        );
      } catch {
        setIsStreaming(false);
      }
    }, 2400);
    return () => window.clearInterval(timer);
  }, [isStreaming, analysis?.overview.dataset_id, analysis?.overview.kind]);

  const handleSelectPreset = async (presetId: string) => {
    const seq = ++loadSeqRef.current;
    const presetName = presets.find((p) => p.id === presetId)?.name || presetId;
    setIsStreaming(false);
    setLoadingLabel(`Discovering causal graph & fitting Digital Twin for ${presetName}…`);
    setLoading(true);
    setError(null);
    setActivePresetId(presetId);
    try {
      const res = await loadPreset({ preset_id: presetId, options });
      if (seq === loadSeqRef.current) {
        applyNewAnalysis(res);
      }
    } catch (e: any) {
      if (seq === loadSeqRef.current) {
        setError(e.message || "Failed to load scenario.");
      }
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const handleEnterWorkbench = async (
    presetId?: string,
    tab: ActiveTab = "twin",
    presenter = false
  ) => {
    if (presenter) setPresenterStep(0);
    navigateRoute(false, tab, presenter);
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (presetId && presetId !== activePresetId) {
      await handleSelectPreset(presetId);
    }
  };

  const handleLaunchTour = () => {
    setPresenterActive(false);
    navigateRoute(false, "twin", false);
    setTourStep(0);
    setTourOpen(true);
    markTourSeen();
  };

  const handlePresenterStepChange = (idx: number) => {
    setPresenterStep(idx);
    const steps = buildPresenterSteps(analysis, activeRecResult);
    const stepId = steps[idx]?.id;
    if (stepId === "whitebox") {
      navigateRoute(false, "whitebox", true);
    } else {
      navigateRoute(false, "twin", true);
    }
  };

  const handleRunSimConfig = async (cfg: {
    preset_id: string;
    n_steps: number;
    noise_level: number;
    confounder_strength: number;
    inject_regime_shift: boolean;
  }) => {
    const seq = ++loadSeqRef.current;
    const presetName = presets.find((p) => p.id === cfg.preset_id)?.name || cfg.preset_id;
    setIsStreaming(false);
    setLoadingLabel(`Generating ${cfg.n_steps} simulation steps & discovering causal DAG for ${presetName}…`);
    setLoading(true);
    setError(null);
    try {
      const res = await loadPreset({ ...cfg, options });
      if (seq === loadSeqRef.current) {
        applyNewAnalysis(res);
        navigateRoute(false, "twin", presenterActive);
      }
    } catch (e: any) {
      if (seq === loadSeqRef.current) {
        setError(e.message || "Simulation failed.");
      }
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const handleReanalyze = async (newOpts: AnalysisOptions) => {
    if (!analysis) return;
    const seq = ++loadSeqRef.current;
    setOptions(newOpts);
    setLoadingLabel(`Re-running causal discovery for ${analysis.overview.name}…`);
    setLoading(true);
    setError(null);
    try {
      const res = await reanalyzeDataset(analysis.overview.dataset_id, newOpts);
      if (seq === loadSeqRef.current) {
        applyNewAnalysis(res);
        navigateRoute(false, "twin", presenterActive);
      }
    } catch (e: any) {
      if (seq === loadSeqRef.current) {
        setError(e.message || "Re-analysis failed.");
      }
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const handleTriggerShock = async () => {
    if (!analysis) return;
    lastShockAtRef.current = Date.now();
    try {
      const tick = await advanceStreamTick(analysis.overview.dataset_id, true);
      setEmergingKeys(tick.emerging_edge_keys);
      setStreamBanner(
        tick.alert_message || "Live anomaly injected — causal graph updated on rolling window!"
      );
      setAnalysis((prev) =>
        prev
          ? {
              ...prev,
              causal_edges: tick.updated_edges,
              telemetry_sample: [...prev.telemetry_sample.slice(-205), ...tick.new_points],
              events: [...prev.events, ...tick.new_events],
              structural_health: tick.structural_health ?? prev.structural_health,
              overview: {
                ...prev.overview,
                rows: prev.overview.rows + tick.new_points.length,
                event_count: prev.overview.event_count + tick.new_events.length,
                current_failure_prob: tick.latest_failure_prob,
              },
            }
          : prev
      );
    } catch (e: any) {
      setError(e.message);
    }
  };

  const handleSelectBaselineStep = async (stepIdx: number) => {
    if (!analysis) return;
    try {
      const st = await fetchStateAtStep(analysis.overview.dataset_id, stepIdx);
      setBaselineIndex(st.step_index);
      setAnalysis((prev) =>
        prev
          ? {
              ...prev,
              incident_state: st.state,
              overview: { ...prev.overview, current_failure_prob: st.failure_prob },
              ...(st.root_cause_attribution ? { root_cause_attribution: st.root_cause_attribution } : {}),
              ...(st.sensitivity_curves ? { sensitivity_curves: st.sensitivity_curves } : {}),
              ...(st.structural_health ? { structural_health: st.structural_health } : {}),
            }
          : prev
      );
    } catch {
      // ignore invalid index
    }
  };

  return (
    <>
      <AnimatePresence mode="wait">
        {showLanding ? (
          <motion.div
            key="landing"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.25 }}
          >
            <LandingPage
              analysis={analysis}
              presets={presets}
              benchmarks={benchmarks}
              onEnterWorkbench={handleEnterWorkbench}
              onOpenGuide={handleLaunchTour}
            />
          </motion.div>
        ) : (
          <motion.div
            key="workbench"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.22 }}
            className="flex min-h-screen bg-[#0B0C0B] text-[#F4F4F0]"
          >
            <LeftRail
              activeTab={activeTab}
              onSelectTab={(tab) => navigateRoute(false, tab, presenterActive)}
              onGoHome={() => {
                setIsStreaming(false);
                setTourOpen(false);
                navigateRoute(true, "twin", false);
              }}
              onOpenGuide={handleLaunchTour}
              trapCount={
                analysis
                  ? analysis.baseline_vs_causal.filter((b) => Boolean(b.trap_warning)).length
                  : 0
              }
            />

            <div className="flex min-w-0 flex-1 flex-col">
              <HeaderBar
                presets={presets}
                activePresetId={activePresetId}
                overview={analysis?.overview || null}
                activeTab={activeTab}
                onSelectTab={(tab) => navigateRoute(false, tab, presenterActive)}
                onSelectPreset={handleSelectPreset}
                onOpenCustomTab={() => navigateRoute(false, "studio", presenterActive)}
                onGoHome={() => {
                  setIsStreaming(false);
                  setTourOpen(false);
                  navigateRoute(true, "twin", false);
                }}
                onOpenGuide={handleLaunchTour}
                presenterActive={presenterActive}
                onTogglePresenter={() => {
                  const next = !presenterActive;
                  if (next) {
                    setTourOpen(false);
                    setPresenterStep(0);
                  }
                  navigateRoute(false, next ? "twin" : activeTab, next);
                }}
                loading={loading}
              />

              <main
                className={
                  activeTab === "twin"
                    ? "relative mx-auto w-full max-w-[1520px] flex-1 px-4 py-2"
                    : "relative mx-auto w-full max-w-[1520px] flex-1 space-y-4 px-5 py-4 pb-24"
                }
              >
                {loading && analysis && (
                  <div className="fixed inset-0 z-40 flex items-center justify-center bg-[#0B0C0B]/85 px-4 backdrop-blur-sm">
                    <SixStageLoader label={loadingLabel} />
                  </div>
                )}
                {error && (
                  <div className="flex items-center justify-between rounded-md border border-rose-400/40 bg-[#1B1215] px-4 py-2.5 text-[12px] text-rose-200">
                    <div className="flex items-center gap-2">
                      <AlertCircle className="h-4 w-4 text-rose-400" />
                      <span>{error}</span>
                    </div>
                    <button onClick={() => setError(null)} className="underline">
                      Dismiss
                    </button>
                  </div>
                )}

                {streamBanner && (
                  <div className="flex items-center justify-between rounded-md border border-amber-400/40 bg-[#1A160D] px-4 py-2 text-[12px] text-amber-200">
                    <div className="flex items-center gap-2">
                      <Radio className="h-4 w-4 animate-pulse text-amber-400" />
                      <span>{streamBanner}</span>
                      {emergingKeys.length > 0 && (
                        <span className="font-mono text-amber-300">
                          Updated: {emergingKeys.join(", ")}
                        </span>
                      )}
                    </div>
                    <button onClick={() => setStreamBanner(null)} className="underline">
                      Close
                    </button>
                  </div>
                )}

                {loading && !analysis ? (
                  <div className="flex h-[68vh] items-center justify-center px-4">
                    <SixStageLoader label={loadingLabel} />
                  </div>
                ) : (
                analysis && (
                  <>
                    {activeTab === "twin" && (
                      <TwinWorkspace
                        analysis={analysis}
                        baselineIndex={baselineIndex}
                        emergingEdgeKeys={emergingKeys}
                        isStreaming={isStreaming}
                        onToggleStream={() => setIsStreaming((s) => !s)}
                        onTriggerShock={handleTriggerShock}
                        presenterActive={presenterActive}
                        presenterStep={presenterStep}
                        onSyncPresenterStep={setPresenterStep}
                        onRecUpdated={setActiveRecResult}
                      />
                    )}

                    {activeTab === "analytics" && (
                      <motion.div
                        initial={{ opacity: 0, y: 10 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.3 }}
                      >
                        <AnalyticsDashboard analysis={analysis} />
                      </motion.div>
                    )}

                    {activeTab === "studio" && (
                      <DataStudio
                        analysis={analysis}
                        activePresetId={activePresetId}
                        baselineIndex={baselineIndex}
                        onSelectBaselineIndex={(idx) => handleSelectBaselineStep(idx)}
                        onRunSimulationConfig={handleRunSimConfig}
                        onCustomAnalysisLoaded={(res) => {
                          applyNewAnalysis(res);
                          navigateRoute(false, "twin", presenterActive);
                        }}
                        options={options}
                        onReanalyzeOptions={handleReanalyze}
                        history={history}
                        onSelectHistoryPreset={(id) => handleSelectPreset(id)}
                      />
                    )}

                    {activeTab === "whitebox" && (
                      <WhiteBoxPipeline analysis={analysis} benchmarks={benchmarks} />
                    )}
                  </>
                )
              )}
              </main>
            </div>

            <PresenterOverlay
              active={presenterActive}
              stepIndex={presenterStep}
              analysis={analysis}
              recResult={activeRecResult}
              onSelectStep={handlePresenterStepChange}
              onClose={() => navigateRoute(false, activeTab, false)}
            />
          </motion.div>
        )}
      </AnimatePresence>

      <ProductTour
        open={tourOpen}
        stepIndex={tourStep}
        onChangeStep={setTourStep}
        onClose={() => {
          markTourSeen();
          setTourOpen(false);
        }}
      />
    </>
  );
}

export default App;
