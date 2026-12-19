import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  BarChart3,
  Check,
  Code2,
  Copy,
  Download,
  Info,
  Loader2,
  Maximize2,
  Move,
  RotateCcw,
  Sparkles,
  Terminal,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { getModelDownloadUrl, predictWithModel } from "../api";
import type { PredictResponse, SingleModelResult, TrainResponse } from "../types";

interface ModelOutputViewProps {
  trainResult: TrainResponse;
}

const CLUSTER_COLORS = [
  "#818CF8",
  "#34D399",
  "#FBBF24",
  "#F472B6",
  "#38BDF8",
  "#C084FC",
  "#FB7185",
  "#2DD4BF",
];

function fmtMetric(val: number | null | undefined, suffix = "", digits = 4): string {
  if (val === null || val === undefined) return "—";
  if (Math.abs(val) >= 1000) {
    return `${val.toLocaleString(undefined, { maximumFractionDigits: 2 })}${suffix}`;
  }
  return `${val.toFixed(digits)}${suffix}`;
}

function formatAxisTick(value: number): string {
  if (typeof value !== "number" || Number.isNaN(value)) return String(value);
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(value / 1_000).toFixed(0)}k`;
  if (abs >= 1_000) return `${(value / 1_000).toFixed(1)}k`;
  if (abs > 0 && abs < 0.01) return value.toExponential(1);
  return Number(value.toFixed(2)).toString();
}

interface ChartViewport {
  zoom: number;
  panX: number;
  panY: number;
}

const DEFAULT_VIEWPORT: ChartViewport = { zoom: 1, panX: 0, panY: 0 };

function padDomain(minVal: number, maxVal: number, zoom = 1, pan = 0): [number, number] {
  const rawSpan = maxVal - minVal;
  const span = rawSpan > 0 ? rawSpan : Math.max(Math.abs(maxVal) * 0.2, 1);
  const baseSpan = span * 1.16; // ~8% breathing room on each side at 1x zoom
  const visibleHalf = baseSpan / (2 * zoom);
  const center = (minVal + maxVal) / 2 + pan * baseSpan;
  return [center - visibleHalf, center + visibleHalf];
}

interface DarkTooltipProps {
  active?: boolean;
  payload?: Array<{
    name?: string;
    value?: number | string;
    color?: string;
    dataKey?: string;
    payload?: Record<string, unknown>;
  }>;
  label?: string | number;
}

const DarkTooltip: React.FC<DarkTooltipProps> = ({ active, payload, label }) => {
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div className="rounded-lg bg-[#0F1014] border border-[#2A2C38] px-3 py-2 shadow-xl shadow-black/70 text-[11px] font-mono text-[#F4F4F5] space-y-1">
      {label !== undefined && label !== "" && (
        <div className="text-[#A1A1AA] border-b border-[#1F2028] pb-1 mb-1">{String(label)}</div>
      )}
      {payload.map((entry, idx) => {
        const displayVal =
          typeof entry.value === "number"
            ? entry.value.toLocaleString(undefined, { maximumFractionDigits: 4 })
            : String(entry.value ?? "—");
        return (
          <div key={idx} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-[#A1A1AA]">
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: entry.color || "#818CF8" }}
              />
              <span>{entry.name || entry.dataKey}</span>
            </span>
            <span className="text-[#F4F4F5] font-semibold">{displayVal}</span>
          </div>
        );
      })}
    </div>
  );
};

interface ChartCardProps {
  title: string;
  subtitle?: React.ReactNode;
  viewport?: ChartViewport;
  onViewportChange?: React.Dispatch<React.SetStateAction<ChartViewport>>;
  heightClass?: string;
  renderChart: (isFullscreen: boolean) => React.ReactNode;
}

const ChartCard: React.FC<ChartCardProps> = ({
  title,
  subtitle,
  viewport,
  onViewportChange,
  heightClass = "h-[340px]",
  renderChart,
}) => {
  const [fullscreen, setFullscreen] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const dragStateRef = useRef<{
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
    width: number;
    height: number;
    zoom: number;
  } | null>(null);

  useEffect(() => {
    if (!fullscreen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFullscreen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fullscreen]);

  const isInteractive = Boolean(viewport && onViewportChange);
  const isModified =
    Boolean(viewport) &&
    (viewport!.zoom !== 1 || viewport!.panX !== 0 || viewport!.panY !== 0);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!viewport || !onViewportChange || e.button !== 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    dragStateRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      origPanX: viewport.panX,
      origPanY: viewport.panY,
      width: Math.max(rect.width - 80, 100),
      height: Math.max(rect.height - 50, 100),
      zoom: viewport.zoom,
    };
    setIsDragging(true);
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || !onViewportChange) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    const nextPanX = drag.origPanX - dx / (drag.width * drag.zoom);
    const nextPanY = drag.origPanY + dy / (drag.height * drag.zoom);
    onViewportChange((prev) => ({ ...prev, panX: nextPanX, panY: nextPanY }));
  };

  const handlePointerEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragStateRef.current) return;
    dragStateRef.current = null;
    setIsDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const zoomIn = () =>
    onViewportChange?.((v) => ({ ...v, zoom: Math.min(6, +(v.zoom * 1.25).toFixed(2)) }));
  const zoomOut = () =>
    onViewportChange?.((v) => ({ ...v, zoom: Math.max(0.5, +(v.zoom / 1.25).toFixed(2)) }));
  const resetView = () => onViewportChange?.(DEFAULT_VIEWPORT);

  const controls = (isFs: boolean) => (
    <div className="flex items-center gap-1">
      {isInteractive && (
        <>
          <span
            className="hidden sm:inline-flex items-center gap-1 px-1.5 py-1 text-[10px] text-[#5E606E] select-none"
            title="Click and drag on the chart to pan"
          >
            <Move className="w-3 h-3" />
            Drag to pan
          </span>
          <button
            type="button"
            onClick={zoomOut}
            title="Zoom out"
            className="p-1.5 rounded bg-[#09090B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] hover:border-[#2E303C] transition-colors"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="px-1.5 font-mono text-[10px] text-[#8B8D98] min-w-[38px] text-center">
            {Math.round((viewport?.zoom ?? 1) * 100)}%
          </span>
          <button
            type="button"
            onClick={zoomIn}
            title="Zoom in"
            className="p-1.5 rounded bg-[#09090B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] hover:border-[#2E303C] transition-colors"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          {isModified && (
            <button
              type="button"
              onClick={resetView}
              title="Reset zoom & pan"
              className="p-1.5 rounded bg-[#09090B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] hover:border-[#2E303C] transition-colors"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </>
      )}
      <button
        type="button"
        onClick={() => setFullscreen(!isFs)}
        title={isFs ? "Exit fullscreen (Esc)" : "Expand fullscreen"}
        className="p-1.5 rounded bg-[#09090B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] hover:border-[#2E303C] transition-colors"
      >
        {isFs ? <X className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
      </button>
    </div>
  );

  const panSurfaceProps = isInteractive
    ? {
        onPointerDown: handlePointerDown,
        onPointerMove: handlePointerMove,
        onPointerUp: handlePointerEnd,
        onPointerCancel: handlePointerEnd,
      }
    : {};

  const panCursorClass = isInteractive
    ? isDragging
      ? "cursor-grabbing select-none"
      : "cursor-grab select-none"
    : "";

  return (
    <>
      <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-4 flex flex-col">
        <div className="flex items-center justify-between gap-2 mb-3">
          <div className="min-w-0">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5]">
              {title}
            </div>
            {subtitle && <div className="mt-0.5 text-[11px] text-[#8B8D98]">{subtitle}</div>}
          </div>
          {controls(false)}
        </div>
        <div
          {...panSurfaceProps}
          className={`${heightClass} w-full ${panCursorClass}`}
        >
          {renderChart(false)}
        </div>
      </div>

      {fullscreen && (
        <div
          className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm p-4 sm:p-8 flex items-center justify-center"
          onClick={() => setFullscreen(false)}
        >
          <div
            className="w-full h-full max-w-6xl max-h-[88vh] rounded-xl bg-[#0F1014] border border-[#2A2C38] shadow-2xl p-5 flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4 pb-3 mb-3 border-b border-[#1F2028]">
              <div>
                <h3 className="text-sm font-semibold uppercase tracking-wider text-[#F4F4F5]">
                  {title}
                </h3>
                {subtitle && <div className="mt-0.5 text-xs text-[#8B8D98]">{subtitle}</div>}
              </div>
              {controls(true)}
            </div>
            <div
              {...panSurfaceProps}
              className={`flex-1 min-h-0 w-full ${panCursorClass}`}
            >
              {renderChart(true)}
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export const ModelOutputView: React.FC<ModelOutputViewProps> = ({ trainResult }) => {
  const [activeModelId, setActiveModelId] = useState<string>(
    trainResult.results[0]?.model_id ?? ""
  );
  const [bottomTab, setBottomTab] = useState<"predict" | "code" | "download">("predict");
  const [copiedCode, setCopiedCode] = useState(false);

  // Per-chart zoom & pan viewports
  const [avpView, setAvpView] = useState<ChartViewport>(DEFAULT_VIEWPORT);
  const [resView, setResView] = useState<ChartViewport>(DEFAULT_VIEWPORT);
  const [clusterView, setClusterView] = useState<ChartViewport>(DEFAULT_VIEWPORT);

  // Prediction state
  const [featureValues, setFeatureValues] = useState<Record<string, string>>({});
  const [predicting, setPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState<PredictResponse | null>(null);
  const [predictionError, setPredictionError] = useState<string | null>(null);

  useEffect(() => {
    setActiveModelId(trainResult.results[0]?.model_id ?? "");
  }, [trainResult]);

  const activeResult: SingleModelResult | undefined = useMemo(
    () =>
      trainResult.results.find((r) => r.model_id === activeModelId) ??
      trainResult.results[0],
    [trainResult, activeModelId]
  );

  // Sync default prediction inputs & reset zoom when active model changes
  useEffect(() => {
    if (!activeResult) return;
    const defaults: Record<string, string> = {};
    for (const fi of activeResult.feature_inputs) {
      defaults[fi.name] = String(fi.default_value ?? "");
    }
    setFeatureValues(defaults);
    setPredictionResult(null);
    setPredictionError(null);
    setAvpView(DEFAULT_VIEWPORT);
    setResView(DEFAULT_VIEWPORT);
    setClusterView(DEFAULT_VIEWPORT);
  }, [activeResult?.model_id]);

  // Compute padded/zoomed/panned domains for residuals and clusters
  const residualDomains = useMemo(() => {
    const pts = activeResult?.regression_charts?.residuals_vs_predicted;
    if (!pts || pts.length === 0) return null;
    const xs = pts.map((p) => p.predicted);
    const ys = pts.map((p) => p.residual);
    return {
      x: padDomain(Math.min(...xs), Math.max(...xs), resView.zoom, resView.panX),
      y: padDomain(Math.min(...ys, 0), Math.max(...ys, 0), resView.zoom, resView.panY),
    };
  }, [activeResult?.regression_charts, resView]);

  const clusterDomains = useMemo(() => {
    const pts = activeResult?.clustering_charts?.scatter_2d;
    if (!pts || pts.length === 0) return null;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    return {
      x: padDomain(Math.min(...xs), Math.max(...xs), clusterView.zoom, clusterView.panX),
      y: padDomain(Math.min(...ys), Math.max(...ys), clusterView.zoom, clusterView.panY),
    };
  }, [activeResult?.clustering_charts, clusterView]);

  // Group clustering scatter points by cluster label for colored Scatter series
  const clusterGroups = useMemo(() => {
    if (!activeResult?.clustering_charts) return [];
    const map = new Map<string, { x: number; y: number }[]>();
    for (const pt of activeResult.clustering_charts.scatter_2d) {
      const list = map.get(pt.cluster) ?? [];
      list.push({ x: pt.x, y: pt.y });
      map.set(pt.cluster, list);
    }
    return Array.from(map.entries());
  }, [activeResult?.clustering_charts]);

  const cmMax = useMemo(() => {
    if (!activeResult?.classification_charts) return 1;
    let mx = 1;
    for (const row of activeResult.classification_charts.confusion_matrix) {
      for (const v of row) {
        if (v > mx) mx = v;
      }
    }
    return mx;
  }, [activeResult?.classification_charts]);

  if (!activeResult) return null;

  const isRegression = activeResult.task_type === "regression";
  const isClassification =
    activeResult.task_type === "binary_classification" ||
    activeResult.task_type === "multiclass_classification";
  const isClustering = activeResult.task_type === "clustering";

  const kpis = (() => {
    const m = activeResult.metrics;
    const cvText =
      m.cv_mean !== null && m.cv_mean !== undefined
        ? `${m.cv_mean.toFixed(3)} ± ${(m.cv_std ?? 0).toFixed(3)}`
        : "—";

    if (isRegression) {
      return [
        { label: "Test R²", value: fmtMetric(m.test_r2), highlight: true },
        { label: "RMSE", value: fmtMetric(m.rmse, "", 2) },
        { label: "MAE", value: fmtMetric(m.mae, "", 2) },
        { label: "MAPE", value: fmtMetric(m.mape, "%", 2) },
        { label: "Train R²", value: fmtMetric(m.train_r2) },
        { label: "CV Mean ± Std", value: cvText },
        { label: "Train Time", value: `${activeResult.train_time_ms.toFixed(0)} ms` },
      ];
    }
    if (isClassification) {
      return [
        { label: "Test Accuracy", value: fmtMetric(m.test_accuracy), highlight: true },
        { label: "F1 Score", value: fmtMetric(m.f1), highlight: true },
        { label: "Precision", value: fmtMetric(m.precision) },
        { label: "Recall", value: fmtMetric(m.recall) },
        { label: "ROC-AUC", value: fmtMetric(m.roc_auc) },
        { label: "Train Acc", value: fmtMetric(m.train_accuracy) },
        { label: "CV Mean ± Std", value: cvText },
        { label: "Train Time", value: `${activeResult.train_time_ms.toFixed(0)} ms` },
      ];
    }
    if (activeResult.algorithm_id === "pca") {
      return [
        {
          label: "Explained Variance",
          value: fmtMetric((m.explained_variance ?? 0) * 100, "%", 2),
          highlight: true,
        },
        { label: "PC1 Variance", value: fmtMetric((m.pc1_variance ?? 0) * 100, "%", 2) },
        { label: "PC2 Variance", value: fmtMetric((m.pc2_variance ?? 0) * 100, "%", 2) },
        { label: "Components", value: `${Math.round(m.n_components ?? 2)}` },
        { label: "Train Time", value: `${activeResult.train_time_ms.toFixed(0)} ms` },
      ];
    }
    return [
      { label: "Silhouette Score", value: fmtMetric(m.silhouette_score), highlight: true },
      { label: "Davies-Bouldin", value: fmtMetric(m.davies_bouldin) },
      { label: "Clusters", value: `${Math.round(m.n_clusters ?? 0)}` },
      { label: "Noise Points", value: `${Math.round(m.noise_points ?? 0)}` },
      { label: "Train Time", value: `${activeResult.train_time_ms.toFixed(0)} ms` },
    ];
  })();

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    setPredicting(true);
    setPredictionError(null);
    try {
      const payload: Record<string, string | number | null> = {};
      for (const fi of activeResult.feature_inputs) {
        const raw = featureValues[fi.name] ?? "";
        if (fi.kind === "numeric") {
          payload[fi.name] = raw === "" ? null : Number(raw);
        } else {
          payload[fi.name] = raw === "" ? null : raw;
        }
      }
      const res = await predictWithModel(activeResult.model_id, payload);
      setPredictionResult(res);
    } catch (err) {
      setPredictionError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setPredicting(false);
    }
  };

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(activeResult.python_code);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  const avpDomains = activeResult.regression_charts
    ? {
        x: padDomain(
          activeResult.regression_charts.min_val,
          activeResult.regression_charts.max_val,
          avpView.zoom,
          avpView.panX
        ),
        y: padDomain(
          activeResult.regression_charts.min_val,
          activeResult.regression_charts.max_val,
          avpView.zoom,
          avpView.panY
        ),
      }
    : undefined;

  return (
    <div className="space-y-6 pb-12">
      {/* Multi-Model Leaderboard & Comparison Chart */}
      {trainResult.compare_mode && trainResult.leaderboard.length > 1 && (
        <section className="grid grid-cols-1 xl:grid-cols-5 gap-4">
          <div className="xl:col-span-3 rounded-lg bg-[#14151B] border border-[#1F2028] overflow-hidden">
            <div className="px-4 py-3 border-b border-[#1F2028] flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Award className="w-4 h-4 text-[#6366F1]" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5]">
                  Model Comparison Leaderboard
                </h2>
              </div>
              <span className="text-[11px] text-[#5E606E]">Click a row to inspect diagnostics</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#1F2028] bg-[#0F1014]/60 text-[11px] text-[#8B8D98]">
                    <th className="py-2 px-3">Rank</th>
                    <th className="py-2 px-3">Algorithm</th>
                    <th className="py-2 px-3 text-right">
                      {trainResult.leaderboard[0].primary_metric_name}
                    </th>
                    <th className="py-2 px-3 text-right">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2028]">
                  {trainResult.leaderboard.map((entry) => {
                    const selected = entry.model_id === activeResult.model_id;
                    return (
                      <tr
                        key={entry.model_id}
                        onClick={() => setActiveModelId(entry.model_id)}
                        className={`cursor-pointer transition-colors ${
                          selected ? "bg-[#6366F1]/12" : "hover:bg-[#1A1B23]"
                        }`}
                      >
                        <td className="py-2.5 px-3 font-mono">
                          <span
                            className={`inline-flex items-center justify-center w-5 h-5 rounded text-[11px] ${
                              entry.rank === 1
                                ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                                : "bg-[#0F1014] text-[#8B8D98] border border-[#1F2028]"
                            }`}
                          >
                            {entry.rank}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-medium text-[#F4F4F5]">
                          {entry.algorithm_name}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-[#F4F4F5]">
                          {fmtMetric(entry.primary_metric_value)}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-[#8B8D98]">
                          {entry.train_time_ms.toFixed(0)} ms
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="xl:col-span-2">
            <ChartCard
              title={`${trainResult.leaderboard[0].primary_metric_name} Comparison`}
              heightClass="h-[220px]"
              renderChart={() => (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={trainResult.leaderboard.map((e) => ({
                      name: e.algorithm_name.replace(/ Regressor| Classifier| Clustering/g, ""),
                      score: e.primary_metric_value ?? 0,
                    }))}
                    margin={{ top: 12, right: 16, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: "#A1A1AA", fontSize: 11 }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                    />
                    <YAxis
                      tickFormatter={formatAxisTick}
                      tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                    />
                    <Tooltip content={<DarkTooltip />} cursor={{ fill: "rgba(99,102,241,0.08)" }} />
                    <Bar dataKey="score" name="Score" radius={[4, 4, 0, 0]}>
                      {trainResult.leaderboard.map((e) => (
                        <Cell
                          key={e.model_id}
                          fill={e.rank === 1 ? "#10B981" : "#818CF8"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              )}
            />
          </div>
        </section>
      )}

      {/* Active Model Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <h2 className="text-base font-semibold text-[#F4F4F5]">
            {activeResult.algorithm_name}
          </h2>
          <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-[#14151B] border border-[#1F2028] text-[#8B8D98]">
            {activeResult.model_id}
          </span>
        </div>
        <div className="font-mono text-[11px] text-[#8B8D98]">
          {isClustering
            ? `${activeResult.rows_used.toLocaleString()} rows clustered`
            : `${activeResult.train_rows.toLocaleString()} train · ${activeResult.test_rows.toLocaleString()} test`}
        </div>
      </div>

      {/* Top KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-2.5">
        {kpis.map((kpi) => (
          <div
            key={kpi.label}
            className={`rounded-lg px-3 py-2.5 border ${
              kpi.highlight
                ? "bg-[#6366F1]/8 border-[#6366F1]/30"
                : "bg-[#14151B] border-[#1F2028]"
            }`}
          >
            <div className="text-[11px] text-[#8B8D98] truncate">{kpi.label}</div>
            <div className="mt-1 font-mono text-sm font-semibold text-[#F4F4F5] truncate">
              {kpi.value}
            </div>
          </div>
        ))}
      </div>

      {/* Overfitting Banner & Notes */}
      {activeResult.overfitting_warning && (
        <div className="rounded-lg bg-amber-500/8 border border-amber-500/30 px-4 py-3 flex items-start gap-2.5 text-xs text-amber-200">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <span>{activeResult.overfitting_warning}</span>
        </div>
      )}

      {activeResult.notes.length > 0 && (
        <div className="rounded-lg bg-[#14151B] border border-[#1F2028] px-4 py-2.5 space-y-1">
          {activeResult.notes.map((n, i) => (
            <div key={i} className="flex items-start gap-2 text-xs text-[#8B8D98]">
              <Info className="w-3.5 h-3.5 text-[#6366F1] shrink-0 mt-0.5" />
              <span>{n}</span>
            </div>
          ))}
        </div>
      )}

      {/* Diagnostic Visualizations */}
      {isRegression && activeResult.regression_charts && avpDomains && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {/* Actual vs Predicted */}
          <ChartCard
            title="Actual vs. Predicted (Test Set)"
            subtitle="Dashed line = ideal 1:1 prediction"
            viewport={avpView}
            onViewportChange={setAvpView}
            renderChart={(isFs) => (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 18, right: 24, bottom: 26, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" />
                  <XAxis
                    type="number"
                    dataKey="actual"
                    name="Actual"
                    domain={avpDomains.x}
                    allowDataOverflow
                    tickFormatter={formatAxisTick}
                    tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                    axisLine={{ stroke: "#2A2C38" }}
                    tickLine={false}
                    label={{
                      value: "Actual",
                      position: "insideBottom",
                      offset: -14,
                      fill: "#8B8D98",
                      fontSize: 11,
                    }}
                  />
                  <YAxis
                    type="number"
                    dataKey="predicted"
                    name="Predicted"
                    domain={avpDomains.y}
                    allowDataOverflow
                    tickFormatter={formatAxisTick}
                    tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                    axisLine={{ stroke: "#2A2C38" }}
                    tickLine={false}
                    width={56}
                    label={{
                      value: "Predicted",
                      angle: -90,
                      position: "insideLeft",
                      fill: "#8B8D98",
                      fontSize: 11,
                    }}
                  />
                  <ZAxis range={isFs ? [56, 56] : [36, 36]} />
                  <Tooltip
                    content={<DarkTooltip />}
                    cursor={{ stroke: "#5E606E", strokeDasharray: "3 3" }}
                  />
                  <ReferenceLine
                    segment={[
                      {
                        x: activeResult.regression_charts!.min_val,
                        y: activeResult.regression_charts!.min_val,
                      },
                      {
                        x: activeResult.regression_charts!.max_val,
                        y: activeResult.regression_charts!.max_val,
                      },
                    ]}
                    stroke="#10B981"
                    strokeDasharray="5 5"
                    strokeWidth={1.75}
                  />
                  <Scatter
                    name="Test Point"
                    data={activeResult.regression_charts!.actual_vs_predicted}
                    fill="#818CF8"
                    stroke="#C7D2FE"
                    strokeWidth={0.75}
                    fillOpacity={0.85}
                  />
                </ScatterChart>
              </ResponsiveContainer>
            )}
          />

          {/* Residuals vs Predicted */}
          <ChartCard
            title="Residuals vs. Predicted"
            subtitle="Centered around zero indicates unbiased errors"
            viewport={resView}
            onViewportChange={setResView}
            renderChart={(isFs) => (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 18, right: 24, bottom: 26, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" />
                  <XAxis
                    type="number"
                    dataKey="predicted"
                    name="Predicted"
                    domain={residualDomains?.x}
                    allowDataOverflow
                    tickFormatter={formatAxisTick}
                    tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                    axisLine={{ stroke: "#2A2C38" }}
                    tickLine={false}
                    label={{
                      value: "Predicted",
                      position: "insideBottom",
                      offset: -14,
                      fill: "#8B8D98",
                      fontSize: 11,
                    }}
                  />
                  <YAxis
                    type="number"
                    dataKey="residual"
                    name="Residual"
                    domain={residualDomains?.y}
                    allowDataOverflow
                    tickFormatter={formatAxisTick}
                    tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                    axisLine={{ stroke: "#2A2C38" }}
                    tickLine={false}
                    width={56}
                    label={{
                      value: "Residual",
                      angle: -90,
                      position: "insideLeft",
                      fill: "#8B8D98",
                      fontSize: 11,
                    }}
                  />
                  <ZAxis range={isFs ? [56, 56] : [36, 36]} />
                  <Tooltip
                    content={<DarkTooltip />}
                    cursor={{ stroke: "#5E606E", strokeDasharray: "3 3" }}
                  />
                  <ReferenceLine y={0} stroke="#F59E0B" strokeDasharray="5 5" strokeWidth={1.75} />
                  <Scatter
                    name="Residual"
                    data={activeResult.regression_charts!.residuals_vs_predicted}
                    fill="#38BDF8"
                    stroke="#BAE6FD"
                    strokeWidth={0.75}
                    fillOpacity={0.85}
                  />
                </ScatterChart>
              </ResponsiveContainer>
            )}
          />
        </div>
      )}

      {isClassification && activeResult.classification_charts && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {/* Confusion Matrix Heatmap */}
          <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5]">
                Confusion Matrix
              </div>
              <span className="text-[10px] font-mono text-[#5E606E]">Rows: Actual · Cols: Pred</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse font-mono text-xs">
                <thead>
                  <tr>
                    <th className="p-2 text-[10px] text-[#5E606E] text-left">Actual \ Pred</th>
                    {activeResult.classification_charts.labels.map((lbl) => (
                      <th key={lbl} className="p-2 text-[11px] text-[#8B8D98] text-center">
                        {lbl}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {activeResult.classification_charts.confusion_matrix.map((row, rIdx) => (
                    <tr key={rIdx}>
                      <td className="p-2 text-[11px] text-[#8B8D98] font-medium">
                        {activeResult.classification_charts!.labels[rIdx]}
                      </td>
                      {row.map((val, cIdx) => {
                        const intensity = val / cmMax;
                        const isDiag = rIdx === cIdx;
                        const bg = isDiag
                          ? `rgba(99, 102, 241, ${0.12 + intensity * 0.55})`
                          : `rgba(244, 63, 94, ${val > 0 ? 0.1 + intensity * 0.45 : 0.03})`;
                        return (
                          <td
                            key={cIdx}
                            style={{ backgroundColor: bg }}
                            className="p-3 text-center border border-[#1F2028] text-[#F4F4F5] font-semibold"
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Per-Class Classification Report */}
            <div className="pt-2 border-t border-[#1F2028]">
              <div className="text-[11px] font-medium text-[#8B8D98] mb-2">
                Classification Report
              </div>
              <table className="w-full text-left font-mono text-[11px]">
                <thead>
                  <tr className="text-[#5E606E] border-b border-[#1F2028]">
                    <th className="py-1.5">Class</th>
                    <th className="py-1.5 text-right">Prec</th>
                    <th className="py-1.5 text-right">Rec</th>
                    <th className="py-1.5 text-right">F1</th>
                    <th className="py-1.5 text-right">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2028]">
                  {activeResult.classification_charts.classification_report.map((row) => (
                    <tr key={row.label}>
                      <td className="py-1.5 text-[#F4F4F5]">{row.label}</td>
                      <td className="py-1.5 text-right text-[#8B8D98]">{row.precision.toFixed(3)}</td>
                      <td className="py-1.5 text-right text-[#8B8D98]">{row.recall.toFixed(3)}</td>
                      <td className="py-1.5 text-right text-[#F4F4F5]">{row.f1.toFixed(3)}</td>
                      <td className="py-1.5 text-right text-[#5E606E]">{row.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* ROC Curve */}
          <ChartCard
            title="ROC Curve"
            subtitle={
              activeResult.classification_charts.roc_curve ? (
                <span className="font-mono text-emerald-400">
                  AUC = {activeResult.classification_charts.roc_curve.auc.toFixed(4)}
                </span>
              ) : undefined
            }
            renderChart={() =>
              activeResult.classification_charts?.roc_curve ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={activeResult.classification_charts.roc_curve.points}
                    margin={{ top: 14, right: 24, bottom: 24, left: 6 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" />
                    <XAxis
                      type="number"
                      dataKey="fpr"
                      domain={[0, 1]}
                      tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                      label={{
                        value: "False Positive Rate",
                        position: "insideBottom",
                        offset: -14,
                        fill: "#8B8D98",
                        fontSize: 11,
                      }}
                    />
                    <YAxis
                      type="number"
                      domain={[0, 1]}
                      tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                      label={{
                        value: "True Positive Rate",
                        angle: -90,
                        position: "insideLeft",
                        fill: "#8B8D98",
                        fontSize: 11,
                      }}
                    />
                    <Tooltip content={<DarkTooltip />} />
                    <ReferenceLine
                      segment={[
                        { x: 0, y: 0 },
                        { x: 1, y: 1 },
                      ]}
                      stroke="#5E606E"
                      strokeDasharray="4 4"
                    />
                    <Line
                      type="monotone"
                      dataKey="tpr"
                      stroke="#818CF8"
                      strokeWidth={2.25}
                      dot={false}
                      name="TPR"
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center text-xs text-[#5E606E]">
                  ROC curve unavailable for this model or split.
                </div>
              )
            }
          />
        </div>
      )}

      {isClustering && activeResult.clustering_charts && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
          <div className="xl:col-span-2">
            <ChartCard
              title="2D PCA Cluster Projection"
              subtitle={`${activeResult.clustering_charts.x_label} vs ${activeResult.clustering_charts.y_label}`}
              viewport={clusterView}
              onViewportChange={setClusterView}
              renderChart={(isFs) => (
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 16, right: 24, bottom: 24, left: 6 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" />
                    <XAxis
                      type="number"
                      dataKey="x"
                      name={activeResult.clustering_charts!.x_label}
                      domain={clusterDomains?.x}
                      allowDataOverflow
                      tickFormatter={formatAxisTick}
                      tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                    />
                    <YAxis
                      type="number"
                      dataKey="y"
                      name={activeResult.clustering_charts!.y_label}
                      domain={clusterDomains?.y}
                      allowDataOverflow
                      tickFormatter={formatAxisTick}
                      tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                      axisLine={{ stroke: "#2A2C38" }}
                      tickLine={false}
                    />
                    <ZAxis range={isFs ? [56, 56] : [36, 36]} />
                    <Tooltip
                      content={<DarkTooltip />}
                      cursor={{ stroke: "#5E606E", strokeDasharray: "3 3" }}
                    />
                    {clusterGroups.map(([label, pts], idx) => (
                      <Scatter
                        key={label}
                        name={label}
                        data={pts}
                        fill={
                          label === "Noise"
                            ? "#71717A"
                            : CLUSTER_COLORS[idx % CLUSTER_COLORS.length]
                        }
                        fillOpacity={0.88}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              )}
            />
          </div>

          <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-4">
            <div className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5] mb-3">
              {activeResult.algorithm_id === "pca"
                ? "Component Variance"
                : "Cluster Distribution"}
            </div>
            <div className="space-y-2.5">
              {activeResult.clustering_charts.cluster_distribution.map((row, idx) => (
                <div key={row.cluster} className="space-y-1">
                  <div className="flex items-center justify-between text-xs font-mono">
                    <span className="flex items-center gap-2 text-[#F4F4F5]">
                      <span
                        className="w-2.5 h-2.5 rounded-full"
                        style={{
                          backgroundColor:
                            row.cluster === "Noise"
                              ? "#71717A"
                              : CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
                        }}
                      />
                      {row.cluster}
                    </span>
                    <span className="text-[#8B8D98]">
                      {activeResult.algorithm_id === "pca"
                        ? `${row.pct}%`
                        : `${row.count} (${row.pct}%)`}
                    </span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[#09090B] overflow-hidden">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.min(100, row.pct)}%`,
                        backgroundColor:
                          row.cluster === "Noise"
                            ? "#71717A"
                            : CLUSTER_COLORS[idx % CLUSTER_COLORS.length],
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Feature Importance / Coefficients */}
      {activeResult.feature_importance.length > 0 && (
        <ChartCard
          title="Top Feature Drivers"
          subtitle={
            activeResult.importance_method ? (
              <span className="inline-flex items-center gap-1.5 font-mono">
                <BarChart3 className="w-3.5 h-3.5 text-[#6366F1]" />
                {activeResult.importance_method}
              </span>
            ) : undefined
          }
          heightClass="h-[320px]"
          renderChart={() => (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={activeResult.feature_importance}
                layout="vertical"
                margin={{ top: 8, right: 24, left: 16, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1F2028" horizontal={false} />
                <XAxis
                  type="number"
                  tickFormatter={formatAxisTick}
                  tick={{ fill: "#A1A1AA", fontSize: 11, fontFamily: "JetBrains Mono" }}
                  axisLine={{ stroke: "#2A2C38" }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={150}
                  tick={{ fill: "#F4F4F5", fontSize: 11, fontFamily: "JetBrains Mono" }}
                  axisLine={{ stroke: "#2A2C38" }}
                  tickLine={false}
                />
                <Tooltip content={<DarkTooltip />} cursor={{ fill: "rgba(99,102,241,0.08)" }} />
                <Bar dataKey="importance" name="Importance" radius={[0, 4, 4, 0]}>
                  {activeResult.feature_importance.map((item) => (
                    <Cell
                      key={item.feature}
                      fill={
                        item.direction === "negative"
                          ? "#F43F5E"
                          : item.direction === "positive"
                          ? "#10B981"
                          : "#818CF8"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        />
      )}

      {/* Actionable Bottom Tabs */}
      <section className="rounded-lg bg-[#14151B] border border-[#1F2028] overflow-hidden">
        <div className="px-3 pt-2.5 border-b border-[#1F2028] flex items-center gap-1">
          {[
            { id: "predict", label: "Test Prediction", icon: Sparkles },
            { id: "code", label: "Export Python Code", icon: Code2 },
            { id: "download", label: "Download Pipeline", icon: Download },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = bottomTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setBottomTab(tab.id as typeof bottomTab)}
                className={`flex items-center gap-1.5 px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
                  active
                    ? "border-[#6366F1] text-[#F4F4F5]"
                    : "border-transparent text-[#8B8D98] hover:text-[#F4F4F5]"
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <div className="p-4">
          {bottomTab === "predict" && (
            <form onSubmit={handlePredict} className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {activeResult.feature_inputs.map((fi) => (
                  <div key={fi.name} className="space-y-1">
                    <label className="text-[11px] font-mono text-[#8B8D98] block truncate">
                      {fi.name}
                    </label>
                    {fi.kind === "categorical" && fi.options && fi.options.length > 0 ? (
                      <select
                        value={featureValues[fi.name] ?? ""}
                        onChange={(e) =>
                          setFeatureValues((prev) => ({
                            ...prev,
                            [fi.name]: e.target.value,
                          }))
                        }
                        className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                      >
                        {fi.options.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type={fi.kind === "numeric" ? "number" : "text"}
                        step="any"
                        value={featureValues[fi.name] ?? ""}
                        onChange={(e) =>
                          setFeatureValues((prev) => ({
                            ...prev,
                            [fi.name]: e.target.value,
                          }))
                        }
                        className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                      />
                    )}
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="submit"
                  disabled={predicting}
                  className="px-4 h-8 rounded-md bg-[#6366F1] hover:bg-[#5558E6] text-white text-xs font-medium inline-flex items-center gap-1.5 transition-colors disabled:opacity-50"
                >
                  {predicting ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Terminal className="w-3.5 h-3.5" />
                  )}
                  <span>Run Prediction</span>
                </button>

                {predictionError && (
                  <span className="text-xs text-rose-400">{predictionError}</span>
                )}
              </div>

              {predictionResult && (
                <div className="rounded-lg bg-[#09090B] border border-[#1F2028] p-3.5 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] uppercase tracking-wider text-[#8B8D98]">
                      Predicted Output
                    </span>
                    <span className="font-mono text-base font-semibold text-emerald-400">
                      {typeof predictionResult.prediction === "object"
                        ? JSON.stringify(predictionResult.prediction)
                        : String(predictionResult.prediction)}
                    </span>
                  </div>

                  {predictionResult.probabilities && (
                    <div className="space-y-1.5 pt-2 border-t border-[#1F2028]">
                      <div className="text-[10px] uppercase tracking-wider text-[#5E606E]">
                        Class Probabilities
                      </div>
                      {Object.entries(predictionResult.probabilities).map(([cls, prob]) => (
                        <div key={cls} className="space-y-1">
                          <div className="flex justify-between font-mono text-[11px]">
                            <span className="text-[#F4F4F5]">{cls}</span>
                            <span className="text-[#8B8D98]">{(prob * 100).toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 rounded-full bg-[#14151B] overflow-hidden">
                            <div
                              className="h-full rounded-full bg-[#6366F1]"
                              style={{ width: `${Math.min(100, prob * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </form>
          )}

          {bottomTab === "code" && (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[#8B8D98]">
                  Standalone reproducible scikit-learn script
                </span>
                <button
                  type="button"
                  onClick={handleCopyCode}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#09090B] border border-[#1F2028] hover:border-[#2E303C] text-xs text-[#F4F4F5] transition-colors"
                >
                  {copiedCode ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5 text-[#8B8D98]" />
                      <span>Copy Python</span>
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 rounded-lg bg-[#09090B] border border-[#1F2028] overflow-x-auto font-mono text-[11px] leading-relaxed text-[#F4F4F5]/90 max-h-[380px]">
                <code>{activeResult.python_code}</code>
              </pre>
            </div>
          )}

          {bottomTab === "download" && (
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-lg bg-[#09090B] border border-[#1F2028] p-4">
              <div className="space-y-1">
                <div className="text-xs font-medium text-[#F4F4F5]">
                  Fitted scikit-learn Pipeline (.joblib)
                </div>
                <p className="text-[11px] text-[#8B8D98]">
                  Includes the complete leak-free ColumnTransformer (imputers, scalers, encoders)
                  and trained {activeResult.algorithm_name}. Load locally with{" "}
                  <code className="font-mono text-[#F4F4F5]">joblib.load(...)</code>.
                </p>
              </div>
              <a
                href={getModelDownloadUrl(activeResult.model_id)}
                download
                className="shrink-0 inline-flex items-center justify-center gap-2 px-4 h-9 rounded-md bg-[#6366F1] hover:bg-[#5558E6] text-white text-xs font-medium transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .joblib</span>
              </a>
            </div>
          )}
        </div>
      </section>
    </div>
  );
};
