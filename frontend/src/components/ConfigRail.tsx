import React from "react";
import {
  AlertTriangle,
  Check,
  Info,
  Loader2,
  Play,
  Sliders,
  Sparkles,
} from "lucide-react";
import type {
  AlgorithmSpec,
  ColumnWarning,
  DatasetProfile,
  HyperparamSpec,
  PrepConfig,
  TaskType,
  ValidationConfig,
} from "../types";

export type RailTab = "data" | "prep" | "train";

interface ConfigRailProps {
  activeTab: RailTab;
  onTabChange: (tab: RailTab) => void;
  dataset: DatasetProfile | null;
  targetColumn: string | null;
  onTargetChange: (col: string | null) => void;
  taskType: TaskType;
  canOverrideTask: boolean;
  allowedOverrideTasks: TaskType[];
  onTaskOverride: (task: TaskType) => void;
  targetWarnings: ColumnWarning[];
  prep: PrepConfig;
  onPrepChange: (next: PrepConfig) => void;
  validation: ValidationConfig;
  onValidationChange: (next: ValidationConfig) => void;
  algorithms: AlgorithmSpec[];
  compareMode: boolean;
  onCompareModeChange: (enabled: boolean) => void;
  selectedAlgorithms: string[];
  onSelectedAlgorithmsChange: (ids: string[]) => void;
  hyperparams: Record<string, Record<string, string | number | null>>;
  onHyperparamChange: (
    algoId: string,
    paramName: string,
    value: string | number | null
  ) => void;
  training: boolean;
  elapsedSeconds: number;
  onTrain: () => void;
}

const TASK_LABELS: Record<TaskType, string> = {
  regression: "Regression",
  binary_classification: "Binary Classification",
  multiclass_classification: "Multiclass Classification",
  clustering: "Unsupervised / Clustering",
};

export const ConfigRail: React.FC<ConfigRailProps> = ({
  activeTab,
  onTabChange,
  dataset,
  targetColumn,
  onTargetChange,
  taskType,
  canOverrideTask,
  allowedOverrideTasks,
  onTaskOverride,
  targetWarnings,
  prep,
  onPrepChange,
  validation,
  onValidationChange,
  algorithms,
  compareMode,
  onCompareModeChange,
  selectedAlgorithms,
  onSelectedAlgorithmsChange,
  hyperparams,
  onHyperparamChange,
  training,
  elapsedSeconds,
  onTrain,
}) => {
  const compatibleAlgos = algorithms.filter((a) => a.tasks.includes(taskType));
  const activeAlgoSpec = compatibleAlgos.find((a) => a.id === selectedAlgorithms[0]);
  const anyNeedsScaling = compatibleAlgos
    .filter((a) => selectedAlgorithms.includes(a.id))
    .some((a) => a.needs_scaling_hint);

  const availableFeatureCols = dataset
    ? dataset.columns.filter((c) => c.name !== targetColumn)
    : [];

  const hasHighCardinalitySelected = availableFeatureCols.some(
    (c) =>
      prep.selected_features.includes(c.name) &&
      c.warnings.some((w) => w.code === "high_cardinality")
  );

  const toggleFeature = (name: string) => {
    const exists = prep.selected_features.includes(name);
    const next = exists
      ? prep.selected_features.filter((f) => f !== name)
      : [...prep.selected_features, name];
    onPrepChange({ ...prep, selected_features: next });
  };

  const toggleAlgorithm = (algoId: string) => {
    if (!compareMode) {
      onSelectedAlgorithmsChange([algoId]);
      return;
    }
    if (selectedAlgorithms.includes(algoId)) {
      if (selectedAlgorithms.length > 1) {
        onSelectedAlgorithmsChange(selectedAlgorithms.filter((id) => id !== algoId));
      }
    } else if (selectedAlgorithms.length < 5) {
      onSelectedAlgorithmsChange([...selectedAlgorithms, algoId]);
    }
  };

  const renderHyperparamControl = (algoId: string, hp: HyperparamSpec) => {
    const currentVal = hyperparams[algoId]?.[hp.name] ?? hp.default;

    return (
      <div key={hp.name} className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <label className="text-[11px] font-medium text-[#F4F4F5]">{hp.label}</label>
          {hp.type === "int_or_none" && (
            <span className="text-[10px] font-mono text-[#5E606E]">empty = auto</span>
          )}
        </div>

        {hp.type === "select" ? (
          <select
            value={String(currentVal ?? hp.default)}
            onChange={(e) => onHyperparamChange(algoId, hp.name, e.target.value)}
            className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
          >
            {(hp.options ?? []).map((opt) => (
              <option key={String(opt)} value={String(opt)}>
                {String(opt)}
              </option>
            ))}
          </select>
        ) : (
          <input
            type="number"
            value={currentVal === null || currentVal === undefined ? "" : String(currentVal)}
            placeholder={hp.type === "int_or_none" ? "Unlimited" : undefined}
            min={hp.min ?? undefined}
            max={hp.max ?? undefined}
            step={hp.step ?? (hp.type === "float" ? 0.01 : 1)}
            onChange={(e) => {
              const raw = e.target.value;
              if (raw === "") {
                onHyperparamChange(algoId, hp.name, hp.type === "int_or_none" ? null : "");
              } else {
                const parsed = Number(raw);
                if (!Number.isNaN(parsed)) {
                  onHyperparamChange(algoId, hp.name, parsed);
                }
              }
            }}
            className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
          />
        )}
        <p className="text-[10px] text-[#5E606E] leading-snug">{hp.tooltip}</p>
      </div>
    );
  };

  const canTrain =
    Boolean(dataset) &&
    prep.selected_features.length > 0 &&
    selectedAlgorithms.length > 0 &&
    !training;

  return (
    <aside className="w-[340px] shrink-0 bg-[#0F1014] border-r border-[#1F2028] flex flex-col h-full">
      {/* Compact 3-Tab Switcher */}
      <div className="p-2.5 border-b border-[#1F2028]">
        <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#09090B] border border-[#1F2028]">
          {(
            [
              { id: "data", label: "1. Data" },
              { id: "prep", label: "2. Prep" },
              { id: "train", label: "3. Train" },
            ] as { id: RailTab; label: string }[]
          ).map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`py-1.5 rounded-md text-xs font-medium transition-colors ${
                  active
                    ? "bg-[#14151B] text-[#F4F4F5] border border-[#1F2028] shadow-sm"
                    : "text-[#8B8D98] hover:text-[#F4F4F5] border border-transparent"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Scrollable Tab Content */}
      <div className="flex-1 overflow-y-auto px-3.5 py-4 space-y-5">
        {!dataset ? (
          <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-4 text-xs text-[#8B8D98] leading-relaxed">
            Upload a CSV or choose a built-in sample dataset from the top bar to configure your
            pipeline.
          </div>
        ) : activeTab === "data" ? (
          <>
            {/* Target Selection */}
            <div className="space-y-2">
              <label className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Target Column (y)
              </label>
              <select
                value={targetColumn ?? "__NONE__"}
                onChange={(e) =>
                  onTargetChange(e.target.value === "__NONE__" ? null : e.target.value)
                }
                className="w-full h-9 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
              >
                <option value="__NONE__">None (Unsupervised)</option>
                {dataset.columns.map((col) => (
                  <option key={col.name} value={col.name}>
                    {col.name} ({col.inferred_type})
                  </option>
                ))}
              </select>
              <p className="text-[11px] text-[#5E606E]">
                Choose the column to predict, or leave as None for clustering / PCA.
              </p>
            </div>

            {/* Inferred Task Card */}
            <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-[#8B8D98]">Detected Task</span>
                <span className="inline-flex items-center gap-1 text-[11px] font-mono px-2 py-0.5 rounded bg-[#6366F1]/10 text-[#818CF8] border border-[#6366F1]/25">
                  <Sparkles className="w-3 h-3" />
                  {TASK_LABELS[taskType]}
                </span>
              </div>

              {canOverrideTask && allowedOverrideTasks.length > 1 && (
                <div className="pt-2 border-t border-[#1F2028] space-y-1.5">
                  <div className="text-[10px] uppercase tracking-wider text-[#5E606E]">
                    Manual Task Override
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {allowedOverrideTasks.map((t) => (
                      <button
                        key={t}
                        type="button"
                        onClick={() => onTaskOverride(t)}
                        className={`px-2 py-1 rounded text-[11px] font-medium border transition-colors ${
                          taskType === t
                            ? "bg-[#6366F1]/15 text-[#F4F4F5] border-[#6366F1]/40"
                            : "bg-[#09090B] text-[#8B8D98] border-[#1F2028] hover:text-[#F4F4F5]"
                        }`}
                      >
                        {TASK_LABELS[t]}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="text-[11px] text-[#5E606E]">
                {compatibleAlgos.length} compatible algorithms unlocked in{" "}
                <button
                  type="button"
                  onClick={() => onTabChange("train")}
                  className="text-[#818CF8] hover:underline"
                >
                  3. Train
                </button>
                .
              </div>
            </div>

            {/* Target Warnings */}
            {targetWarnings.map((w, i) => (
              <div
                key={`${w.code}-${i}`}
                className="rounded-lg bg-amber-500/5 border border-amber-500/25 p-3 space-y-1"
              >
                <div className="flex items-center gap-1.5 text-xs font-medium text-amber-400">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                  <span>{w.code}</span>
                </div>
                <p className="text-[11px] text-[#F4F4F5]/90">{w.message}</p>
                <p className="text-[11px] text-[#8B8D98]">{w.recommendation}</p>
              </div>
            ))}

            {/* Quick Summary */}
            <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-3 space-y-2 text-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Dataset Snapshot
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
                <div className="flex justify-between">
                  <span className="text-[#5E606E]">Rows</span>
                  <span>{dataset.row_count.toLocaleString()}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#5E606E]">Cols</span>
                  <span>{dataset.col_count}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#5E606E]">Features</span>
                  <span>{prep.selected_features.length}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#5E606E]">Dupes</span>
                  <span>{dataset.duplicate_rows}</span>
                </div>
              </div>
            </div>
          </>
        ) : activeTab === "prep" ? (
          <>
            {/* Feature Selection */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                  Features ({prep.selected_features.length}/{availableFeatureCols.length})
                </label>
                <div className="flex items-center gap-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() =>
                      onPrepChange({
                        ...prep,
                        selected_features: availableFeatureCols
                          .filter((c) => !c.recommended_drop)
                          .map((c) => c.name),
                      })
                    }
                    className="text-[#818CF8] hover:underline"
                  >
                    Recommended
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onPrepChange({
                        ...prep,
                        selected_features: availableFeatureCols.map((c) => c.name),
                      })
                    }
                    className="text-[#8B8D98] hover:text-[#F4F4F5]"
                  >
                    All
                  </button>
                </div>
              </div>

              <div className="rounded-lg bg-[#09090B] border border-[#1F2028] divide-y divide-[#1F2028] max-h-48 overflow-y-auto">
                {availableFeatureCols.map((col) => {
                  const checked = prep.selected_features.includes(col.name);
                  return (
                    <label
                      key={col.name}
                      className="flex items-center justify-between gap-2 px-2.5 py-2 hover:bg-[#14151B] cursor-pointer text-xs"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleFeature(col.name)}
                          className="rounded border-[#2E303C] bg-[#14151B] accent-[#6366F1]"
                        />
                        <span className="font-mono text-[11px] text-[#F4F4F5] truncate">
                          {col.name}
                        </span>
                      </div>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {col.recommended_drop && (
                          <span className="text-[9px] font-mono px-1 py-0.5 rounded bg-amber-500/10 text-amber-400">
                            drop?
                          </span>
                        )}
                        <span className="text-[10px] font-mono text-[#5E606E]">
                          {col.inferred_type.slice(0, 3)}
                        </span>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            {/* Missing Value Imputation */}
            <div className="space-y-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Missing Values (Fit on Train)
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[#8B8D98]">Numeric Imputation</label>
                <select
                  value={prep.numeric_imputation}
                  onChange={(e) =>
                    onPrepChange({
                      ...prep,
                      numeric_imputation: e.target.value as PrepConfig["numeric_imputation"],
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                >
                  <option value="median">Median (Robust default)</option>
                  <option value="mean">Mean</option>
                  <option value="constant_zero">Constant (0)</option>
                  <option value="drop_rows">Drop rows with missing</option>
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[#8B8D98]">Categorical Imputation</label>
                <select
                  value={prep.categorical_imputation}
                  onChange={(e) =>
                    onPrepChange({
                      ...prep,
                      categorical_imputation: e.target
                        .value as PrepConfig["categorical_imputation"],
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                >
                  <option value="most_frequent">Most Frequent</option>
                  <option value="constant_missing">Constant ("missing")</option>
                  <option value="drop_rows">Drop rows with missing</option>
                </select>
              </div>
            </div>

            {/* Encoding & Scaling */}
            <div className="space-y-3">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Encoding & Scaling
              </div>
              <div className="space-y-1">
                <label className="text-[11px] text-[#8B8D98]">Categorical Encoding</label>
                <select
                  value={prep.categorical_encoding}
                  onChange={(e) =>
                    onPrepChange({
                      ...prep,
                      categorical_encoding: e.target
                        .value as PrepConfig["categorical_encoding"],
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                >
                  <option value="one_hot">One-Hot (ignore unseen)</option>
                  <option value="ordinal">Ordinal (unknown → -1)</option>
                </select>
                {hasHighCardinalitySelected && prep.categorical_encoding === "one_hot" && (
                  <p className="text-[10px] text-amber-400">
                    High-cardinality column selected — Ordinal encoding avoids dimension explosion.
                  </p>
                )}
              </div>

              <div className="space-y-1">
                <label className="text-[11px] text-[#8B8D98]">Numeric Scaling</label>
                <select
                  value={prep.numeric_scaling}
                  onChange={(e) =>
                    onPrepChange({
                      ...prep,
                      numeric_scaling: e.target.value as PrepConfig["numeric_scaling"],
                    })
                  }
                  className="w-full h-8 px-2.5 rounded-md bg-[#09090B] border border-[#1F2028] text-xs text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
                >
                  <option value="standard">StandardScaler (z-score)</option>
                  <option value="minmax">MinMaxScaler ([0, 1])</option>
                  <option value="robust">RobustScaler (IQR)</option>
                  <option value="none">None</option>
                </select>
                <p className="text-[10px] text-[#5E606E] flex items-start gap-1">
                  <Info className="w-3 h-3 shrink-0 mt-0.5" />
                  <span>
                    {anyNeedsScaling
                      ? "Linear, SVM, KNN, and Clustering benefit strongly from scaling."
                      : "Tree ensembles don't require scaling, though it is safe to keep enabled."}
                  </span>
                </p>
              </div>
            </div>

            {/* Toggles */}
            <div className="space-y-2.5 pt-1">
              <label className="flex items-start gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={prep.clip_outliers}
                  onChange={(e) =>
                    onPrepChange({ ...prep, clip_outliers: e.target.checked })
                  }
                  className="mt-0.5 rounded accent-[#6366F1]"
                />
                <div className="text-xs">
                  <div className="text-[#F4F4F5]">IQR Outlier Clipping</div>
                  <div className="text-[10px] text-[#5E606E]">
                    Clips numeric outliers to 1.5×IQR bounds fit strictly on training rows.
                  </div>
                </div>
              </label>

              <label className="flex items-start gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={prep.drop_duplicates}
                  onChange={(e) =>
                    onPrepChange({ ...prep, drop_duplicates: e.target.checked })
                  }
                  className="mt-0.5 rounded accent-[#6366F1]"
                />
                <div className="text-xs">
                  <div className="text-[#F4F4F5]">Drop exact duplicate rows</div>
                  <div className="text-[10px] text-[#5E606E]">
                    Removes {dataset.duplicate_rows} duplicate rows prior to splitting.
                  </div>
                </div>
              </label>
            </div>
          </>
        ) : (
          <>
            {/* Mode Switcher */}
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Algorithm
              </span>
              <button
                type="button"
                onClick={() => onCompareModeChange(!compareMode)}
                className={`px-2 py-1 rounded-md text-[11px] font-medium border transition-colors ${
                  compareMode
                    ? "bg-[#6366F1]/15 text-[#818CF8] border-[#6366F1]/35"
                    : "bg-[#14151B] text-[#8B8D98] border-[#1F2028] hover:text-[#F4F4F5]"
                }`}
              >
                {compareMode ? `Compare (${selectedAlgorithms.length}/5)` : "Compare Models"}
              </button>
            </div>

            {/* Algorithm Selector List */}
            <div className="space-y-1.5">
              {compatibleAlgos.map((algo) => {
                const isSelected = selectedAlgorithms.includes(algo.id);
                return (
                  <button
                    key={algo.id}
                    type="button"
                    onClick={() => toggleAlgorithm(algo.id)}
                    className={`w-full text-left px-3 py-2 rounded-lg border transition-colors ${
                      isSelected
                        ? "bg-[#6366F1]/10 border-[#6366F1]/40 text-[#F4F4F5]"
                        : "bg-[#14151B] border-[#1F2028] text-[#8B8D98] hover:border-[#2E303C] hover:text-[#F4F4F5]"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium">{algo.name}</span>
                      <div className="flex items-center gap-1.5">
                        <span className="text-[10px] font-mono text-[#5E606E]">
                          {algo.family}
                        </span>
                        {isSelected && <Check className="w-3.5 h-3.5 text-[#818CF8]" />}
                      </div>
                    </div>
                    <p className="mt-0.5 text-[10px] text-[#5E606E] line-clamp-1">
                      {algo.description}
                    </p>
                  </button>
                );
              })}
            </div>

            {/* Contextual Hyperparameters (Single Mode) */}
            {!compareMode && activeAlgoSpec && activeAlgoSpec.hyperparams.length > 0 && (
              <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-3 space-y-3">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                  <Sliders className="w-3.5 h-3.5 text-[#6366F1]" />
                  <span>Hyperparameters</span>
                </div>
                {activeAlgoSpec.hyperparams.map((hp) =>
                  renderHyperparamControl(activeAlgoSpec.id, hp)
                )}
              </div>
            )}

            {/* Validation Settings */}
            <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-3 space-y-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#8B8D98]">
                Validation & Split
              </div>

              {taskType !== "clustering" && (
                <>
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-[#8B8D98]">Train / Test Split</span>
                      <span className="font-mono text-[#F4F4F5]">
                        {Math.round(validation.train_size * 100)}% /{" "}
                        {Math.round((1 - validation.train_size) * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={60}
                      max={90}
                      step={5}
                      value={Math.round(validation.train_size * 100)}
                      onChange={(e) =>
                        onValidationChange({
                          ...validation,
                          train_size: Number(e.target.value) / 100,
                        })
                      }
                      className="w-full strata-range"
                    />
                  </div>

                  {taskType !== "regression" && (
                    <label className="flex items-center justify-between text-xs cursor-pointer">
                      <span className="text-[#8B8D98]">Stratify target</span>
                      <input
                        type="checkbox"
                        checked={validation.stratify}
                        onChange={(e) =>
                          onValidationChange({
                            ...validation,
                            stratify: e.target.checked,
                          })
                        }
                        className="rounded accent-[#6366F1]"
                      />
                    </label>
                  )}

                  <div className="space-y-1.5">
                    <span className="text-xs text-[#8B8D98]">Cross-Validation Folds</span>
                    <div className="grid grid-cols-4 gap-1">
                      {([null, 3, 5, 10] as const).map((fold) => {
                        const active = validation.cv_folds === fold;
                        return (
                          <button
                            key={String(fold)}
                            type="button"
                            onClick={() =>
                              onValidationChange({ ...validation, cv_folds: fold })
                            }
                            className={`py-1 rounded text-xs font-mono border transition-colors ${
                              active
                                ? "bg-[#6366F1]/15 text-[#F4F4F5] border-[#6366F1]/40"
                                : "bg-[#09090B] text-[#8B8D98] border-[#1F2028] hover:text-[#F4F4F5]"
                            }`}
                          >
                            {fold === null ? "None" : `${fold}x`}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </>
              )}

              <div className="flex items-center justify-between gap-3">
                <label className="text-xs text-[#8B8D98]">Random Seed</label>
                <input
                  type="number"
                  min={0}
                  max={999999}
                  value={validation.random_seed}
                  onChange={(e) =>
                    onValidationChange({
                      ...validation,
                      random_seed: Math.max(0, Number(e.target.value) || 0),
                    })
                  }
                  className="w-24 h-7 px-2 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] text-right focus:outline-none focus:border-[#6366F1]"
                />
              </div>
            </div>
          </>
        )}
      </div>

      {/* Pinned Primary Action Button */}
      <div className="p-3 border-t border-[#1F2028] bg-[#0F1014]">
        <button
          type="button"
          disabled={!canTrain}
          onClick={onTrain}
          className="w-full h-10 rounded-lg bg-[#6366F1] hover:bg-[#5558E6] disabled:opacity-45 disabled:hover:bg-[#6366F1] text-white text-xs font-semibold tracking-wide flex items-center justify-center gap-2 transition-colors shadow-lg shadow-[#6366F1]/15"
        >
          {training ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span className="font-mono">Training… {elapsedSeconds.toFixed(1)}s</span>
            </>
          ) : (
            <>
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>
                {compareMode && selectedAlgorithms.length > 1
                  ? `Compare ${selectedAlgorithms.length} Models`
                  : "Train Model"}
              </span>
            </>
          )}
        </button>
      </div>
    </aside>
  );
};
