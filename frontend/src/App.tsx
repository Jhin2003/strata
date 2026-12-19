import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, BarChart2, Database, FileSpreadsheet, UploadCloud } from "lucide-react";
import {
  fetchAlgorithms,
  fetchSamples,
  inferTask,
  loadSampleDataset,
  trainModels,
  uploadCsvDataset,
} from "./api";
import { ConfigRail, type RailTab } from "./components/ConfigRail";
import { CsvExplorerView } from "./components/CsvExplorerView";
import { DatasetProfileView } from "./components/DatasetProfileView";
import { ModelOutputView } from "./components/ModelOutputView";
import { TopBar } from "./components/TopBar";
import type {
  AlgorithmSpec,
  ColumnWarning,
  DatasetProfile,
  PrepConfig,
  SampleDatasetInfo,
  TaskType,
  TrainResponse,
  ValidationConfig,
} from "./types";

const DEFAULT_PREP: PrepConfig = {
  selected_features: [],
  numeric_imputation: "median",
  categorical_imputation: "most_frequent",
  categorical_encoding: "one_hot",
  numeric_scaling: "standard",
  clip_outliers: false,
  drop_duplicates: false,
};

const DEFAULT_VALIDATION: ValidationConfig = {
  train_size: 0.8,
  stratify: true,
  cv_folds: null,
  random_seed: 42,
};

export function App() {
  const [samples, setSamples] = useState<SampleDatasetInfo[]>([]);
  const [algorithms, setAlgorithms] = useState<AlgorithmSpec[]>([]);
  const [dataset, setDataset] = useState<DatasetProfile | null>(null);
  const [loadingDataset, setLoadingDataset] = useState(false);

  const [railTab, setRailTab] = useState<RailTab>("data");
  const [canvasView, setCanvasView] = useState<"profile" | "csv" | "output">("profile");

  const [targetColumn, setTargetColumn] = useState<string | null>(null);
  const [taskType, setTaskType] = useState<TaskType>("clustering");
  const [canOverrideTask, setCanOverrideTask] = useState(false);
  const [allowedOverrideTasks, setAllowedOverrideTasks] = useState<TaskType[]>([]);
  const [targetWarnings, setTargetWarnings] = useState<ColumnWarning[]>([]);

  const [prep, setPrep] = useState<PrepConfig>(DEFAULT_PREP);
  const [validation, setValidation] = useState<ValidationConfig>(DEFAULT_VALIDATION);
  const [compareMode, setCompareMode] = useState(false);
  const [selectedAlgorithms, setSelectedAlgorithms] = useState<string[]>([]);
  const [hyperparams, setHyperparams] = useState<
    Record<string, Record<string, string | number | null>>
  >({});

  const [training, setTraining] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [trainResult, setTrainResult] = useState<TrainResponse | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const pickDefaultAlgorithms = useCallback(
    (task: TaskType, allAlgos: AlgorithmSpec[], isCompare: boolean) => {
      const compatible = allAlgos.filter((a) => a.tasks.includes(task));
      if (compatible.length === 0) return [];
      const preferredOrder: Record<TaskType, string[]> = {
        regression: ["random_forest_reg", "hist_gb_reg", "ridge"],
        binary_classification: ["random_forest_clf", "logistic_regression", "hist_gb_clf"],
        multiclass_classification: ["random_forest_clf", "hist_gb_clf", "logistic_regression"],
        clustering: ["kmeans", "agglomerative", "dbscan"],
      };
      const ranked = preferredOrder[task].filter((id) =>
        compatible.some((a) => a.id === id)
      );
      if (isCompare) {
        return ranked.slice(0, 3);
      }
      return [ranked[0] ?? compatible[0].id];
    },
    []
  );

  const applyDatasetProfile = useCallback(
    (profile: DatasetProfile, allAlgos: AlgorithmSpec[]) => {
      setDataset(profile);
      setTargetColumn(profile.default_target);
      setTaskType(profile.inferred_task);
      setCanOverrideTask(profile.can_override_task);
      setAllowedOverrideTasks(
        profile.can_override_task
          ? [
              profile.inferred_task,
              profile.inferred_task === "regression"
                ? "multiclass_classification"
                : "regression",
            ]
          : [profile.inferred_task]
      );
      setTargetWarnings(profile.target_warnings);

      const recommendedFeatures = profile.columns
        .filter((c) => !c.recommended_drop && c.name !== profile.default_target)
        .map((c) => c.name);

      const hasHighCard = profile.columns.some(
        (c) =>
          recommendedFeatures.includes(c.name) &&
          c.warnings.some((w) => w.code === "high_cardinality")
      );

      setPrep({
        ...DEFAULT_PREP,
        selected_features: recommendedFeatures,
        categorical_encoding: hasHighCard ? "ordinal" : "one_hot",
      });

      setCompareMode(false);
      setSelectedAlgorithms(pickDefaultAlgorithms(profile.inferred_task, allAlgos, false));
      setTrainResult(null);
      setCanvasView("profile");
      setRailTab("data");
      setErrorBanner(null);
    },
    [pickDefaultAlgorithms]
  );

  // Initial load: fetch algorithms, samples, and auto-load first sample
  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoadingDataset(true);
      try {
        const [algoList, sampleList] = await Promise.all([
          fetchAlgorithms(),
          fetchSamples(),
        ]);
        if (cancelled) return;
        setAlgorithms(algoList);
        setSamples(sampleList);
        if (sampleList.length > 0) {
          const profile = await loadSampleDataset(sampleList[0].id);
          if (!cancelled) {
            applyDatasetProfile(profile, algoList);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setErrorBanner(
            err instanceof Error
              ? err.message
              : "Could not connect to Strata backend on port 8000."
          );
        }
      } finally {
        if (!cancelled) setLoadingDataset(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [applyDatasetProfile]);

  // Live training elapsed timer
  useEffect(() => {
    if (!training) return;
    const start = performance.now();
    const timer = window.setInterval(() => {
      setElapsedSeconds((performance.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(timer);
  }, [training]);

  const handleSelectSample = async (sampleId: string) => {
    setLoadingDataset(true);
    setErrorBanner(null);
    try {
      const profile = await loadSampleDataset(sampleId);
      applyDatasetProfile(profile, algorithms);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to load sample dataset.");
    } finally {
      setLoadingDataset(false);
    }
  };

  const handleUploadFile = async (file: File) => {
    setLoadingDataset(true);
    setErrorBanner(null);
    try {
      const profile = await uploadCsvDataset(file);
      applyDatasetProfile(profile, algorithms);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to upload CSV.");
    } finally {
      setLoadingDataset(false);
    }
  };

  const handleTargetChange = async (nextTarget: string | null) => {
    if (!dataset) return;
    setTargetColumn(nextTarget);
    setErrorBanner(null);

    // Ensure target column is excluded from selected features
    setPrep((prev) => ({
      ...prev,
      selected_features: dataset.columns
        .filter((c) => !c.recommended_drop && c.name !== nextTarget)
        .map((c) => c.name),
    }));

    try {
      const res = await inferTask(dataset.dataset_id, nextTarget);
      setTaskType(res.inferred_task);
      setCanOverrideTask(res.can_override_task);
      setAllowedOverrideTasks(res.allowed_override_tasks);
      setTargetWarnings(res.target_warnings);
      setSelectedAlgorithms(pickDefaultAlgorithms(res.inferred_task, algorithms, compareMode));
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to infer task type.");
    }
  };

  const handleTaskOverride = (nextTask: TaskType) => {
    setTaskType(nextTask);
    setSelectedAlgorithms(pickDefaultAlgorithms(nextTask, algorithms, compareMode));
  };

  const handleCompareModeChange = (enabled: boolean) => {
    setCompareMode(enabled);
    if (enabled && selectedAlgorithms.length < 2) {
      setSelectedAlgorithms(pickDefaultAlgorithms(taskType, algorithms, true));
    } else if (!enabled && selectedAlgorithms.length > 1) {
      setSelectedAlgorithms([selectedAlgorithms[0]]);
    }
  };

  const handleHyperparamChange = (
    algoId: string,
    paramName: string,
    value: string | number | null
  ) => {
    setHyperparams((prev) => ({
      ...prev,
      [algoId]: {
        ...(prev[algoId] ?? {}),
        [paramName]: value,
      },
    }));
  };

  const handleTrain = async () => {
    if (!dataset) return;
    setTraining(true);
    setElapsedSeconds(0);
    setErrorBanner(null);
    try {
      const response = await trainModels({
        dataset_id: dataset.dataset_id,
        target_column: targetColumn,
        task_type: taskType,
        compare_mode: compareMode,
        algorithms: selectedAlgorithms,
        hyperparams,
        prep,
        validation,
      });
      setTrainResult(response);
      setCanvasView("output");
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Training failed.");
    } finally {
      setTraining(false);
    }
  };

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(true);
  };
  const onDragLeave = () => setDragActive(false);
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleUploadFile(file);
  };

  return (
    <div
      className="h-screen w-screen overflow-hidden flex flex-col bg-[#09090B] text-[#F4F4F5]"
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      <TopBar
        dataset={dataset}
        samples={samples}
        loadingDataset={loadingDataset}
        onSelectSample={handleSelectSample}
        onUploadFile={handleUploadFile}
      />

      {/* Drag-and-drop overlay */}
      {dragActive && (
        <div className="fixed inset-0 z-50 bg-[#09090B]/85 backdrop-blur-sm flex items-center justify-center pointer-events-none">
          <div className="rounded-xl border-2 border-dashed border-[#6366F1] bg-[#14151B] px-10 py-8 text-center space-y-2">
            <UploadCloud className="w-8 h-8 text-[#6366F1] mx-auto" />
            <div className="text-sm font-medium text-[#F4F4F5]">Drop CSV dataset to analyze</div>
            <div className="text-xs text-[#8B8D98]">Processed locally in memory (up to 25 MB)</div>
          </div>
        </div>
      )}

      {/* Main 2-Pane Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        <ConfigRail
          activeTab={railTab}
          onTabChange={setRailTab}
          dataset={dataset}
          targetColumn={targetColumn}
          onTargetChange={handleTargetChange}
          taskType={taskType}
          canOverrideTask={canOverrideTask}
          allowedOverrideTasks={allowedOverrideTasks}
          onTaskOverride={handleTaskOverride}
          targetWarnings={targetWarnings}
          prep={prep}
          onPrepChange={setPrep}
          validation={validation}
          onValidationChange={setValidation}
          algorithms={algorithms}
          compareMode={compareMode}
          onCompareModeChange={handleCompareModeChange}
          selectedAlgorithms={selectedAlgorithms}
          onSelectedAlgorithmsChange={setSelectedAlgorithms}
          hyperparams={hyperparams}
          onHyperparamChange={handleHyperparamChange}
          training={training}
          elapsedSeconds={elapsedSeconds}
          onTrain={handleTrain}
        />

        {/* Right Analytical Canvas */}
        <main className="flex-1 min-w-0 overflow-y-auto px-6 py-5">
          {/* Subtle top-left view switcher pills */}
          <div className="flex items-center justify-between gap-4 mb-5">
            <div className="inline-flex items-center gap-1 p-1 rounded-lg bg-[#0F1014] border border-[#1F2028]">
              <button
                type="button"
                onClick={() => setCanvasView("profile")}
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium transition-colors ${
                  canvasView === "profile"
                    ? "bg-[#14151B] text-[#F4F4F5] border border-[#1F2028]"
                    : "text-[#8B8D98] hover:text-[#F4F4F5] border border-transparent"
                }`}
              >
                <Database className="w-3.5 h-3.5" />
                <span>Dataset Profile</span>
              </button>
              <button
                type="button"
                disabled={!dataset}
                onClick={() => setCanvasView("csv")}
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium transition-colors disabled:opacity-40 ${
                  canvasView === "csv"
                    ? "bg-[#14151B] text-[#F4F4F5] border border-[#1F2028]"
                    : "text-[#8B8D98] hover:text-[#F4F4F5] border border-transparent"
                }`}
              >
                <FileSpreadsheet className="w-3.5 h-3.5" />
                <span>CSV Explorer</span>
              </button>
              <button
                type="button"
                disabled={!trainResult}
                onClick={() => setCanvasView("output")}
                className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-medium transition-colors disabled:opacity-40 ${
                  canvasView === "output"
                    ? "bg-[#14151B] text-[#F4F4F5] border border-[#1F2028]"
                    : "text-[#8B8D98] hover:text-[#F4F4F5] border border-transparent"
                }`}
              >
                <BarChart2 className="w-3.5 h-3.5" />
                <span>Model Output</span>
              </button>
            </div>

            {loadingDataset && (
              <span className="text-xs font-mono text-[#8B8D98]">Profiling dataset…</span>
            )}
          </div>

          {errorBanner && (
            <div className="mb-5 rounded-lg bg-rose-500/10 border border-rose-500/30 px-4 py-3 flex items-start gap-2.5 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
              <span>{errorBanner}</span>
            </div>
          )}

          {!dataset ? (
            <div className="h-[60vh] flex flex-col items-center justify-center text-center space-y-3">
              <UploadCloud className="w-10 h-10 text-[#5E606E]" />
              <div className="text-sm font-medium text-[#F4F4F5]">No dataset loaded</div>
              <p className="text-xs text-[#8B8D98] max-w-sm">
                Drag and drop a CSV file anywhere, click Upload CSV, or pick one of the built-in
                offline sample datasets above.
              </p>
            </div>
          ) : canvasView === "output" && trainResult ? (
            <ModelOutputView trainResult={trainResult} />
          ) : canvasView === "csv" ? (
            <CsvExplorerView dataset={dataset} targetColumn={targetColumn} />
          ) : (
            <DatasetProfileView
              dataset={dataset}
              targetColumn={targetColumn}
              targetWarnings={targetWarnings}
              selectedFeatures={prep.selected_features}
              onOpenCsvExplorer={() => setCanvasView("csv")}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
