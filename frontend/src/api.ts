import type {
  AlgorithmSpec,
  DatasetProfile,
  DatasetRowsResponse,
  PredictResponse,
  SampleDatasetInfo,
  TaskInferenceResponse,
  TaskType,
  TrainRequest,
  TrainResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        message = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        message = body.detail[0].msg;
      }
    } catch {
      // keep fallback message
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

export async function fetchSamples(): Promise<SampleDatasetInfo[]> {
  const res = await fetch(apiUrl("/api/samples"));
  return handleJson<SampleDatasetInfo[]>(res);
}

export async function loadSampleDataset(sampleId: string): Promise<DatasetProfile> {
  const res = await fetch(apiUrl(`/api/samples/${encodeURIComponent(sampleId)}/load`), {
    method: "POST",
  });
  return handleJson<DatasetProfile>(res);
}

export async function uploadCsvDataset(file: File): Promise<DatasetProfile> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(apiUrl("/api/datasets/upload"), {
    method: "POST",
    body: form,
  });
  return handleJson<DatasetProfile>(res);
}

export async function inferTask(
  datasetId: string,
  targetColumn: string | null
): Promise<TaskInferenceResponse> {
  const res = await fetch(
    apiUrl(`/api/datasets/${encodeURIComponent(datasetId)}/infer-task`),
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: targetColumn }),
    }
  );
  return handleJson<TaskInferenceResponse>(res);
}

export async function fetchAlgorithms(taskType?: TaskType): Promise<AlgorithmSpec[]> {
  const query = taskType ? `?task_type=${encodeURIComponent(taskType)}` : "";
  const res = await fetch(apiUrl(`/api/algorithms${query}`));
  return handleJson<AlgorithmSpec[]>(res);
}

export async function trainModels(payload: TrainRequest): Promise<TrainResponse> {
  const res = await fetch(apiUrl("/api/train"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<TrainResponse>(res);
}

export async function predictWithModel(
  modelId: string,
  features: Record<string, string | number | null>
): Promise<PredictResponse> {
  const res = await fetch(apiUrl(`/api/models/${encodeURIComponent(modelId)}/predict`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features }),
  });
  return handleJson<PredictResponse>(res);
}

export function getModelDownloadUrl(modelId: string): string {
  return apiUrl(`/api/models/${encodeURIComponent(modelId)}/download`);
}

export async function fetchDatasetRows(
  datasetId: string,
  params: {
    offset?: number;
    limit?: number;
    search?: string;
    sort_by?: string | null;
    sort_dir?: "asc" | "desc";
  }
): Promise<DatasetRowsResponse> {
  const sp = new URLSearchParams();
  if (params.offset !== undefined) sp.set("offset", String(params.offset));
  if (params.limit !== undefined) sp.set("limit", String(params.limit));
  if (params.search && params.search.trim()) sp.set("search", params.search.trim());
  if (params.sort_by) {
    sp.set("sort_by", params.sort_by);
    sp.set("sort_dir", params.sort_dir ?? "asc");
  }
  const res = await fetch(
    apiUrl(`/api/datasets/${encodeURIComponent(datasetId)}/rows?${sp.toString()}`)
  );
  return handleJson<DatasetRowsResponse>(res);
}

export function getDatasetCsvDownloadUrl(datasetId: string): string {
  return apiUrl(`/api/datasets/${encodeURIComponent(datasetId)}/csv`);
}
