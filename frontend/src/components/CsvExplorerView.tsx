import React, { useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  FileCode2,
  Loader2,
  Search,
  Table2,
  X,
} from "lucide-react";
import { fetchDatasetRows, getDatasetCsvDownloadUrl } from "../api";
import type { DatasetProfile, DatasetRowsResponse } from "../types";

interface CsvExplorerViewProps {
  dataset: DatasetProfile;
  targetColumn: string | null;
}

export const CsvExplorerView: React.FC<CsvExplorerViewProps> = ({
  dataset,
  targetColumn,
}) => {
  const [mode, setMode] = useState<"table" | "raw">("table");
  const [searchInput, setSearchInput] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [limit, setLimit] = useState<number>(50);
  const [offset, setOffset] = useState<number>(0);
  const [sortBy, setSortBy] = useState<string | null>(null);
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");

  const [data, setData] = useState<DatasetRowsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedRaw, setCopiedRaw] = useState(false);

  // Reset pagination/search when switching datasets
  useEffect(() => {
    setSearchInput("");
    setDebouncedSearch("");
    setOffset(0);
    setSortBy(null);
    setSortDir("asc");
  }, [dataset.dataset_id]);

  // Debounce search input
  useEffect(() => {
    const id = window.setTimeout(() => {
      setDebouncedSearch(searchInput);
      setOffset(0);
    }, 220);
    return () => window.clearTimeout(id);
  }, [searchInput]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetchDatasetRows(dataset.dataset_id, {
          offset,
          limit,
          search: debouncedSearch,
          sort_by: sortBy,
          sort_dir: sortDir,
        });
        if (!cancelled) setData(res);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load CSV rows.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [dataset.dataset_id, offset, limit, debouncedSearch, sortBy, sortDir]);

  const handleSort = (col: string) => {
    if (sortBy !== col) {
      setSortBy(col);
      setSortDir("asc");
    } else if (sortDir === "asc") {
      setSortDir("desc");
    } else {
      setSortBy(null);
      setSortDir("asc");
    }
    setOffset(0);
  };

  const handleCopyRaw = async () => {
    if (!data?.raw_csv_chunk) return;
    try {
      await navigator.clipboard.writeText(data.raw_csv_chunk);
      setCopiedRaw(true);
      setTimeout(() => setCopiedRaw(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  const filteredRows = data?.filtered_rows ?? dataset.row_count;
  const totalPages = Math.max(1, Math.ceil(filteredRows / limit));
  const currentPage = Math.floor(offset / limit) + 1;
  const rangeStart = filteredRows === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + limit, filteredRows);

  return (
    <div className="space-y-4 pb-8">
      {/* Toolbar */}
      <div className="rounded-lg bg-[#14151B] border border-[#1F2028] p-3 flex flex-wrap items-center justify-between gap-3">
        {/* Search */}
        <div className="relative flex-1 min-w-[220px] max-w-md">
          <Search className="w-3.5 h-3.5 text-[#5E606E] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Filter rows across all columns…"
            className="w-full h-8 pl-8 pr-8 rounded-md bg-[#09090B] border border-[#1F2028] text-xs text-[#F4F4F5] placeholder:text-[#5E606E] focus:outline-none focus:border-[#6366F1]"
          />
          {searchInput && (
            <button
              type="button"
              onClick={() => setSearchInput("")}
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#5E606E] hover:text-[#F4F4F5]"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {/* Right Controls */}
        <div className="flex flex-wrap items-center gap-2">
          {/* Table / Raw CSV toggle */}
          <div className="inline-flex items-center p-0.5 rounded-md bg-[#09090B] border border-[#1F2028]">
            <button
              type="button"
              onClick={() => setMode("table")}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                mode === "table"
                  ? "bg-[#14151B] text-[#F4F4F5]"
                  : "text-[#8B8D98] hover:text-[#F4F4F5]"
              }`}
            >
              <Table2 className="w-3.5 h-3.5" />
              <span>Table</span>
            </button>
            <button
              type="button"
              onClick={() => setMode("raw")}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition-colors ${
                mode === "raw"
                  ? "bg-[#14151B] text-[#F4F4F5]"
                  : "text-[#8B8D98] hover:text-[#F4F4F5]"
              }`}
            >
              <FileCode2 className="w-3.5 h-3.5" />
              <span>Raw CSV</span>
            </button>
          </div>

          {/* Page Size */}
          <select
            value={limit}
            onChange={(e) => {
              setLimit(Number(e.target.value));
              setOffset(0);
            }}
            className="h-8 px-2 rounded-md bg-[#09090B] border border-[#1F2028] text-xs font-mono text-[#F4F4F5] focus:outline-none focus:border-[#6366F1]"
          >
            <option value={25}>25 / page</option>
            <option value={50}>50 / page</option>
            <option value={100}>100 / page</option>
            <option value={200}>200 / page</option>
          </select>

          {/* Download Full CSV */}
          <a
            href={getDatasetCsvDownloadUrl(dataset.dataset_id)}
            download={dataset.filename}
            className="inline-flex items-center gap-1.5 h-8 px-3 rounded-md bg-[#09090B] hover:bg-[#1C1E26] border border-[#1F2028] text-xs font-medium text-[#F4F4F5] transition-colors"
          >
            <Download className="w-3.5 h-3.5 text-[#8B8D98]" />
            <span>Download CSV</span>
          </a>
        </div>
      </div>

      {error && (
        <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Main Content Box */}
      <div className="rounded-lg bg-[#14151B] border border-[#1F2028] overflow-hidden flex flex-col">
        {loading && !data ? (
          <div className="h-64 flex items-center justify-center gap-2 text-xs text-[#8B8D98]">
            <Loader2 className="w-4 h-4 animate-spin text-[#6366F1]" />
            <span>Loading CSV rows…</span>
          </div>
        ) : mode === "table" ? (
          <div className="overflow-auto max-h-[calc(100vh-270px)]">
            <table className="w-full text-left border-collapse">
              <thead className="sticky top-0 bg-[#0F1014] z-10">
                <tr className="border-b border-[#1F2028] text-[11px] font-mono text-[#8B8D98]">
                  <th className="py-2.5 px-3 text-[#5E606E] w-12">#</th>
                  {(data?.columns ?? dataset.columns.map((c) => c.name)).map((col) => {
                    const isSorted = sortBy === col;
                    const isTarget = col === targetColumn;
                    return (
                      <th key={col} className="py-2.5 px-3 whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => handleSort(col)}
                          className="inline-flex items-center gap-1.5 hover:text-[#F4F4F5] transition-colors"
                        >
                          <span className={isTarget ? "text-[#818CF8]" : ""}>{col}</span>
                          {isSorted ? (
                            sortDir === "asc" ? (
                              <ArrowUp className="w-3 h-3 text-[#6366F1]" />
                            ) : (
                              <ArrowDown className="w-3 h-3 text-[#6366F1]" />
                            )
                          ) : (
                            <ArrowUpDown className="w-3 h-3 text-[#5E606E]/60" />
                          )}
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2028] font-mono text-[11px]">
                {data && data.rows.length === 0 ? (
                  <tr>
                    <td
                      colSpan={(data.columns.length || 1) + 1}
                      className="py-12 text-center text-xs font-sans text-[#5E606E]"
                    >
                      No rows match "{debouncedSearch}".
                    </td>
                  </tr>
                ) : (
                  (data?.rows ?? []).map((row, idx) => (
                    <tr key={offset + idx} className="hover:bg-[#1A1B23]/60">
                      <td className="py-1.5 px-3 text-[#5E606E]">{offset + idx + 1}</td>
                      {(data?.columns ?? []).map((col) => {
                        const val = row[col];
                        return (
                          <td
                            key={col}
                            className="py-1.5 px-3 whitespace-nowrap text-[#F4F4F5]/90"
                          >
                            {val === null || val === undefined ? (
                              <span className="text-[#5E606E] italic">null</span>
                            ) : (
                              String(val)
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="flex flex-col">
            <div className="px-4 py-2 border-b border-[#1F2028] bg-[#0F1014]/60 flex items-center justify-between">
              <span className="font-mono text-[11px] text-[#8B8D98]">
                {dataset.filename} (rows {rangeStart}–{rangeEnd})
              </span>
              <button
                type="button"
                onClick={handleCopyRaw}
                className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-[#09090B] border border-[#1F2028] text-[11px] text-[#F4F4F5] hover:border-[#2E303C]"
              >
                {copiedRaw ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-400" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3 text-[#8B8D98]" />
                    <span>Copy Page CSV</span>
                  </>
                )}
              </button>
            </div>
            <pre className="p-4 overflow-auto max-h-[calc(100vh-305px)] font-mono text-[11px] leading-relaxed text-[#F4F4F5]/90 bg-[#09090B]">
              <code>{data?.raw_csv_chunk ?? ""}</code>
            </pre>
          </div>
        )}

        {/* Pagination Footer */}
        <div className="px-4 py-2.5 border-t border-[#1F2028] bg-[#0F1014]/80 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="font-mono text-[11px] text-[#8B8D98] flex items-center gap-2">
            <span>
              Showing <span className="text-[#F4F4F5]">{rangeStart}–{rangeEnd}</span> of{" "}
              <span className="text-[#F4F4F5]">{filteredRows.toLocaleString()}</span> rows
            </span>
            {data && data.filtered_rows !== data.total_rows && (
              <span className="text-[#5E606E]">
                (filtered from {data.total_rows.toLocaleString()})
              </span>
            )}
            {loading && <Loader2 className="w-3 h-3 animate-spin text-[#6366F1]" />}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset(0)}
              className="px-2 py-1 rounded bg-[#14151B] border border-[#1F2028] text-[11px] font-mono text-[#8B8D98] hover:text-[#F4F4F5] disabled:opacity-35"
            >
              First
            </button>
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
              className="p-1 rounded bg-[#14151B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] disabled:opacity-35"
              title="Previous page"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="px-2 font-mono text-[11px] text-[#8B8D98]">
              {currentPage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={offset + limit >= filteredRows}
              onClick={() => setOffset(offset + limit)}
              className="p-1 rounded bg-[#14151B] border border-[#1F2028] text-[#8B8D98] hover:text-[#F4F4F5] disabled:opacity-35"
              title="Next page"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              disabled={offset + limit >= filteredRows}
              onClick={() => setOffset(Math.max(0, (totalPages - 1) * limit))}
              className="px-2 py-1 rounded bg-[#14151B] border border-[#1F2028] text-[11px] font-mono text-[#8B8D98] hover:text-[#F4F4F5] disabled:opacity-35"
            >
              Last
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
