import React from "react";
import { AlertTriangle, CheckCircle2, Table2, Activity } from "lucide-react";
import type { ColumnProfile, ColumnWarning, DatasetProfile } from "../types";

interface DatasetProfileViewProps {
  dataset: DatasetProfile;
  targetColumn: string | null;
  targetWarnings: ColumnWarning[];
  selectedFeatures: string[];
  onOpenCsvExplorer?: () => void;
}

const TYPE_STYLES: Record<string, string> = {
  numeric: "bg-[#6366F1]/10 text-[#818CF8] border-[#6366F1]/25",
  categorical: "bg-emerald-500/10 text-emerald-400 border-emerald-500/25",
  boolean: "bg-sky-500/10 text-sky-400 border-sky-500/25",
  datetime: "bg-violet-500/10 text-violet-400 border-violet-500/25",
  id_like: "bg-amber-500/10 text-amber-400 border-amber-500/25",
};

function fmtNum(val: number | null, digits = 2): string {
  if (val === null || val === undefined) return "—";
  if (Math.abs(val) >= 10000) return val.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return val.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export const DatasetProfileView: React.FC<DatasetProfileViewProps> = ({
  dataset,
  targetColumn,
  targetWarnings,
  selectedFeatures,
  onOpenCsvExplorer,
}) => {
  const totalMissing = dataset.columns.reduce((acc, c) => acc + c.missing_count, 0);
  const totalCells = Math.max(1, dataset.row_count * dataset.col_count);
  const missingRate = ((totalMissing / totalCells) * 100).toFixed(2);

  const allWarnings = [
    ...targetWarnings.map((w) => ({ col: targetColumn ?? "Target", warning: w })),
    ...dataset.columns.flatMap((c) => c.warnings.map((w) => ({ col: c.name, warning: w }))),
  ];

  const renderSummary = (col: ColumnProfile) => {
    if (col.inferred_type === "numeric") {
      return (
        <div className="font-mono text-[11px] text-[#8B8D98] flex flex-wrap gap-x-3 gap-y-0.5">
          <span>
            min <span className="text-[#F4F4F5]">{fmtNum(col.min)}</span>
          </span>
          <span>
            mean <span className="text-[#F4F4F5]">{fmtNum(col.mean)}</span>
          </span>
          <span>
            max <span className="text-[#F4F4F5]">{fmtNum(col.max)}</span>
          </span>
          {col.skew !== null && (
            <span>
              skew <span className="text-[#F4F4F5]">{fmtNum(col.skew, 2)}</span>
            </span>
          )}
        </div>
      );
    }
    if (col.top_categories && col.top_categories.length > 0) {
      return (
        <div className="flex flex-wrap gap-1.5">
          {col.top_categories.slice(0, 3).map((cat) => (
            <span
              key={cat.value}
              className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-[#0F1014] border border-[#1F2028] text-[#8B8D98]"
            >
              {cat.value} <span className="text-[#5E606E]">{cat.pct}%</span>
            </span>
          ))}
        </div>
      );
    }
    return (
      <span className="font-mono text-[11px] text-[#5E606E] truncate block max-w-[260px]">
        {col.sample_values.slice(0, 3).join(", ")}
      </span>
    );
  };

  return (
    <div className="space-y-6 pb-10">
      {/* KPI Overview Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          { label: "Rows", value: dataset.row_count.toLocaleString() },
          { label: "Columns", value: `${dataset.col_count}` },
          {
            label: "Active Features",
            value: `${selectedFeatures.length} / ${
              targetColumn ? dataset.col_count - 1 : dataset.col_count
            }`,
          },
          { label: "Missing Cells", value: `${totalMissing.toLocaleString()} (${missingRate}%)` },
          { label: "Duplicates", value: dataset.duplicate_rows.toLocaleString() },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-lg bg-[#14151B] border border-[#1F2028] px-3.5 py-3"
          >
            <div className="text-[11px] text-[#8B8D98]">{kpi.label}</div>
            <div className="mt-1 font-mono text-base font-semibold text-[#F4F4F5]">
              {kpi.value}
            </div>
          </div>
        ))}
      </div>

      {/* Smart Data Warnings */}
      {allWarnings.length > 0 && (
        <div className="rounded-lg bg-[#14151B] border border-amber-500/25 p-3.5 space-y-2">
          <div className="flex items-center gap-2 text-xs font-medium text-amber-400">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>Smart Data Warnings ({allWarnings.length})</span>
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
            {allWarnings.map((item, idx) => (
              <div
                key={`${item.col}-${item.warning.code}-${idx}`}
                className="rounded-md bg-[#0F1014] border border-[#1F2028] px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span className="font-mono font-medium text-[#F4F4F5]">{item.col}</span>
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20">
                    {item.warning.code}
                  </span>
                </div>
                <p className="mt-1 text-[#8B8D98]">{item.warning.message}</p>
                <p className="mt-0.5 text-[11px] text-[#5E606E]">{item.warning.recommendation}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Column Health Table */}
      <section className="rounded-lg bg-[#14151B] border border-[#1F2028] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#1F2028] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-[#6366F1]" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5]">
              Column Health
            </h2>
          </div>
          <span className="text-[11px] font-mono text-[#5E606E]">
            {dataset.memory_kb.toFixed(1)} KB in memory
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#1F2028] bg-[#0F1014]/60 text-[11px] font-medium text-[#8B8D98]">
                <th className="py-2.5 px-4">Column</th>
                <th className="py-2.5 px-3">Type</th>
                <th className="py-2.5 px-3 text-right">Missing</th>
                <th className="py-2.5 px-3 text-right">Unique</th>
                <th className="py-2.5 px-4">Distribution / Top Values</th>
                <th className="py-2.5 px-4">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2028] text-xs">
              {dataset.columns.map((col) => {
                const isTarget = col.name === targetColumn;
                const isSelected = selectedFeatures.includes(col.name);
                return (
                  <tr
                    key={col.name}
                    className={`hover:bg-[#1A1B23]/60 transition-colors ${
                      !isTarget && !isSelected ? "opacity-55" : ""
                    }`}
                  >
                    <td className="py-2.5 px-4 font-mono text-[#F4F4F5] whitespace-nowrap">
                      <div className="flex items-center gap-2">
                        <span>{col.name}</span>
                        {isTarget && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#6366F1]/15 text-[#818CF8] border border-[#6366F1]/30">
                            target
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-3 whitespace-nowrap">
                      <span
                        className={`font-mono text-[10px] px-1.5 py-0.5 rounded border ${
                          TYPE_STYLES[col.inferred_type] ?? TYPE_STYLES.categorical
                        }`}
                      >
                        {col.inferred_type}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono whitespace-nowrap">
                      <span
                        className={
                          col.missing_pct > 40
                            ? "text-rose-400"
                            : col.missing_count > 0
                            ? "text-amber-400"
                            : "text-[#5E606E]"
                        }
                      >
                        {col.missing_count} ({col.missing_pct}%)
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono text-[#8B8D98] whitespace-nowrap">
                      {col.unique_count.toLocaleString()}
                    </td>
                    <td className="py-2.5 px-4">{renderSummary(col)}</td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      {col.warnings.length > 0 ? (
                        <div className="flex flex-wrap gap-1">
                          {col.warnings.map((w) => (
                            <span
                              key={w.code}
                              title={w.message}
                              className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 border border-amber-500/20"
                            >
                              {w.code}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[11px] text-emerald-400/90">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          Healthy
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Data Preview (First 20 Rows) */}
      <section className="rounded-lg bg-[#14151B] border border-[#1F2028] overflow-hidden">
        <div className="px-4 py-3 border-b border-[#1F2028] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Table2 className="w-4 h-4 text-[#6366F1]" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-[#F4F4F5]">
              Data Preview
            </h2>
          </div>
          <div className="flex items-center gap-3">
            <span className="text-[11px] font-mono text-[#5E606E]">
              Showing first {dataset.preview_rows.length} of {dataset.row_count.toLocaleString()} rows
            </span>
            {onOpenCsvExplorer && (
              <button
                type="button"
                onClick={onOpenCsvExplorer}
                className="text-[11px] font-medium text-[#818CF8] hover:text-[#A5B4FC] transition-colors"
              >
                Inspect full CSV →
              </button>
            )}
          </div>
        </div>
        <div className="overflow-x-auto max-h-[380px]">
          <table className="w-full text-left border-collapse">
            <thead className="sticky top-0 bg-[#0F1014] z-10">
              <tr className="border-b border-[#1F2028] text-[11px] font-mono text-[#8B8D98]">
                <th className="py-2 px-3 text-[#5E606E]">#</th>
                {dataset.columns.map((col) => (
                  <th key={col.name} className="py-2 px-3 whitespace-nowrap">
                    {col.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2028] font-mono text-[11px]">
              {dataset.preview_rows.map((row, rIdx) => (
                <tr key={rIdx} className="hover:bg-[#1A1B23]/50">
                  <td className="py-1.5 px-3 text-[#5E606E]">{rIdx + 1}</td>
                  {dataset.columns.map((col) => {
                    const val = row[col.name];
                    return (
                      <td
                        key={col.name}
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
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
