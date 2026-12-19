import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, Database, Layers, Upload } from "lucide-react";
import type { DatasetProfile, SampleDatasetInfo } from "../types";

interface TopBarProps {
  dataset: DatasetProfile | null;
  samples: SampleDatasetInfo[];
  loadingDataset: boolean;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (file: File) => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  dataset,
  samples,
  loadingDataset,
  onSelectSample,
  onUploadFile,
}) => {
  const [samplesOpen, setSamplesOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setSamplesOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = "";
    }
  };

  return (
    <header className="h-[52px] shrink-0 bg-[#0F1014] border-b border-[#1F2028] px-4 flex items-center justify-between gap-4 select-none">
      {/* Left: Brand + Active Dataset Pill + Samples Dropdown */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <div className="w-7 h-7 rounded-md bg-[#6366F1]/15 border border-[#6366F1]/30 flex items-center justify-center text-[#6366F1]">
            <Layers className="w-4 h-4" />
          </div>
          <span className="font-semibold text-[15px] tracking-tight text-[#F4F4F5]">
            Strata
          </span>
        </div>

        <div className="h-4 w-[1px] bg-[#1F2028] shrink-0" />

        {dataset && (
          <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#14151B] border border-[#1F2028] text-xs min-w-0">
            <Database className="w-3.5 h-3.5 text-[#8B8D98] shrink-0" />
            <span className="font-mono text-[#F4F4F5] truncate max-w-[200px]">
              {dataset.filename}
            </span>
            <span className="text-[#5E606E]">·</span>
            <span className="font-mono text-[#8B8D98] shrink-0">
              {dataset.row_count.toLocaleString()} × {dataset.col_count}
            </span>
          </div>
        )}

        {/* Samples Dropdown */}
        <div className="relative" ref={dropdownRef}>
          <button
            type="button"
            disabled={loadingDataset}
            onClick={() => setSamplesOpen((o) => !o)}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium text-[#8B8D98] hover:text-[#F4F4F5] hover:bg-[#14151B] border border-transparent hover:border-[#1F2028] transition-colors disabled:opacity-50"
          >
            <span>Samples</span>
            <ChevronDown className="w-3.5 h-3.5" />
          </button>

          {samplesOpen && (
            <div className="absolute left-0 mt-1.5 w-80 rounded-lg bg-[#14151B] border border-[#1F2028] shadow-2xl shadow-black/60 py-1.5 z-50">
              <div className="px-3 py-1.5 text-[11px] font-medium uppercase tracking-wider text-[#5E606E]">
                Built-in Offline Datasets
              </div>
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => {
                    setSamplesOpen(false);
                    onSelectSample(s.id);
                  }}
                  className="w-full text-left px-3 py-2 hover:bg-[#1C1E26] transition-colors flex flex-col gap-0.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-[#F4F4F5]">{s.name}</span>
                    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#6366F1]/10 text-[#818CF8] border border-[#6366F1]/20">
                      {s.task_label}
                    </span>
                  </div>
                  <span className="text-[11px] text-[#8B8D98] leading-snug">
                    {s.description}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Right: Upload CSV */}
      <div className="flex items-center gap-2 shrink-0">
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,text/csv"
          className="hidden"
          onChange={handleFileChange}
        />
        <button
          type="button"
          disabled={loadingDataset}
          onClick={() => fileInputRef.current?.click()}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#14151B] hover:bg-[#1C1E26] text-[#F4F4F5] border border-[#1F2028] hover:border-[#2E303C] transition-colors disabled:opacity-50"
        >
          <Upload className="w-3.5 h-3.5 text-[#8B8D98]" />
          <span>Upload CSV</span>
        </button>
      </div>
    </header>
  );
};
