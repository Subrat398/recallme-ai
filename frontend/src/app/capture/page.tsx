"use client";

import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  FileAudio,
  FileImage,
  FileText,
  Loader2,
  Sparkles,
  Type,
  UploadCloud,
} from "lucide-react";
import { api } from "@/lib/api";
import type { DuplicateCheckResponse, MemoryRecord } from "@/lib/types";
import { DuplicateReviewModal } from "@/components/memory/DuplicateReviewModal";
import { useShell } from "@/components/shell/AppShell";
import { ErrorBanner, PageHeader, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

const DEFAULT_CATEGORIES = [
  "Education",
  "Career",
  "Friends",
  "Family",
  "Shopping",
  "Health and Fitness",
  "Finance",
  "Travel",
  "Ideas",
  "Daily Tasks",
  "Important Information",
];

type CaptureTab = "text" | "audio" | "image" | "pdf";

export default function CaptureMemoryPage() {
  const { bumpDataVersion, openMemoryModal } = useShell();
  const { pushToast } = useToast();

  const [tab, setTab] = useState<CaptureTab>("text");

  // Text state
  const [textTitle, setTextTitle] = useState("");
  const [textBody, setTextBody] = useState("");
  const [textCategory, setTextCategory] = useState("Important Information");
  const [textPerson, setTextPerson] = useState("");
  const [textTags, setTextTags] = useState("");
  const [textSummary, setTextSummary] = useState("");

  // Multimodal upload & extraction state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [stagedId, setStagedId] = useState<string | null>(null);
  const [extracting, setExtracting] = useState(false);
  const [extractedReady, setExtractedReady] = useState(false);
  const [mmTitle, setMmTitle] = useState("");
  const [mmText, setMmText] = useState("");
  const [mmCategory, setMmCategory] = useState("Important Information");
  const [mmPerson, setMmPerson] = useState("");
  const [mmTags, setMmTags] = useState("");
  const [mmSummary, setMmSummary] = useState("");
  const [mmPageCount, setMmPageCount] = useState(1);
  const [mmWarning, setMmWarning] = useState("");

  // Shared save / duplicate state
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedRecord, setSavedRecord] = useState<MemoryRecord | null>(null);
  const [duplicateData, setDuplicateData] = useState<DuplicateCheckResponse | null>(null);
  const [dragActive, setDragActive] = useState(false);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const clearMultimodalState = async () => {
    if (stagedId) {
      api.discardStagedUpload(stagedId).catch(() => {});
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setStagedId(null);
    setExtractedReady(false);
    setMmTitle("");
    setMmText("");
    setMmPerson("");
    setMmTags("");
    setMmSummary("");
    setMmWarning("");
    setMmPageCount(1);
  };

  const handleSelectFile = async (file: File) => {
    await clearMultimodalState();
    setError(null);
    setSavedRecord(null);
    setSelectedFile(file);
    if (tab === "image" || tab === "audio") {
      setPreviewUrl(URL.createObjectURL(file));
    }
  };

  const handleExtract = async () => {
    if (!selectedFile) return;
    setExtracting(true);
    setError(null);
    try {
      if (tab === "audio") {
        const res = await api.transcribeAudioUpload(selectedFile);
        setStagedId(res.staged_id);
        setMmTitle(res.suggested_title);
        setMmText(res.transcript);
        setMmCategory(res.suggested_category);
        setExtractedReady(true);
        pushToast("Whisper transcription complete", "success");
      } else if (tab === "image") {
        const res = await api.extractImageOcr(selectedFile);
        setStagedId(res.staged_id);
        setMmTitle(res.suggested_title);
        setMmText(res.extracted_text);
        setMmCategory(res.suggested_category);
        setMmWarning(
          res.has_text
            ? ""
            : "No readable text was detected in this image. Enter notes manually before saving."
        );
        setExtractedReady(true);
        pushToast("OCR extraction complete", "success");
      } else if (tab === "pdf") {
        const res = await api.extractPdfText(selectedFile);
        setStagedId(res.staged_id);
        setMmTitle(res.suggested_title);
        setMmText(res.extracted_text);
        setMmCategory(res.suggested_category);
        setMmPageCount(res.page_count);
        setMmWarning(res.warning || "");
        setExtractedReady(true);
        pushToast(`Extracted ${res.page_count} PDF page(s)`, "success");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Extraction failed.");
    } finally {
      setExtracting(false);
    }
  };

  const handleSuggestCategory = async () => {
    try {
      const res = await api.suggestCategory(textTitle, textBody);
      setTextCategory(res.category);
      pushToast(`Suggested category: ${res.category}`, "info");
    } catch {
      // Non-fatal
    }
  };

  const handleSaveText = async (forceSave = false) => {
    setSaving(true);
    setError(null);
    setSavedRecord(null);
    try {
      const res = await api.createTextMemory({
        title: textTitle,
        content: textBody,
        category: textCategory,
        person: textPerson,
        tags: textTags,
        summary: textSummary,
        force_save: forceSave,
      });
      if (res.status === "duplicate_review") {
        setDuplicateData(res.duplicate);
      } else {
        setDuplicateData(null);
        setSavedRecord(res.memory);
        setTextTitle("");
        setTextBody("");
        setTextPerson("");
        setTextTags("");
        setTextSummary("");
        bumpDataVersion();
        pushToast(`Saved memory #${res.memory.id}`, "success");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save memory.");
    } finally {
      setSaving(false);
    }
  };

  const handleSaveMultimodal = async (forceSave = false) => {
    if (!stagedId || tab === "text") return;
    setSaving(true);
    setError(null);
    try {
      const res = await api.saveMultimodalMemory({
        source_type: tab,
        staged_id: stagedId,
        title: mmTitle,
        extracted_text: mmText,
        category: mmCategory,
        person: mmPerson,
        tags: mmTags,
        summary: mmSummary,
        page_count: mmPageCount,
        force_save: forceSave,
      });
      if (res.status === "duplicate_review") {
        setDuplicateData(res.duplicate);
      } else {
        setDuplicateData(null);
        setSavedRecord(res.memory);
        setStagedId(null);
        await clearMultimodalState();
        bumpDataVersion();
        pushToast(`Saved ${tab.toUpperCase()} memory #${res.memory.id}`, "success");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save multimodal memory.");
    } finally {
      setSaving(false);
    }
  };

  const handleMerge = async (targetMemoryId: number) => {
    setSaving(true);
    setError(null);
    try {
      const isText = tab === "text";
      const res = await api.mergeMemory({
        target_memory_id: targetMemoryId,
        new_title: isText ? textTitle : mmTitle,
        new_content: isText ? textBody : mmText,
        new_extracted_text: isText ? undefined : mmText,
        new_person: isText ? textPerson : mmPerson,
        new_tags: isText ? textTags : mmTags,
        new_source_type: tab,
        staged_id: isText ? null : stagedId,
      });
      setDuplicateData(null);
      setSavedRecord(res.memory);
      setStagedId(null);
      if (isText) {
        setTextTitle("");
        setTextBody("");
        setTextPerson("");
        setTextTags("");
        setTextSummary("");
      } else {
        await clearMultimodalState();
      }
      bumpDataVersion();
      pushToast(`Merged into Memory #${targetMemoryId}`, "success");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Merge failed.");
    } finally {
      setSaving(false);
    }
  };

  const handleDiscardDuplicate = async () => {
    setDuplicateData(null);
    if (tab !== "text" && stagedId) {
      await clearMultimodalState();
    }
    pushToast("Draft discarded; temporary upload cleaned", "info");
  };

  const acceptExt =
    tab === "audio"
      ? ".wav,.mp3,.m4a"
      : tab === "image"
      ? ".png,.jpg,.jpeg"
      : ".pdf";

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeader
        eyebrow="Multimodal Ingestion"
        title="Capture Memory"
        subtitle="Capture notes, voice recordings, images (OCR), and PDFs with duplicate detection, AI enrichment, and timeline extraction."
      />

      {/* Tabs */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {[
          { id: "text", label: "Text Note", icon: Type },
          { id: "audio", label: "Voice / Audio", icon: FileAudio },
          { id: "image", label: "Image OCR", icon: FileImage },
          { id: "pdf", label: "PDF Document", icon: FileText },
        ].map((item) => {
          const Icon = item.icon;
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={async () => {
                if (item.id !== tab) {
                  await clearMultimodalState();
                  setError(null);
                  setSavedRecord(null);
                  setTab(item.id as CaptureTab);
                }
              }}
              className={`flex items-center justify-center gap-2 rounded-[9px] border px-3 py-2.5 text-xs font-medium transition-colors ${
                active
                  ? "border-[rgba(155,123,255,0.45)] bg-[rgba(155,123,255,0.12)] text-[#F4F5FA]"
                  : "border-[rgba(156,163,184,0.16)] bg-[#101625] text-[#9CA3B8] hover:text-[#F4F5FA]"
              }`}
            >
              <Icon className={`h-4 w-4 ${active ? "text-[#9B7BFF]" : ""}`} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </div>

      {error && <ErrorBanner message={error} />}

      {savedRecord && (
        <div className="rounded-[10px] border border-[rgba(85,214,232,0.38)] bg-[rgba(85,214,232,0.08)] p-4 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4 text-[#55D6E8]" />
              <span className="font-medium text-[#F4F5FA]">
                Saved #{savedRecord.id}: {savedRecord.title}
              </span>
            </div>
            <button
              type="button"
              onClick={() => openMemoryModal(savedRecord.id)}
              className="text-xs font-medium text-[#55D6E8] hover:underline"
            >
              Inspect Memory →
            </button>
          </div>
          {savedRecord.summary && (
            <p className="mt-1.5 text-xs text-[#9CA3B8]">{savedRecord.summary}</p>
          )}
          <div className="mt-2 flex flex-wrap gap-1.5">
            <ToneBadge tone="amber">{savedRecord.category}</ToneBadge>
            {savedRecord.tags.map((t) => (
              <ToneBadge key={t}>#{t}</ToneBadge>
            ))}
          </div>
        </div>
      )}

      {tab === "text" ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSaveText(false);
          }}
          className="ns-surface space-y-4 p-5 sm:p-6"
        >
          <div>
            <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Title *</label>
            <input
              required
              value={textTitle}
              onChange={(e) => setTextTitle(e.target.value)}
              placeholder="e.g., Python course recommended by Rahul"
              className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3.5 py-2.5 text-sm text-[#F4F5FA]"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Memory Content *</label>
            <textarea
              required
              rows={6}
              value={textBody}
              onChange={(e) => setTextBody(e.target.value)}
              placeholder="Write what you want to remember, including dates, people, courses, or project context..."
              className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3.5 py-2.5 text-sm text-[#F4F5FA]"
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <div className="mb-1 flex items-center justify-between">
                <label className="text-xs font-medium text-[#9CA3B8]">Category</label>
                <button
                  type="button"
                  onClick={handleSuggestCategory}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-[#9B7BFF] hover:underline"
                >
                  <Sparkles className="h-3 w-3" /> Suggest
                </button>
              </div>
              <select
                value={textCategory}
                onChange={(e) => setTextCategory(e.target.value)}
                className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              >
                {DEFAULT_CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                Associated People (optional)
              </label>
              <input
                value={textPerson}
                onChange={(e) => setTextPerson(e.target.value)}
                placeholder="e.g., Rahul, Prof. Mehta"
                className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                Tags (comma-separated, optional)
              </label>
              <input
                value={textTags}
                onChange={(e) => setTextTags(e.target.value)}
                placeholder="e.g., python, course"
                className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                Summary (optional — AI-generated if blank)
              </label>
              <input
                value={textSummary}
                onChange={(e) => setTextSummary(e.target.value)}
                placeholder="Auto-generated when left blank"
                className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={saving || !textTitle.trim() || !textBody.trim()}
            className="inline-flex items-center gap-2 rounded-lg bg-[#9B7BFF] px-5 py-2.5 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-50"
          >
            {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
            {saving ? "Checking duplicates & saving..." : "Save Memory"}
          </button>
        </form>
      ) : (
        <div className="ns-surface space-y-4 p-5 sm:p-6">
          {/* Drag-and-drop Upload Zone */}
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleSelectFile(f);
            }}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-[10px] border border-dashed px-6 py-8 text-center transition-colors ${
              dragActive
                ? "border-[#55D6E8] bg-[rgba(85,214,232,0.08)]"
                : "border-[rgba(156,163,184,0.28)] bg-[#080B12] hover:border-[#9B7BFF]"
            }`}
          >
            <UploadCloud className="h-7 w-7 text-[#9B7BFF]" />
            <p className="mt-2 text-sm font-medium text-[#F4F5FA]">
              Drop a {tab.toUpperCase()} file here or click to browse
            </p>
            <p className="mt-1 text-xs text-[#9CA3B8]">
              Accepted: {acceptExt} • Processing runs locally with strict validation.
            </p>
            <input
              type="file"
              accept={acceptExt}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleSelectFile(f);
              }}
            />
          </label>

          {selectedFile && (
            <div className="ns-elevated space-y-3 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-[#F4F5FA]">
                  {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
                </span>
                <button
                  type="button"
                  disabled={extracting}
                  onClick={handleExtract}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#55D6E8] px-3.5 py-1.5 text-xs font-semibold text-[#080B12] disabled:opacity-50"
                >
                  {extracting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
                  {extracting
                    ? "Processing locally..."
                    : tab === "audio"
                    ? "Transcribe Audio"
                    : tab === "image"
                    ? "Run OCR Extraction"
                    : "Extract PDF Text"}
                </button>
              </div>

              {tab === "audio" && previewUrl && (
                <audio controls src={previewUrl} className="w-full" />
              )}
              {tab === "image" && previewUrl && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={previewUrl}
                  alt={selectedFile.name}
                  className="max-h-64 rounded-lg border border-[rgba(156,163,184,0.18)] object-contain"
                />
              )}
            </div>
          )}

          {mmWarning && <ErrorBanner message={mmWarning} />}

          {extractedReady && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSaveMultimodal(false);
              }}
              className="space-y-3 border-t border-[rgba(156,163,184,0.14)] pt-4"
            >
              <div>
                <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Title *</label>
                <input
                  required
                  value={mmTitle}
                  onChange={(e) => setMmTitle(e.target.value)}
                  className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                  Extracted Text Preview (editable) *
                </label>
                <textarea
                  required
                  rows={6}
                  value={mmText}
                  onChange={(e) => setMmText(e.target.value)}
                  className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                />
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">Category</label>
                  <select
                    value={mmCategory}
                    onChange={(e) => setMmCategory(e.target.value)}
                    className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                  >
                    {DEFAULT_CATEGORIES.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-[#9CA3B8]">
                    Associated People
                  </label>
                  <input
                    value={mmPerson}
                    onChange={(e) => setMmPerson(e.target.value)}
                    className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                  />
                </div>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <input
                  value={mmTags}
                  onChange={(e) => setMmTags(e.target.value)}
                  placeholder="Tags (comma-separated)"
                  className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                />
                <input
                  value={mmSummary}
                  onChange={(e) => setMmSummary(e.target.value)}
                  placeholder="Optional summary"
                  className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
                />
              </div>
              <button
                type="submit"
                disabled={saving}
                className="inline-flex items-center gap-2 rounded-lg bg-[#9B7BFF] px-5 py-2.5 text-xs font-semibold text-[#080B12] disabled:opacity-50"
              >
                {saving ? "Saving..." : `Save ${tab.toUpperCase()} Memory`}
              </button>
            </form>
          )}
        </div>
      )}

      <DuplicateReviewModal
        duplicate={duplicateData}
        draftTitle={tab === "text" ? textTitle : mmTitle}
        busy={saving}
        onMerge={handleMerge}
        onSaveAnyway={() =>
          tab === "text" ? handleSaveText(true) : handleSaveMultimodal(true)
        }
        onDiscard={handleDiscardDuplicate}
      />
    </div>
  );
}
