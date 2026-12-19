"use client";

import React, { Suspense, useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import {
  ArrowRight,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  GitBranch,
  Mic,
  Paperclip,
  Plus,
  Send,
  ShieldCheck,
  SlidersHorizontal,
  Square,
  Volume2,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import { blobToWavBlob } from "@/lib/wavEncoder";
import type {
  AskResponse,
  ChatMessageItem,
  DuplicateCheckResponse,
  EvidenceAssessment,
  RelatedPreview,
  SourceReference,
} from "@/lib/types";
import { DuplicateReviewModal } from "@/components/memory/DuplicateReviewModal";
import { useShell } from "@/components/shell/AppShell";
import { ErrorBanner, PageHeader, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

interface MessageMeta {
  sources?: SourceReference[];
  evidence?: EvidenceAssessment | null;
  reasoning_chains?: string[];
  followup_suggestions?: string[];
  related_previews?: RelatedPreview[];
  rewritten_question?: string | null;
  was_rewritten?: boolean;
  found?: boolean;
}

const DEFAULT_CATS = [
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

function AskContent() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const { openMemoryModal, refreshConversations, bumpDataVersion } = useShell();
  const { pushToast } = useToast();

  const [conversationId, setConversationId] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [metaByChatId, setMetaByChatId] = useState<Record<number, MessageMeta>>({});
  const [input, setInput] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [suggested, setSuggested] = useState<
    Array<{ label: string; question: string; icon: string }>
  >([]);

  // Tuning controls
  const [tuneOpen, setTuneOpen] = useState(false);
  const [topK, setTopK] = useState(5);
  const [minScorePct, setMinScorePct] = useState(25);

  // Voice mode state (never auto-records; no auto-save)
  const [voiceMode, setVoiceMode] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [voiceDuration, setVoiceDuration] = useState<number | null>(null);
  const [playingChatId, setPlayingChatId] = useState<number | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const ttsAudioRef = useRef<HTMLAudioElement | null>(null);

  // Quick Save Attachment modal
  const [attachOpen, setAttachOpen] = useState(false);
  const [quickTitle, setQuickTitle] = useState("");
  const [quickBody, setQuickBody] = useState("");
  const [quickCat, setQuickCat] = useState("Important Information");
  const [quickBusy, setQuickBusy] = useState(false);
  const [duplicateData, setDuplicateData] = useState<DuplicateCheckResponse | null>(null);

  // Evidence expandable state
  const [expandedEvidence, setExpandedEvidence] = useState<Record<number, boolean>>({});
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api
      .getSuggestedQuestions()
      .then((res) => setSuggested(res.suggestions))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const convParam = searchParams.get("conv");
    const isNew = searchParams.get("new");
    if (isNew === "1") {
      setConversationId(null);
      setMessages([]);
      setError(null);
      return;
    }
    if (convParam && !Number.isNaN(Number(convParam))) {
      const cid = Number(convParam);
      setConversationId(cid);
      api
        .getConversation(cid)
        .then((res) => {
          setMessages(res.messages);
          setError(null);
        })
        .catch(() => {
          setMessages([]);
        });
    }
  }, [searchParams]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, asking]);

  const submitQuestion = useCallback(
    async (questionText: string) => {
      const cleaned = questionText.trim();
      if (!cleaned || asking) return;
      setAsking(true);
      setError(null);
      setInput("");

      try {
        const res: AskResponse = await api.askRecallMe({
          question: cleaned,
          conversation_id: conversationId,
          top_k: topK,
          min_score: minScorePct / 100,
        });

        if (res.error) {
          setError(res.error);
          setInput(cleaned);
          return;
        }

        const finalConvId = res.conversation_id;
        if (finalConvId !== null && finalConvId !== conversationId) {
          setConversationId(finalConvId);
          router.replace(`/ask?conv=${finalConvId}`);
        }

        const newChatId = res.chat_id ?? Date.now();
        setMessages((prev) => [
          ...prev,
          {
            id: newChatId,
            question: res.question,
            answer: res.answer,
            created_at: new Date().toISOString(),
            created_display: "Just now",
            conversation_id: finalConvId,
          },
        ]);
        setMetaByChatId((prev) => ({
          ...prev,
          [newChatId]: {
            sources: res.sources,
            evidence: res.evidence,
            reasoning_chains: res.reasoning_chains,
            followup_suggestions: res.followup_suggestions,
            related_previews: res.related_previews,
            rewritten_question: res.rewritten_question,
            was_rewritten: res.was_rewritten,
            found: res.found,
          },
        }));
        refreshConversations();
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to answer question.");
        setInput(cleaned);
      } finally {
        setAsking(false);
      }
    },
    [asking, conversationId, minScorePct, refreshConversations, router, topK]
  );

  const startRecording = async () => {
    if (recording) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      audioChunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const rawBlob = new Blob(audioChunksRef.current, { type: rec.mimeType || "audio/webm" });
        setTranscribing(true);
        try {
          const wavBlob = await blobToWavBlob(rawBlob, 16000);
          const tx = await api.transcribeVoiceQuestion(wavBlob, "voice_question.wav");
          setInput(tx.transcript);
          setVoiceDuration(tx.duration_seconds);
          pushToast("Transcript ready to review or send", "success");
        } catch (err) {
          pushToast(
            "Voice transcription failed",
            "error",
            err instanceof Error ? err.message : undefined
          );
        } finally {
          setTranscribing(false);
        }
      };
      mediaRecorderRef.current = rec;
      rec.start();
      setRecording(true);
    } catch {
      pushToast("Microphone permission denied or unavailable", "error");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && recording) {
      mediaRecorderRef.current.stop();
      setRecording(false);
    }
  };

  const handleVoiceFileUpload = async (file: File) => {
    setTranscribing(true);
    try {
      const tx = await api.transcribeVoiceQuestion(file, file.name);
      setInput(tx.transcript);
      setVoiceDuration(tx.duration_seconds);
      pushToast("Audio transcribed cleanly", "success");
    } catch (err) {
      pushToast("Audio transcription error", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setTranscribing(false);
    }
  };

  const playTts = async (chatId: number, text: string) => {
    try {
      if (ttsAudioRef.current) {
        ttsAudioRef.current.pause();
      }
      setPlayingChatId(chatId);
      const wavBlob = await api.synthesizeVoiceReply(text);
      const url = URL.createObjectURL(wavBlob);
      const audio = new Audio(url);
      ttsAudioRef.current = audio;
      audio.onended = () => {
        setPlayingChatId(null);
        URL.revokeObjectURL(url);
      };
      await audio.play();
    } catch (err) {
      setPlayingChatId(null);
      pushToast("Offline TTS unavailable", "error", err instanceof Error ? err.message : undefined);
    }
  };

  const handleQuickSave = async (forceSave = false) => {
    setQuickBusy(true);
    try {
      const res = await api.createTextMemory({
        title: quickTitle,
        content: quickBody,
        category: quickCat,
        force_save: forceSave,
      });
      if (res.status === "duplicate_review") {
        setDuplicateData(res.duplicate);
      } else {
        setDuplicateData(null);
        setAttachOpen(false);
        setQuickTitle("");
        setQuickBody("");
        bumpDataVersion();
        pushToast(`Saved memory #${res.memory.id}`, "success");
      }
    } catch (err) {
      pushToast("Could not save quick note", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setQuickBusy(false);
    }
  };

  const handleQuickMerge = async (targetMemoryId: number) => {
    setQuickBusy(true);
    try {
      await api.mergeMemory({
        target_memory_id: targetMemoryId,
        new_title: quickTitle,
        new_content: quickBody,
        new_source_type: "text",
      });
      setDuplicateData(null);
      setAttachOpen(false);
      setQuickTitle("");
      setQuickBody("");
      bumpDataVersion();
      pushToast(`Merged note into Memory #${targetMemoryId}`, "success");
    } catch (err) {
      pushToast("Merge failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setQuickBusy(false);
    }
  };

  const latestMsg = messages[messages.length - 1];
  const latestMeta = latestMsg ? metaByChatId[latestMsg.id] : undefined;

  return (
    <div className="mx-auto flex max-w-4xl flex-col">
      <PageHeader
        eyebrow="Contextual & Multi-Hop Intelligence"
        title="Ask RecallMe"
        subtitle="Answers are strictly grounded in saved memories, relationships, and timeline events — never invented."
        rightSlot={
          <>
            <button
              type="button"
              onClick={() => {
                setVoiceMode((v) => !v);
                setVoiceDuration(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                voiceMode
                  ? "border-[rgba(85,214,232,0.45)] bg-[rgba(85,214,232,0.12)] text-[#55D6E8]"
                  : "border-[rgba(156,163,184,0.2)] bg-[#101625] text-[#F4F5FA]"
              }`}
            >
              <Mic className="h-3.5 w-3.5" />
              {voiceMode ? "Voice Mode On" : "Voice"}
            </button>
            <button
              type="button"
              onClick={() => setAttachOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#101625] px-3 py-1.5 text-xs font-medium text-[#F4F5FA] hover:border-[#9B7BFF]"
            >
              <Paperclip className="h-3.5 w-3.5" />
              Quick Save
            </button>
            <button
              type="button"
              onClick={() => setTuneOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#101625] px-3 py-1.5 text-xs font-medium text-[#9CA3B8] hover:text-[#F4F5FA]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Tune
            </button>
            {conversationId !== null && (
              <button
                type="button"
                onClick={() => {
                  setConversationId(null);
                  setMessages([]);
                  router.replace("/ask?new=1");
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-[rgba(155,123,255,0.3)] px-3 py-1.5 text-xs font-medium text-[#9B7BFF]"
              >
                <Plus className="h-3.5 w-3.5" />
                New Chat
              </button>
            )}
          </>
        }
      />

      {tuneOpen && (
        <div className="ns-surface mb-5 grid gap-4 p-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex justify-between text-xs text-[#9CA3B8]">
              <span>Max source memories</span>
              <span className="text-[#F4F5FA]">{topK}</span>
            </div>
            <input
              type="range"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-[#9B7BFF]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs text-[#9CA3B8]">
              <span>Minimum semantic match (%)</span>
              <span className="text-[#F4F5FA]">{minScorePct}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={80}
              step={5}
              value={minScorePct}
              onChange={(e) => setMinScorePct(Number(e.target.value))}
              className="w-full accent-[#55D6E8]"
            />
          </div>
        </div>
      )}

      {attachOpen && (
        <div className="ns-surface mb-5 space-y-3 p-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#F4F5FA]">Quick Save Memory Note</h2>
            <div className="flex items-center gap-3">
              <Link href="/capture" className="text-xs text-[#55D6E8] hover:underline">
                Full Multimodal Capture →
              </Link>
              <button
                type="button"
                onClick={() => setAttachOpen(false)}
                aria-label="Close quick save"
                className="text-[#9CA3B8]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <input
              value={quickTitle}
              onChange={(e) => setQuickTitle(e.target.value)}
              placeholder="Title..."
              className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
            />
            <select
              value={quickCat}
              onChange={(e) => setQuickCat(e.target.value)}
              className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
            >
              {DEFAULT_CATS.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
          <textarea
            rows={3}
            value={quickBody}
            onChange={(e) => setQuickBody(e.target.value)}
            placeholder="Write a quick memory note..."
            className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
          />
          <button
            type="button"
            disabled={quickBusy || !quickTitle.trim() || !quickBody.trim()}
            onClick={() => handleQuickSave(false)}
            className="rounded-md bg-[#9B7BFF] px-4 py-1.5 text-xs font-semibold text-[#080B12] disabled:opacity-50"
          >
            {quickBusy ? "Checking duplicates..." : "Save Note"}
          </button>
        </div>
      )}

      {/* Welcome / Empty Conversation State */}
      {messages.length === 0 && !error && (
        <div className="ns-ambient-hero mb-6 p-6 text-center sm:p-8">
          <h2 className="text-lg font-semibold text-[#F4F5FA]">
            Ask across your connected second brain
          </h2>
          <p className="mx-auto mt-1 max-w-xl text-xs leading-relaxed text-[#9CA3B8]">
            Follow-ups stay isolated to this conversation. AI responses are never automatically saved
            as memories.
          </p>

          <div className="mt-6 grid gap-2.5 text-left sm:grid-cols-2">
            {suggested.map((s, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => submitQuestion(s.question)}
                className="ns-elevated flex items-start justify-between gap-2 p-3.5 text-left transition-colors hover:border-[rgba(155,123,255,0.45)]"
              >
                <div>
                  <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-[#9B7BFF]">
                    {s.label}
                  </p>
                  <p className="mt-1 text-xs leading-relaxed text-[#F4F5FA]">{s.question}</p>
                </div>
                <ArrowRight className="mt-1 h-3.5 w-3.5 shrink-0 text-[#55D6E8]" />
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Conversation Stream */}
      <div className="space-y-6">
        {messages.map((msg) => {
          const meta = metaByChatId[msg.id];
          const sources = meta?.sources || [];
          const evidence = meta?.evidence;
          const chains = meta?.reasoning_chains || [];
          const relatedPreviews = meta?.related_previews || [];
          const evOpen = expandedEvidence[msg.id] ?? false;

          return (
            <div key={msg.id} className="space-y-3">
              {/* User message */}
              <div className="flex justify-end">
                <div className="max-w-[85%] rounded-[12px] border border-[rgba(155,123,255,0.28)] bg-[#151C2C] px-4 py-2.5 text-sm leading-relaxed text-[#F4F5FA]">
                  {msg.question}
                </div>
              </div>

              {/* Assistant grounded response */}
              <div className="ns-surface p-5">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#9B7BFF]">
                      RecallMe Intelligence
                    </span>
                    {meta?.was_rewritten && meta.rewritten_question && (
                      <ToneBadge tone="cyan">Searched as: {meta.rewritten_question}</ToneBadge>
                    )}
                    {evidence && evidence.evidence_level !== "None" && (
                      <ToneBadge
                        tone={
                          evidence.evidence_level === "High"
                            ? "cyan"
                            : evidence.evidence_level === "Partial" ||
                              evidence.evidence_level === "Low"
                            ? "amber"
                            : "violet"
                        }
                      >
                        <ShieldCheck className="h-3 w-3" />
                        {evidence.evidence_level} Evidence
                      </ToneBadge>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => playTts(msg.id, msg.answer)}
                    className="inline-flex items-center gap-1 rounded-md border border-[rgba(156,163,184,0.18)] px-2 py-1 text-[11px] text-[#9CA3B8] hover:text-[#F4F5FA]"
                  >
                    <Volume2 className="h-3 w-3 text-[#55D6E8]" />
                    {playingChatId === msg.id ? "Playing..." : "Listen"}
                  </button>
                </div>

                <div className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-[#F4F5FA]">
                  {msg.answer}
                </div>

                {/* Expandable Evidence & Multi-Hop Reasoning Panel */}
                {(evidence && evidence.evidence_level !== "None") || sources.length > 0 ? (
                  <div className="mt-4 border-t border-[rgba(156,163,184,0.12)] pt-3">
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedEvidence((prev) => ({ ...prev, [msg.id]: !evOpen }))
                      }
                      className="flex w-full items-center justify-between text-xs font-medium text-[#55D6E8]"
                    >
                      <span>
                        Evidence & Citations ({sources.length} source memory
                        {sources.length === 1 ? "" : "ies"})
                      </span>
                      {evOpen ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                    </button>

                    {evOpen && (
                      <div className="mt-3 space-y-3">
                        {evidence && (
                          <div className="rounded-lg border border-[rgba(156,163,184,0.14)] bg-[#080B12] p-3 text-xs">
                            <p className="text-[#9CA3B8]">
                              Direct supporting memories:{" "}
                              <strong className="text-[#F4F5FA]">
                                {evidence.direct_memory_ids.length}
                              </strong>{" "}
                              • Linked inferences:{" "}
                              <strong className="text-[#F4F5FA]">
                                {evidence.inferred_links.length}
                              </strong>
                            </p>
                            {chains.length > 0 && (
                              <div className="mt-2 space-y-1">
                                <p className="font-medium text-[#9B7BFF]">
                                  Multi-Hop Reasoning Chain
                                </p>
                                {chains.map((ch, cidx) => (
                                  <p key={cidx} className="font-mono text-[11px] text-[#55D6E8]">
                                    {ch}
                                  </p>
                                ))}
                              </div>
                            )}
                            {evidence.incomplete_notes.length > 0 && (
                              <p className="mt-2 text-[#F3B969]">
                                Partial / Unestablished: {evidence.incomplete_notes.join(" ")}
                              </p>
                            )}
                          </div>
                        )}

                        <div className="grid gap-2 sm:grid-cols-2">
                          {sources.map((src) => (
                            <div
                              key={src.memory_id}
                              className="ns-elevated flex flex-col justify-between gap-2 p-3 text-xs"
                            >
                              <div>
                                <div className="flex items-start justify-between gap-2">
                                  <span className="font-medium text-[#F4F5FA]">{src.title}</span>
                                  <ToneBadge
                                    tone={src.evidence_type === "direct" ? "amber" : "cyan"}
                                  >
                                    {src.evidence_type === "direct"
                                      ? "Direct"
                                      : `Hop ${src.hop_depth}`}
                                  </ToneBadge>
                                </div>
                                <p className="mt-0.5 text-[11px] text-[#9CA3B8]">
                                  {src.category} • Saved {src.created_display}
                                </p>
                                {src.event_dates.length > 0 && (
                                  <p className="mt-1 text-[11px] text-[#9B7BFF]">
                                    Timeline: {src.event_dates.slice(0, 2).join(" | ")}
                                  </p>
                                )}
                                <p className="mt-1.5 line-clamp-2 text-[#9CA3B8]">{src.snippet}</p>
                              </div>
                              <button
                                type="button"
                                onClick={() => openMemoryModal(src.memory_id)}
                                className="inline-flex items-center gap-1 self-start text-[11px] font-medium text-[#F3B969] hover:underline"
                              >
                                Open Original Memory #{src.memory_id}
                                <ExternalLink className="h-3 w-3" />
                              </button>
                            </div>
                          ))}
                        </div>

                        {relatedPreviews.length > 0 && (
                          <div className="space-y-1.5">
                            <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                              <GitBranch className="h-3 w-3 text-[#55D6E8]" /> Related Memory Previews
                            </p>
                            <div className="flex flex-wrap gap-2">
                              {relatedPreviews.map((rp) => (
                                <button
                                  key={rp.memory_id}
                                  type="button"
                                  onClick={() => openMemoryModal(rp.memory_id)}
                                  className="rounded-md border border-[rgba(85,214,232,0.28)] bg-[rgba(85,214,232,0.08)] px-2.5 py-1 text-[11px] text-[#55D6E8] hover:bg-[rgba(85,214,232,0.16)]"
                                >
                                  #{rp.memory_id} {rp.title} ({rp.relationship_type})
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
            </div>
          );
        })}

        {asking && (
          <div className="ns-surface animate-pulse p-5">
            <div className="h-3 w-36 rounded bg-[#151C2C]" />
            <div className="mt-3 h-4 w-5/6 rounded bg-[#151C2C]" />
            <div className="mt-2 h-4 w-2/3 rounded bg-[#151C2C]" />
          </div>
        )}

        {error && <ErrorBanner message={error} onRetry={() => input && submitQuestion(input)} />}

        {/* Contextual Follow-up Suggestions */}
        {!asking && latestMeta?.followup_suggestions && latestMeta.followup_suggestions.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-[11px] font-medium text-[#9CA3B8]">Follow-up:</span>
            {latestMeta.followup_suggestions.map((fu, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => submitQuestion(fu)}
                className="rounded-full border border-[rgba(155,123,255,0.3)] bg-[rgba(155,123,255,0.08)] px-3 py-1 text-xs text-[#C4B5FD] hover:bg-[rgba(155,123,255,0.16)]"
              >
                {fu}
              </button>
            ))}
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Voice Controls Bar when Voice Mode enabled */}
      {voiceMode && (
        <div className="ns-surface mt-5 flex flex-wrap items-center justify-between gap-3 p-4">
          <div>
            <p className="text-xs font-semibold text-[#F4F5FA]">
              Voice Input (Local Whisper • Explicit Activation Only)
            </p>
            <p className="text-[11px] text-[#9CA3B8]">
              {transcribing
                ? "Transcribing locally..."
                : voiceDuration !== null
                ? `Transcript ready (${voiceDuration.toFixed(1)}s) — edit below before sending.`
                : "Click Record to speak or upload a WAV/MP3/M4A question."}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {!recording ? (
              <button
                type="button"
                onClick={startRecording}
                disabled={transcribing}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#55D6E8] px-3.5 py-2 text-xs font-semibold text-[#080B12] disabled:opacity-50"
              >
                <Mic className="h-3.5 w-3.5" />
                Record
              </button>
            ) : (
              <button
                type="button"
                onClick={stopRecording}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#F3B969] px-3.5 py-2 text-xs font-semibold text-[#080B12]"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Recording
              </button>
            )}
            <label className="cursor-pointer rounded-lg border border-[rgba(156,163,184,0.22)] px-3 py-2 text-xs text-[#9CA3B8] hover:text-[#F4F5FA]">
              Upload Audio
              <input
                type="file"
                accept=".wav,.mp3,.m4a"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleVoiceFileUpload(f);
                }}
              />
            </label>
          </div>
        </div>
      )}

      {/* Composer */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submitQuestion(input);
        }}
        className="sticky bottom-16 z-20 mt-6 rounded-[12px] border border-[rgba(156,163,184,0.24)] bg-[#101625]/95 p-2 shadow-2xl backdrop-blur-md md:bottom-4"
      >
        <div className="flex items-center gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              voiceMode
                ? "Speak or edit your transcribed question here..."
                : "Ask anything across your memories, people, courses, projects, or timeline..."
            }
            className="w-full bg-transparent px-3 py-2 text-sm text-[#F4F5FA] placeholder-[#9CA3B8] focus:outline-none"
          />
          <button
            type="submit"
            disabled={asking || !input.trim()}
            aria-label="Send question"
            className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#9B7BFF] px-4 py-2 text-xs font-semibold text-[#080B12] hover:opacity-90 disabled:opacity-45"
          >
            <Send className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Ask</span>
          </button>
        </div>
      </form>

      <DuplicateReviewModal
        duplicate={duplicateData}
        draftTitle={quickTitle}
        busy={quickBusy}
        onMerge={handleQuickMerge}
        onSaveAnyway={() => handleQuickSave(true)}
        onDiscard={() => setDuplicateData(null)}
      />
    </div>
  );
}

export default function AskPage() {
  return (
    <Suspense fallback={<div className="ns-surface h-48 animate-pulse p-6" />}>
      <AskContent />
    </Suspense>
  );
}
