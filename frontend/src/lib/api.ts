import type {
  AskResponse,
  ChatMessageItem,
  ConversationItem,
  DashboardPayload,
  DuplicateCheckResponse,
  KnowledgeGraphEdge,
  KnowledgeGraphNode,
  MemoryRecord,
  RelationshipRecord,
  TimelineEventRecord,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...options,
    headers: {
      ...(options?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(options?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (payload?.detail) {
        detail = String(payload.detail);
      }
    } catch {
      // Ignore parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<{ status: string; product: string; total_memories: number }>("/api/v1/health"),

  getDashboard: () => requestJson<DashboardPayload>("/api/v1/dashboard"),

  listMemories: (params: Record<string, string | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== "All") qs.set(k, v);
    });
    return requestJson<{
      memories: MemoryRecord[];
      available_tags: string[];
      categories: string[];
      source_types: string[];
    }>(`/api/v1/memories?${qs.toString()}`);
  },

  hybridSearch: (params: Record<string, string>) => {
    const qs = new URLSearchParams(params);
    return requestJson<{
      results: Array<{
        memory: MemoryRecord;
        rrf_score: number | null;
        semantic_score: number | null;
        rerank_score: number | null;
        reranked: boolean;
        retrieval_sources: string[];
        matched_text: string;
      }>;
    }>(`/api/v1/memories/search?${qs.toString()}`);
  },

  getMemoryDetail: (id: number) =>
    requestJson<{
      memory: MemoryRecord;
      related: Array<{
        relationship: RelationshipRecord;
        related_memory: MemoryRecord;
        relationship_type: string;
        explanation: string;
        confidence: number;
        direction: string;
      }>;
      timeline_events: TimelineEventRecord[];
      merge_history: Array<{
        id: number;
        target_memory_id: number;
        merged_title: string;
        added_content: string;
        added_source_type: string;
        merged_summary: string;
        merged_at: string;
      }>;
    }>(`/api/v1/memories/${id}`),

  createTextMemory: (body: {
    title: string;
    content: string;
    category: string;
    person?: string;
    tags?: string;
    summary?: string;
    force_save?: boolean;
  }) =>
    requestJson<
      | { status: "saved"; memory: MemoryRecord }
      | { status: "duplicate_review"; duplicate: DuplicateCheckResponse }
    >("/api/v1/memories/text", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  mergeMemory: (body: {
    target_memory_id: number;
    new_title: string;
    new_content: string;
    new_extracted_text?: string;
    new_person?: string;
    new_tags?: string;
    new_source_type?: string;
    staged_id?: string | null;
  }) =>
    requestJson<{ status: "merged"; memory: MemoryRecord; merge_record_id: number }>(
      "/api/v1/memories/merge",
      {
        method: "POST",
        body: JSON.stringify(body),
      }
    ),

  updateMemory: (
    id: number,
    body: {
      title: string;
      original_content: string;
      category: string;
      person: string;
      tags: string;
      summary?: string;
      extracted_text?: string;
    }
  ) =>
    requestJson<{ memory: MemoryRecord }>(`/api/v1/memories/${id}`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  deleteMemory: (id: number) =>
    requestJson<{ deleted: boolean; memory_id: number }>(`/api/v1/memories/${id}`, {
      method: "DELETE",
    }),

  suggestCategory: (title: string, content: string) =>
    requestJson<{ category: string }>("/api/v1/capture/suggest-category", {
      method: "POST",
      body: JSON.stringify({ title, content }),
    }),

  transcribeAudioUpload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<{
      transcript: string;
      language: string;
      suggested_title: string;
      suggested_summary: string;
      suggested_category: string;
      staged_id: string;
      filename: string;
      size_bytes: number;
    }>("/api/v1/capture/audio/transcribe", { method: "POST", body: fd });
  },

  extractImageOcr: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<{
      extracted_text: string;
      has_text: boolean;
      dimensions: [number, number];
      suggested_title: string;
      suggested_summary: string;
      suggested_category: string;
      staged_id: string;
      filename: string;
      size_bytes: number;
    }>("/api/v1/capture/image/ocr", { method: "POST", body: fd });
  },

  extractPdfText: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return requestJson<{
      extracted_text: string;
      page_count: number;
      pages_with_text: number;
      is_scanned: boolean;
      warning: string;
      suggested_title: string;
      suggested_summary: string;
      suggested_category: string;
      staged_id: string;
      filename: string;
      size_bytes: number;
    }>("/api/v1/capture/pdf/extract", { method: "POST", body: fd });
  },

  saveMultimodalMemory: (body: {
    source_type: "audio" | "image" | "pdf";
    staged_id: string;
    title: string;
    extracted_text: string;
    category: string;
    person?: string;
    tags?: string;
    summary?: string;
    page_count?: number;
    force_save?: boolean;
  }) =>
    requestJson<
      | { status: "saved"; memory: MemoryRecord }
      | { status: "duplicate_review"; duplicate: DuplicateCheckResponse; staged_id: string }
    >("/api/v1/capture/save-multimodal", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  discardStagedUpload: (stagedId: string) =>
    requestJson<{ cleaned: boolean }>(`/api/v1/capture/staged/${encodeURIComponent(stagedId)}`, {
      method: "DELETE",
    }),

  getSuggestedQuestions: () =>
    requestJson<{ suggestions: Array<{ label: string; question: string; icon: string }> }>(
      "/api/v1/chat/suggested-questions"
    ),

  listConversations: () =>
    requestJson<{ conversations: ConversationItem[] }>("/api/v1/conversations"),

  getConversation: (id: number) =>
    requestJson<{ conversation: ConversationItem; messages: ChatMessageItem[] }>(
      `/api/v1/conversations/${id}`
    ),

  deleteConversation: (id: number) =>
    requestJson<{ deleted: boolean }>(`/api/v1/conversations/${id}`, { method: "DELETE" }),

  askRecallMe: (body: {
    question: string;
    conversation_id?: number | null;
    top_k?: number;
    min_score?: number;
  }) =>
    requestJson<AskResponse>("/api/v1/chat/ask", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  transcribeVoiceQuestion: (blob: Blob, filename = "voice_question.wav") => {
    const fd = new FormData();
    fd.append("file", blob, filename);
    return requestJson<{ transcript: string; duration_seconds: number; language: string }>(
      "/api/v1/chat/voice/transcribe",
      { method: "POST", body: fd }
    );
  },

  synthesizeVoiceReply: async (text: string): Promise<Blob> => {
    const res = await fetch("/api/v1/chat/voice/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      throw new Error("Offline voice synthesis is unavailable.");
    }
    return res.blob();
  },

  getGraph: (params: { entity_types?: string[]; relationship_type?: string; search?: string } = {}) => {
    const qs = new URLSearchParams();
    if (params.entity_types?.length) qs.set("entity_types", params.entity_types.join(","));
    if (params.relationship_type && params.relationship_type !== "All") {
      qs.set("relationship_type", params.relationship_type);
    }
    if (params.search?.trim()) qs.set("search", params.search.trim());
    return requestJson<{
      nodes: KnowledgeGraphNode[];
      edges: KnowledgeGraphEdge[];
      stats: {
        total_nodes: number;
        total_edges: number;
        by_node_type: Record<string, number>;
        by_edge_type: Record<string, number>;
      };
      available_node_types: string[];
      available_edge_types: string[];
    }>(`/api/v1/graph?${qs.toString()}`);
  },

  getGraphNode: (nodeKey: string) =>
    requestJson<{
      node: KnowledgeGraphNode;
      connections: Array<{
        edge: KnowledgeGraphEdge;
        neighbor: KnowledgeGraphNode;
        direction: "incoming" | "outgoing";
      }>;
      source_memories: MemoryRecord[];
    }>(`/api/v1/graph/node/${encodeURIComponent(nodeKey)}`),

  discoverRelationships: () =>
    requestJson<{ memories_scanned: number; connections_created: number }>("/api/v1/graph/discover", {
      method: "POST",
    }),

  deleteRelationship: (id: number) =>
    requestJson<{ deleted: boolean }>(`/api/v1/relationships/${id}`, { method: "DELETE" }),

  getTimeline: (params: Record<string, string | undefined> = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v && v !== "All") qs.set(k, v);
    });
    return requestJson<{
      events: Array<{
        event: TimelineEventRecord;
        memory: MemoryRecord;
        event_date_display: string;
        saved_date_display: string;
      }>;
      filter_options: {
        years: string[];
        months: string[];
        categories: string[];
        people: string[];
        technologies: string[];
        projects: string[];
      };
      categories: string[];
      date_precisions: string[];
      stats: {
        total_events: number;
        dated_events: number;
        unknown_date_events: number;
        events_by_category: Record<string, number>;
      };
    }>(`/api/v1/timeline?${qs.toString()}`);
  },

  createTimelineEvent: (body: {
    memory_id: number;
    event_title: string;
    event_description: string;
    event_date: string;
    date_precision: string;
    event_category: string;
    entities: string;
  }) =>
    requestJson<{ event: TimelineEventRecord }>("/api/v1/timeline/events", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  updateTimelineEvent: (
    eventId: number,
    body: {
      event_title: string;
      event_description: string;
      event_date: string;
      date_precision: string;
      event_category: string;
      entities: string;
    }
  ) =>
    requestJson<{ event: TimelineEventRecord }>(`/api/v1/timeline/events/${eventId}`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  deleteTimelineEvent: (eventId: number) =>
    requestJson<{ deleted: boolean }>(`/api/v1/timeline/events/${eventId}`, { method: "DELETE" }),

  extractMissingTimeline: () =>
    requestJson<{ memories_scanned: number; events_created: number; errors: number }>(
      "/api/v1/timeline/extract",
      { method: "POST" }
    ),

  getInsights: () =>
    requestJson<{
      stats: DashboardPayload["stats"];
      activity: DashboardPayload["activity"];
      top_technologies: DashboardPayload["insights"]["top_technologies"];
      top_people: DashboardPayload["insights"]["top_people"];
      active_projects: DashboardPayload["insights"]["active_projects"];
      top_courses: DashboardPayload["insights"]["top_courses"];
      knowledge_areas: DashboardPayload["insights"]["knowledge_areas"];
      top_tags: DashboardPayload["insights"]["top_tags"];
      recent_relationships: DashboardPayload["insights"]["recent_relationships"];
      recently_connected_memories: DashboardPayload["insights"]["recently_connected_memories"];
      total_relationships: number;
      timeline_stats: DashboardPayload["insights"]["timeline_stats"];
    }>("/api/v1/insights"),

  getSettings: () =>
    requestJson<{
      product: string;
      provider: string;
      active_model: string;
      env_detected: boolean;
      gemini_configured: boolean;
      voice_enabled: boolean;
      tts_enabled: boolean;
      tts_available: boolean;
      max_upload_size_mb: number;
      sqlite_path: string;
      memory_stats: DashboardPayload["stats"];
      vector_stats: {
        embedding_model: string;
        chroma_dir: string;
        indexed_memories: number;
        chunk_count: number;
      };
    }>("/api/v1/settings"),

  testGemini: () => requestJson<{ ok: boolean; message: string }>("/api/v1/settings/test-gemini", { method: "POST" }),

  rebuildIndex: () => requestJson<{ chunks_indexed: number }>("/api/v1/settings/rebuild-index", { method: "POST" }),

  backfillSmart: () =>
    requestJson<{ total: number; updated: number; skipped: number; errors: number }>(
      "/api/v1/settings/backfill-smart",
      { method: "POST" }
    ),
};
