export interface MemoryRecord {
  id: number;
  title: string;
  original_content: string;
  extracted_text: string;
  summary: string;
  category: string;
  person: string;
  source_type: "text" | "audio" | "image" | "pdf";
  created_at: string;
  created_display: string;
  updated_at: string;
  tags: string[];
  entities: Record<string, string[]>;
  relationship_count?: number;
}

export interface TimelineEventRecord {
  id: number;
  memory_id: number;
  event_title: string;
  event_description: string;
  event_date: string;
  date_precision: "exact" | "month" | "year" | "unknown";
  event_date_display: string;
  event_category: string;
  entities: string[];
  created_at: string;
  updated_at: string;
  is_manual: boolean;
}

export interface RelationshipRecord {
  id: number;
  source_memory_id: number;
  target_memory_id: number;
  relationship_type: string;
  explanation: string;
  confidence: number;
  created_at: string;
  updated_at: string;
}

export interface KnowledgeGraphNode {
  node_key: string;
  node_type:
    | "memory"
    | "person"
    | "organization"
    | "technology"
    | "course"
    | "project"
    | "place"
    | "timeline_event";
  label: string;
  memory_id: number | null;
  source_memory_ids: number[];
  metadata: Record<string, unknown>;
}

export interface KnowledgeGraphEdge {
  source_node_key: string;
  target_node_key: string;
  edge_type: string;
  label: string;
  confidence: number;
  is_direct: boolean;
  explanation: string;
  source_memory_ids: number[];
}

export interface SourceReference {
  memory_id: number;
  title: string;
  created_at: string;
  created_display: string;
  category: string;
  person: string;
  source_type: string;
  score: number | null;
  snippet: string;
  rrf_score: number | null;
  retrieval_sources: string[];
  rerank_score: number | null;
  reranked: boolean;
  event_dates: string[];
  evidence_type: string;
  hop_depth: number;
  evidence_note: string;
}

export interface EvidenceAssessment {
  evidence_level: "High" | "Moderate" | "Partial" | "Low" | "None";
  direct_memory_ids: number[];
  inferred_links: Array<{
    from_memory_id: number;
    to_memory_id: number;
    from_title: string;
    to_title: string;
    bridge_label: string;
    evidence_type: string;
    explanation: string;
    confidence: number;
    is_low_confidence: boolean;
  }>;
  claims: Array<{
    claim_kind: string;
    summary: string;
    source_memory_ids: number[];
    source_titles: string[];
    is_direct: boolean;
    confidence: number | null;
  }>;
  incomplete_notes: string[];
  reasoning_chains: string[];
  has_low_confidence_inference: boolean;
}

export interface RelatedPreview {
  memory_id: number;
  title: string;
  category: string;
  relationship_type: string;
  explanation: string;
  confidence: number;
}

export interface AskResponse {
  question: string;
  answer: string;
  found: boolean;
  error: string | null;
  chat_id: number | null;
  conversation_id: number | null;
  rewritten_question: string | null;
  was_rewritten: boolean;
  sources: SourceReference[];
  evidence: EvidenceAssessment | null;
  reasoning_chains: string[];
  followup_suggestions: string[];
  related_previews: RelatedPreview[];
}

export interface ConversationItem {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatMessageItem {
  id: number;
  question: string;
  answer: string;
  created_at: string;
  created_display?: string;
  conversation_id: number | null;
}

export interface DuplicateCandidate {
  memory: MemoryRecord;
  level: "high" | "medium" | "low";
  reason: string;
  is_exact_match: boolean;
  semantic_score: number | null;
  rerank_score: number | null;
  rrf_score: number | null;
  retrieval_sources: string[];
}

export interface DuplicateCheckResponse {
  enabled: boolean;
  level: "high" | "medium" | "low";
  has_duplicates: boolean;
  best_match: DuplicateCandidate | null;
  candidates: DuplicateCandidate[];
}

export interface DashboardPayload {
  stats: {
    total_memories: number;
    saved_today: number;
    by_source: Record<string, number>;
    by_category: Record<string, number>;
  };
  activity: Array<{ date: string; count: number }>;
  insights: {
    top_technologies: Array<{ name: string; mentions: number }>;
    top_people: Array<{ name: string; mentions: number }>;
    active_projects: Array<{ name: string; mentions: number }>;
    top_courses: Array<{ name: string; mentions: number }>;
    knowledge_areas: Array<{ category: string; memories: number }>;
    top_tags: Array<{ tag: string; memories: number }>;
    recent_relationships: Array<{
      relationship_id: number;
      source_id: number;
      source_title: string;
      target_id: number;
      target_title: string;
      relationship_type: string;
      explanation: string;
      confidence: number;
      updated_at: string;
    }>;
    recently_connected_memories: Array<{
      memory_id: number;
      title: string;
      category: string;
      updated_at: string;
    }>;
    total_relationships: number;
    timeline_stats: {
      total_events: number;
      dated_events: number;
      unknown_date_events: number;
      events_by_category: Record<string, number>;
      learning_activity: Array<{ period: string; events: number }>;
      recent_events: Array<{
        event: TimelineEventRecord;
        memory_id: number;
        memory_title: string;
        saved_date_display: string;
      }>;
    };
  };
  graph_preview: {
    nodes: KnowledgeGraphNode[];
    edges: KnowledgeGraphEdge[];
    stats: {
      total_nodes: number;
      total_edges: number;
      by_node_type: Record<string, number>;
      by_edge_type: Record<string, number>;
    };
  };
  recent_memories: MemoryRecord[];
}
