"""Data models representing RecallMe AI records."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Memory:
    """Represents a saved memory item with its associated tags and extracted entities."""

    id: int
    title: str
    original_content: str
    extracted_text: str
    summary: str
    category: str
    person: str
    source_type: str
    created_at: str
    updated_at: str
    tags: list[str] = field(default_factory=list)
    entities: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class Tag:
    """Represents a normalized tag stored in SQLite."""

    id: int
    tag_name: str


@dataclass
class Conversation:
    """Represents an isolated multi-turn conversation session."""

    id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass
class ChatMessage:
    """Represents a saved Q&A exchange in chat_history."""

    id: int
    question: str
    answer: str
    created_at: str
    conversation_id: int | None = None


@dataclass
class MemoryMergeRecord:
    """Audit record documenting when and how a memory merge occurred."""

    id: int
    target_memory_id: int
    merged_title: str
    added_content: str
    added_source_type: str
    merged_summary: str
    merged_at: str


@dataclass
class MemoryRelationship:
    """Directed factual relationship connecting two saved memories."""

    id: int
    source_memory_id: int
    target_memory_id: int
    relationship_type: str
    explanation: str
    confidence: float
    created_at: str
    updated_at: str


@dataclass
class TimelineEvent:
    """Structured chronological timeline event linked to a saved memory."""

    id: int
    memory_id: int
    event_title: str
    event_description: str
    event_date: str
    date_precision: str
    event_category: str
    entities: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    is_manual: bool = False


@dataclass
class KnowledgeGraphNode:
    """Deduplicated node in the Personal Knowledge Graph."""

    node_key: str
    node_type: str
    label: str
    memory_id: int | None = None
    source_memory_ids: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class KnowledgeGraphEdge:
    """Deduplicated directed or factual edge in the Personal Knowledge Graph."""

    source_node_key: str
    target_node_key: str
    edge_type: str
    label: str
    confidence: float = 1.0
    is_direct: bool = True
    explanation: str = ""
    source_memory_ids: list[int] = field(default_factory=list)
