"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  ExternalLink,
  Loader2,
  RotateCcw,
  Search,
  Share2,
  Sparkles,
} from "lucide-react";
import { api } from "@/lib/api";
import type { KnowledgeGraphEdge, KnowledgeGraphNode, MemoryRecord } from "@/lib/types";
import { NeuralGraphCanvas } from "@/components/neural/NeuralGraphCanvas";
import { useShell } from "@/components/shell/AppShell";
import { EmptyState, ErrorBanner, PageHeader, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

const ENTITY_TYPES = [
  { key: "memory", label: "Memories" },
  { key: "person", label: "People" },
  { key: "organization", label: "Organizations" },
  { key: "technology", label: "Technologies" },
  { key: "course", label: "Courses" },
  { key: "project", label: "Projects" },
  { key: "place", label: "Places" },
  { key: "timeline_event", label: "Timeline Events" },
];

export default function NeuralGraphPage() {
  const { openMemoryModal, dataVersion, bumpDataVersion } = useShell();
  const { pushToast } = useToast();

  const [nodes, setNodes] = useState<KnowledgeGraphNode[]>([]);
  const [edges, setEdges] = useState<KnowledgeGraphEdge[]>([]);
  const [availableEdgeTypes, setAvailableEdgeTypes] = useState<string[]>([]);
  const [stats, setStats] = useState({ total_nodes: 0, total_edges: 0 });

  const [entityFilters, setEntityFilters] = useState<string[]>([]);
  const [relationshipFilter, setRelationshipFilter] = useState("All");
  const [search, setSearch] = useState("");
  const [selectedNodeKey, setSelectedNodeKey] = useState<string | null>(null);
  const [nodeDetail, setNodeDetail] = useState<{
    node: KnowledgeGraphNode;
    connections: Array<{
      edge: KnowledgeGraphEdge;
      neighbor: KnowledgeGraphNode;
      direction: "incoming" | "outgoing";
    }>;
    source_memories: MemoryRecord[];
  } | null>(null);

  const [loading, setLoading] = useState(true);
  const [discovering, setDiscovering] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadGraph = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getGraph({
        entity_types: entityFilters.length ? entityFilters : undefined,
        relationship_type: relationshipFilter,
        search,
      });
      setNodes(res.nodes);
      setEdges(res.edges);
      setStats({ total_nodes: res.stats.total_nodes, total_edges: res.stats.total_edges });
      setAvailableEdgeTypes(res.available_edge_types);
      setSelectedNodeKey((prev) => {
        if (prev && res.nodes.some((n) => n.node_key === prev)) return prev;
        return res.nodes[0]?.node_key ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load knowledge graph.");
    } finally {
      setLoading(false);
    }
  }, [entityFilters, relationshipFilter, search]);

  useEffect(() => {
    const t = setTimeout(loadGraph, 150);
    return () => clearTimeout(t);
  }, [loadGraph, dataVersion]);

  useEffect(() => {
    if (!selectedNodeKey) {
      setNodeDetail(null);
      return;
    }
    let cancelled = false;
    api
      .getGraphNode(selectedNodeKey)
      .then((res) => {
        if (!cancelled) setNodeDetail(res);
      })
      .catch(() => {
        if (!cancelled) setNodeDetail(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedNodeKey]);

  const toggleEntityType = (key: string) => {
    setEntityFilters((prev) =>
      prev.includes(key) ? prev.filter((item) => item !== key) : [...prev, key]
    );
  };

  const handleDiscover = async () => {
    setDiscovering(true);
    try {
      const res = await api.discoverRelationships();
      pushToast(
        `Scanned ${res.memories_scanned} memory/memories`,
        "success",
        `Created ${res.connections_created} new relationship(s).`
      );
      bumpDataVersion();
      await loadGraph();
    } catch (err) {
      pushToast("Discovery failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setDiscovering(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Signature Experience"
        title="Neural Graph"
        subtitle="Explore persisted entities, semantic relationships, and timeline connections across your saved knowledge."
        rightSlot={
          <>
            <button
              type="button"
              onClick={() => {
                setEntityFilters([]);
                setRelationshipFilter("All");
                setSearch("");
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#101625] px-3 py-2 text-xs text-[#9CA3B8] hover:text-[#F4F5FA]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Graph
            </button>
            <button
              type="button"
              disabled={discovering}
              onClick={handleDiscover}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#9B7BFF] px-3.5 py-2 text-xs font-semibold text-[#080B12] disabled:opacity-50"
            >
              {discovering ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Discover Connections
            </button>
          </>
        }
      />

      {/* Filter Toolbar */}
      <section className="ns-surface space-y-3 p-4">
        <div className="grid gap-3 md:grid-cols-[1.5fr_1fr]">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#9CA3B8]" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search node by title, person, technology, course, project..."
              className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] py-2 pl-9 pr-3 text-sm text-[#F4F5FA]"
            />
          </div>
          <select
            aria-label="Filter by relationship type"
            value={relationshipFilter}
            onChange={(e) => setRelationshipFilter(e.target.value)}
            className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
          >
            <option value="All">All Relationship & Edge Types</option>
            {availableEdgeTypes.map((et) => (
              <option key={et} value={et}>
                {et}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {ENTITY_TYPES.map((et) => {
            const active = entityFilters.includes(et.key);
            return (
              <button
                key={et.key}
                type="button"
                onClick={() => toggleEntityType(et.key)}
                className={`rounded-full border px-3 py-1 text-[11px] font-medium transition-colors ${
                  active
                    ? "border-[rgba(85,214,232,0.45)] bg-[rgba(85,214,232,0.14)] text-[#55D6E8]"
                    : "border-[rgba(156,163,184,0.2)] bg-[#080B12] text-[#9CA3B8] hover:text-[#F4F5FA]"
                }`}
              >
                {et.label}
              </button>
            );
          })}
        </div>
      </section>

      {error && <ErrorBanner message={error} onRetry={loadGraph} />}

      {loading ? (
        <div className="h-[440px] animate-pulse rounded-[10px] bg-[#101625]" />
      ) : nodes.length === 0 ? (
        <EmptyState
          icon={Share2}
          title="No graph nodes or connections match these filters"
          description="Save memories with people, technologies, courses, projects, or timeline events, or click Discover Connections."
        />
      ) : (
        <div className="grid gap-4 lg:grid-cols-[1.8fr_1fr]">
          <div>
            <NeuralGraphCanvas
              nodes={nodes}
              edges={edges}
              selectedNodeKey={selectedNodeKey}
              onSelectNode={setSelectedNodeKey}
              heightClass="h-[460px]"
            />
            <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9CA3B8]">
              <span>
                Visible: <strong className="text-[#F4F5FA]">{stats.total_nodes}</strong> nodes •{" "}
                <strong className="text-[#F4F5FA]">{stats.total_edges}</strong> edges
              </span>
              <span>Scroll to zoom • Drag canvas to pan • Click node to inspect</span>
            </div>
          </div>

          {/* Node Inspector */}
          <aside className="ns-surface flex flex-col justify-between p-5">
            {nodeDetail ? (
              <div className="space-y-4">
                <div>
                  <p className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#55D6E8]">
                    Node Inspector
                  </p>
                  <div className="mt-2 flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-semibold text-[#F4F5FA]">
                      {nodeDetail.node.label}
                    </h2>
                    <ToneBadge
                      tone={nodeDetail.node.node_type === "memory" ? "amber" : "violet"}
                    >
                      {nodeDetail.node.node_type.replace("_", " ")}
                    </ToneBadge>
                  </div>
                  {typeof nodeDetail.node.metadata?.summary === "string" &&
                    nodeDetail.node.metadata.summary && (
                      <p className="mt-2 text-xs leading-relaxed text-[#9CA3B8]">
                        {nodeDetail.node.metadata.summary}
                      </p>
                    )}
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                    Connected Nodes ({nodeDetail.connections.length})
                  </p>
                  {nodeDetail.connections.length === 0 ? (
                    <p className="text-xs text-[#9CA3B8]">No visible edges for this node.</p>
                  ) : (
                    <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
                      {nodeDetail.connections.map((c, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setSelectedNodeKey(c.neighbor.node_key)}
                          className="ns-elevated flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs hover:border-[#55D6E8]"
                        >
                          <div className="min-w-0">
                            <p className="truncate font-medium text-[#F4F5FA]">
                              {c.direction === "outgoing" ? "→" : "←"} {c.neighbor.label}
                            </p>
                            <p className="truncate text-[11px] text-[#55D6E8]">
                              {c.edge.label}
                              {!c.edge.is_direct
                                ? ` (${Math.round(c.edge.confidence * 100)}%)`
                                : ""}
                            </p>
                          </div>
                          <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[#9CA3B8]" />
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {nodeDetail.source_memories.length > 0 && (
                  <div className="border-t border-[rgba(156,163,184,0.14)] pt-3">
                    <p className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                      Original Source Memories
                    </p>
                    <div className="space-y-1.5">
                      {nodeDetail.source_memories.map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => openMemoryModal(m.id)}
                          className="flex w-full items-center justify-between gap-2 rounded-md border border-[rgba(243,185,105,0.3)] bg-[rgba(243,185,105,0.08)] px-3 py-2 text-left text-xs font-medium text-[#F3B969] hover:bg-[rgba(243,185,105,0.16)]"
                        >
                          <span className="truncate">
                            #{m.id} — {m.title}
                          </span>
                          <ExternalLink className="h-3.5 w-3.5 shrink-0" />
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-[#9CA3B8]">Click any node to inspect its details.</p>
            )}
          </aside>
        </div>
      )}
    </div>
  );
}
