"use client";

import React, { useEffect, useState } from "react";
import { Activity, BookOpen, Code2, FolderKanban, GitBranch, Users } from "lucide-react";
import { api } from "@/lib/api";
import { useShell } from "@/components/shell/AppShell";
import { ErrorBanner, PageHeader, SkeletonGrid, ToneBadge } from "@/components/ui/StateViews";

type InsightsResponse = Awaited<ReturnType<typeof api.getInsights>>;

export default function PersonalInsightsPage() {
  const { openMemoryModal, dataVersion } = useShell();
  const [data, setData] = useState<InsightsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .getInsights()
      .then(setData)
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load insights."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, [dataVersion]);

  const maxTech = Math.max(1, ...(data?.top_technologies.map((t) => t.mentions) || [1]));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Grounded Personal Analytics"
        title="Personal Insights"
        subtitle="Computed strictly from saved SQLite records. Factual entity/memory counts are clearly separated from AI-inferred relationships."
      />

      {error && <ErrorBanner message={error} onRetry={load} />}
      {loading && <SkeletonGrid count={6} />}

      {data && (
        <>
          <section className="grid gap-4 lg:grid-cols-3">
            {/* Technologies */}
            <div className="ns-surface p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                  <Code2 className="h-4 w-4 text-[#9B7BFF]" /> Frequently Mentioned Technologies
                </h2>
                <ToneBadge tone="neutral">Factual Count</ToneBadge>
              </div>
              {data.top_technologies.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">No technology entities saved yet.</p>
              ) : (
                <div className="space-y-2.5">
                  {data.top_technologies.map((tech) => (
                    <div key={tech.name}>
                      <div className="mb-1 flex justify-between text-xs">
                        <span className="text-[#F4F5FA]">{tech.name}</span>
                        <span className="text-[#9CA3B8]">{tech.mentions} memory</span>
                      </div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-[#151C2C]">
                        <div
                          className="h-full rounded-full bg-[#9B7BFF]"
                          style={{
                            width: `${Math.max(10, Math.round((tech.mentions / maxTech) * 100))}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* People */}
            <div className="ns-surface p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                  <Users className="h-4 w-4 text-[#55D6E8]" /> People Mentioned
                </h2>
                <ToneBadge tone="neutral">Factual Count</ToneBadge>
              </div>
              {data.top_people.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">No people recorded yet.</p>
              ) : (
                <div className="space-y-2">
                  {data.top_people.map((p) => (
                    <div
                      key={p.name}
                      className="ns-elevated flex items-center justify-between px-3 py-2 text-xs"
                    >
                      <span className="font-medium text-[#F4F5FA]">{p.name}</span>
                      <ToneBadge tone="cyan">{p.mentions} memory</ToneBadge>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Active Projects */}
            <div className="ns-surface p-5">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                  <FolderKanban className="h-4 w-4 text-[#F3B969]" /> Active Projects
                </h2>
                <ToneBadge tone="neutral">Factual Count</ToneBadge>
              </div>
              {data.active_projects.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">No project entities recorded yet.</p>
              ) : (
                <div className="space-y-2">
                  {data.active_projects.map((proj) => (
                    <div
                      key={proj.name}
                      className="ns-elevated flex items-center justify-between px-3 py-2 text-xs"
                    >
                      <span className="font-medium text-[#F4F5FA]">{proj.name}</span>
                      <ToneBadge tone="amber">{proj.mentions} memory</ToneBadge>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          <section className="grid gap-4 lg:grid-cols-2">
            {/* Learning Areas & Timeline Trends */}
            <div className="ns-surface space-y-4 p-5">
              <div className="flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                  <BookOpen className="h-4 w-4 text-[#9B7BFF]" /> Learning Areas & Timeline Trends
                </h2>
                <ToneBadge tone="neutral">Factual History</ToneBadge>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <p className="mb-2 text-xs font-medium text-[#9CA3B8]">Top Knowledge Areas</p>
                  <div className="space-y-1.5 text-xs">
                    {data.knowledge_areas.map((ka) => (
                      <div key={ka.category} className="flex justify-between">
                        <span className="text-[#F4F5FA]">{ka.category}</span>
                        <span className="text-[#9CA3B8]">{ka.memories}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div>
                  <p className="mb-2 text-xs font-medium text-[#9CA3B8]">Learning Over Time</p>
                  {data.timeline_stats.learning_activity.length === 0 ? (
                    <p className="text-xs text-[#9CA3B8]">No dated learning events yet.</p>
                  ) : (
                    <div className="space-y-1.5 text-xs">
                      {data.timeline_stats.learning_activity.map((la) => (
                        <div key={la.period} className="flex justify-between">
                          <span className="text-[#F4F5FA]">{la.period}</span>
                          <span className="text-[#55D6E8]">{la.events} event(s)</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* AI-Discovered Relationships */}
            <div className="ns-surface space-y-3 p-5">
              <div className="flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-semibold text-[#F4F5FA]">
                  <GitBranch className="h-4 w-4 text-[#55D6E8]" /> Recent Memory Relationships
                </h2>
                <ToneBadge tone="violet">AI-Inferred Links ({data.total_relationships})</ToneBadge>
              </div>
              {data.recent_relationships.length === 0 ? (
                <p className="text-xs text-[#9CA3B8]">
                  No inter-memory relationships discovered yet.
                </p>
              ) : (
                <div className="space-y-2">
                  {data.recent_relationships.map((rel) => (
                    <div key={rel.relationship_id} className="ns-elevated p-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-medium text-[#F4F5FA]">
                          <button
                            type="button"
                            onClick={() => openMemoryModal(rel.source_id)}
                            className="text-[#F3B969] hover:underline"
                          >
                            {rel.source_title}
                          </button>{" "}
                          → {rel.relationship_type} →{" "}
                          <button
                            type="button"
                            onClick={() => openMemoryModal(rel.target_id)}
                            className="text-[#F3B969] hover:underline"
                          >
                            {rel.target_title}
                          </button>
                        </span>
                        <ToneBadge tone="cyan">
                          {Math.round(rel.confidence * 100)}% confidence
                        </ToneBadge>
                      </div>
                      <p className="mt-1 text-[#9CA3B8]">{rel.explanation}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          <div className="ns-surface flex flex-wrap items-center justify-between gap-3 p-4 text-xs text-[#9CA3B8]">
            <span className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-[#9B7BFF]" />
              Popular tags:{" "}
              {data.top_tags.length > 0
                ? data.top_tags.map((t) => `#${t.tag} (${t.memories})`).join(" • ")
                : "None yet"}
            </span>
            <span>All metrics derived directly from local SQLite tables.</span>
          </div>
        </>
      )}
    </div>
  );
}
