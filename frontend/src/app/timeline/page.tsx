"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Calendar, Clock, Edit3, ExternalLink, Loader2, Plus, Sparkles, Trash2 } from "lucide-react";
import { api } from "@/lib/api";
import type { MemoryRecord, TimelineEventRecord } from "@/lib/types";
import { useShell } from "@/components/shell/AppShell";
import { EmptyState, ErrorBanner, PageHeader, ToneBadge } from "@/components/ui/StateViews";
import { useToast } from "@/components/ui/ToastProvider";

interface TimelineRow {
  event: TimelineEventRecord;
  memory: MemoryRecord;
  event_date_display: string;
  saved_date_display: string;
}

export default function TimelinePage() {
  const { openMemoryModal, dataVersion, bumpDataVersion } = useShell();
  const { pushToast } = useToast();

  const [events, setEvents] = useState<TimelineRow[]>([]);
  const [memories, setMemories] = useState<MemoryRecord[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [precisions, setPrecisions] = useState<string[]>([]);
  const [filterOpts, setFilterOpts] = useState({
    years: [] as string[],
    months: [] as string[],
    categories: [] as string[],
    people: [] as string[],
    technologies: [] as string[],
    projects: [] as string[],
  });
  const [stats, setStats] = useState({
    total_events: 0,
    dated_events: 0,
    unknown_date_events: 0,
  });

  // Filters
  const [year, setYear] = useState("All");
  const [month, setMonth] = useState("All");
  const [category, setCategory] = useState("All");
  const [person, setPerson] = useState("All");
  const [project, setProject] = useState("All");
  const [sortOrder, setSortOrder] = useState<"newest" | "oldest">("newest");

  // Manual create & edit
  const [addOpen, setAddOpen] = useState(false);
  const [newMemId, setNewMemId] = useState<number>(0);
  const [newTitle, setNewTitle] = useState("");
  const [newDate, setNewDate] = useState("");
  const [newPrec, setNewPrec] = useState("auto");
  const [newCat, setNewCat] = useState("Learning");
  const [newEntities, setNewEntities] = useState("");
  const [newDesc, setNewDesc] = useState("");

  const [editingId, setEditingId] = useState<number | null>(null);
  const [edTitle, setEdTitle] = useState("");
  const [edDate, setEdDate] = useState("");
  const [edPrec, setEdPrec] = useState("unknown");
  const [edCat, setEdCat] = useState("Event");
  const [edEntities, setEdEntities] = useState("");
  const [edDesc, setEdDesc] = useState("");

  const [loading, setLoading] = useState(true);
  const [extracting, setExtracting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadTimeline = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [tlRes, memRes] = await Promise.all([
        api.getTimeline({ year, month, category, person, project, sort_order: sortOrder }),
        api.listMemories({}),
      ]);
      setEvents(tlRes.events);
      setFilterOpts(tlRes.filter_options);
      setCategories(tlRes.categories);
      setPrecisions(tlRes.date_precisions);
      setStats({
        total_events: tlRes.stats.total_events,
        dated_events: tlRes.stats.dated_events,
        unknown_date_events: tlRes.stats.unknown_date_events,
      });
      setMemories(memRes.memories);
      if (memRes.memories.length > 0 && newMemId === 0) {
        setNewMemId(memRes.memories[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load timeline.");
    } finally {
      setLoading(false);
    }
  }, [category, month, newMemId, person, project, sortOrder, year]);

  useEffect(() => {
    loadTimeline();
  }, [loadTimeline, dataVersion]);

  const handleExtractMissing = async () => {
    setExtracting(true);
    try {
      const res = await api.extractMissingTimeline();
      pushToast(
        `Scanned ${res.memories_scanned} memory/memories`,
        "success",
        `Added ${res.events_created} timeline event(s).`
      );
      bumpDataVersion();
      await loadTimeline();
    } catch (err) {
      pushToast("Extraction failed", "error", err instanceof Error ? err.message : undefined);
    } finally {
      setExtracting(false);
    }
  };

  const handleCreateEvent = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await api.createTimelineEvent({
        memory_id: newMemId,
        event_title: newTitle,
        event_description: newDesc,
        event_date: newDate,
        date_precision: newPrec,
        event_category: newCat,
        entities: newEntities,
      });
      setAddOpen(false);
      setNewTitle("");
      setNewDate("");
      setNewEntities("");
      setNewDesc("");
      pushToast("Timeline event added", "success");
      bumpDataVersion();
      await loadTimeline();
    } catch (err) {
      pushToast("Invalid timeline event", "error", err instanceof Error ? err.message : undefined);
    }
  };

  const handleUpdateEvent = async (e: React.FormEvent) => {
    e.preventDefault();
    if (editingId === null) return;
    try {
      await api.updateTimelineEvent(editingId, {
        event_title: edTitle,
        event_description: edDesc,
        event_date: edDate,
        date_precision: edPrec,
        event_category: edCat,
        entities: edEntities,
      });
      setEditingId(null);
      pushToast("Timeline event updated", "success");
      await loadTimeline();
    } catch (err) {
      pushToast("Update failed", "error", err instanceof Error ? err.message : undefined);
    }
  };

  const handleDeleteEvent = async (id: number) => {
    try {
      await api.deleteTimelineEvent(id);
      pushToast("Timeline event deleted", "info");
      await loadTimeline();
    } catch (err) {
      pushToast("Delete failed", "error", err instanceof Error ? err.message : undefined);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Personal Chronology"
        title="Timeline"
        subtitle="Explicit event dates and precision kept strictly distinct from when each memory was saved."
        rightSlot={
          <>
            <button
              type="button"
              onClick={() => setAddOpen((v) => !v)}
              disabled={memories.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[rgba(156,163,184,0.22)] bg-[#101625] px-3 py-2 text-xs font-medium text-[#F4F5FA] disabled:opacity-40"
            >
              <Plus className="h-3.5 w-3.5" />
              Add Event
            </button>
            <button
              type="button"
              onClick={handleExtractMissing}
              disabled={extracting || memories.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#9B7BFF] px-3.5 py-2 text-xs font-semibold text-[#080B12] disabled:opacity-45"
            >
              {extracting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Extract Missing Events
            </button>
          </>
        }
      />

      {/* Metrics */}
      <section className="grid gap-3 sm:grid-cols-3">
        <div className="ns-surface p-4">
          <p className="text-xs text-[#9CA3B8]">Total Timeline Events</p>
          <p className="mt-1 text-2xl font-semibold text-[#F4F5FA]">{stats.total_events}</p>
        </div>
        <div className="ns-surface p-4">
          <p className="text-xs text-[#9CA3B8]">Explicitly Dated Events</p>
          <p className="mt-1 text-2xl font-semibold text-[#55D6E8]">{stats.dated_events}</p>
        </div>
        <div className="ns-surface p-4">
          <p className="text-xs text-[#9CA3B8]">Unknown Event Date</p>
          <p className="mt-1 text-2xl font-semibold text-[#F3B969]">
            {stats.unknown_date_events}
          </p>
        </div>
      </section>

      {addOpen && memories.length > 0 && (
        <form onSubmit={handleCreateEvent} className="ns-surface space-y-3 p-5">
          <h2 className="text-sm font-semibold text-[#F4F5FA]">Add Manual Timeline Event</h2>
          <div className="grid gap-3 sm:grid-cols-2">
            <select
              value={newMemId}
              onChange={(e) => setNewMemId(Number(e.target.value))}
              className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
            >
              {memories.map((m) => (
                <option key={m.id} value={m.id}>
                  #{m.id}: {m.title}
                </option>
              ))}
            </select>
            <select
              value={newCat}
              onChange={(e) => setNewCat(e.target.value)}
              className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
          <input
            required
            value={newTitle}
            onChange={(e) => setNewTitle(e.target.value)}
            placeholder="Event title..."
            className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-sm text-[#F4F5FA]"
          />
          <div className="grid gap-3 sm:grid-cols-3">
            <input
              value={newDate}
              onChange={(e) => setNewDate(e.target.value)}
              placeholder="YYYY-MM-DD, YYYY-MM, YYYY, or blank"
              className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
            />
            <select
              value={newPrec}
              onChange={(e) => setNewPrec(e.target.value)}
              className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
            >
              <option value="auto">Auto-detect precision</option>
              {precisions.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
            <input
              value={newEntities}
              onChange={(e) => setNewEntities(e.target.value)}
              placeholder="People / tech / projects..."
              className="rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
            />
          </div>
          <textarea
            rows={2}
            value={newDesc}
            onChange={(e) => setNewDesc(e.target.value)}
            placeholder="Concise description..."
            className="w-full rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-2 text-xs text-[#F4F5FA]"
          />
          <div className="flex gap-2">
            <button
              type="submit"
              className="rounded-md bg-[#9B7BFF] px-4 py-1.5 text-xs font-semibold text-[#080B12]"
            >
              Save Event
            </button>
            <button
              type="button"
              onClick={() => setAddOpen(false)}
              className="rounded-md border border-[rgba(156,163,184,0.2)] px-4 py-1.5 text-xs text-[#9CA3B8]"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {/* Filters */}
      <section className="ns-surface grid gap-2.5 p-4 sm:grid-cols-3 lg:grid-cols-6">
        <select
          aria-label="Filter by year"
          value={year}
          onChange={(e) => setYear(e.target.value)}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="All">All Years</option>
          {filterOpts.years.map((y) => (
            <option key={y} value={y}>
              {y}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by month"
          value={month}
          onChange={(e) => setMonth(e.target.value)}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="All">All Months</option>
          {filterOpts.months.map((m) => (
            <option key={m} value={m}>
              Month {m}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by category"
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="All">All Categories</option>
          {categories.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by person"
          value={person}
          onChange={(e) => setPerson(e.target.value)}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="All">All People</option>
          {filterOpts.people.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>

        <select
          aria-label="Filter by project"
          value={project}
          onChange={(e) => setProject(e.target.value)}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="All">All Projects</option>
          {filterOpts.projects.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>

        <select
          aria-label="Chronological sort"
          value={sortOrder}
          onChange={(e) => setSortOrder(e.target.value as "newest" | "oldest")}
          className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-2.5 py-2 text-xs text-[#F4F5FA]"
        >
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
        </select>
      </section>

      {error && <ErrorBanner message={error} onRetry={loadTimeline} />}

      {loading ? (
        <div className="h-48 animate-pulse rounded-[10px] bg-[#101625]" />
      ) : events.length === 0 ? (
        <EmptyState
          icon={Clock}
          title="No timeline events match these filters"
          description="Save memories with explicit dates or milestones, click Extract Missing Events, or add an event manually."
        />
      ) : (
        <div className="relative space-y-4 border-l border-[rgba(155,123,255,0.28)] pl-5">
          {events.map(({ event, memory, event_date_display, saved_date_display }) => (
            <article key={event.id} className="ns-surface relative p-5">
              <span
                aria-hidden="true"
                className="absolute -left-[25px] top-6 h-2.5 w-2.5 rounded-full border border-[#9B7BFF] bg-[#080B12]"
              />

              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <ToneBadge tone={event.event_date ? "cyan" : "amber"}>
                      <Calendar className="h-3 w-3" /> Event: {event_date_display}
                    </ToneBadge>
                    <ToneBadge tone="violet">{event.event_category}</ToneBadge>
                    <ToneBadge>{event.is_manual ? "Manual" : "Extracted"}</ToneBadge>
                  </div>
                  <h2 className="mt-2 text-base font-semibold text-[#F4F5FA]">
                    {event.event_title}
                  </h2>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => openMemoryModal(memory.id)}
                    className="inline-flex items-center gap-1 rounded-md border border-[rgba(243,185,105,0.3)] px-2.5 py-1 text-xs text-[#F3B969]"
                  >
                    Memory #{memory.id}
                    <ExternalLink className="h-3 w-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setEditingId(event.id);
                      setEdTitle(event.event_title);
                      setEdDate(event.event_date);
                      setEdPrec(event.date_precision);
                      setEdCat(event.event_category);
                      setEdEntities(event.entities.join(", "));
                      setEdDesc(event.event_description);
                    }}
                    aria-label="Edit timeline event"
                    className="rounded-md p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
                  >
                    <Edit3 className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteEvent(event.id)}
                    aria-label="Delete timeline event"
                    className="rounded-md p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F3B969]"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              {event.event_description && (
                <p className="mt-2 text-sm leading-relaxed text-[#9CA3B8]">
                  {event.event_description}
                </p>
              )}

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9CA3B8]">
                <span>
                  Linked to <strong className="text-[#F4F5FA]">{memory.title}</strong> • Memory
                  Saved Date: {saved_date_display}
                </span>
                <div className="flex flex-wrap gap-1.5">
                  {event.entities.map((ent) => (
                    <ToneBadge key={ent} tone="neutral">
                      {ent}
                    </ToneBadge>
                  ))}
                </div>
              </div>

              {editingId === event.id && (
                <form
                  onSubmit={handleUpdateEvent}
                  className="mt-4 space-y-2.5 border-t border-[rgba(156,163,184,0.14)] pt-4"
                >
                  <input
                    required
                    value={edTitle}
                    onChange={(e) => setEdTitle(e.target.value)}
                    className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-sm text-[#F4F5FA]"
                  />
                  <div className="grid gap-2 sm:grid-cols-3">
                    <input
                      value={edDate}
                      onChange={(e) => setEdDate(e.target.value)}
                      placeholder="YYYY-MM-DD, YYYY-MM, YYYY, or blank"
                      className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-xs text-[#F4F5FA]"
                    />
                    <select
                      value={edPrec}
                      onChange={(e) => setEdPrec(e.target.value)}
                      className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-xs text-[#F4F5FA]"
                    >
                      {precisions.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                    <select
                      value={edCat}
                      onChange={(e) => setEdCat(e.target.value)}
                      className="rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-xs text-[#F4F5FA]"
                    >
                      {categories.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                  <input
                    value={edEntities}
                    onChange={(e) => setEdEntities(e.target.value)}
                    className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-xs text-[#F4F5FA]"
                  />
                  <textarea
                    rows={2}
                    value={edDesc}
                    onChange={(e) => setEdDesc(e.target.value)}
                    className="w-full rounded-md border border-[rgba(156,163,184,0.2)] bg-[#080B12] px-3 py-1.5 text-xs text-[#F4F5FA]"
                  />
                  <div className="flex gap-2">
                    <button
                      type="submit"
                      className="rounded-md bg-[#9B7BFF] px-3.5 py-1.5 text-xs font-semibold text-[#080B12]"
                    >
                      Save Changes
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="rounded-md border border-[rgba(156,163,184,0.2)] px-3.5 py-1.5 text-xs text-[#9CA3B8]"
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              )}
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
