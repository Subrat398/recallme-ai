"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Activity,
  Bell,
  BookOpen,
  Brain,
  Clock,
  Compass,
  FilePlus2,
  Menu,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
  Share2,
  Trash2,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { ConversationItem } from "@/lib/types";
import { CommandPalette } from "@/components/shell/CommandPalette";
import { MemoryDetailModal } from "@/components/memory/MemoryDetailModal";
import { useToast } from "@/components/ui/ToastProvider";

interface ShellContextValue {
  openMemoryModal: (id: number) => void;
  refreshConversations: () => void;
  dataVersion: number;
  bumpDataVersion: () => void;
}

const ShellContext = createContext<ShellContextValue | null>(null);

const PRIMARY_NAV = [
  { label: "Neural Dashboard", href: "/", icon: Compass },
  { label: "Ask RecallMe", href: "/ask", icon: MessageSquare },
  { label: "Memory Library", href: "/library", icon: BookOpen },
  { label: "Capture Memory", href: "/capture", icon: FilePlus2 },
  { label: "Neural Graph", href: "/graph", icon: Share2 },
  { label: "Timeline", href: "/timeline", icon: Clock },
  { label: "Personal Insights", href: "/insights", icon: Activity },
  { label: "Settings", href: "/settings", icon: Settings },
];

const MOBILE_TABS = [
  { label: "Home", href: "/", icon: Compass },
  { label: "Ask", href: "/ask", icon: MessageSquare },
  { label: "Library", href: "/library", icon: BookOpen },
  { label: "Capture", href: "/capture", icon: FilePlus2 },
  { label: "Graph", href: "/graph", icon: Share2 },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { notifications, clearNotifications, pushToast } = useToast();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const [modalMemoryId, setModalMemoryId] = useState<number | null>(null);
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [dataVersion, setDataVersion] = useState(0);

  const bumpDataVersion = useCallback(() => {
    setDataVersion((v) => v + 1);
  }, []);

  const refreshConversations = useCallback(() => {
    api
      .listConversations()
      .then((res) => setConversations(res.conversations))
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations, dataVersion, pathname]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleDeleteConversation = async (id: number) => {
    try {
      await api.deleteConversation(id);
      refreshConversations();
      pushToast("Conversation removed", "info");
    } catch {
      pushToast("Failed to remove conversation", "error");
    }
  };

  const renderNavLinks = (isMobile = false) => (
    <nav aria-label="Primary navigation" className="space-y-1">
      {PRIMARY_NAV.map((item) => {
        const Icon = item.icon;
        const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
        return (
          <Link
            key={item.href}
            href={item.href}
            onClick={() => isMobile && setMobileMenuOpen(false)}
            className={`group flex items-center gap-3 rounded-[9px] px-3 py-2 text-[13.5px] font-medium transition-colors ${
              active
                ? "border border-[rgba(155,123,255,0.34)] bg-[rgba(155,123,255,0.12)] text-[#F4F5FA]"
                : "border border-transparent text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
            }`}
          >
            <Icon
              className={`h-4 w-4 shrink-0 ${
                active ? "text-[#9B7BFF]" : "text-[#9CA3B8] group-hover:text-[#55D6E8]"
              }`}
            />
            {(!collapsed || isMobile) && <span className="truncate">{item.label}</span>}
          </Link>
        );
      })}
    </nav>
  );

  return (
    <ShellContext.Provider
      value={{
        openMemoryModal: setModalMemoryId,
        refreshConversations,
        dataVersion,
        bumpDataVersion,
      }}
    >
      <div className="flex min-h-screen w-full bg-[#080B12] text-[#F4F5FA]">
        {/* Desktop Collapsible Sidebar */}
        <aside
          className={`hidden md:flex md:flex-col md:border-r md:border-[rgba(156,163,184,0.14)] md:bg-[#0B101B] transition-all duration-200 ${
            collapsed ? "md:w-[72px]" : "md:w-[258px]"
          }`}
        >
          <div className="flex items-center justify-between gap-2 border-b border-[rgba(156,163,184,0.14)] px-3.5 py-4">
            <Link href="/" className="flex min-w-0 items-center gap-2.5">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[rgba(155,123,255,0.35)] bg-[rgba(155,123,255,0.12)]">
                <Brain className="h-4 w-4 text-[#9B7BFF]" />
              </div>
              {!collapsed && (
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold tracking-tight text-[#F4F5FA]">
                    RecallMe AI
                  </p>
                  <p className="truncate text-[11px] text-[#55D6E8]">Neural Space</p>
                </div>
              )}
            </Link>
            <button
              type="button"
              onClick={() => setCollapsed((v) => !v)}
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              className="rounded-md p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
            >
              {collapsed ? (
                <PanelLeftOpen className="h-4 w-4" />
              ) : (
                <PanelLeftClose className="h-4 w-4" />
              )}
            </button>
          </div>

          <div className="flex-1 overflow-y-auto px-2.5 py-4">
            {renderNavLinks(false)}

            {!collapsed && (
              <div className="mt-6 border-t border-[rgba(156,163,184,0.12)] pt-4">
                <div className="mb-2 flex items-center justify-between px-2">
                  <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-[#9CA3B8]">
                    Recent Conversations
                  </span>
                  <Link
                    href="/ask?new=1"
                    className="text-[11px] font-medium text-[#55D6E8] hover:underline"
                  >
                    + New
                  </Link>
                </div>
                {conversations.length === 0 ? (
                  <p className="px-2 text-xs text-[#9CA3B8]">No conversations yet.</p>
                ) : (
                  <div className="space-y-1">
                    {conversations.slice(0, 7).map((conv) => (
                      <div
                        key={conv.id}
                        className="group flex items-center justify-between gap-1 rounded-md px-2 py-1.5 text-xs text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
                      >
                        <button
                          type="button"
                          onClick={() => router.push(`/ask?conv=${conv.id}`)}
                          className="min-w-0 flex-1 truncate text-left"
                        >
                          {conv.title}
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete ${conv.title}`}
                          onClick={() => handleDeleteConversation(conv.id)}
                          className="opacity-0 group-hover:opacity-100 rounded p-0.5 text-[#9CA3B8] hover:text-[#F3B969]"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {!collapsed && (
            <div className="border-t border-[rgba(156,163,184,0.14)] px-4 py-3 text-[11px] text-[#9CA3B8]">
              <p className="font-medium text-[#F4F5FA]">Your Mind. Connected.</p>
              <p className="mt-0.5">Local-first single-user workspace</p>
            </div>
          )}
        </aside>

        {/* Main Column */}
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Top Navigation Bar */}
          <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-2 border-b border-[rgba(156,163,184,0.14)] bg-[#080B12]/90 px-3 backdrop-blur-md sm:gap-3 sm:px-6">
            <div className="flex shrink-0 items-center gap-2 md:hidden">
              <button
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                aria-label="Open navigation menu"
                className="rounded-md border border-[rgba(156,163,184,0.18)] p-1.5 text-[#F4F5FA]"
              >
                <Menu className="h-4 w-4" />
              </button>
              <Link href="/" className="flex items-center gap-1.5 whitespace-nowrap">
                <Brain className="h-4 w-4 shrink-0 text-[#9B7BFF]" />
                <span className="text-sm font-semibold text-[#F4F5FA]">Neural Space</span>
              </Link>
            </div>

            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="flex min-w-0 flex-1 max-w-md items-center justify-between gap-2 rounded-lg border border-[rgba(156,163,184,0.18)] bg-[#101625] px-2.5 py-1.5 text-xs text-[#9CA3B8] hover:border-[rgba(155,123,255,0.45)] hover:text-[#F4F5FA] sm:px-3"
            >
              <span className="flex min-w-0 items-center gap-2">
                <Search className="h-3.5 w-3.5 shrink-0 text-[#9B7BFF]" />
                <span className="truncate sm:hidden">Search...</span>
                <span className="hidden truncate sm:inline">Search memories, entities, or jump...</span>
              </span>
              <kbd className="hidden rounded border border-[rgba(156,163,184,0.2)] px-1.5 py-0.5 text-[10px] sm:inline-block">
                ⌘K
              </kbd>
            </button>

            <div className="relative flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => setNotifOpen((v) => !v)}
                aria-label="Activity notifications"
                className="relative rounded-lg border border-[rgba(156,163,184,0.18)] bg-[#101625] p-2 text-[#9CA3B8] hover:text-[#F4F5FA]"
              >
                <Bell className="h-4 w-4" />
                {notifications.length > 0 && (
                  <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-[#55D6E8]" />
                )}
              </button>

              {notifOpen && (
                <div className="absolute right-0 top-12 z-40 w-72 rounded-[10px] border border-[rgba(156,163,184,0.22)] bg-[#101625] p-3 shadow-2xl">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-xs font-semibold text-[#F4F5FA]">Notifications</span>
                    {notifications.length > 0 && (
                      <button
                        type="button"
                        onClick={clearNotifications}
                        className="text-[11px] text-[#55D6E8] hover:underline"
                      >
                        Clear
                      </button>
                    )}
                  </div>
                  {notifications.length === 0 ? (
                    <p className="text-xs text-[#9CA3B8]">No recent activity notifications.</p>
                  ) : (
                    <div className="max-h-56 space-y-2 overflow-y-auto">
                      {notifications.map((n) => (
                        <div key={n.id} className="rounded-md bg-[#151C2C] p-2 text-xs">
                          <p className="font-medium text-[#F4F5FA]">{n.title}</p>
                          <p className="text-[10px] text-[#9CA3B8]">{n.createdAt}</p>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </header>

          {/* Main Content */}
          <main className="mx-auto w-full max-w-[1220px] flex-1 px-4 pb-24 pt-6 sm:px-6 md:pb-12">
            {children}
          </main>
        </div>

        {/* Mobile Slide-Over Menu */}
        {mobileMenuOpen && (
          <div
            className="fixed inset-0 z-50 flex bg-black/75 md:hidden"
            onClick={(e) => {
              if (e.target === e.currentTarget) setMobileMenuOpen(false);
            }}
          >
            <div className="flex h-full w-72 flex-col border-r border-[rgba(156,163,184,0.2)] bg-[#0B101B] p-4">
              <div className="mb-4 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Brain className="h-5 w-5 text-[#9B7BFF]" />
                  <div>
                    <p className="text-sm font-semibold text-[#F4F5FA]">RecallMe AI</p>
                    <p className="text-[11px] text-[#55D6E8]">Your Mind. Connected.</p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setMobileMenuOpen(false)}
                  aria-label="Close navigation menu"
                  className="rounded p-1 text-[#9CA3B8]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="flex-1 overflow-y-auto">
                {renderNavLinks(true)}
                {conversations.length > 0 && (
                  <div className="mt-6 border-t border-[rgba(156,163,184,0.14)] pt-4">
                    <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.12em] text-[#9CA3B8]">
                      Recent Conversations
                    </p>
                    <div className="space-y-1">
                      {conversations.slice(0, 6).map((c) => (
                        <button
                          key={c.id}
                          type="button"
                          onClick={() => {
                            setMobileMenuOpen(false);
                            router.push(`/ask?conv=${c.id}`);
                          }}
                          className="block w-full truncate rounded-md px-2 py-2 text-left text-xs text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
                        >
                          {c.title}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Mobile Bottom Tab Bar */}
        <nav
          aria-label="Mobile navigation"
          className="fixed bottom-0 left-0 right-0 z-30 flex items-center justify-around border-t border-[rgba(156,163,184,0.16)] bg-[#0B101B]/95 px-2 py-1.5 backdrop-blur-md md:hidden"
        >
          {MOBILE_TABS.map((item) => {
            const Icon = item.icon;
            const active = item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`flex min-w-[54px] flex-col items-center gap-0.5 rounded-lg px-2 py-1 text-[10px] font-medium ${
                  active ? "text-[#9B7BFF]" : "text-[#9CA3B8]"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          onOpenMemory={(id) => setModalMemoryId(id)}
        />
        <MemoryDetailModal
          memoryId={modalMemoryId}
          onClose={() => setModalMemoryId(null)}
          onSelectMemory={(id) => setModalMemoryId(id)}
          onChanged={bumpDataVersion}
        />
      </div>
    </ShellContext.Provider>
  );
}

export function useShell() {
  const ctx = useContext(ShellContext);
  if (!ctx) {
    throw new Error("useShell must be used inside AppShell");
  }
  return ctx;
}
