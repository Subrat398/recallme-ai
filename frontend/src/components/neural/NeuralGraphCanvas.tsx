"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Crosshair, Maximize2, Minus, Plus, RotateCcw } from "lucide-react";
import type { KnowledgeGraphEdge, KnowledgeGraphNode } from "@/lib/types";
import { NEURAL_TOKENS } from "@/styles/tokens";

interface Point {
  x: number;
  y: number;
}

function computeForceLayout(
  nodes: KnowledgeGraphNode[],
  edges: KnowledgeGraphEdge[],
  width = 860,
  height = 460
): Record<string, Point> {
  const pos: Record<string, Point> = {};
  const vel: Record<string, Point> = {};
  const count = nodes.length;
  if (count === 0) return pos;

  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.34;

  // Deterministic circular seed grouped lightly by node_type
  const sorted = [...nodes].sort((a, b) => a.node_key.localeCompare(b.node_key));
  sorted.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(1, count);
    const jitter = ((idx % 3) - 1) * 18;
    pos[n.node_key] = {
      x: cx + Math.cos(angle) * (radius + jitter),
      y: cy + Math.sin(angle) * (radius + jitter),
    };
    vel[n.node_key] = { x: 0, y: 0 };
  });

  if (count === 1) {
    pos[sorted[0].node_key] = { x: cx, y: cy };
    return pos;
  }

  // Deterministic spring-repulsion iterations
  const iterations = Math.min(110, 45 + count * 3);
  const kRepel = 3800;
  const kSpring = 0.035;
  const targetLen = Math.max(85, Math.min(145, 540 / Math.sqrt(count)));

  for (let step = 0; step < iterations; step++) {
    for (let i = 0; i < sorted.length; i++) {
      const a = sorted[i].node_key;
      for (let j = i + 1; j < sorted.length; j++) {
        const b = sorted[j].node_key;
        const dx = pos[a].x - pos[b].x;
        const dy = pos[a].y - pos[b].y;
        const distSq = Math.max(120, dx * dx + dy * dy);
        const dist = Math.sqrt(distSq);
        const force = kRepel / distSq;
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        vel[a].x += fx;
        vel[a].y += fy;
        vel[b].x -= fx;
        vel[b].y -= fy;
      }
    }

    for (const edge of edges) {
      const p1 = pos[edge.source_node_key];
      const p2 = pos[edge.target_node_key];
      if (!p1 || !p2) continue;
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.max(1, Math.sqrt(dx * dx + dy * dy));
      const force = (dist - targetLen) * kSpring;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      vel[edge.source_node_key].x += fx;
      vel[edge.source_node_key].y += fy;
      vel[edge.target_node_key].x -= fx;
      vel[edge.target_node_key].y -= fy;
    }

    for (const n of sorted) {
      const k = n.node_key;
      // Gentle center gravity
      vel[k].x += (cx - pos[k].x) * 0.014;
      vel[k].y += (cy - pos[k].y) * 0.014;
      vel[k].x *= 0.82;
      vel[k].y *= 0.82;
      pos[k].x = Math.max(54, Math.min(width - 54, pos[k].x + vel[k].x));
      pos[k].y = Math.max(46, Math.min(height - 46, pos[k].y + vel[k].y));
    }
  }

  return pos;
}

export function NeuralGraphCanvas({
  nodes,
  edges,
  selectedNodeKey,
  onSelectNode,
  heightClass = "h-[430px]",
  compact = false,
}: {
  nodes: KnowledgeGraphNode[];
  edges: KnowledgeGraphEdge[];
  selectedNodeKey: string | null;
  onSelectNode: (nodeKey: string) => void;
  heightClass?: string;
  compact?: boolean;
}) {
  const width = 860;
  const height = 460;
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
  const [focusMode, setFocusMode] = useState(false);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const draggingRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
  });

  const positions = useMemo(() => computeForceLayout(nodes, edges, width, height), [nodes, edges]);

  const connectedToSelection = useMemo(() => {
    const activeKey = hoveredKey || selectedNodeKey;
    if (!activeKey) return null;
    const set = new Set<string>([activeKey]);
    edges.forEach((e) => {
      if (e.source_node_key === activeKey) set.add(e.target_node_key);
      if (e.target_node_key === activeKey) set.add(e.source_node_key);
    });
    return set;
  }, [edges, hoveredKey, selectedNodeKey]);

  const degreeMap = useMemo(() => {
    const deg: Record<string, number> = {};
    edges.forEach((e) => {
      deg[e.source_node_key] = (deg[e.source_node_key] || 0) + 1;
      deg[e.target_node_key] = (deg[e.target_node_key] || 0) + 1;
    });
    return deg;
  }, [edges]);

  useEffect(() => {
    if (!selectedNodeKey) setFocusMode(false);
  }, [selectedNodeKey]);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setFocusMode(false);
  };

  const centerOnSelected = () => {
    if (!selectedNodeKey || !positions[selectedNodeKey]) return;
    const p = positions[selectedNodeKey];
    setPan({ x: width / 2 - p.x, y: height / 2 - p.y });
    setZoom(1.35);
    setFocusMode(true);
  };

  const visibleNodes =
    focusMode && connectedToSelection
      ? nodes.filter((n) => connectedToSelection.has(n.node_key))
      : nodes;
  const visibleKeySet = new Set(visibleNodes.map((n) => n.node_key));
  const visibleEdges = edges.filter(
    (e) => visibleKeySet.has(e.source_node_key) && visibleKeySet.has(e.target_node_key)
  );

  return (
    <div className="relative overflow-hidden rounded-[10px] border border-[rgba(156,163,184,0.16)] bg-[#080B12]">
      {/* Subtle coordinate grid */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-[0.18]"
        style={{
          backgroundImage:
            "radial-gradient(rgba(155,123,255,0.45) 1px, transparent 1px)",
          backgroundSize: "26px 26px",
        }}
      />

      {/* Graph controls */}
      {!compact && (
        <div className="absolute right-3 top-3 z-10 flex items-center gap-1 rounded-lg border border-[rgba(156,163,184,0.2)] bg-[#101625]/95 p-1">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.4, +(z + 0.2).toFixed(2)))}
            aria-label="Zoom in"
            title="Zoom in"
            className="rounded p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.55, +(z - 0.2).toFixed(2)))}
            aria-label="Zoom out"
            title="Zoom out"
            className="rounded p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={centerOnSelected}
            disabled={!selectedNodeKey}
            aria-label="Focus on connected nodes"
            title="Focus on connected nodes"
            className={`rounded p-1.5 ${
              focusMode
                ? "bg-[rgba(85,214,232,0.15)] text-[#55D6E8]"
                : "text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
            } disabled:opacity-40`}
          >
            <Crosshair className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={resetView}
            aria-label="Reset graph view"
            title="Reset view"
            className="rounded p-1.5 text-[#9CA3B8] hover:bg-[#151C2C] hover:text-[#F4F5FA]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {compact && (
        <div className="pointer-events-none absolute bottom-2.5 right-3 z-10 flex items-center gap-1.5 rounded-md border border-[rgba(156,163,184,0.16)] bg-[#101625]/90 px-2.5 py-1 text-[11px] text-[#9CA3B8]">
          <Maximize2 className="h-3 w-3 text-[#55D6E8]" />
          Click any node to inspect
        </div>
      )}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className={`w-full select-none ${heightClass} cursor-grab active:cursor-grabbing`}
        onWheel={(e) => {
          if (compact) return;
          e.preventDefault();
          const delta = e.deltaY < 0 ? 0.12 : -0.12;
          setZoom((z) => Math.max(0.55, Math.min(2.4, +(z + delta).toFixed(2))));
        }}
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).closest("[data-node-btn='true']")) return;
          draggingRef.current = {
            active: true,
            startX: e.clientX,
            startY: e.clientY,
            origX: pan.x,
            origY: pan.y,
          };
        }}
        onPointerMove={(e) => {
          if (!draggingRef.current.active) return;
          const dx = e.clientX - draggingRef.current.startX;
          const dy = e.clientY - draggingRef.current.startY;
          setPan({ x: draggingRef.current.origX + dx, y: draggingRef.current.origY + dy });
        }}
        onPointerUp={() => {
          draggingRef.current.active = false;
        }}
        onPointerLeave={() => {
          draggingRef.current.active = false;
        }}
      >
        <g
          transform={`translate(${width / 2 + pan.x}, ${height / 2 + pan.y}) scale(${zoom}) translate(${-width / 2}, ${-height / 2})`}
        >
          {/* Edges */}
          {visibleEdges.map((edge, idx) => {
            const p1 = positions[edge.source_node_key];
            const p2 = positions[edge.target_node_key];
            if (!p1 || !p2) return null;
            const highlighted =
              connectedToSelection &&
              connectedToSelection.has(edge.source_node_key) &&
              connectedToSelection.has(edge.target_node_key);
            const dimmed = connectedToSelection && !highlighted;
            const strokeColor = edge.is_direct ? "rgba(155, 123, 255, 0.36)" : "rgba(85, 214, 232, 0.58)";

            return (
              <line
                key={`${edge.source_node_key}-${edge.target_node_key}-${edge.edge_type}-${idx}`}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={highlighted ? "#55D6E8" : strokeColor}
                strokeWidth={highlighted ? 2.1 : 1.25}
                strokeOpacity={dimmed ? 0.16 : 0.85}
                strokeDasharray={edge.is_direct ? undefined : "4 3"}
              />
            );
          })}

          {/* Nodes */}
          {visibleNodes.map((node) => {
            const p = positions[node.node_key];
            if (!p) return null;
            const color = NEURAL_TOKENS.nodeColors[node.node_type] || "#9B7BFF";
            const isSelected = node.node_key === selectedNodeKey;
            const isConnected = connectedToSelection ? connectedToSelection.has(node.node_key) : true;
            const deg = degreeMap[node.node_key] || 0;
            const radius = isSelected ? 14 : Math.min(12.5, 7.5 + Math.sqrt(deg) * 1.4);
            const shortLabel =
              node.label.length > 22 ? `${node.label.slice(0, 20)}…` : node.label;

            return (
              <g
                key={node.node_key}
                data-node-btn="true"
                role="button"
                tabIndex={0}
                aria-label={`${node.node_type}: ${node.label}`}
                transform={`translate(${p.x}, ${p.y})`}
                className="cursor-pointer outline-none"
                opacity={isConnected ? 1 : 0.28}
                onClick={() => onSelectNode(node.node_key)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectNode(node.node_key);
                  }
                }}
                onMouseEnter={() => setHoveredKey(node.node_key)}
                onMouseLeave={() => setHoveredKey(null)}
              >
                {isSelected && (
                  <circle
                    r={radius + 7}
                    fill="none"
                    stroke={color}
                    strokeOpacity={0.45}
                    strokeWidth={1.6}
                    className="ns-node-pulse"
                  />
                )}
                <circle
                  r={radius}
                  fill="#101625"
                  stroke={color}
                  strokeWidth={isSelected ? 2.6 : 1.8}
                />
                <circle
                  r={Math.max(3.2, radius * 0.44)}
                  fill={color}
                  className={node.node_type === "memory" ? "ns-node-pulse" : undefined}
                />
                <text
                  y={radius + 13}
                  textAnchor="middle"
                  fill={isSelected ? "#F4F5FA" : "#9CA3B8"}
                  fontSize={isSelected ? 11.5 : 10.5}
                  fontWeight={isSelected ? 600 : 500}
                >
                  {shortLabel}
                </text>
              </g>
            );
          })}
        </g>
      </svg>
    </div>
  );
}
