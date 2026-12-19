"""Interactive dark-mode Personal Knowledge Graph explorer (Phase 8 Update 3)."""

from __future__ import annotations

import html
import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from components.memory_cards import show_memory_details_dialog
from components.theme import COLORS, render_empty_state, render_page_header
from database.models import KnowledgeGraphEdge, KnowledgeGraphNode, Memory
from services.knowledge_graph_service import build_knowledge_graph, get_node_details
from utils.config import GRAPH_NODE_TYPES

_NODE_TYPE_META: dict[str, tuple[str, str]] = {
    "memory": ("Saved Memory", "#19C37D"),
    "person": ("Person", "#38BDF8"),
    "technology": ("Technology", "#A78BFA"),
    "course": ("Course", "#FBBF24"),
    "project": ("Project", "#F472B6"),
    "organization": ("Organization", "#FB923C"),
    "place": ("Place", "#2DD4BF"),
    "timeline_event": ("Timeline Event", "#EAB308"),
}


def _build_plotly_figure(
    nodes: list[KnowledgeGraphNode],
    edges: list[KnowledgeGraphEdge],
    selected_node_key: str | None = None,
) -> go.Figure:
    """Create a dark interactive NetworkX + Plotly graph visualization."""
    g = nx.Graph()
    for node in nodes:
        g.add_node(node.node_key)
    for edge in edges:
        g.add_edge(edge.source_node_key, edge.target_node_key)

    pos = nx.spring_layout(g, seed=42, k=0.95 / max(1.0, len(nodes) ** 0.35)) if nodes else {}

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for edge in edges:
        if edge.source_node_key not in pos or edge.target_node_key not in pos:
            continue
        x0, y0 = pos[edge.source_node_key]
        x1, y1 = pos[edge.target_node_key]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    if edge_x:
        fig.add_trace(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                line={"width": 1.4, "color": "#4B5563"},
                hoverinfo="none",
                mode="lines",
                showlegend=False,
            )
        )

    by_type: dict[str, list[KnowledgeGraphNode]] = {}
    for node in nodes:
        by_type.setdefault(node.node_type, []).append(node)

    for ntype, group_nodes in by_type.items():
        type_label, color = _NODE_TYPE_META.get(ntype, (ntype.title(), COLORS["accent"]))
        xs: list[float] = []
        ys: list[float] = []
        texts: list[str] = []
        hover_texts: list[str] = []
        customdata: list[str] = []
        sizes: list[int] = []
        line_widths: list[float] = []

        for node in group_nodes:
            x, y = pos[node.node_key]
            xs.append(x)
            ys.append(y)
            short_lbl = node.label if len(node.label) <= 24 else f"{node.label[:22]}…"
            texts.append(short_lbl)
            deg = g.degree(node.node_key) if node.node_key in g else 0
            hover_texts.append(
                f"<b>{html.escape(node.label)}</b><br>Type: {html.escape(type_label)}"
                f"<br>Connections: {deg}<br>Source memories: {len(node.source_memory_ids)}"
            )
            customdata.append(node.node_key)
            is_sel = node.node_key == selected_node_key
            sizes.append(26 if is_sel else min(22, 13 + deg * 2))
            line_widths.append(3.0 if is_sel else 1.2)

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=type_label,
                text=texts,
                textposition="top center",
                textfont={"size": 11, "color": COLORS["text"]},
                hovertext=hover_texts,
                hoverinfo="text",
                customdata=customdata,
                marker={
                    "size": sizes,
                    "color": color,
                    "line": {"width": line_widths, "color": "#F5F5F5"},
                },
            )
        )

    fig.update_layout(
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["surface"],
        margin={"l": 10, "r": 10, "t": 12, "b": 10},
        height=470,
        clickmode="event+select",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"color": COLORS["text"], "size": 11},
        },
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
    )
    return fig


def render_knowledge_graph_page() -> None:
    """Render the interactive Personal Knowledge Graph explorer page."""
    render_page_header(
        "KNOWLEDGE GRAPH",
        "Personal Knowledge Graph",
        (
            "Interactive map of how your saved memories connect with people, courses, "
            "technologies, projects, organizations, places, and timeline events."
        ),
    )

    unfiltered = build_knowledge_graph(persist_cache=True)

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.8, 1.5, 1.5], gap="small")
        with c1:
            search_q = st.text_input(
                "Search node",
                key="kg_search_query",
                placeholder="Filter by name, technology, course, project...",
            )
        with c2:
            selected_entity_types = st.multiselect(
                "Entity Types",
                options=list(GRAPH_NODE_TYPES),
                default=[],
                format_func=lambda t: _NODE_TYPE_META.get(t, (t.title(), ""))[0],
                placeholder="All node types",
                key="kg_entity_type_filter",
            )
        with c3:
            edge_options = ["All"] + list(unfiltered["available_edge_types"])
            selected_edge_type = st.selectbox(
                "Relationship / Edge Type",
                options=edge_options,
                key="kg_edge_type_filter",
            )

    graph = build_knowledge_graph(
        entity_types=selected_entity_types or None,
        relationship_types=[selected_edge_type] if selected_edge_type != "All" else None,
        search_query=search_q,
        persist_cache=False,
    )

    nodes: list[KnowledgeGraphNode] = graph["nodes"]
    edges: list[KnowledgeGraphEdge] = graph["edges"]
    stats = graph["stats"]

    k1, k2, k3 = st.columns(3, gap="medium")
    k1.metric("Graph Nodes", int(stats["total_nodes"]))
    k2.metric("Graph Connections", int(stats["total_edges"]))
    k3.metric("Node Types Visible", len(stats["by_node_type"]))

    if not nodes:
        with st.container(border=True):
            render_empty_state(
                "layers",
                "No knowledge graph nodes match these filters",
                (
                    "Save memories with people, courses, technologies, projects, or timeline events "
                    "to populate your Personal Knowledge Graph."
                ),
            )
        return

    node_keys = [n.node_key for n in sorted(nodes, key=lambda n: (n.node_type, n.label.lower()))]
    current_selected = st.session_state.get("kg_selected_node_key")
    if current_selected not in graph["nodes_by_key"]:
        current_selected = node_keys[0]
        st.session_state.kg_selected_node_key = current_selected

    graph_col, inspector_col = st.columns([1.85, 1.15], gap="large")
    with graph_col:
        with st.container(border=True):
            fig = _build_plotly_figure(nodes, edges, selected_node_key=current_selected)
            selection_state = st.plotly_chart(
                fig,
                width="stretch",
                key="kg_plotly_chart",
                on_select="rerun",
            )
            # Update selected node when user clicks a point directly in the interactive graph
            if selection_state and isinstance(selection_state, dict):
                pts = selection_state.get("selection", {}).get("points", [])
                if pts and pts[0].get("customdata") in graph["nodes_by_key"]:
                    clicked_key = str(pts[0]["customdata"])
                    if clicked_key != current_selected:
                        st.session_state.kg_selected_node_key = clicked_key
                        current_selected = clicked_key

    with inspector_col:
        with st.container(border=True):
            st.markdown("#### Node Inspector")
            chosen_key = st.selectbox(
                "Inspect Node",
                options=node_keys,
                index=node_keys.index(current_selected) if current_selected in node_keys else 0,
                format_func=lambda k: (
                    f"{_NODE_TYPE_META.get(graph['nodes_by_key'][k].node_type, (graph['nodes_by_key'][k].node_type,))[0]}: "
                    f"{graph['nodes_by_key'][k].label}"
                ),
                key="kg_inspector_select",
            )
            st.session_state.kg_selected_node_key = chosen_key

            details = get_node_details(chosen_key, graph)
            if details:
                node_obj: KnowledgeGraphNode = details["node"]
                type_lbl, badge_color = _NODE_TYPE_META.get(
                    node_obj.node_type, (node_obj.node_type.title(), COLORS["accent"])
                )
                st.markdown(
                    f"**{html.escape(node_obj.label)}** "
                    f"<span class='rm-badge' style='border-color:{badge_color};color:{badge_color};'>"
                    f"{html.escape(type_lbl)}</span>",
                    unsafe_allow_html=True,
                )
                if node_obj.metadata.get("summary"):
                    st.caption(str(node_obj.metadata["summary"]))
                elif node_obj.metadata.get("event_date_display"):
                    st.caption(
                        f"Event Date: {node_obj.metadata['event_date_display']} • "
                        f"{node_obj.metadata.get('description', '')}"
                    )

                st.markdown(f"**Connected Nodes ({len(details['connections'])})**")
                if not details["connections"]:
                    st.caption("No edges for this node under current filters.")
                else:
                    for conn in details["connections"][:8]:
                        edge: KnowledgeGraphEdge = conn["edge"]
                        nbr: KnowledgeGraphNode = conn["neighbor"]
                        arrow = "→" if conn["direction"] == "outgoing" else "←"
                        conf_note = (
                            f" ({round(edge.confidence * 100)}%)"
                            if not edge.is_direct
                            else ""
                        )
                        if st.button(
                            f"{arrow} {edge.label}{conf_note}: {nbr.label}",
                            key=f"kg_nbr_{chosen_key}_{edge.edge_type}_{nbr.node_key}",
                            width="stretch",
                        ):
                            st.session_state.kg_selected_node_key = nbr.node_key
                            st.rerun()

                source_mems: list[Memory] = details["source_memories"]
                if source_mems:
                    st.markdown(f"**Source Memories ({len(source_mems)})**")
                    for src_mem in source_mems[:5]:
                        if st.button(
                            f"Open #{src_mem.id}: {src_mem.title}",
                            key=f"kg_open_mem_{chosen_key}_{src_mem.id}",
                            icon=":material/visibility:",
                            type="primary",
                            width="stretch",
                        ):
                            show_memory_details_dialog(src_mem)
