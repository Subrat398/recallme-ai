"""Centralized design system, color tokens, SVG icons, and global CSS for RecallMe AI."""

from __future__ import annotations

import html
import streamlit as st

COLORS: dict[str, str] = {
    "bg": "#171717",
    "sidebar": "#202020",
    "surface": "#242424",
    "elevated": "#2C2C2C",
    "border": "#383838",
    "text": "#F5F5F5",
    "muted": "#A3A3A3",
    "accent": "#19C37D",
    "accent_hover": "#15A86A",
    "error": "#EF4444",
    "success": "#22C55E",
    "warning": "#F59E0B",
}

# Crisp 1.75px stroke SVG icons (Lucide-style) to avoid emojis in UI chrome
_SVG_PATHS: dict[str, str] = {
    "brain": (
        '<path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 '
        '3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-1.54Z"/>'
        '<path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 '
        '3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-1.54Z"/>'
    ),
    "sparkles": (
        '<path d="M12 3l1.9 4.8L19 9.7l-4.8 1.9L12 16.5l-2.2-4.9L5 9.7l4.8-1.9L12 3Z"/>'
        '<path d="M19 15l.9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z"/>'
    ),
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "text": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/>'
    ),
    "audio": (
        '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<line x1="12" y1="19" x2="12" y2="22"/>'
    ),
    "image": (
        '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>'
        '<circle cx="8.5" cy="8.5" r="1.5"/>'
        '<polyline points="21 15 16 10 5 21"/>'
    ),
    "pdf": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<path d="M9 15h6"/>'
    ),
    "lock": (
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
    ),
    "calendar": (
        '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/>'
        '<line x1="16" y1="2" x2="16" y2="6"/>'
        '<line x1="8" y1="2" x2="8" y2="6"/>'
        '<line x1="3" y1="10" x2="21" y2="10"/>'
    ),
    "user": (
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    """Return an inline SVG icon string for clean, emoji-free SaaS UI elements."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["text"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(size)}" height="{int(size)}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(color)}" '
        f'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" '
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;">{inner}</svg>'
    )


def inject_global_styles() -> None:
    """Inject centralized dark theme CSS design tokens and component styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --rm-bg: {COLORS['bg']};
            --rm-sidebar: {COLORS['sidebar']};
            --rm-surface: {COLORS['surface']};
            --rm-elevated: {COLORS['elevated']};
            --rm-border: {COLORS['border']};
            --rm-text: {COLORS['text']};
            --rm-muted: {COLORS['muted']};
            --rm-accent: {COLORS['accent']};
            --rm-accent-hover: {COLORS['accent_hover']};
            --rm-error: {COLORS['error']};
            --rm-success: {COLORS['success']};
            --rm-radius-sm: 8px;
            --rm-radius-md: 12px;
            --rm-radius-lg: 16px;
        }}

        html, body, .stApp, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background-color: var(--rm-bg);
            color: var(--rm-text);
        }}

        .block-container,
        div[data-testid="stMainBlockContainer"] {{
            padding-top: 3.85rem !important;
            padding-bottom: 3.25rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1180px !important;
            width: 100% !important;
        }}

        header[data-testid="stHeader"] {{
            background: rgba(23, 23, 23, 0.94) !important;
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #242424;
            height: 3rem !important;
        }}

        /* Accessible focus ring */
        *:focus-visible {{
            outline: 2px solid var(--rm-accent) !important;
            outline-offset: 2px !important;
        }}

        /* Sidebar shell */
        section[data-testid="stSidebar"] {{
            background-color: var(--rm-sidebar) !important;
            border-right: 1px solid var(--rm-border) !important;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1rem !important;
            padding-bottom: 1.25rem !important;
        }}
        .rm-brand {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.6rem 0.75rem;
            background: var(--rm-surface);
            border: 1px solid var(--rm-border);
            border-radius: var(--rm-radius-md);
            margin-bottom: 0.85rem;
        }}
        .rm-brand-badge {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 34px;
            height: 34px;
            border-radius: 9px;
            background: rgba(25, 195, 125, 0.14);
            border: 1px solid rgba(25, 195, 125, 0.35);
            color: var(--rm-accent);
        }}
        .rm-brand-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: var(--rm-text);
            letter-spacing: -0.01em;
            line-height: 1.2;
        }}
        .rm-brand-sub {{
            font-size: 0.72rem;
            font-weight: 500;
            color: var(--rm-muted);
        }}
        .rm-nav-label {{
            font-size: 0.67rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--rm-muted);
            margin: 0.85rem 0 0.35rem 0.25rem;
        }}

        /* Sidebar radio menu styled like Linear/ChatGPT navigation */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.2rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            width: 100%;
            padding: 0.48rem 0.72rem !important;
            border-radius: var(--rm-radius-sm) !important;
            border: 1px solid transparent;
            border-left: 3px solid transparent;
            transition: background-color 0.14s ease, border-color 0.14s ease;
            cursor: pointer;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            color: var(--rm-muted) !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: var(--rm-surface) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {{
            color: var(--rm-text) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: var(--rm-elevated) !important;
            border-color: var(--rm-border) !important;
            border-left: 3px solid var(--rm-accent) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: var(--rm-text) !important;
            font-weight: 600 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            white-space: nowrap !important;
        }}

        /* Sidebar recent conversation items */
        section[data-testid="stSidebar"] button[kind="secondary"] {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            color: var(--rm-muted) !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.36rem 0.6rem !important;
            font-size: 0.81rem !important;
            border-radius: var(--rm-radius-sm) !important;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
            background-color: var(--rm-surface) !important;
            border-color: var(--rm-border) !important;
            color: var(--rm-text) !important;
        }}
        .rm-sidebar-divider {{
            height: 1px;
            background: var(--rm-border);
            margin: 0.8rem 0;
        }}
        .rm-sidebar-empty {{
            font-size: 0.78rem;
            color: var(--rm-muted);
            padding: 0.25rem 0.35rem;
        }}
        .rm-profile-card {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            background: var(--rm-surface);
            border: 1px solid var(--rm-border);
            border-radius: var(--rm-radius-md);
            padding: 0.55rem 0.7rem;
            margin-top: 0.25rem;
        }}
        .rm-profile-left {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
        }}
        .rm-avatar {{
            width: 28px;
            height: 28px;
            border-radius: 999px;
            background: var(--rm-elevated);
            border: 1px solid var(--rm-border);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: var(--rm-accent);
        }}
        .rm-profile-name {{
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--rm-text);
            line-height: 1.2;
        }}
        .rm-profile-meta {{
            font-size: 0.7rem;
            color: var(--rm-muted);
        }}
        .rm-profile-count {{
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--rm-accent);
            background: rgba(25, 195, 125, 0.12);
            border: 1px solid rgba(25, 195, 125, 0.3);
            border-radius: 999px;
            padding: 0.12rem 0.5rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Page Header */
        .rm-page-header {{
            margin-bottom: 1.25rem;
            padding-bottom: 0.85rem;
            border-bottom: 1px solid var(--rm-border);
        }}
        .rm-page-kicker {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--rm-accent);
            margin-bottom: 0.2rem;
        }}
        .rm-page-title {{
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            color: var(--rm-text) !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
        }}
        .rm-page-subtitle {{
            font-size: 0.9rem;
            color: var(--rm-muted);
            margin: 0.3rem 0 0 0;
        }}

        /* ChatGPT-inspired Conversation Shell */
        .rm-chat-topbar {{
            display: flex;
            align-items: center;
            height: 38px;
        }}
        .rm-model-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: var(--rm-surface);
            border: 1px solid var(--rm-border);
            color: var(--rm-text);
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .rm-status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 999px;
            display: inline-block;
        }}
        .rm-chat-welcome {{
            text-align: center;
            max-width: 640px;
            margin: 2.75rem auto 1.65rem auto;
            padding: 0 1rem;
        }}
        .rm-welcome-emblem {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 52px;
            height: 52px;
            background: rgba(25, 195, 125, 0.12);
            border: 1px solid rgba(25, 195, 125, 0.35);
            border-radius: 14px;
            color: var(--rm-accent);
            margin-bottom: 1rem;
        }}
        .rm-welcome-title {{
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            color: var(--rm-text) !important;
            margin: 0 0 0.45rem 0 !important;
            line-height: 1.25 !important;
        }}
        .rm-welcome-sub {{
            font-size: 0.94rem;
            color: var(--rm-muted);
            line-height: 1.5;
            margin: 0;
        }}

        /* Chat messages & markdown */
        div[data-testid="stChatMessage"] {{
            background-color: var(--rm-surface);
            border: 1px solid var(--rm-border);
            border-radius: var(--rm-radius-md);
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
        }}
        div[data-testid="stChatMessage"] pre {{
            background-color: var(--rm-sidebar) !important;
            border: 1px solid var(--rm-border) !important;
            border-radius: var(--rm-radius-sm) !important;
        }}
        /* Single clean border on bottom chat input (avoid double nested border) */
        div[data-testid="stChatInput"] > div {{
            background-color: var(--rm-surface) !important;
            border: 1px solid var(--rm-border) !important;
            border-radius: var(--rm-radius-md) !important;
        }}
        div[data-testid="stChatInput"] textarea {{
            background-color: transparent !important;
            color: var(--rm-text) !important;
            border: none !important;
            box-shadow: none !important;
        }}

        /* Subtle dark alerts matching design tokens */
        div[data-testid="stAlert"] {{
            background-color: var(--rm-sidebar) !important;
            border: 1px solid var(--rm-border) !important;
            border-radius: var(--rm-radius-md) !important;
            color: var(--rm-text) !important;
        }}

        /* Source Citations (First-Class Evidence Cards) */
        .rm-evidence-header {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--rm-muted);
            margin-bottom: 0.45rem;
        }}
        .rm-source-card {{
            background: var(--rm-sidebar);
            border: 1px solid var(--rm-border);
            border-left: 3px solid var(--rm-accent);
            border-radius: var(--rm-radius-sm);
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.5rem;
        }}
        .rm-source-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }}
        .rm-source-title {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-weight: 600;
            font-size: 0.86rem;
            color: var(--rm-text);
        }}
        .rm-source-meta {{
            font-size: 0.75rem;
            color: var(--rm-muted);
            margin-top: 0.2rem;
        }}
        .rm-source-snippet {{
            font-size: 0.82rem;
            color: #D4D4D4;
            margin-top: 0.35rem;
            line-height: 1.45;
            border-top: 1px solid #2C2C2C;
            padding-top: 0.35rem;
        }}

        /* Error state box */
        .rm-error-card {{
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.4);
            border-radius: var(--rm-radius-md);
            padding: 0.85rem 1rem;
            margin: 0.5rem 0;
        }}
        .rm-error-title {{
            font-size: 0.85rem;
            font-weight: 700;
            color: #FCA5A5;
            margin-bottom: 0.2rem;
        }}
        .rm-error-body {{
            font-size: 0.84rem;
            color: #FECACA;
        }}

        /* Responsive KPI Grid */
        .rm-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 0.9rem;
        }}
        .rm-kpi-card {{
            background: var(--rm-surface);
            border: 1px solid var(--rm-border);
            border-radius: var(--rm-radius-md);
            padding: 0.85rem 0.95rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        .rm-kpi-card:hover {{
            border-color: var(--rm-accent);
            background: var(--rm-elevated);
        }}
        .rm-kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.4rem;
        }}
        .rm-kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--rm-muted);
        }}
        .rm-kpi-icon {{
            color: var(--rm-accent);
            display: inline-flex;
        }}
        .rm-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--rm-text);
            font-variant-numeric: tabular-nums;
            line-height: 1.1;
        }}

        /* Empty States */
        .rm-empty-hero {{
            text-align: center;
            padding: 2rem 1.25rem 1rem 1.25rem;
            max-width: 520px;
            margin: 0 auto;
        }}
        .rm-empty-icon {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 48px;
            height: 48px;
            border-radius: 12px;
            background: var(--rm-elevated);
            border: 1px solid var(--rm-border);
            color: var(--rm-accent);
            margin-bottom: 0.75rem;
        }}
        .rm-empty-hero h3 {{
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--rm-text);
            margin: 0 0 0.35rem 0;
        }}
        .rm-empty-hero p {{
            color: var(--rm-muted);
            font-size: 0.88rem;
            line-height: 1.5;
            margin: 0;
        }}

        /* Bordered Containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--rm-surface);
            border-radius: var(--rm-radius-md) !important;
            border-color: var(--rm-border) !important;
        }}

        /* Inputs, Selectboxes, Dropzones */
        input, textarea, div[data-baseweb="select"] > div {{
            background-color: var(--rm-bg) !important;
            color: var(--rm-text) !important;
            border-color: var(--rm-border) !important;
            border-radius: var(--rm-radius-sm) !important;
        }}
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: var(--rm-sidebar) !important;
            border: 1px dashed var(--rm-border) !important;
            border-radius: var(--rm-radius-md) !important;
            transition: border-color 0.15s ease;
        }}
        section[data-testid="stFileUploaderDropzone"]:hover {{
            border-color: var(--rm-accent) !important;
        }}

        /* Memory Cards */
        .rm-card-title {{
            font-size: 1.02rem;
            font-weight: 700;
            color: var(--rm-text);
            line-height: 1.3;
        }}
        .rm-card-meta {{
            display: flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            color: var(--rm-muted);
            margin-top: 0.2rem;
            margin-bottom: 0.45rem;
        }}
        .rm-card-badges {{
            display: flex;
            flex-wrap: wrap;
            justify-content: flex-end;
            gap: 0.3rem;
        }}
        .rm-card-summary {{
            font-size: 0.89rem;
            color: #E5E5E5;
            line-height: 1.5;
            margin: 0.25rem 0 0.55rem 0;
        }}
        .rm-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.18rem 0.56rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
        }}
        .rm-badge-cat {{
            background-color: rgba(25, 195, 125, 0.12);
            color: var(--rm-accent);
            border: 1px solid rgba(25, 195, 125, 0.28);
        }}
        .rm-badge-src {{
            background-color: var(--rm-elevated);
            color: var(--rm-text);
            border: 1px solid var(--rm-border);
        }}
        .rm-badge-score {{
            background-color: rgba(25, 195, 125, 0.18);
            color: var(--rm-accent);
            border: 1px solid rgba(25, 195, 125, 0.38);
        }}
        .rm-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-bottom: 0.5rem;
        }}
        .rm-person-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            background-color: var(--rm-bg);
            border: 1px solid var(--rm-border);
            color: var(--rm-text);
            padding: 0.14rem 0.52rem;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 500;
        }}
        .rm-tag {{
            display: inline-flex;
            align-items: center;
            background-color: var(--rm-bg);
            border: 1px solid var(--rm-border);
            color: var(--rm-muted);
            padding: 0.12rem 0.48rem;
            border-radius: 6px;
            font-size: 0.74rem;
            font-weight: 500;
        }}

        /* Tabs & Buttons */
        div[data-testid="stTabs"] button[role="tab"] {{
            border-radius: 8px 8px 0 0;
            font-weight: 600;
            color: var(--rm-muted);
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            color: var(--rm-accent) !important;
        }}
        /* Single-line crisp action buttons; multi-line cards only on welcome suggestions */
        div[data-testid="stButton"] button,
        div[data-testid="stPopover"] button {{
            min-height: 2.35rem;
            height: auto !important;
            white-space: nowrap !important;
            padding: 0.42rem 0.78rem !important;
        }}
        div[data-testid="stButton"] button p,
        div[data-testid="stPopover"] button p {{
            white-space: nowrap !important;
            line-height: 1.3 !important;
        }}
        div[data-testid="stButton"].st-key-rag_ex_0 button,
        div[data-testid="stButton"].st-key-rag_ex_1 button,
        div[data-testid="stButton"].st-key-rag_ex_2 button,
        div[data-testid="stButton"].st-key-rag_ex_3 button {{
            white-space: normal !important;
            text-align: left !important;
            justify-content: flex-start !important;
            padding: 0.85rem 1rem !important;
            min-height: 5.2rem !important;
            overflow: hidden !important;
        }}
        div[data-testid="stButton"].st-key-rag_ex_0 button p,
        div[data-testid="stButton"].st-key-rag_ex_1 button p,
        div[data-testid="stButton"].st-key-rag_ex_2 button p,
        div[data-testid="stButton"].st-key-rag_ex_3 button p,
        div[data-testid="stButton"].st-key-rag_ex_0 button div,
        div[data-testid="stButton"].st-key-rag_ex_1 button div,
        div[data-testid="stButton"].st-key-rag_ex_2 button div,
        div[data-testid="stButton"].st-key-rag_ex_3 button div {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
            text-align: left !important;
            line-height: 1.4 !important;
            width: 100% !important;
        }}
        button[kind="primary"] {{
            background-color: var(--rm-accent) !important;
            color: #081C13 !important;
            border: none !important;
            border-radius: var(--rm-radius-sm) !important;
            font-weight: 600 !important;
            transition: background-color 0.14s ease !important;
        }}
        button[kind="primary"]:hover {{
            background-color: var(--rm-accent-hover) !important;
        }}
        button[kind="secondary"] {{
            background-color: var(--rm-surface) !important;
            color: var(--rm-text) !important;
            border: 1px solid var(--rm-border) !important;
            border-radius: var(--rm-radius-sm) !important;
            font-weight: 500 !important;
            transition: border-color 0.14s ease, background-color 0.14s ease !important;
        }}
        button[kind="secondary"]:hover {{
            border-color: var(--rm-accent) !important;
            background-color: var(--rm-elevated) !important;
        }}

        @media (max-width: 1024px) {{
            .rm-kpi-grid {{
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }}
        }}

        /* Responsive adjustments for smaller screens */
        @media (max-width: 768px) {{
            .rm-kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
            .block-container {{
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
            }}
            .rm-chat-welcome {{
                margin: 1.25rem auto 1rem auto;
            }}
            .rm-welcome-title {{
                font-size: 1.35rem !important;
            }}
            .rm-card-badges {{
                justify-content: flex-start;
                margin-top: 0.25rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    """Render a consistent header block across non-chat pages."""
    st.markdown(
        f"""
        <div class="rm-page-header">
            <div class="rm-page-kicker">{html.escape(kicker)}</div>
            <h1 class="rm-page-title">{html.escape(title)}</h1>
            <p class="rm-page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon_name: str, title: str, message: str) -> None:
    """Render a clean, reusable empty state card."""
    st.markdown(
        f"""
        <div class="rm-empty-hero">
            <div class="rm-empty-icon">{svg_icon(icon_name, size=24, color=COLORS['accent'])}</div>
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_retrieval_badges(
    retrieval_sources: list[str] | None = None,
    semantic_score: float | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
    reranked: bool = False,
) -> str:
    """Render retrieval channel indicators and honest relevance score pills."""
    parts: list[str] = []
    if retrieval_sources:
        method_label = " + ".join(s.title() for s in retrieval_sources)
        parts.append(
            f"<span class='rm-badge rm-badge-src'>{html.escape(method_label)}</span>"
        )
    if reranked:
        parts.append("<span class='rm-badge rm-badge-src'>Reranked</span>")
    if reranked and rerank_score is not None:
        parts.append(
            f"<span class='rm-badge rm-badge-score'>Relevance {rerank_score:+.2f}</span>"
        )
    elif semantic_score is not None:
        pct = round(max(0.0, min(1.0, semantic_score)) * 100)
        parts.append(f"<span class='rm-badge rm-badge-score'>{pct}% semantic</span>")
    elif rrf_score is not None:
        parts.append(f"<span class='rm-badge rm-badge-score'>RRF {rrf_score:.4f}</span>")
    return "".join(parts)
