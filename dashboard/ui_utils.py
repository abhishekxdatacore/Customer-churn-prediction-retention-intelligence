"""Shared UI styling, KPI cards, and Plotly dark-navy theme utilities."""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

import config


def inject_custom_css() -> None:
    """Apply premium dark-navy & blue typography, card, and layout styling."""
    t = config.THEME
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background: radial-gradient(circle at 12% 0%, #132344 0%, {t['bg_primary']} 48%, #070C17 100%);
            color: {t['text_primary']};
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0D172B 0%, #091020 100%);
            border-right: 1px solid {t['border']};
        }}
        section[data-testid="stSidebar"] .stRadio > label {{
            color: {t['text_secondary']};
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            padding: 0.48rem 0.7rem;
            border-radius: 10px;
            margin-bottom: 0.18rem;
            transition: background 0.18s ease, border-color 0.18s ease;
            border: 1px solid transparent;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(59, 130, 246, 0.12);
            border-color: rgba(59, 130, 246, 0.35);
        }}

        /* Main block spacing */
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }}

        /* Hero / Page Header */
        .hero-header {{
            background: linear-gradient(135deg, rgba(19, 32, 59, 0.96) 0%, rgba(16, 27, 51, 0.92) 60%, rgba(30, 58, 138, 0.38) 100%);
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent_primary']};
            border-radius: 14px;
            padding: 1.15rem 1.45rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
        }}
        .hero-title {{
            font-size: 1.6rem;
            font-weight: 800;
            color: {t['text_primary']};
            margin: 0 0 0.2rem 0;
            letter-spacing: -0.02em;
        }}
        .hero-subtitle {{
            font-size: 0.92rem;
            color: {t['text_secondary']};
            margin: 0;
            line-height: 1.45;
        }}

        /* KPI Cards */
        .kpi-card {{
            background: linear-gradient(160deg, {t['bg_card']} 0%, #0E1930 100%);
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.24);
            height: 100%;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .kpi-card:hover {{
            border-color: rgba(59, 130, 246, 0.55);
            transform: translateY(-2px);
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {t['text_secondary']};
            margin-bottom: 0.42rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {t['text_primary']};
            line-height: 1.15;
            margin-bottom: 0.3rem;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            font-weight: 500;
            color: {t['text_secondary']};
        }}

        /* Accent top borders */
        .accent-blue {{ border-top: 3px solid {t['accent_primary']}; }}
        .accent-cyan {{ border-top: 3px solid {t['accent_cyan']}; }}
        .accent-green {{ border-top: 3px solid {t['success']}; }}
        .accent-amber {{ border-top: 3px solid {t['warning']}; }}
        .accent-red {{ border-top: 3px solid {t['danger']}; }}
        .accent-indigo {{ border-top: 3px solid {t['accent_indigo']}; }}

        /* Insight box */
        .insight-box {{
            background: rgba(16, 27, 51, 0.85);
            border: 1px solid {t['border']};
            border-left: 3px solid {t['accent_cyan']};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin: 0.45rem 0;
            font-size: 0.89rem;
            color: {t['text_primary']};
            line-height: 1.5;
        }}

        /* Section divider label */
        .section-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {t['text_primary']};
            margin: 1.1rem 0 0.55rem 0;
            padding-bottom: 0.3rem;
            border-bottom: 1px solid rgba(31, 53, 94, 0.75);
        }}

        /* Badges */
        .risk-badge {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }}
        .badge-high {{
            background: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.5);
        }}
        .badge-medium {{
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.5);
        }}
        .badge-low {{
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.5);
        }}

        /* Recommendation card */
        .rec-card {{
            background: rgba(19, 32, 59, 0.88);
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
        }}
        .rec-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.35rem;
        }}
        .rec-cat {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t['accent_cyan']};
        }}
        .rec-action {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {t['text_primary']};
            margin-bottom: 0.25rem;
        }}
        .rec-rationale {{
            font-size: 0.84rem;
            color: {t['text_secondary']};
            line-height: 1.4;
        }}

        /* Disclaimer bar */
        .disclaimer-bar {{
            background: rgba(30, 58, 138, 0.18);
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 10px;
            padding: 0.65rem 0.95rem;
            font-size: 0.8rem;
            color: #CBD5E1;
            margin-top: 0.9rem;
        }}

        /* Sidebar brand */
        .brand-box {{
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.18) 0%, rgba(6, 182, 212, 0.1) 100%);
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-radius: 12px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.9rem;
        }}
        .brand-title {{
            font-size: 1.02rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.2;
        }}
        .brand-sub {{
            font-size: 0.73rem;
            color: #93C5FD;
            margin: 0.25rem 0 0 0;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            font-weight: 600;
        }}

        /* Tabs styling */
        button[data-baseweb="tab"] {{
            font-weight: 600;
            color: {t['text_secondary']};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #60A5FA;
        }}

        /* Hide default Streamlit footer noise */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent styled page header banner."""
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">{html.escape(title)}</div>
            <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "blue",
    sub_color: str | None = None,
) -> None:
    """Render a dark-navy KPI card with top accent border."""
    sub_style = f"color: {sub_color};" if sub_color else ""
    st.markdown(
        f"""
        <div class="kpi-card accent-{html.escape(accent)}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub" style="{sub_style}">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_insight(text: str) -> None:
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


def render_risk_badge(risk_tier: str) -> str:
    cls_map = {
        "High Risk": "badge-high",
        "Medium Risk": "badge-medium",
        "Low Risk": "badge-low",
    }
    cls = cls_map.get(risk_tier, "badge-medium")
    return f'<span class="risk-badge {cls}">{html.escape(risk_tier)}</span>'


def render_recommendation_card(rec: dict[str, Any]) -> None:
    priority = str(rec.get("priority", "Medium"))
    p_cls = {
        "Critical": "badge-high",
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(priority, "badge-medium")
    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rec-header">
                <span class="rec-cat">{html.escape(str(rec.get("category", "Action")))}</span>
                <span class="risk-badge {p_cls}">{html.escape(priority)} Priority</span>
            </div>
            <div class="rec-action">{html.escape(str(rec.get("action", "")))}</div>
            <div class="rec-rationale">
                {html.escape(str(rec.get("rationale", "")))}
                <br><span style="color:#60A5FA;font-weight:600;">Channel:</span> {html.escape(str(rec.get("channel", "Standard")))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 370, title: str | None = None) -> go.Figure:
    """Apply consistent dark-navy styling to any Plotly figure."""
    t = config.THEME
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(16, 27, 51, 0.55)",
        plot_bgcolor="rgba(10, 17, 32, 0.55)",
        font=dict(family="Inter, sans-serif", color=t["text_primary"], size=12),
        colorway=config.PLOTLY_COLORWAY,
        height=height,
        margin=dict(l=48, r=24, t=48 if title else 28, b=44),
        legend=dict(
            bgcolor="rgba(10, 17, 32, 0.5)",
            bordercolor=t["border"],
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="rgba(31, 53, 94, 0.45)", zerolinecolor=t["border"]),
        yaxis=dict(gridcolor="rgba(31, 53, 94, 0.45)", zerolinecolor=t["border"]),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color=t["text_primary"], family="Inter, sans-serif"),
            x=0.02,
        )
    fig.update_layout(**layout_kwargs)
    return fig
