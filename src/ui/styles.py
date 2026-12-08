"""Custom CSS and reusable UI components matching EMSI Data Mining visual identity."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            .hero-banner {
                background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 60%, #163D1A 100%);
                padding: 1.8rem 2rem;
                border-radius: 14px;
                color: #FFFFFF;
                margin-bottom: 1.5rem;
                border-left: 6px solid #C59B27;
                box-shadow: 0 6px 20px rgba(27, 94, 32, 0.16);
            }
            .hero-banner h1 {
                margin: 0;
                font-size: 2.05rem;
                font-weight: 800;
                color: #FFFFFF;
            }
            .hero-banner p {
                margin: 0.45rem 0 0 0;
                color: #E8F5E9;
                font-size: 1.0rem;
            }
            .section-title {
                font-size: 1.55rem;
                font-weight: 700;
                color: #1B5E20;
                border-bottom: 2px solid #C59B27;
                padding-bottom: 0.35rem;
                margin: 1.2rem 0 1rem 0;
            }
            .info-card {
                background: #FFFFFF;
                border: 1px solid #DFD9C8;
                border-left: 4px solid #1B5E20;
                border-radius: 10px;
                padding: 1rem 1.2rem;
                margin-bottom: 0.8rem;
            }
            .leakage-guard {
                background: #ECFDF5;
                border: 1px solid #A7F3D0;
                border-left: 5px solid #1B5E20;
                border-radius: 10px;
                padding: 0.85rem 1.1rem;
                margin: 0.75rem 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
