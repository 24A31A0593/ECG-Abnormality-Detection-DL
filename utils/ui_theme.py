import streamlit as st


DARK_CSS = """
<style>
    /* Global Dark Navy Theme */
    .stApp {
        background: linear-gradient(180deg, #060B16 0%, #0A1124 50%, #070D1A 100%);
        color: #E2E8F0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070E1D 0%, #0D1830 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.16);
    }

    h1, h2, h3, h4 {
        color: #F8FAFC !important;
        letter-spacing: -0.02em;
    }

    .hero-banner {
        background: linear-gradient(135deg, rgba(14, 34, 68, 0.92) 0%, rgba(10, 22, 46, 0.96) 100%);
        border: 1px solid rgba(0, 229, 255, 0.25);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 180, 255, 0.08);
    }

    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #00E5FF 55%, #A5F3FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.0rem;
        margin: 0;
    }

    .metric-card {
        background: linear-gradient(145deg, rgba(17, 29, 56, 0.92), rgba(11, 20, 40, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }

    .metric-card:hover {
        border-color: rgba(0, 229, 255, 0.55);
    }

    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7DD3FC;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }

    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }

    .metric-delta {
        font-size: 0.82rem;
        color: #34D399;
        margin-top: 0.3rem;
    }

    .info-panel {
        background: rgba(15, 27, 52, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }

    .status-badge-normal {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(52, 211, 153, 0.5);
        color: #34D399;
        font-weight: 700;
        font-size: 0.95rem;
    }

    .status-badge-abnormal {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        background: rgba(244, 63, 94, 0.18);
        border: 1px solid rgba(251, 113, 133, 0.55);
        color: #FB7185;
        font-weight: 700;
        font-size: 0.95rem;
    }

    .stButton > button {
        background: linear-gradient(90deg, #0284C7 0%, #06B6D4 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
    }

    .stButton > button:hover {
        background: linear-gradient(90deg, #0369A1 0%, #0891B2 100%);
        color: #FFFFFF;
    }
</style>
"""


def apply_theme():
    st.markdown(DARK_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta: str = ""):
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_dark_layout(fig, title="", height=360):
    fig.update_layout(
        title=dict(text=title, font=dict(color="#E2E8F0", size=15)),
        height=height,
        paper_bgcolor="rgba(10, 17, 36, 0.0)",
        plot_bgcolor="rgba(13, 24, 48, 0.65)",
        font=dict(color="#CBD5E1"),
        xaxis=dict(gridcolor="rgba(56, 189, 248, 0.12)", zerolinecolor="rgba(56, 189, 248, 0.2)"),
        yaxis=dict(gridcolor="rgba(56, 189, 248, 0.12)", zerolinecolor="rgba(56, 189, 248, 0.2)"),
        margin=dict(l=40, r=20, t=45, b=40),
        legend=dict(bgcolor="rgba(10, 17, 36, 0.6)", bordercolor="rgba(56, 189, 248, 0.2)", borderwidth=1),
    )
    return fig
