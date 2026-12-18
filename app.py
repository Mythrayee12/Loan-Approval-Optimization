"""Streamlit Web Application: Loan Approval using Linear and Integer Programming."""
import io
import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from optimizer.models import LoanApplicant, OptimizationConfig, OptimizationResult
from optimizer.data_generator import (
    generate_loan_dataset,
    applicants_to_dataframe,
    dataframe_to_applicants,
    CATEGORIES
)
from optimizer.lp_solver import solve_loan_approval_lp
from optimizer.ip_solver import solve_loan_approval_ip
from optimizer.sensitivity import (
    compute_budget_sensitivity,
    compute_risk_return_frontier,
    compute_stress_test
)
from optimizer.lp_exporter import generate_lp_file_content

# Page configuration
st.set_page_config(
    page_title="Loan Approval Optimization | LP & MILP Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional Institutional Blue Theme & Typography CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #0F172A;
    }

    /* Main background */
    .stApp {
        background-color: #F8FAFC;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    .main-header {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #0F2744;
        margin-bottom: 0.2rem;
    }

    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.6rem;
        font-weight: 400;
    }

    /* Metric Cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1D4ED8;
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 39, 68, 0.05);
        margin-bottom: 1rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .metric-card:hover {
        box-shadow: 0 4px 12px rgba(29, 78, 216, 0.08);
        border-top: 3px solid #2563EB;
    }
    .metric-title {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0F2744;
        margin-top: 0.25rem;
        letter-spacing: -0.02em;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #0284C7;
        margin-top: 0.25rem;
        font-weight: 600;
    }
    .metric-sub-neutral {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.25rem;
        font-weight: 500;
    }

    /* Tab navigation styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #F1F5F9;
        padding: 6px;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        font-weight: 600;
        font-size: 0.88rem;
        border-radius: 6px;
        color: #475569;
        border: none;
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 4px rgba(29, 78, 216, 0.2);
    }

    /* Buttons */
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background-color: #1D4ED8;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 6px;
        border: none;
        padding: 0.55rem 1.25rem;
        transition: background-color 0.15s ease;
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #1E40AF;
        color: #FFFFFF;
    }

    /* Download button */
    .stDownloadButton > button {
        background-color: #F8FAFC;
        color: #1D4ED8;
        border: 1px solid #CBD5E1;
        font-weight: 600;
        border-radius: 6px;
    }
    .stDownloadButton > button:hover {
        background-color: #EFF6FF;
        border-color: #93C5FD;
        color: #1E40AF;
    }

    /* Section headers inside tabs */
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F2744;
        margin-bottom: 0.8rem;
        letter-spacing: -0.01em;
    }

    /* Badge tags */
    .badge-approved {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 700;
        color: #065F46;
        background-color: #D1FAE5;
        border-radius: 4px;
    }
    .badge-declined {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 700;
        color: #991B1B;
        background-color: #FEE2E2;
        border-radius: 4px;
    }
    .badge-partial {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.78rem;
        font-weight: 700;
        color: #1E40AF;
        background-color: #DBEAFE;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR: CONTROLS & DATA CONFIGURATION
# ==========================================
st.sidebar.markdown("<div style='font-size:1.15rem; font-weight:700; color:#0F2744; margin-bottom:0.75rem;'>Portfolio Configuration</div>", unsafe_allow_html=True)

# 1. Dataset Selection
st.sidebar.markdown("<div style='font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#64748B; margin-top:0.5rem;'>1. Applicant Pool</div>", unsafe_allow_html=True)
data_source = st.sidebar.selectbox(
    "Choose Applicant Source",
    [
        "Preset: 100 Balanced Applicants",
        "Preset: 250 Standard Portfolio",
        "Preset: High-Yield FinTech Portfolio",
        "Preset: Conservative Bank Portfolio",
        "Upload Custom CSV",
        "Custom Synthetic Generator"
    ],
    label_visibility="collapsed"
)

@st.cache_data
def load_preset_data(source_name: str) -> pd.DataFrame:
    if source_name == "Preset: 100 Balanced Applicants":
        return pd.read_csv("data/sample_loans_100.csv")
    elif source_name == "Preset: 250 Standard Portfolio":
        return pd.read_csv("data/sample_loans_250.csv")
    elif source_name == "Preset: High-Yield FinTech Portfolio":
        return pd.read_csv("data/high_yield_fintech_loans.csv")
    elif source_name == "Preset: Conservative Bank Portfolio":
        return pd.read_csv("data/conservative_bank_loans.csv")
    else:
        return pd.read_csv("data/sample_loans_100.csv")

if data_source.startswith("Preset"):
    df_raw = load_preset_data(data_source)
    applicants = dataframe_to_applicants(df_raw)
elif data_source == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV containing applicant data", type=["csv"])
    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
        applicants = dataframe_to_applicants(df_raw)
    else:
        st.sidebar.info("Using default 100 sample applicants until file is uploaded.")
        df_raw = load_preset_data("Preset: 100 Balanced Applicants")
        applicants = dataframe_to_applicants(df_raw)
else:  # Custom Synthetic Generator
    n_gen = st.sidebar.slider("Number of Applicants", min_value=20, max_value=500, value=120, step=10)
    gen_seed = st.sidebar.number_input("Random Seed", value=42, step=1)
    applicants = generate_loan_dataset(n_samples=n_gen, seed=int(gen_seed))
    df_raw = applicants_to_dataframe(applicants)

total_requested = sum(a.requested_amount for a in applicants)
st.sidebar.caption(f"Pool: **{len(applicants)} applicants** | Total Requested: **${total_requested:,.0f}**")

# 2. Capital & Lending Constraints
st.sidebar.markdown("<div style='font-size:0.85rem; font-weight:700; text-transform:uppercase; color:#64748B; margin-top:1rem;'>2. Capital & Risk Limits</div>", unsafe_allow_html=True)

default_budget = min(total_requested * 0.65, 1_500_000.0)
budget_input = st.sidebar.number_input(
    "Total Lending Budget ($)",
    min_value=10_000.0,
    max_value=max(total_requested * 1.5, 5_000_000.0),
    value=float(round(default_budget, -4)),
    step=25_000.0,
    format="%.2f"
)

max_risk_pct = st.sidebar.slider(
    "Max Portfolio Default Loss Rate (%)",
    min_value=0.5,
    max_value=5.0,
    value=2.2,
    step=0.1,
    help="Upper bound on total expected default loss as a percentage of total capital deployed."
)

min_credit_score = st.sidebar.slider(
    "Min Weighted Credit Score",
    min_value=600,
    max_value=760,
    value=685,
    step=5,
    help="Lower bound on the dollar-weighted average credit score of approved loans."
)

max_dti_pct = st.sidebar.slider(
    "Max Weighted DTI (%)",
    min_value=20.0,
    max_value=48.0,
    value=36.0,
    step=1.0,
    help="Upper bound on dollar-weighted Debt-to-Income ratio."
)

# 3. Operational Policy Constraints
with st.sidebar.expander("Operational & Diversification Limits", expanded=False):
    st.write("**Operational Approval Counts:**")
    enable_min_count = st.checkbox("Enforce Minimum Loan Approvals", value=False)
    min_count = st.number_input("Min Loans Count", min_value=1, max_value=len(applicants), value=10) if enable_min_count else None

    enable_max_count = st.checkbox("Enforce Processing Capacity Cap", value=False)
    max_count = st.number_input("Max Operational Processing Limit", min_value=1, max_value=len(applicants), value=len(applicants)) if enable_max_count else None

    st.write("**Fixed Processing Cost per Loan:**")
    fixed_fee = st.number_input("Origination Fee Deduction ($/loan)", min_value=0.0, max_value=1000.0, value=0.0, step=50.0)

    st.write("**Category Max Percentage Caps:**")
    category_max_pct = {}
    for cat in CATEGORIES:
        cap_val = st.slider(f"Max % {cat}", min_value=10, max_value=100, value=100, step=5)
        if cap_val < 100:
            category_max_pct[cat] = cap_val / 100.0

# Build config object
config = OptimizationConfig(
    budget=budget_input,
    max_portfolio_default_rate=max_risk_pct / 100.0,
    min_portfolio_credit_score=float(min_credit_score),
    max_portfolio_dti=max_dti_pct / 100.0,
    min_loans_count=min_count,
    max_loans_count=max_count,
    category_max_pct=category_max_pct,
    fixed_fee_per_loan=fixed_fee
)

# ==========================================
# SOLVE BOTH LP AND IP MODELS
# ==========================================
lp_result = solve_loan_approval_lp(applicants, config)
ip_result = solve_loan_approval_ip(applicants, config)

# Integrality gap
integrality_gap_pct = 0.0
if lp_result.success and lp_result.objective_value > 1e-6 and ip_result.success:
    integrality_gap_pct = ((lp_result.objective_value - ip_result.objective_value) / lp_result.objective_value) * 100.0


# ==========================================
# MAIN INTERFACE HEADER
# ==========================================
st.markdown("<div class='main-header'>Loan Approval Portfolio Optimization</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>Operations Research Portfolio Allocation using Continuous Linear Programming (LP) and 0-1 Mixed Integer Linear Programming (MILP)</div>",
    unsafe_allow_html=True
)

# TOP LEVEL KPI METRICS ROW
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Optimal Net Return (IP)</div>
        <div class='metric-value'>${ip_result.objective_value:,.0f}</div>
        <div class='metric-sub'>LP Bound: ${lp_result.objective_value:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    budget_used_pct = (ip_result.total_capital_lent / config.budget * 100) if config.budget > 0 else 0
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Capital Deployed</div>
        <div class='metric-value'>${ip_result.total_capital_lent:,.0f}</div>
        <div class='metric-sub'>{budget_used_pct:.1f}% of ${config.budget:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Approved Loans (IP)</div>
        <div class='metric-value'>{ip_result.approved_count} <span style='font-size:0.95rem;color:#64748B;'>/ {len(applicants)}</span></div>
        <div class='metric-sub-neutral'>LP: {lp_result.approved_count} full + {lp_result.partial_count} partial</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Portfolio ROI</div>
        <div class='metric-value'>{ip_result.portfolio_roi:.2f}%</div>
        <div class='metric-sub'>LP ROI: {lp_result.portfolio_roi:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class='metric-card'>
        <div class='metric-title'>Integrality Gap</div>
        <div class='metric-value'>{integrality_gap_pct:.2f}%</div>
        <div class='metric-sub-neutral'>${lp_result.objective_value - ip_result.objective_value:,.0f} Discrete Cost</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# MAIN TABS NAVIGATION
# ==========================================
tabs = st.tabs([
    "Portfolio Optimization (LP vs IP)",
    "Loan Decision Inspector",
    "Sensitivity & Efficient Frontier",
    "Single Applicant Underwriter",
    "Mathematical Formulations"
])


# ==========================================
# TAB 1: PORTFOLIO OPTIMIZATION & COMPARISON
# ==========================================
with tabs[0]:
    st.markdown("<div class='section-title'>Comparative Model Analysis: Continuous LP vs. Discrete MILP</div>", unsafe_allow_html=True)

    if not ip_result.success:
        st.error(f"Integer Programming Solver Error: {ip_result.status_message}. Adjust lending budget or loosen portfolio constraints.")
    if not lp_result.success:
        st.warning(f"Linear Programming Solver Error: {lp_result.status_message}.")

    # Comparison table
    summary_data = {
        "Metric": [
            "Decision Variable Type",
            "Optimal Net Return ($)",
            "Total Capital Deployed ($)",
            "Budget Utilization (%)",
            "Expected Default Loss ($)",
            "Portfolio Default Loss Rate (%)",
            "Weighted Avg Credit Score",
            "Weighted Avg DTI Ratio (%)",
            "Fully Approved Loans",
            "Partially Approved Loans",
            "Rejected Loans",
            "Solve Time (seconds)"
        ],
        "Linear Programming (Relaxation)": [
            "Continuous: x_i in [0, 1]",
            f"${lp_result.objective_value:,.2f}",
            f"${lp_result.total_capital_lent:,.2f}",
            f"{(lp_result.total_capital_lent / config.budget * 100):.2f}%",
            f"${lp_result.total_default_loss:,.2f}",
            f"{lp_result.portfolio_default_rate:.2f}%",
            f"{lp_result.weighted_credit_score:.1f}",
            f"{lp_result.weighted_dti * 100:.2f}%",
            f"{lp_result.approved_count}",
            f"{lp_result.partial_count} (Fractional Funding)",
            f"{lp_result.rejected_count}",
            f"{lp_result.solve_time_seconds:.4f}s"
        ],
        "Integer Programming (0-1 MILP)": [
            "Binary: x_i in {0, 1}",
            f"${ip_result.objective_value:,.2f}",
            f"${ip_result.total_capital_lent:,.2f}",
            f"{(ip_result.total_capital_lent / config.budget * 100):.2f}%",
            f"${ip_result.total_default_loss:,.2f}",
            f"{ip_result.portfolio_default_rate:.2f}%",
            f"{ip_result.weighted_credit_score:.1f}",
            f"{ip_result.weighted_dti * 100:.2f}%",
            f"{ip_result.approved_count}",
            "0 (Discrete Enforcement)",
            f"{ip_result.rejected_count}",
            f"{ip_result.solve_time_seconds:.4f}s"
        ],
        "Difference / Policy Impact": [
            "Integrality Requirement",
            f"-${lp_result.objective_value - ip_result.objective_value:,.2f} ({integrality_gap_pct:.2f}% gap)",
            f"-${lp_result.total_capital_lent - ip_result.total_capital_lent:,.2f}",
            f"{(ip_result.total_capital_lent - lp_result.total_capital_lent)/config.budget * 100:+.2f}%",
            f"-${lp_result.total_default_loss - ip_result.total_default_loss:,.2f}",
            f"{ip_result.portfolio_default_rate - lp_result.portfolio_default_rate:+.2f}%",
            f"{ip_result.weighted_credit_score - lp_result.weighted_credit_score:+.1f}",
            f"{(ip_result.weighted_dti - lp_result.weighted_dti) * 100:+.2f}%",
            f"{ip_result.approved_count - lp_result.approved_count:+d}",
            f"-{lp_result.partial_count} partial eliminated",
            f"{ip_result.rejected_count - lp_result.rejected_count:+d}",
            f"{ip_result.solve_time_seconds - lp_result.solve_time_seconds:+.4f}s"
        ]
    }
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

    # Interactive Visualizations Grid
    row1_c1, row1_c2 = st.columns(2)

    with row1_c1:
        st.markdown("<div class='section-title'>Capital Deployment by Category</div>", unsafe_allow_html=True)
        cat_df_list = []
        for cat in CATEGORIES:
            cat_df_list.append({
                "Category": cat,
                "Model": "Linear Programming",
                "Allocated Capital ($)": lp_result.category_allocation.get(cat, 0.0)
            })
            cat_df_list.append({
                "Category": cat,
                "Model": "Integer Programming",
                "Allocated Capital ($)": ip_result.category_allocation.get(cat, 0.0)
            })
        cat_plot_df = pd.DataFrame(cat_df_list)
        fig_cat = px.bar(
            cat_plot_df,
            x="Category",
            y="Allocated Capital ($)",
            color="Model",
            barmode="group",
            text_auto="$,.0f",
            color_discrete_sequence=["#2563EB", "#0D9488"],
            title="Capital Allocation per Category (LP vs IP)"
        )
        fig_cat.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with row1_c2:
        st.markdown("<div class='section-title'>Risk vs. Net Return Rate by Approval Status</div>", unsafe_allow_html=True)
        scatter_records = []
        for i, a in enumerate(applicants):
            ip_status = "Approved (IP)" if ip_result.approved_flags[i] else "Rejected (IP)"
            lp_alloc = lp_result.allocations[i] if i < len(lp_result.allocations) else 0.0
            lp_desc = "Full (LP 1.0)" if lp_alloc >= 0.999 else ("Partial (LP)" if lp_alloc > 0.001 else "Rejected (LP)")

            scatter_records.append({
                "Applicant ID": a.id,
                "Name": a.name,
                "Category": a.category,
                "Credit Score": a.credit_score,
                "Requested Amount ($)": a.requested_amount,
                "Default Prob (PD %)": a.probability_of_default * 100,
                "Net Return Rate (%)": a.net_return_rate * 100,
                "IP Status": ip_status,
                "LP Status": lp_desc,
                "LP Allocation": round(lp_alloc, 3)
            })
        scatter_df = pd.DataFrame(scatter_records)

        fig_scatter = px.scatter(
            scatter_df,
            x="Default Prob (PD %)",
            y="Net Return Rate (%)",
            color="IP Status",
            size="Requested Amount ($)",
            hover_data=["Applicant ID", "Name", "Category", "Credit Score", "LP Allocation"],
            color_discrete_map={"Approved (IP)": "#2563EB", "Rejected (IP)": "#94A3B8"},
            title="Applicant Decision Boundary (Risk vs Return)",
            labels={"Default Prob (PD %)": "Probability of Default (PD %)", "Net Return Rate (%)": "Net Yield (%)"}
        )
        fig_scatter.add_vline(x=config.max_portfolio_default_rate * 100, line_dash="dash", line_color="#D97706", annotation_text="Portfolio Risk Cap")
        fig_scatter.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif")
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Row 2: Distribution Comparison
    row2_c1, row2_c2 = st.columns(2)

    with row2_c1:
        st.markdown("<div class='section-title'>Credit Score Profile of Underwriting Decisions</div>", unsafe_allow_html=True)
        fig_hist = px.histogram(
            scatter_df,
            x="Credit Score",
            color="IP Status",
            barmode="overlay",
            nbins=25,
            color_discrete_map={"Approved (IP)": "#2563EB", "Rejected (IP)": "#94A3B8"},
            title="FICO Score Distribution: Approved vs. Rejected"
        )
        fig_hist.add_vline(x=config.min_portfolio_credit_score, line_dash="dot", line_color="#1E3A8A", annotation_text=f"Min Port Avg ({config.min_portfolio_credit_score})")
        fig_hist.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif")
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with row2_c2:
        st.markdown("<div class='section-title'>Portfolio Composition by Category</div>", unsafe_allow_html=True)
        ip_cat_series = pd.Series(ip_result.category_allocation)
        fig_pie = px.pie(
            values=ip_cat_series.values,
            names=ip_cat_series.index,
            hole=0.45,
            title="Capital Allocation Share (IP)",
            color_discrete_sequence=["#1D4ED8", "#2563EB", "#38BDF8", "#0D9488", "#64748B"]
        )
        fig_pie.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif")
        )
        st.plotly_chart(fig_pie, use_container_width=True)


# ==========================================
# TAB 2: DETAILED DECISION INSPECTOR
# ==========================================
with tabs[1]:
    st.markdown("<div class='section-title'>Underwriting Decisions & Applicant Dossier</div>", unsafe_allow_html=True)

    master_rows = []
    for i, a in enumerate(applicants):
        lp_val = float(lp_result.allocations[i]) if i < len(lp_result.allocations) else 0.0
        ip_val = int(ip_result.allocations[i]) if i < len(ip_result.allocations) else 0

        ip_badge = "Approved" if ip_val == 1 else "Declined"

        if lp_val >= 0.999:
            lp_badge = "100% Approved"
        elif lp_val <= 0.001:
            lp_badge = "0% Declined"
        else:
            lp_badge = f"{lp_val*100:.1f}% Partial"

        master_rows.append({
            "Applicant ID": a.id,
            "Borrower Name": a.name,
            "Category": a.category,
            "Requested ($)": a.requested_amount,
            "Rate (%)": round(a.interest_rate * 100, 2),
            "FICO Score": a.credit_score,
            "Risk Grade": a.risk_grade,
            "DTI Ratio": round(a.debt_to_income, 3),
            "PD (%)": round(a.probability_of_default * 100, 2),
            "Net Return ($)": round(a.net_expected_return, 2),
            "IP Decision": ip_badge,
            "LP Decision": lp_badge,
            "LP Funded ($)": round(a.requested_amount * lp_val, 2),
            "IP Funded ($)": round(a.requested_amount * ip_val, 2)
        })

    master_df = pd.DataFrame(master_rows)

    # Interactive Filters Row
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        sel_cat = st.multiselect("Filter Category", options=CATEGORIES, default=CATEGORIES)
    with f_col2:
        sel_dec = st.multiselect("Filter IP Decision", options=["Approved", "Declined"], default=["Approved", "Declined"])
    with f_col3:
        sel_grade = st.multiselect("Filter Risk Grade", options=sorted(master_df["Risk Grade"].unique()), default=sorted(master_df["Risk Grade"].unique()))
    with f_col4:
        search_query = st.text_input("Search Borrower / ID", "")

    # Apply filters
    filtered_df = master_df[
        (master_df["Category"].isin(sel_cat)) &
        (master_df["IP Decision"].isin(sel_dec)) &
        (master_df["Risk Grade"].isin(sel_grade))
    ]
    if search_query:
        filtered_df = filtered_df[
            filtered_df["Borrower Name"].str.contains(search_query, case=False) |
            filtered_df["Applicant ID"].str.contains(search_query, case=False)
        ]

    st.caption(f"Showing **{len(filtered_df)}** of **{len(master_df)}** loan applicants")
    st.dataframe(filtered_df, use_container_width=True, height=400)

    # Download Buttons
    down_c1, down_c2 = st.columns(2)
    with down_c1:
        csv_buffer = io.StringIO()
        master_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Decision Dataset (CSV)",
            data=csv_buffer.getvalue(),
            file_name="loan_underwriting_decisions.csv",
            mime="text/csv"
        )
    with down_c2:
        lp_text = generate_lp_file_content(applicants, config, binary=True)
        st.download_button(
            label="Download Mathematical LP File (.lp)",
            data=lp_text,
            file_name="loan_approval_model.lp",
            mime="text/plain"
        )

    # Single Applicant Inspector
    st.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Applicant Financial Dossier</div>", unsafe_allow_html=True)
    selected_id = st.selectbox(
        "Select an applicant to audit economic contribution:",
        options=master_df["Applicant ID"].tolist(),
        format_func=lambda x: f"{x} - {master_df.loc[master_df['Applicant ID']==x, 'Borrower Name'].values[0]} ({master_df.loc[master_df['Applicant ID']==x, 'Category'].values[0]})"
    )

    app_obj = next(a for a in applicants if a.id == selected_id)
    app_row = master_df[master_df["Applicant ID"] == selected_id].iloc[0]

    d_col1, d_col2, d_col3 = st.columns([1, 1, 1])
    with d_col1:
        st.write(f"**Borrower:** {app_obj.name} (`{app_obj.id}`)")
        st.write(f"**Category:** {app_obj.category}")
        st.write(f"**Requested Amount:** ${app_obj.requested_amount:,.2f}")
        st.write(f"**Annual Income:** ${app_obj.annual_income:,.2f}")
        st.write(f"**Debt-to-Income (DTI):** {app_obj.debt_to_income*100:.1f}%")

    with d_col2:
        st.write(f"**Credit Score (FICO):** {app_obj.credit_score}")
        st.write(f"**Credit Rating:** {app_obj.risk_grade}")
        st.write(f"**Interest Rate:** {app_obj.interest_rate*100:.2f}%")
        st.write(f"**Probability of Default:** {app_obj.probability_of_default*100:.2f}%")
        st.write(f"**Loss Given Default (LGD):** {app_obj.loss_given_default*100:.1f}%")

    with d_col3:
        st.write(f"**Gross Annual Revenue:** ${app_obj.gross_interest_revenue:,.2f}")
        st.write(f"**Expected Default Loss:** ${app_obj.expected_default_loss:,.2f}")
        st.write(f"**Net Profit Contribution:** ${app_obj.net_expected_return:,.2f}")
        st.write(f"**IP Decision:** {app_row['IP Decision']}")
        st.write(f"**LP Decision:** {app_row['LP Decision']}")


# ==========================================
# TAB 3: SENSITIVITY & EFFICIENT FRONTIER
# ==========================================
with tabs[2]:
    st.markdown("<div class='section-title'>Capital Sensitivity, Dual Shadow Prices & Macro Stress Tests</div>", unsafe_allow_html=True)
    st.markdown("""
    Sensitivity analysis evaluates how variations in key constraints (available capital budget and portfolio risk tolerance) 
    alter the optimal portfolio return. In Linear Programming, **Dual Variables (Shadow Prices)** indicate the exact marginal economic value of each constraint.
    """)

    # Shadow Prices / Duals Table
    st.markdown("<div style='font-size:0.95rem; font-weight:700; color:#0F2744; margin-top:1rem; margin-bottom:0.5rem;'>Dual Variables & Shadow Prices (LP Continuous Duality)</div>", unsafe_allow_html=True)
    if lp_result.shadow_prices:
        shadow_rows = []
        for name, price in lp_result.shadow_prices.items():
            slack_val = lp_result.slack_values.get(name, 0.0)
            status = "Binding (Active Bottleneck)" if abs(slack_val) < 1e-4 else f"Non-binding (Slack: {slack_val:,.1f})"
            
            if "Budget" in name:
                econ_interp = f"Each additional $1.00 of lending capital increases net portfolio return by ${price:.4f}."
            elif "Default Rate" in name:
                econ_interp = f"Loosening the risk cap by +1% default rate increases net return by approximately ${price*0.01:,.2f}."
            elif "Credit Score" in name:
                econ_interp = f"Lowering minimum score requirement by 1 point increases net return by ${price:,.2f}."
            else:
                econ_interp = f"Marginal profit impact of relaxing this constraint is ${price:.4f} per unit."

            shadow_rows.append({
                "Constraint Name": name,
                "Shadow Price": round(price, 5),
                "Slack Residual": round(slack_val, 4),
                "Constraint Status": status,
                "Economic Interpretation": econ_interp
            })
        st.dataframe(pd.DataFrame(shadow_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Shadow prices are extracted from the continuous LP dual problem.")

    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)

    # Budget Scaling & Integrality Gap Curve
    s_col1, s_col2 = st.columns(2)

    with s_col1:
        st.markdown("<div class='section-title'>Capital Budget Scaling Curve</div>", unsafe_allow_html=True)
        with st.spinner("Computing sensitivity across budget levels..."):
            df_sens = compute_budget_sensitivity(applicants, config, n_points=8)
        
        fig_budget = go.Figure()
        fig_budget.add_trace(go.Scatter(
            x=df_sens["Available Budget ($)"],
            y=df_sens["LP Net Return ($)"],
            mode="lines+markers",
            name="LP Continuous Upper Bound",
            line=dict(color="#2563EB", width=2.5, dash="dot")
        ))
        fig_budget.add_trace(go.Scatter(
            x=df_sens["Available Budget ($)"],
            y=df_sens["IP Net Return ($)"],
            mode="lines+markers",
            name="IP Discrete Solution",
            line=dict(color="#0D9488", width=3)
        ))
        fig_budget.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif"),
            title="Portfolio Return vs. Lending Capital Available",
            xaxis_title="Capital Budget ($)",
            yaxis_title="Expected Net Dollar Return ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_budget, use_container_width=True)

    with s_col2:
        st.markdown("<div class='section-title'>Risk-Return Efficient Frontier</div>", unsafe_allow_html=True)
        with st.spinner("Calculating efficient frontier..."):
            df_frontier = compute_risk_return_frontier(applicants, config, n_points=8)

        fig_front = px.line(
            df_frontier,
            x="Max Loss Tolerance (%)",
            y="IP Net Return ($)",
            markers=True,
            title="Efficient Frontier: Return vs. Risk Cap",
            labels={"Max Loss Tolerance (%)": "Max Allowed Portfolio Default Rate (%)", "IP Net Return ($)": "Expected Net Return ($)"},
            color_discrete_sequence=["#1D4ED8"]
        )
        fig_front.update_layout(
            template="plotly_white",
            font=dict(family="Plus Jakarta Sans, sans-serif")
        )
        st.plotly_chart(fig_front, use_container_width=True)

    # Macro Stress Testing
    st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Macroeconomic Stress Testing Simulation</div>", unsafe_allow_html=True)
    st.write("Evaluating portfolio robustness against economic shocks (recession, credit crunch, stagflation):")
    with st.spinner("Simulating macro shock scenarios..."):
        stress_df = compute_stress_test(applicants, config)
    st.dataframe(stress_df, use_container_width=True, hide_index=True)


# ==========================================
# TAB 4: SINGLE APPLICANT UNDERWRITER
# ==========================================
with tabs[3]:
    st.markdown("<div class='section-title'>Interactive Underwriter Sandbox: Test a New Applicant</div>", unsafe_allow_html=True)
    st.write("Input a prospective borrower's details to evaluate whether the optimization model would approve them:")

    with st.form("single_underwriter_form"):
        u_col1, u_col2, u_col3 = st.columns(3)
        with u_col1:
            u_name = st.text_input("Applicant Name", "Morgan Vance")
            u_cat = st.selectbox("Loan Purpose / Category", CATEGORIES)
            u_amt = st.number_input("Requested Principal Amount ($)", min_value=1_000.0, max_value=500_000.0, value=35_000.0, step=5_000.0)
        with u_col2:
            u_score = st.slider("FICO Credit Score", min_value=450, max_value=850, value=715, step=5)
            u_rate = st.number_input("Quoted Interest Rate (%)", min_value=3.0, max_value=30.0, value=9.5, step=0.25)
            u_income = st.number_input("Annual Income ($)", min_value=15_000.0, max_value=600_000.0, value=85_000.0, step=5_000.0)
        with u_col3:
            u_dti = st.slider("Debt-to-Income Ratio (DTI %)", min_value=5.0, max_value=65.0, value=28.0, step=1.0)
            u_lgd = st.slider("Estimated LGD (%)", min_value=20.0, max_value=80.0, value=45.0, step=5.0)

        eval_btn = st.form_submit_button("Run Underwriting Assessment", use_container_width=True)

    if eval_btn:
        score_factor = (820 - u_score) / 280.0
        base_pd = 0.005 + 0.155 * (max(0.0, score_factor) ** 2.2)
        dti_adj = 1.0 + (u_dti/100.0 - 0.32) * 1.2
        cand_pd = float(np.clip(base_pd * dti_adj, 0.004, 0.35))
        cand_net_rate = (u_rate / 100.0) - (cand_pd * (u_lgd / 100.0))
        cand_net_profit = cand_net_rate * u_amt

        budget_shadow_price = lp_result.shadow_prices.get("Capital Budget ($)", 0.08)

        st.markdown("<div style='margin-top:1.5rem;'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Assessment Result</div>", unsafe_allow_html=True)
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.metric("Estimated Default Prob (PD)", f"{cand_pd * 100:.2f}%")
            st.metric("Net Return Rate", f"{cand_net_rate * 100:.2f}%")

        with res_col2:
            st.metric("Expected Net Profit", f"${cand_net_profit:,.2f}")
            st.metric("Portfolio Hurdle Rate", f"{budget_shadow_price * 100:.2f}%")

        with res_col3:
            passes_hurdle = cand_net_rate >= budget_shadow_price
            passes_score = u_score >= (config.min_portfolio_credit_score - 20)
            passes_dti = (u_dti / 100.0) <= (config.max_portfolio_dti + 0.05)

            if passes_hurdle and passes_score and passes_dti:
                st.success("Recommendation: Approve. Applicant generates positive marginal surplus above the capital hurdle rate.")
            elif passes_score and not passes_hurdle:
                rec_rate = (budget_shadow_price + cand_pd * (u_lgd / 100.0)) * 100
                st.warning(f"Recommendation: Conditional. Yield is below portfolio opportunity cost. Reprice loan to at least {rec_rate:.2f}% to approve.")
            else:
                st.error("Recommendation: Decline. Credit profile exceeds risk tolerance or violates underwriting debt-to-income limits.")


# ==========================================
# TAB 5: MATHEMATICAL FORMULATIONS
# ==========================================
with tabs[4]:
    st.markdown("<div class='section-title'>Mathematical Formulation & Optimization Theory</div>", unsafe_allow_html=True)

    st.markdown(r"""
    ### 1. Continuous Linear Programming (LP) Formulation
    Let $N$ be the number of applicants. For each applicant $i \in \{1, \dots, N\}$:
    - $L_i$: Requested loan principal amount ($)
    - $r_i$: Annual interest rate
    - $p_i$: Probability of Default (PD)
    - $LGD_i$: Loss Given Default
    - $S_i$: Credit score
    - $DTI_i$: Debt-to-income ratio
    - $x_i \in [0, 1]$: Decision variable representing the **fraction** of loan $i$ approved.

    #### Objective Function
    Maximize total expected portfolio dollar profit:
    $$\max_{x} \quad \sum_{i=1}^N \Big( r_i - p_i \cdot LGD_i \Big) L_i \cdot x_i$$

    #### Constraints
    1. **Capital Budget Limit**:
       $$\sum_{i=1}^N L_i \cdot x_i \le B$$

    2. **Linearized Portfolio Default Loss Rate**:
       $$\frac{\sum_{i=1}^N p_i \cdot LGD_i \cdot L_i \cdot x_i}{\sum_{i=1}^N L_i \cdot x_i} \le \alpha_{\max} \iff \sum_{i=1}^N \Big( p_i \cdot LGD_i - \alpha_{\max} \Big) L_i \cdot x_i \le 0$$

    3. **Linearized Portfolio Minimum Credit Score**:
       $$\frac{\sum_{i=1}^N S_i \cdot L_i \cdot x_i}{\sum_{i=1}^N L_i \cdot x_i} \ge S_{\min} \iff \sum_{i=1}^N \Big( S_{\min} - S_i \Big) L_i \cdot x_i \le 0$$

    4. **Linearized Portfolio Maximum DTI**:
       $$\sum_{i=1}^N \Big( DTI_i - DTI_{\max} \Big) L_i \cdot x_i \le 0$$

    5. **Category Diversification Cap ($u_c$)**:
       $$\sum_{i \in \text{Category } c} L_i \cdot x_i - u_c \sum_{j=1}^N L_j \cdot x_j \le 0$$

    6. **Continuous Variable Bounds**:
       $$0 \le x_i \le 1 \quad \forall i \in \{1, \dots, N\}$$

    ---

    ### 2. Mixed-Integer Linear Programming (MILP / 0-1 BIP) Formulation
    In consumer and commercial banking, loans cannot usually be approved fractionally. Integer Programming strictly enforces:
    $$x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, N\}$$

    Additionally, if a fixed origination or underwriting operational cost $f_i$ is incurred per approved loan:
    $$\max_{x \in \{0, 1\}^N} \quad \sum_{i=1}^N \Big( (r_i - p_i \cdot LGD_i) L_i - f_i \Big) x_i$$
    subject to all aforementioned portfolio constraints.

    ---

    ### 3. Duality, Shadow Prices & Integrality Gap
    - **Dual Shadow Price ($\lambda_{\text{budget}}$)**: In the continuous LP, the dual variable associated with the budget constraint represents the marginal return of capital:
      $$\lambda_{\text{budget}} = \frac{\partial \text{Portfolio Return}}{\partial \text{Budget}}$$
      This represents the bank's internal cost of capital or hurdle rate. Any loan with net yield below $\lambda_{\text{budget}}$ will be declined.
    - **Integrality Gap**: The loss in objective value incurred by requiring integer {0, 1} decisions instead of fractional allocations:
      $$\text{Gap} = \frac{\text{Obj}_{\text{LP}} - \text{Obj}_{\text{IP}}}{\text{Obj}_{\text{LP}}} \times 100\%$$
    """)
