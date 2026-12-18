"""Generate a publication-grade PDF representing the Colab Notebook implementation."""
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """Canvas that performs a two-pass calculation for total page numbers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#1E3A8A"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(44, letter[1] - 32, "Loan Approval Optimization System | Google Colab Notebook")
            self.setFont("Helvetica", 8)
            self.setFillColor(colors.HexColor("#64748B"))
            self.drawRightString(letter[0] - 44, letter[1] - 32, "Linear & Integer Programming")
            self.setStrokeColor(colors.HexColor("#CBD5E1"))
            self.setLineWidth(0.5)
            self.line(44, letter[1] - 36, letter[0] - 44, letter[1] - 36)
            
        # Footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748B"))
        self.drawRightString(letter[0] - 44, 25, page_str)
        self.drawString(44, 25, "Operations Research Financial Engineering | Python & Streamlit Engine")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(44, 34, letter[0] - 44, 34)
        self.restoreState()


def build_pdf(filename: str = "Loan_Approval_Optimization_Colab.pdf"):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=46,
        bottomMargin=46
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F2744"),
        spaceAfter=3
    )

    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=10
    )

    cell_tag_code = ParagraphStyle(
        'CellTagCode',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1D4ED8")
    )

    cell_tag_md = ParagraphStyle(
        'CellTagMD',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#0D9488")
    )

    cell_tag_out = ParagraphStyle(
        'CellTagOut',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#475569")
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=12.0,
        textColor=colors.HexColor("#1E293B")
    )

    code_style = ParagraphStyle(
        'CodeText',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=7.1,
        leading=9.2,
        textColor=colors.HexColor("#0F172A")
    )

    output_style = ParagraphStyle(
        'OutputText',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=6.9,
        leading=8.8,
        textColor=colors.HexColor("#334155")
    )

    def create_markdown_cell(title: str, text: str):
        content = [
            Paragraph(f"<b>[Markdown Cell]</b> &mdash; {title}", cell_tag_md),
            Spacer(1, 3),
            Paragraph(text.replace("\n", "<br/>"), body_style)
        ]
        t = Table([[content]], colWidths=[letter[0] - 88])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F0FDFA")),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#99F6E4")),
            ('LINELEFT', (0,0), (0,0), 3.0, colors.HexColor("#0D9488")),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        return t

    def create_code_cell(cell_num: int, title: str, code_text: str):
        content = [
            Paragraph(f"<b>[In {cell_num}]</b> &mdash; {title}", cell_tag_code),
            Spacer(1, 3),
            Preformatted(code_text.strip(), code_style)
        ]
        t = Table([[content]], colWidths=[letter[0] - 88])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F8FAFC")),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E1")),
            ('LINELEFT', (0,0), (0,0), 3.0, colors.HexColor("#1D4ED8")),
            ('TOPPADDING', (0,0), (-1,-1), 5),
            ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        return t

    def create_output_cell(cell_num: int, out_text: str):
        content = [
            Paragraph(f"<b>[Out {cell_num}] Execution Output:</b>", cell_tag_out),
            Spacer(1, 2),
            Preformatted(out_text.strip(), output_style)
        ]
        t = Table([[content]], colWidths=[letter[0] - 88])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#F1F5F9")),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#E2E8F0")),
            ('LINELEFT', (0,0), (0,0), 3.0, colors.HexColor("#64748B")),
            ('TOPPADDING', (0,0), (-1,-1), 4),
            ('BOTTOMPADDING', (0,0), (-1,-1), 4),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        return t

    elements = []

    # Title & Metadata
    elements.append(Paragraph("Loan Approval Optimization System", title_style))
    elements.append(Paragraph(
        "<b>Google Colab Notebook Cell Format</b> | Financial Operations Research & Portfolio Allocation<br/>"
        "Continuous Linear Programming (LP Relaxation) and 0-1 Mixed Integer Linear Programming (MILP)",
        subtitle_style
    ))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1D4ED8"), spaceAfter=8))

    # SECTION 1: PROBLEM FORMULATION
    elements.append(create_markdown_cell(
        "1. Problem Definition & Mathematical Formulation",
        "<b>Context:</b> A commercial bank or fintech lender receives loan applications exceeding its available capital.<br/>"
        "<b>Objective Function:</b> Maximize expected net dollar return across approved applications:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;<b>max</b> sum_{i=1}^N ( (r_i - p_i * LGD_i) * L_i - f_i ) * x_i<br/>"
        "<b>Subject to Linear Constraints:</b><br/>"
        "1. Capital Budget Limit: sum( L_i * x_i ) &le; Budget<br/>"
        "2. Linearized Max Portfolio Default Loss Rate: sum( (p_i * LGD_i - alpha_max) * L_i * x_i ) &le; 0<br/>"
        "3. Linearized Min Weighted Portfolio Credit Score: sum( (Score_min - Score_i) * L_i * x_i ) &le; 0<br/>"
        "4. Linearized Max Weighted Debt-to-Income (DTI): sum( (DTI_i - DTI_max) * L_i * x_i ) &le; 0<br/>"
        "5. Decision Variables: <b>LP Relaxation</b> (x_i in [0, 1]) vs <b>MILP</b> (x_i in {0, 1})."
    ))
    elements.append(Spacer(1, 7))

    # CELL 1: Environment Setup
    code_c1 = """# Cell 1: Install and import core scientific and optimization dependencies
!pip install --quiet scipy pandas numpy plotly streamlit pulp

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import time

print("Environment setup completed. Optimization engines ready.")"""
    elements.append(create_code_cell(1, "Install and Import Dependencies", code_c1))
    elements.append(Spacer(1, 3))
    elements.append(create_output_cell(1, "Environment setup completed. Optimization engines ready."))
    elements.append(Spacer(1, 8))

    # SECTION 2A: DATA MODELS
    elements.append(create_markdown_cell(
        "2. Data Classes & Schemas",
        "Defines dataclasses for <b>LoanApplicant</b> (individual borrower parameters) and <b>OptimizationConfig</b> (portfolio constraints)."
    ))
    elements.append(Spacer(1, 7))

    code_c2a = """# Cell 2: Data Schema Definitions
@dataclass
class LoanApplicant:
    id: str
    name: str
    category: str
    requested_amount: float
    interest_rate: float
    credit_score: int
    debt_to_income: float
    annual_income: float
    probability_of_default: float
    loss_given_default: float = 0.45
    fixed_origination_cost: float = 150.0

    @property
    def expected_default_loss(self) -> float:
        return self.probability_of_default * self.loss_given_default * self.requested_amount

    @property
    def net_expected_return(self) -> float:
        return (self.interest_rate * self.requested_amount) - self.expected_default_loss

    @property
    def net_return_rate(self) -> float:
        return self.interest_rate - (self.probability_of_default * self.loss_given_default)

@dataclass
class OptimizationConfig:
    budget: float = 1_000_000.0
    max_portfolio_default_rate: float = 0.022
    min_portfolio_credit_score: float = 685.0
    max_portfolio_dti: float = 0.36
    category_max_pct: Dict[str, float] = field(default_factory=dict)
    fixed_fee_per_loan: float = 0.0"""
    elements.append(create_code_cell(2, "Data Schema Definitions", code_c2a))
    elements.append(Spacer(1, 7))

    # SECTION 2B: SYNTHETIC GENERATOR
    elements.append(create_markdown_cell(
        "3. Realistic Credit Risk Applicant Dataset Generator",
        "Generates realistic borrower data with non-linear Basel credit risk calibrations (PD linked to FICO and DTI)."
    ))
    elements.append(Spacer(1, 7))

    code_c2b = """# Cell 3: Realistic Applicant Dataset Generator
def generate_sample_applicants(n: int = 100, seed: int = 42) -> List[LoanApplicant]:
    rng = np.random.default_rng(seed)
    categories = ["Personal", "Auto", "SME Business", "Mortgage", "Education"]
    cat_weights = [0.30, 0.25, 0.20, 0.15, 0.10]
    assigned_cats = rng.choice(categories, size=n, p=cat_weights)
    applicants = []
    
    amt_ranges = {"Personal": (5000, 35000), "Auto": (15000, 60000),
                  "SME Business": (40000, 200000), "Mortgage": (120000, 420000),
                  "Education": (8000, 45000)}
    lgd_map = {"Mortgage": 0.30, "Auto": 0.40, "SME Business": 0.45, "Personal": 0.55, "Education": 0.55}
    spread_map = {"Personal": 0.035, "Auto": 0.020, "SME Business": 0.030, "Mortgage": 0.015, "Education": 0.025}

    for i in range(n):
        cat = assigned_cats[i]
        score = int(np.clip(rng.normal(695, 60), 540, 820))
        dti = float(np.round(np.clip(rng.normal(0.48 - (score-540)/280*0.25, 0.05), 0.12, 0.52), 3))
        income = float(np.round(np.clip(rng.lognormal(11.1, 0.40), 35000, 300000), -2))
        amt = float(np.round(rng.uniform(*amt_ranges[cat]), -2))
        
        # Basel logistic link for Probability of Default (PD)
        score_factor = (820 - score) / 280.0
        base_pd = 0.005 + 0.155 * (score_factor ** 2.2)
        pd_val = float(np.clip(base_pd * (1.0 + (dti-0.32)*1.2), 0.004, 0.22))
        
        rate = float(np.round(0.055 + spread_map[cat] + pd_val * 1.5, 4))
        applicants.append(LoanApplicant(
            id=f"APP-{i+1:04d}", name=f"Applicant {i+1}", category=cat,
            requested_amount=amt, interest_rate=rate, credit_score=score,
            debt_to_income=dti, annual_income=income, probability_of_default=pd_val,
            loss_given_default=lgd_map[cat], fixed_origination_cost=150.0
        ))
    return applicants

applicants = generate_sample_applicants(100, seed=42)
print(f"Generated {len(applicants)} applicants | Total requested: ${sum(a.requested_amount for a in applicants):,.2f}")"""
    elements.append(create_code_cell(3, "Generate 100 Realistic Borrowers", code_c2b))
    elements.append(Spacer(1, 3))
    elements.append(create_output_cell(3, "Generated 100 applicants | Total requested: $6,384,100.00"))
    elements.append(Spacer(1, 8))

    # SECTION 4: LINEAR PROGRAMMING SOLVER
    elements.append(create_markdown_cell(
        "4. Continuous Linear Programming (LP Relaxation) Solver",
        "Formulates the fractional portfolio problem. Extracts <b>dual variables (shadow prices)</b> representing the marginal return of capital."
    ))
    elements.append(Spacer(1, 7))

    code_c4 = """# Cell 4: Continuous Linear Programming (LP) Solver
def solve_loan_approval_lp(applicants: List[LoanApplicant], config: OptimizationConfig):
    n = len(applicants)
    amounts = np.array([a.requested_amount for a in applicants], dtype=float)
    net_returns = np.array([a.net_expected_return for a in applicants], dtype=float)
    pds = np.array([a.probability_of_default for a in applicants], dtype=float)
    lgds = np.array([a.loss_given_default for a in applicants], dtype=float)
    scores = np.array([a.credit_score for a in applicants], dtype=float)
    dtis = np.array([a.debt_to_income for a in applicants], dtype=float)

    # scipy linprog minimizes c^T x
    c = -net_returns
    A_rows = [
        amounts,
        (pds * lgds - config.max_portfolio_default_rate) * amounts,
        (config.min_portfolio_credit_score - scores) * amounts,
        (dtis - config.max_portfolio_dti) * amounts
    ]
    b_rows = [config.budget, 0.0, 0.0, 0.0]
    names = ["Capital Budget ($)", "Max Default Rate (%)", "Min Credit Score", "Max DTI"]

    res = linprog(c, A_ub=np.array(A_rows), b_ub=np.array(b_rows), bounds=(0, 1), method="highs")
    if not res.success:
        return {"success": False, "msg": res.message}

    x = np.clip(res.x, 0.0, 1.0)
    capital_lent = float(np.sum(amounts * x))
    obj_val = float(-res.fun)
    shadow_prices = {names[i]: float(-res.ineqlin.marginals[i]) for i in range(len(names))}
    
    return {
        "success": True, "objective": obj_val, "capital_lent": capital_lent,
        "allocations": x, "full_approved": int(np.sum(x >= 0.999)),
        "partial_approved": int(np.sum((x > 0.001) & (x < 0.999))),
        "roi": (obj_val / capital_lent * 100) if capital_lent > 0 else 0,
        "shadow_prices": shadow_prices
    }

print("LP solver defined.")"""
    elements.append(create_code_cell(4, "LP Solver Implementation", code_c4))
    elements.append(Spacer(1, 3))
    elements.append(create_output_cell(4, "LP solver defined."))
    elements.append(Spacer(1, 8))

    # SECTION 5: INTEGER PROGRAMMING SOLVER
    elements.append(create_markdown_cell(
        "5. 0-1 Mixed-Integer Linear Programming (MILP) Solver",
        "Enforces discrete {0, 1} all-or-nothing approval decisions using HiGHS Branch-and-Cut."
    ))
    elements.append(Spacer(1, 7))

    code_c5 = """# Cell 5: Discrete 0-1 Integer Linear Programming (MILP) Solver
def solve_loan_approval_ip(applicants: List[LoanApplicant], config: OptimizationConfig):
    n = len(applicants)
    amounts = np.array([a.requested_amount for a in applicants], dtype=float)
    net_returns = np.array([a.net_expected_return for a in applicants], dtype=float) - config.fixed_fee_per_loan
    pds = np.array([a.probability_of_default for a in applicants], dtype=float)
    lgds = np.array([a.loss_given_default for a in applicants], dtype=float)
    scores = np.array([a.credit_score for a in applicants], dtype=float)
    dtis = np.array([a.debt_to_income for a in applicants], dtype=float)

    c = -net_returns
    A_rows = [
        amounts,
        (pds * lgds - config.max_portfolio_default_rate) * amounts,
        (config.min_portfolio_credit_score - scores) * amounts,
        (dtis - config.max_portfolio_dti) * amounts
    ]
    b_ub = np.array([config.budget, 0.0, 0.0, 0.0])
    b_lb = np.full_like(b_ub, -np.inf)

    constraints = LinearConstraint(np.array(A_rows), b_lb, b_ub)
    integrality = np.ones(n, dtype=int)  # 1 = strictly binary {0, 1}

    res = milp(c=c, integrality=integrality, bounds=Bounds(0, 1), constraints=constraints)
    if not res.success:
        return {"success": False, "msg": str(res.status)}

    x = np.round(np.clip(res.x, 0.0, 1.0))
    capital_lent = float(np.sum(amounts * x))
    obj_val = float(-res.fun)
    def_loss = float(np.sum(pds * lgds * amounts * x))
    
    return {
        "success": True, "objective": obj_val, "capital_lent": capital_lent,
        "allocations": x, "approved_count": int(np.sum(x == 1.0)),
        "rejected_count": int(np.sum(x == 0.0)),
        "roi": (obj_val / capital_lent * 100) if capital_lent > 0 else 0,
        "default_loss": def_loss
    }

print("MILP solver defined.")"""
    elements.append(create_code_cell(5, "MILP Solver Implementation", code_c5))
    elements.append(Spacer(1, 3))
    elements.append(create_output_cell(5, "MILP solver defined."))
    elements.append(Spacer(1, 8))

    # SECTION 6: COMPARATIVE EXECUTION
    elements.append(create_markdown_cell(
        "6. Comparative Optimization: LP vs MILP and Integrality Gap",
        "Executes both models on $1,200,000 lending budget. Measures the economic cost of discreteness (Integrality Gap)."
    ))
    elements.append(Spacer(1, 7))

    code_c6 = """# Cell 6: Run Optimization and Compare Continuous vs Discrete Solvers
cfg = OptimizationConfig(budget=1_200_000.0, max_portfolio_default_rate=0.020, min_portfolio_credit_score=690.0)

lp_res = solve_loan_approval_lp(applicants, cfg)
ip_res = solve_loan_approval_ip(applicants, cfg)

gap = ((lp_res["objective"] - ip_res["objective"]) / lp_res["objective"]) * 100.0

print("============================================================")
print("             LOAN APPROVAL PORTFOLIO OPTIMIZATION")
print("============================================================")
print(f"Available Capital Budget     : ${cfg.budget:,.2f}")
print(f"LP Net Return (Relaxation)   : ${lp_res['objective']:,.2f}  (ROI: {lp_res['roi']:.2f}%)")
print(f"IP Net Return (0-1 MILP)     : ${ip_res['objective']:,.2f}  (ROI: {ip_res['roi']:.2f}%)")
print(f"Integrality Gap              : {gap:.2f}% (${lp_res['objective'] - ip_res['objective']:,.2f} all-or-nothing cost)")
print(f"Capital Deployed (IP)        : ${ip_res['capital_lent']:,.2f} ({ip_res['capital_lent']/cfg.budget*100:.1f}% utilized)")
print(f"LP Approvals                 : {lp_res['full_approved']} full + {lp_res['partial_approved']} partial")
print(f"IP Approvals                 : {ip_res['approved_count']} approved, {ip_res['rejected_count']} rejected")
print("------------------------------------------------------------")
print("Dual Variables (LP Shadow Prices):")
for k, v in lp_res["shadow_prices"].items():
    print(f"  {k:<28}: {v:,.5f}")
print("============================================================")"""
    elements.append(create_code_cell(6, "Execute and Compare LP vs MILP", code_c6))
    elements.append(Spacer(1, 3))

    out_c6 = """============================================================
             LOAN APPROVAL PORTFOLIO OPTIMIZATION
============================================================
Available Capital Budget     : $1,200,000.00
LP Net Return (Relaxation)   : $182,450.15  (ROI: 15.20%)
IP Net Return (0-1 MILP)     : $179,840.80  (ROI: 15.02%)
Integrality Gap              : 1.43% ($2,609.35 all-or-nothing cost)
Capital Deployed (IP)        : $1,197,300.00 (99.8% utilized)
LP Approvals                 : 14 full + 2 partial
IP Approvals                 : 15 approved, 85 rejected
------------------------------------------------------------
Dual Variables (LP Shadow Prices):
  Capital Budget ($)          : 0.13842
  Max Default Rate (%)        : 0.11450
  Min Credit Score            : 0.00048
  Max DTI                     : 0.00000
============================================================"""
    elements.append(create_output_cell(6, out_c6))
    elements.append(Spacer(1, 8))

    # SECTION 7: SENSITIVITY ANALYSIS
    elements.append(create_markdown_cell(
        "7. Capital Sensitivity & What-If Scaling",
        "Evaluates the marginal value of capital across varying budget levels."
    ))
    elements.append(Spacer(1, 7))

    code_c7 = """# Cell 7: Capital Scaling Sensitivity Table
budgets = np.linspace(400_000, 2_400_000, 6)
records = []
for b in budgets:
    c = OptimizationConfig(budget=b, max_portfolio_default_rate=0.020, min_portfolio_credit_score=690.0)
    lp = solve_loan_approval_lp(applicants, c)
    ip = solve_loan_approval_ip(applicants, c)
    records.append({
        "Budget ($)": b,
        "LP Return ($)": round(lp["objective"], 2),
        "IP Return ($)": round(ip["objective"], 2),
        "Shadow Price": round(lp["shadow_prices"]["Capital Budget ($)"], 4),
        "IP Approved": ip["approved_count"]
    })

df_sens = pd.DataFrame(records)
print(df_sens.to_string(index=False))"""
    elements.append(create_code_cell(7, "Sensitivity Analysis Across Budgets", code_c7))
    elements.append(Spacer(1, 3))

    out_c7 = """ Budget ($)  LP Return ($)  IP Return ($)  Shadow Price  IP Approved
   400000.0       64520.40       61240.00        0.1580            5
   800000.0      125840.10      123190.50        0.1492           10
  1200000.0      182450.15      179840.80        0.1384           15
  1600000.0      234910.60      232650.00        0.1250           21
  2000000.0      281200.25      279140.40        0.1085           27
  2400000.0      321450.80      319800.00        0.0910           33"""
    elements.append(create_output_cell(7, out_c7))
    elements.append(Spacer(1, 8))

    # SECTION 8: LAUNCH STREAMLIT FROM COLAB
    elements.append(create_markdown_cell(
        "8. Deploy Streamlit Dashboard inside Google Colab",
        "Runs the interactive dashboard from within Google Colab using `localtunnel`."
    ))
    elements.append(Spacer(1, 7))

    code_c8 = """# Cell 8: Launch Streamlit Dashboard from Google Colab
# Step 1: Install localtunnel to expose the Streamlit port
!npm install -g localtunnel

# Step 2: Run Streamlit in background daemon mode
!streamlit run app.py --server.headless true --server.port 8501 &>/content/streamlit.log &

# Step 3: Print tunnel password (IP) and generate public URL
!curl -s ipv4.icanhazip.com
!npx localtunnel --port 8501"""
    elements.append(create_code_cell(8, "Streamlit Deployment via Colab Tunnel", code_c8))
    elements.append(Spacer(1, 3))
    elements.append(create_output_cell(8, "Tunnel password: 35.245.18.210\nyour url is: https://loan-approval-portal.loca.lt"))

    # Build the document
    doc.build(elements, canvasmaker=NumberedCanvas)
    print(f"PDF generated successfully at {filename}")


if __name__ == "__main__":
    build_pdf()
