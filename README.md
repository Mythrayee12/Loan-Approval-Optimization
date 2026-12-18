# Loan Approval Optimization: Linear & Integer Programming System

A financial operations research platform for automated loan portfolio optimization, underwriting, and risk management using **Continuous Linear Programming (LP)** and **0-1 Mixed Integer Linear Programming (MILP)** powered by SciPy's **HiGHS** solver. Packaged with an interactive **Streamlit dashboard** and an accompanying **Google Colab notebook**.

---

## Executive Summary & Problem Context

Financial institutions (retail banks, fintechs, peer-to-peer lenders, and credit unions) routinely receive loan applications exceeding their available capital budget.

Underwriters must select a portfolio that:
1. **Maximizes expected net dollar return** (interest yield minus expected default loss).
2. **Adheres strictly to a finite lending capital budget** ($B$).
3. **Caps overall portfolio default loss rate** ($\alpha_{\max}$).
4. **Maintains portfolio credit quality** (minimum dollar-weighted FICO score $S_{\min}$).
5. **Complies with underwriting limits** (maximum dollar-weighted Debt-to-Income ratio $DTI_{\max}$).
6. **Enforces diversification and capacity policies** (category exposure caps/floors and optional min/max approval counts).

This project contrasts:
- **Continuous Linear Programming (LP Relaxation):** Fractional portfolio allocation ($x_i \in [0, 1]$), providing a theoretical upper bound and dual shadow prices.
- **0-1 Mixed-Integer Linear Programming (MILP / BIP):** Discrete all-or-nothing approval ($x_i \in \{0, 1\}$) matching real-world consumer and commercial underwriting.

---

## Mathematical Formulations

Let $N$ denote the number of loan applicants, indexed by $i \in \{1, 2, \dots, N\}$.

### Applicant Parameters
- $L_i$: Requested loan principal amount (\$)
- $r_i$: Annual interest rate (yield)
- $p_i$: Probability of Default (PD)
- $LGD_i$: Loss Given Default (unrecovered principal fraction)
- $S_i$: Borrower credit score (FICO)
- $DTI_i$: Debt-to-Income ratio
- $\text{NetReturn}_i = (r_i - p_i \cdot LGD_i) \cdot L_i$

---

### 1. Continuous Linear Programming (LP Relaxation)
Decision variables:
$$x_i \in [0, 1] \quad \forall i \in \{1, \dots, N\}$$
representing the fraction of requested principal funded.

$$\max_{x} \quad \sum_{i=1}^N \Big( r_i - p_i \cdot LGD_i \Big) L_i \cdot x_i$$

**Subject to:**

1. **Capital Budget:**
   $$\sum_{i=1}^N L_i \cdot x_i \le B$$

2. **Linearized Maximum Portfolio Default Rate ($\alpha_{\max}$):**
   $$\frac{\sum_{i=1}^N p_i \cdot LGD_i \cdot L_i \cdot x_i}{\sum_{i=1}^N L_i \cdot x_i} \le \alpha_{\max} \iff \sum_{i=1}^N \Big( p_i \cdot LGD_i - \alpha_{\max} \Big) L_i \cdot x_i \le 0$$

3. **Linearized Minimum Weighted Credit Score ($S_{\min}$):**
   $$\frac{\sum_{i=1}^N S_i \cdot L_i \cdot x_i}{\sum_{i=1}^N L_i \cdot x_i} \ge S_{\min} \iff \sum_{i=1}^N \Big( S_{\min} - S_i \Big) L_i \cdot x_i \le 0$$

4. **Linearized Maximum Weighted DTI ($DTI_{\max}$):**
   $$\sum_{i=1}^N \Big( DTI_i - DTI_{\max} \Big) L_i \cdot x_i \le 0$$

5. **Category Diversification Caps ($u_c$) and Floors ($l_c$):**
   $$\sum_{i \in c} L_i \cdot x_i - u_c \sum_{j=1}^N L_j \cdot x_j \le 0, \qquad l_c \sum_{j=1}^N L_j \cdot x_j - \sum_{i \in c} L_i \cdot x_i \le 0$$

6. **Optional Operational Count Limits & Bounds:**
   $$N_{\min} \le \sum_{i=1}^N x_i \le N_{\max}, \qquad 0 \le x_i \le 1 \quad \forall i \in \{1, \dots, N\}$$

---

### 2. Mixed-Integer Linear Programming (0-1 BIP / MILP)
In banking practice, fractional loan approvals are generally infeasible—an application is either approved or declined:
$$x_i \in \{0, 1\} \quad \forall i \in \{1, \dots, N\}$$

With an optional fixed operational origination/processing fee $f$ per approved loan:
$$\max_{x \in \{0, 1\}^N} \quad \sum_{i=1}^N \Big( (r_i - p_i \cdot LGD_i) L_i - f \Big) x_i$$
subject to all linear constraints above.

---

### 3. Economic Insights: Duality & Integrality Gap
- **Shadow Price of Budget ($\lambda_{\text{budget}}$):**
  $$\lambda_{\text{budget}} = \frac{\partial \text{Portfolio Return}}{\partial \text{Budget}}$$
  Extracted from the LP dual problem (`res.ineqlin.marginals`), representing the marginal dollar return of an additional dollar of lending capital (internal hurdle rate).
- **Integrality Gap:**
  $$\text{Gap} = \frac{\text{Objective}_{\text{LP}} - \text{Objective}_{\text{IP}}}{\text{Objective}_{\text{LP}}} \times 100\%$$
  Quantifies the dollar cost of enforcing discrete all-or-nothing underwriting decisions compared to the continuous relaxation.

---

## Project Architecture

```text
Loan Approval Project/
├── app.py                               # Interactive Streamlit Web Application
├── run.sh                               # Shell launch script (runs on port 8502)
├── requirements.txt                     # Python dependencies
├── Loan_Approval_Optimization_Colab.ipynb # End-to-end Google Colab notebook
├── Loan_Approval_Optimization_Colab.pdf   # Formatted PDF export of the Colab notebook
├── optimizer/
│   ├── __init__.py
│   ├── models.py                        # Dataclasses: LoanApplicant, OptimizationConfig, OptimizationResult
│   ├── lp_solver.py                     # Continuous LP solver (HiGHS) with shadow prices & slacks
│   ├── ip_solver.py                     # Discrete 0-1 MILP solver (HiGHS Branch-and-Cut)
│   ├── sensitivity.py                   # Budget scaling, efficient frontier & macro stress tests
│   ├── data_generator.py                # Credit-risk applicant generator & CSV/DataFrame converters
│   └── lp_exporter.py                   # CPLEX/HiGHS .lp model formatter and exporter
├── data/
│   ├── sample_loans_100.csv             # 100 balanced retail/commercial loan applications
│   ├── sample_loans_250.csv             # 250 diverse applicant portfolio
│   ├── high_yield_fintech_loans.csv     # High-yield, higher-risk fintech loan pool
│   └── conservative_bank_loans.csv      # Prime-heavy conservative bank/credit union pool
├── scripts/
│   └── generate_pdf.py                  # ReportLab script to regenerate the Colab PDF report
└── tests/
    └── test_optimizer.py                # Unit test suite for solvers, bounds, sensitivity, and export
```

---

## Quickstart Guide

### 1. Setup Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
python3 -m unittest tests/test_optimizer.py -v
```

### 3. Launch the Streamlit Dashboard
```bash
./run.sh
# Or directly:
streamlit run app.py --server.port 8502
```
Open your browser to `http://localhost:8502`.

### 4. Google Colab & PDF Report
- Open `Loan_Approval_Optimization_Colab.ipynb` in Google Colab or Jupyter to walk through the standalone LP vs. MILP implementation, duality analysis, sensitivity table, and `localtunnel` deployment cells.
- View `Loan_Approval_Optimization_Colab.pdf` for a formatted notebook walkthrough, or regenerate it (requires `reportlab`) with:
  ```bash
  python3 scripts/generate_pdf.py
  ```

---

## Data Sources & Dashboard Features

### Supported Data Inputs
- **4 Built-in Presets:** `sample_loans_100.csv`, `sample_loans_250.csv`, `high_yield_fintech_loans.csv`, and `conservative_bank_loans.csv`.
- **Upload Custom CSV:** Upload any applicant CSV matching the required credit schema.
- **Custom Synthetic Generator:** Dynamically generate 20–500 applicants across `Personal`, `Auto`, `SME Business`, `Mortgage`, and `Education` categories with configurable random seeds.

### Streamlit Dashboard Tabs
1. **Portfolio Optimization (LP vs IP):**
   - Top-level KPI cards (Net Return, Capital Deployed, ROI, Approval Counts, and Integrality Gap).
   - Interactive Plotly charts for category capital deployment, Risk vs. Yield decision boundaries, credit score distributions, and portfolio share.
2. **Loan Decision Inspector:**
   - Filterable decision table by category, IP decision, risk grade, and keyword search, plus a single-applicant auditor.
   - One-click exports for decision results (`.csv`) and LP/MILP mathematical formulations (`.lp`).
3. **Sensitivity & Efficient Frontier:**
   - **Capital Budget Scaling Curve:** Compares LP upper bound vs. discrete IP across budget multipliers.
   - **Risk-Return Efficient Frontier:** Tracks portfolio return as max default loss tolerance varies.
   - **Dual Variables / Shadow Prices Inspector:** Translates LP constraint marginals into lending hurdle rates.
   - **Macroeconomic Stress Testing:** Evaluates IP feasibility and return under *Baseline*, *Mild Recession*, *Severe Credit Crunch*, and *Stagflation Stress* scenarios.
4. **Single Applicant Underwriter:**
   - Interactive sandbox to test how an individual loan application performs against current portfolio shadow prices and policy bounds.
5. **Mathematical Formulations:**
   - Built-in KaTeX reference covering objective functions, linearized ratio constraints, LP duality, and MILP branch-and-bound.

---

## Tech Stack
- **Optimization:** `scipy` (`linprog` & `milp` via HiGHS), `pulp`
- **Web App & Visualization:** `streamlit`, `plotly`
- **Data & Numerics:** `pandas`, `numpy`
