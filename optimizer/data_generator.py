"""Synthetic and real-world-like loan applicant dataset generator."""
import numpy as np
import pandas as pd
from typing import List
from optimizer.models import LoanApplicant


CATEGORIES = ["Personal", "Auto", "SME Business", "Mortgage", "Education"]

FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Cameron", "Dakota",
    "Avery", "Sam", "Jamie", "Logan", "Kendall", "Reese", "Quinn", "Skyler",
    "Peyton", "Harper", "Rowan", "Finley", "Adrian", "Jesse", "Dana", "Elliott"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Garcia",
    "Rodriguez", "Wilson", "Martinez", "Anderson", "Taylor", "Thomas", "Hernandez",
    "Moore", "Martin", "Jackson", "Thompson", "White", "Lopez", "Lee", "Gonzalez"
]


def generate_loan_dataset(n_samples: int = 100, seed: int = 42) -> List[LoanApplicant]:
    """
    Generate realistic loan applicant data with standard banking credit risk distributions:
    - FICO Credit score (540 - 820)
    - Debt-to-Income (DTI) ratio (12% - 50%)
    - Loan amounts tailored by category
    - Calibrated Probability of Default (PD):
        * Prime (750+): ~0.4% - 1.2%
        * Near-Prime (680-749): ~1.5% - 3.5%
        * Fair (620-679): ~4.0% - 8.0%
        * Subprime (<620): ~9.0% - 18.0%
    - Risk-based pricing (interest rate = benchmark + credit risk spread + category spread)
    """
    rng = np.random.default_rng(seed)
    applicants: List[LoanApplicant] = []

    cat_probs = [0.30, 0.25, 0.20, 0.15, 0.10]
    assigned_cats = rng.choice(CATEGORIES, size=n_samples, p=cat_probs)

    for i in range(n_samples):
        cat = assigned_cats[i]
        
        # Credit score: bell curve centered at 695
        score = int(np.clip(rng.normal(695, 60), 540, 820))
        
        # Annual Income: lognormal distribution ($35k - $300k)
        base_income = rng.lognormal(mean=11.1, sigma=0.40)
        annual_income = float(np.round(np.clip(base_income, 35_000, 300_000), -2))
        
        # DTI: higher score tends to lower DTI
        dti_base = 0.50 - (score - 540) / (820 - 540) * 0.28
        dti = float(np.round(np.clip(rng.normal(dti_base, 0.05), 0.12, 0.52), 3))
        
        # Requested Amount by Category
        if cat == "Personal":
            amt = rng.uniform(5_000, 35_000)
        elif cat == "Auto":
            amt = rng.uniform(15_000, 60_000)
        elif cat == "SME Business":
            amt = rng.uniform(40_000, 200_000)
        elif cat == "Mortgage":
            amt = rng.uniform(120_000, 420_000)
        else:  # Education
            amt = rng.uniform(8_000, 45_000)
            
        requested_amount = float(np.round(amt, -2))
        
        # Realistic Basel PD Calibration (Probability of Default):
        # Maps 820 -> ~0.005 (0.5%), 720 -> ~0.018 (1.8%), 650 -> ~0.055 (5.5%), 560 -> ~0.15 (15%)
        score_factor = (820 - score) / 280.0  # 0 at 820, 1 at 540
        base_pd = 0.005 + 0.155 * (score_factor ** 2.2)
        # DTI adjustment (+/- 20%)
        dti_adjustment = 1.0 + (dti - 0.32) * 1.2
        pd_val = float(np.clip(base_pd * dti_adjustment + rng.normal(0, 0.003), 0.004, 0.22))
        
        # Loss Given Default (LGD):
        # Secured loans (Mortgage, Auto) have collateral -> lower LGD
        if cat == "Mortgage":
            lgd = float(np.round(rng.uniform(0.25, 0.35), 3))
        elif cat == "Auto":
            lgd = float(np.round(rng.uniform(0.35, 0.45), 3))
        elif cat == "SME Business":
            lgd = float(np.round(rng.uniform(0.40, 0.52), 3))
        else:  # Personal, Education
            lgd = float(np.round(rng.uniform(0.50, 0.65), 3))

        # Risk-based Interest Rate Pricing:
        # Base benchmark rate (5.5%) + credit risk spread + category spread
        cat_spread = {"Personal": 0.035, "Auto": 0.020, "SME Business": 0.030, "Mortgage": 0.015, "Education": 0.025}[cat]
        credit_risk_spread = pd_val * 1.5  # Credit risk premium
        interest_rate = float(np.round(0.055 + cat_spread + credit_risk_spread + rng.uniform(-0.005, 0.008), 4))

        first_name = rng.choice(FIRST_NAMES)
        last_name = rng.choice(LAST_NAMES)
        applicant_id = f"APP-{i+1:04d}"
        applicant_name = f"{first_name} {last_name}"

        applicants.append(LoanApplicant(
            id=applicant_id,
            name=applicant_name,
            category=cat,
            requested_amount=requested_amount,
            interest_rate=interest_rate,
            credit_score=score,
            debt_to_income=dti,
            annual_income=annual_income,
            probability_of_default=pd_val,
            loss_given_default=lgd,
            fixed_origination_cost=150.0
        ))

    return applicants


def applicants_to_dataframe(applicants: List[LoanApplicant]) -> pd.DataFrame:
    """Convert list of applicants to a clean Pandas DataFrame for analytics and UI."""
    data = []
    for a in applicants:
        data.append({
            "Applicant ID": a.id,
            "Name": a.name,
            "Category": a.category,
            "Requested Amount ($)": a.requested_amount,
            "Interest Rate (%)": round(a.interest_rate * 100, 2),
            "Credit Score": a.credit_score,
            "Risk Grade": a.risk_grade,
            "DTI Ratio": round(a.debt_to_income, 3),
            "Annual Income ($)": a.annual_income,
            "Default Prob (PD %)": round(a.probability_of_default * 100, 2),
            "Loss Given Default (LGD %)": round(a.loss_given_default * 100, 1),
            "Expected Gross Revenue ($)": round(a.gross_interest_revenue, 2),
            "Expected Default Loss ($)": round(a.expected_default_loss, 2),
            "Expected Net Return ($)": round(a.net_expected_return, 2),
            "Net Return Rate (%)": round(a.net_return_rate * 100, 2)
        })
    return pd.DataFrame(data)


def dataframe_to_applicants(df: pd.DataFrame) -> List[LoanApplicant]:
    """Parse a DataFrame back into LoanApplicant objects."""
    applicants = []
    for _, row in df.iterrows():
        applicants.append(LoanApplicant(
            id=str(row.get("Applicant ID", f"APP-{len(applicants)+1:04d}")),
            name=str(row.get("Name", "Applicant")),
            category=str(row.get("Category", "Personal")),
            requested_amount=float(row.get("Requested Amount ($)", 25000)),
            interest_rate=float(row.get("Interest Rate (%)", 8.0)) / 100.0,
            credit_score=int(row.get("Credit Score", 680)),
            debt_to_income=float(row.get("DTI Ratio", 0.30)),
            annual_income=float(row.get("Annual Income ($)", 60000)),
            probability_of_default=float(row.get("Default Prob (PD %)", 2.5)) / 100.0,
            loss_given_default=float(row.get("Loss Given Default (LGD %)", 45.0)) / 100.0,
            fixed_origination_cost=150.0
        ))
    return applicants
