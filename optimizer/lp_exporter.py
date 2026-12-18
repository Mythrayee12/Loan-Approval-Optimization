"""LP format exporter and mathematical formulation generator."""
from typing import List
from optimizer.models import LoanApplicant, OptimizationConfig


def generate_lp_file_content(applicants: List[LoanApplicant], config: OptimizationConfig, binary: bool = True) -> str:
    """
    Generate an industry-standard CPLEX LP file format text representation
    of the loan approval optimization problem.
    """
    lines = []
    lines.append("\\* Loan Approval Portfolio Optimization Model *\\")
    lines.append(f"\\* Problem Type: {'0-1 Mixed Integer Linear Program' if binary else 'Continuous Linear Program'} *\\")
    lines.append(f"\\* Applicants: {len(applicants)} | Capital Budget: ${config.budget:,.2f} *\\")
    lines.append("")
    
    # Objective
    lines.append("Maximize")
    obj_terms = []
    for a in applicants:
        fee = config.fixed_fee_per_loan if binary else 0.0
        coeff = a.net_expected_return - fee
        sign = "+" if coeff >= 0 else "-"
        obj_terms.append(f" {sign} {abs(coeff):.4f} x_{a.id}")
    
    # Wrap objective across lines
    chunk_size = 6
    for i in range(0, len(obj_terms), chunk_size):
        lines.append(" ".join(obj_terms[i:i+chunk_size]))
        
    lines.append("")
    lines.append("Subject To")
    
    # 1. Budget
    budget_terms = [f"+ {a.requested_amount:.2f} x_{a.id}" for a in applicants]
    lines.append(" Capital_Budget:")
    for i in range(0, len(budget_terms), chunk_size):
        lines.append("  " + " ".join(budget_terms[i:i+chunk_size]))
    lines.append(f"  <= {config.budget:.2f}")
    lines.append("")

    # 2. Risk
    risk_terms = [f"{'+' if (a.probability_of_default * a.loss_given_default - config.max_portfolio_default_rate) >= 0 else '-'} {abs((a.probability_of_default * a.loss_given_default - config.max_portfolio_default_rate) * a.requested_amount):.4f} x_{a.id}" for a in applicants]
    lines.append(" Max_Portfolio_Default_Rate:")
    for i in range(0, len(risk_terms), chunk_size):
        lines.append("  " + " ".join(risk_terms[i:i+chunk_size]))
    lines.append("  <= 0.0")
    lines.append("")

    # 3. Min Score
    score_terms = [f"{'+' if (config.min_portfolio_credit_score - a.credit_score) >= 0 else '-'} {abs((config.min_portfolio_credit_score - a.credit_score) * a.requested_amount):.2f} x_{a.id}" for a in applicants]
    lines.append(" Min_Portfolio_Credit_Score:")
    for i in range(0, len(score_terms), chunk_size):
        lines.append("  " + " ".join(score_terms[i:i+chunk_size]))
    lines.append("  <= 0.0")
    lines.append("")

    # 4. Max DTI
    dti_terms = [f"{'+' if (a.debt_to_income - config.max_portfolio_dti) >= 0 else '-'} {abs((a.debt_to_income - config.max_portfolio_dti) * a.requested_amount):.4f} x_{a.id}" for a in applicants]
    lines.append(" Max_Portfolio_DTI:")
    for i in range(0, len(dti_terms), chunk_size):
        lines.append("  " + " ".join(dti_terms[i:i+chunk_size]))
    lines.append("  <= 0.0")
    lines.append("")

    # Bounds
    lines.append("Bounds")
    for a in applicants:
        lines.append(f" 0 <= x_{a.id} <= 1")
    lines.append("")

    if binary:
        lines.append("Binary")
        bin_terms = [f"x_{a.id}" for a in applicants]
        for i in range(0, len(bin_terms), 10):
            lines.append(" " + " ".join(bin_terms[i:i+10]))

    lines.append("End")
    return "\n".join(lines)
