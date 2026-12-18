"""Mixed-Integer Linear Programming (MILP / 0-1 BIP) solver for discrete loan approvals."""
import time
from typing import List, Dict, Optional
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from optimizer.models import LoanApplicant, OptimizationConfig, OptimizationResult


def solve_loan_approval_ip(
    applicants: List[LoanApplicant],
    config: OptimizationConfig
) -> OptimizationResult:
    """
    Solve the discrete loan approval problem using 0-1 Binary Integer Programming (BIP).
    In this formulation, x_i in {0, 1} strictly enforces all-or-nothing approval.
    
    Objective:
        Maximize sum_i ((ExpectedNetReturn_i - FixedFee) * x_i)
        
    Key Constraints:
        1. Capital Budget: sum_i (L_i * x_i) <= Budget
        2. Portfolio Default Loss Rate: sum_i ((p_i * LGD_i - alpha_max) * L_i * x_i) <= 0
        3. Portfolio Min Credit Score: sum_i ((Score_min - Score_i) * L_i * x_i) <= 0
        4. Portfolio Max DTI: sum_i ((DTI_i - DTI_max) * L_i * x_i) <= 0
        5. Category constraints: min and max percentage allocations
        6. Operational processing limits: min and max approved loan counts
        7. Integrality: x_i in {0, 1} for all i
    """
    start_time = time.time()
    n = len(applicants)
    if n == 0:
        return OptimizationResult(
            solver_name="Integer Programming (0-1 MILP)",
            success=False,
            status_message="No applicants provided.",
            objective_value=0.0,
            allocations=np.array([]),
            approved_flags=np.array([], dtype=bool),
            total_capital_lent=0.0,
            total_default_loss=0.0,
            weighted_credit_score=0.0,
            weighted_dti=0.0,
            portfolio_roi=0.0,
            portfolio_default_rate=0.0,
            approved_count=0,
            partial_count=0,
            rejected_count=0,
            category_allocation={},
            category_percentages={},
            solve_time_seconds=0.0
        )

    amounts = np.array([a.requested_amount for a in applicants], dtype=float)
    net_returns = np.array([a.net_expected_return for a in applicants], dtype=float)
    pds = np.array([a.probability_of_default for a in applicants], dtype=float)
    lgds = np.array([a.loss_given_default for a in applicants], dtype=float)
    scores = np.array([a.credit_score for a in applicants], dtype=float)
    dtis = np.array([a.debt_to_income for a in applicants], dtype=float)
    categories = np.array([a.category for a in applicants])

    # Deduct fixed origination cost if configured
    fee = float(config.fixed_fee_per_loan)
    adjusted_returns = net_returns - fee

    # SciPy MILP minimizes c^T x, so c = -adjusted_returns
    c = -adjusted_returns

    # Constraint matrix
    A_rows = []
    rhs_ub = []
    constraint_names = []

    # 1. Budget
    A_rows.append(amounts)
    rhs_ub.append(config.budget)
    constraint_names.append("Capital Budget ($)")

    # 2. Risk cap
    risk_coeffs = (pds * lgds - config.max_portfolio_default_rate) * amounts
    A_rows.append(risk_coeffs)
    rhs_ub.append(0.0)
    constraint_names.append("Max Portfolio Default Rate (%)")

    # 3. Min Score
    score_coeffs = (config.min_portfolio_credit_score - scores) * amounts
    A_rows.append(score_coeffs)
    rhs_ub.append(0.0)
    constraint_names.append("Min Credit Score")

    # 4. Max DTI
    dti_coeffs = (dtis - config.max_portfolio_dti) * amounts
    A_rows.append(dti_coeffs)
    rhs_ub.append(0.0)
    constraint_names.append("Max DTI Ratio")

    # 5. Category Diversification
    unique_cats = np.unique(categories)
    for cat in unique_cats:
        cat_mask = (categories == cat).astype(float)
        
        if cat in config.category_min_pct and config.category_min_pct[cat] > 0:
            min_pct = config.category_min_pct[cat]
            min_cat_coeff = min_pct * amounts - cat_mask * amounts
            A_rows.append(min_cat_coeff)
            rhs_ub.append(0.0)
            constraint_names.append(f"Min Category %: {cat}")

        if cat in config.category_max_pct and config.category_max_pct[cat] < 1.0:
            max_pct = config.category_max_pct[cat]
            max_cat_coeff = cat_mask * amounts - max_pct * amounts
            A_rows.append(max_cat_coeff)
            rhs_ub.append(0.0)
            constraint_names.append(f"Max Category %: {cat}")

    # 6. Loan count bounds
    if config.max_loans_count is not None and config.max_loans_count > 0:
        A_rows.append(np.ones(n))
        rhs_ub.append(float(config.max_loans_count))
        constraint_names.append("Max Loan Approvals Count")

    if config.min_loans_count is not None and config.min_loans_count > 0:
        A_rows.append(-np.ones(n))
        rhs_ub.append(-float(config.min_loans_count))
        constraint_names.append("Min Loan Approvals Count")

    A_mat = np.array(A_rows, dtype=float)
    b_ub = np.array(rhs_ub, dtype=float)
    b_lb = np.full_like(b_ub, -np.inf)

    constraints = LinearConstraint(A_mat, b_lb, b_ub)
    integrality = np.ones(n, dtype=int)  # 1 indicates integer/binary variable
    bounds = Bounds(0.0, 1.0)

    # Solve MILP using HiGHS Branch and Cut
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints
    )

    solve_duration = time.time() - start_time

    if not res.success:
        return OptimizationResult(
            solver_name="Integer Programming (0-1 MILP)",
            success=False,
            status_message=f"No Integer Feasible Solution: {res.status}",
            objective_value=0.0,
            allocations=np.zeros(n),
            approved_flags=np.zeros(n, dtype=bool),
            total_capital_lent=0.0,
            total_default_loss=0.0,
            weighted_credit_score=0.0,
            weighted_dti=0.0,
            portfolio_roi=0.0,
            portfolio_default_rate=0.0,
            approved_count=0,
            partial_count=0,
            rejected_count=0,
            category_allocation={},
            category_percentages={},
            solve_time_seconds=solve_duration
        )

    # In MILP, solutions are binary 0 or 1
    allocations = np.round(np.clip(res.x, 0.0, 1.0))
    approved_mask = allocations >= 0.5
    rejected_mask = ~approved_mask

    capital_lent = float(np.sum(amounts * allocations))
    net_return_total = float(-res.fun)
    default_loss_total = float(np.sum(pds * lgds * amounts * allocations))

    weighted_score = float(np.sum(scores * amounts * allocations) / capital_lent) if capital_lent > 1e-6 else 0.0
    weighted_dti_val = float(np.sum(dtis * amounts * allocations) / capital_lent) if capital_lent > 1e-6 else 0.0
    roi = (net_return_total / capital_lent) * 100.0 if capital_lent > 1e-6 else 0.0
    def_rate = (default_loss_total / capital_lent) * 100.0 if capital_lent > 1e-6 else 0.0

    # Category Breakdown
    cat_alloc = {}
    cat_pct = {}
    for cat in np.unique(categories):
        mask = categories == cat
        cat_amt = float(np.sum(amounts[mask] * allocations[mask]))
        cat_alloc[cat] = cat_amt
        cat_pct[cat] = (cat_amt / capital_lent * 100.0) if capital_lent > 1e-6 else 0.0

    # Slacks
    slack_dict = {}
    computed_Ax = A_mat @ allocations
    residuals = b_ub - computed_Ax
    for idx, name in enumerate(constraint_names):
        slack_dict[name] = float(residuals[idx])

    return OptimizationResult(
        solver_name="Integer Programming (0-1 MILP)",
        success=True,
        status_message="Optimal integer solution found (HiGHS Branch-and-Cut).",
        objective_value=net_return_total,
        allocations=allocations,
        approved_flags=approved_mask,
        total_capital_lent=capital_lent,
        total_default_loss=default_loss_total,
        weighted_credit_score=weighted_score,
        weighted_dti=weighted_dti_val,
        portfolio_roi=roi,
        portfolio_default_rate=def_rate,
        approved_count=int(np.sum(approved_mask)),
        partial_count=0,
        rejected_count=int(np.sum(rejected_mask)),
        category_allocation=cat_alloc,
        category_percentages=cat_pct,
        slack_values=slack_dict,
        shadow_prices={},  # Discrete MILPs do not have well-defined classical shadow prices like LPs
        solve_time_seconds=solve_duration
    )
