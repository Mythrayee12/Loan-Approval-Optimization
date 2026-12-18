"""Linear Programming (LP) continuous relaxation solver for loan portfolio optimization."""
import time
from typing import List, Dict, Tuple
import numpy as np
from scipy.optimize import linprog

from optimizer.models import LoanApplicant, OptimizationConfig, OptimizationResult


def solve_loan_approval_lp(
    applicants: List[LoanApplicant],
    config: OptimizationConfig
) -> OptimizationResult:
    """
    Solve the loan portfolio optimization problem using Continuous Linear Programming (LP).
    In this formulation, x_i in [0, 1] represents the fraction of loan i approved.
    
    Objective:
        Maximize sum_i (ExpectedNetReturn_i * x_i)
        
    Key Constraints:
        1. Capital Budget: sum_i (L_i * x_i) <= Budget
        2. Portfolio Default Loss Rate: sum_i ((p_i * LGD_i - alpha_max) * L_i * x_i) <= 0
        3. Portfolio Min Credit Score: sum_i ((Score_min - Score_i) * L_i * x_i) <= 0
        4. Portfolio Max DTI: sum_i ((DTI_i - DTI_max) * L_i * x_i) <= 0
        5. Category constraints: min and max percentage allocations
        6. Optional loan count limits: min / max total loans approved
    """
    start_time = time.time()
    n = len(applicants)
    if n == 0:
        return OptimizationResult(
            solver_name="Linear Programming (Relaxation)",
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

    # Vectorized attributes
    amounts = np.array([a.requested_amount for a in applicants], dtype=float)
    net_returns = np.array([a.net_expected_return for a in applicants], dtype=float)
    pds = np.array([a.probability_of_default for a in applicants], dtype=float)
    lgds = np.array([a.loss_given_default for a in applicants], dtype=float)
    scores = np.array([a.credit_score for a in applicants], dtype=float)
    dtis = np.array([a.debt_to_income for a in applicants], dtype=float)
    categories = np.array([a.category for a in applicants])

    # Objective: linprog minimizes c^T x, so c = -net_returns
    c = -net_returns

    # Constraint matrix A_ub * x <= b_ub
    A_rows = []
    b_rows = []
    constraint_names = []

    # 1. Budget Constraint: sum(L_i * x_i) <= Budget
    A_rows.append(amounts)
    b_rows.append(config.budget)
    constraint_names.append("Capital Budget ($)")

    # 2. Portfolio Default Loss Rate: sum((p_i * LGD_i - alpha_max) * L_i * x_i) <= 0
    risk_coeffs = (pds * lgds - config.max_portfolio_default_rate) * amounts
    A_rows.append(risk_coeffs)
    b_rows.append(0.0)
    constraint_names.append("Max Portfolio Default Rate (%)")

    # 3. Minimum Weighted Average Credit Score: sum((Score_min - Score_i) * L_i * x_i) <= 0
    score_coeffs = (config.min_portfolio_credit_score - scores) * amounts
    A_rows.append(score_coeffs)
    b_rows.append(0.0)
    constraint_names.append("Min Credit Score")

    # 4. Maximum Weighted Average DTI: sum((DTI_i - DTI_max) * L_i * x_i) <= 0
    dti_coeffs = (dtis - config.max_portfolio_dti) * amounts
    A_rows.append(dti_coeffs)
    b_rows.append(0.0)
    constraint_names.append("Max DTI Ratio")

    # 5. Category Diversification Constraints
    unique_cats = np.unique(categories)
    for cat in unique_cats:
        cat_mask = (categories == cat).astype(float)
        
        # Min allocation: sum_{i in c} L_i x_i >= min_pct * sum_j L_j x_j
        # <=> sum_j (min_pct * L_j * x_j) - sum_{i in c} (L_i * x_i) <= 0
        if cat in config.category_min_pct and config.category_min_pct[cat] > 0:
            min_pct = config.category_min_pct[cat]
            min_cat_coeff = min_pct * amounts - cat_mask * amounts
            A_rows.append(min_cat_coeff)
            b_rows.append(0.0)
            constraint_names.append(f"Min Category %: {cat}")

        # Max allocation: sum_{i in c} L_i x_i <= max_pct * sum_j L_j x_j
        # <=> sum_{i in c} (L_i * x_i) - sum_j (max_pct * L_j * x_j) <= 0
        if cat in config.category_max_pct and config.category_max_pct[cat] < 1.0:
            max_pct = config.category_max_pct[cat]
            max_cat_coeff = cat_mask * amounts - max_pct * amounts
            A_rows.append(max_cat_coeff)
            b_rows.append(0.0)
            constraint_names.append(f"Max Category %: {cat}")

    # 6. Loan count bounds (operational throughput capacity)
    if config.max_loans_count is not None and config.max_loans_count > 0:
        A_rows.append(np.ones(n))
        b_rows.append(float(config.max_loans_count))
        constraint_names.append("Max Loan Approvals Count")

    if config.min_loans_count is not None and config.min_loans_count > 0:
        A_rows.append(-np.ones(n))
        b_rows.append(-float(config.min_loans_count))
        constraint_names.append("Min Loan Approvals Count")

    A_ub = np.array(A_rows, dtype=float)
    b_ub = np.array(b_rows, dtype=float)

    # Bounds: 0 <= x_i <= 1
    bounds = [(0.0, 1.0) for _ in range(n)]

    # Solve via SciPy HiGHS simplex/interior point
    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs"
    )

    solve_duration = time.time() - start_time

    if not res.success:
        return OptimizationResult(
            solver_name="Linear Programming (Relaxation)",
            success=False,
            status_message=f"Infeasible or Unbounded: {res.message}",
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

    allocations = np.clip(res.x, 0.0, 1.0)
    full_mask = allocations >= 0.999
    partial_mask = (allocations > 0.001) & (allocations < 0.999)
    rejected_mask = allocations <= 0.001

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

    # Shadow prices and slacks
    shadow_prices = {}
    slack_dict = {}
    if hasattr(res, "ineqlin") and res.ineqlin is not None:
        marginals = res.ineqlin.marginals
        residuals = res.ineqlin.residual
        for idx, name in enumerate(constraint_names):
            shadow_prices[name] = float(-marginals[idx]) if idx < len(marginals) else 0.0
            slack_dict[name] = float(residuals[idx]) if idx < len(residuals) else 0.0

    return OptimizationResult(
        solver_name="Linear Programming (Relaxation)",
        success=True,
        status_message="Optimal solution found (HiGHS).",
        objective_value=net_return_total,
        allocations=allocations,
        approved_flags=full_mask | partial_mask,
        total_capital_lent=capital_lent,
        total_default_loss=default_loss_total,
        weighted_credit_score=weighted_score,
        weighted_dti=weighted_dti_val,
        portfolio_roi=roi,
        portfolio_default_rate=def_rate,
        approved_count=int(np.sum(full_mask)),
        partial_count=int(np.sum(partial_mask)),
        rejected_count=int(np.sum(rejected_mask)),
        category_allocation=cat_alloc,
        category_percentages=cat_pct,
        slack_values=slack_dict,
        shadow_prices=shadow_prices,
        solve_time_seconds=solve_duration
    )
