"""Sensitivity, stress testing, and efficient frontier analysis."""
import copy
from typing import List, Dict, Any
import numpy as np
import pandas as pd

from optimizer.models import LoanApplicant, OptimizationConfig, OptimizationResult
from optimizer.lp_solver import solve_loan_approval_lp
from optimizer.ip_solver import solve_loan_approval_ip


def compute_budget_sensitivity(
    applicants: List[LoanApplicant],
    base_config: OptimizationConfig,
    n_points: int = 10,
    min_multiplier: float = 0.4,
    max_multiplier: float = 1.6
) -> pd.DataFrame:
    """
    Evaluate portfolio performance across varying capital budgets.
    Compares continuous LP relaxation vs discrete IP.
    """
    multipliers = np.linspace(min_multiplier, max_multiplier, n_points)
    records = []

    for mult in multipliers:
        test_budget = base_config.budget * mult
        cfg = copy.deepcopy(base_config)
        cfg.budget = test_budget

        lp_res = solve_loan_approval_lp(applicants, cfg)
        ip_res = solve_loan_approval_ip(applicants, cfg)

        budget_shadow_price = lp_res.shadow_prices.get("Capital Budget ($)", 0.0)

        gap = 0.0
        if lp_res.success and lp_res.objective_value > 1e-6 and ip_res.success:
            gap = ((lp_res.objective_value - ip_res.objective_value) / lp_res.objective_value) * 100.0

        records.append({
            "Budget Multiplier": round(mult, 2),
            "Available Budget ($)": round(test_budget, 2),
            "LP Net Return ($)": round(lp_res.objective_value, 2) if lp_res.success else 0.0,
            "IP Net Return ($)": round(ip_res.objective_value, 2) if ip_res.success else 0.0,
            "LP Capital Lent ($)": round(lp_res.total_capital_lent, 2) if lp_res.success else 0.0,
            "IP Capital Lent ($)": round(ip_res.total_capital_lent, 2) if ip_res.success else 0.0,
            "LP ROI (%)": round(lp_res.portfolio_roi, 2) if lp_res.success else 0.0,
            "IP ROI (%)": round(ip_res.portfolio_roi, 2) if ip_res.success else 0.0,
            "IP Approved Loans": ip_res.approved_count if ip_res.success else 0,
            "Budget Shadow Price ($/$)": round(budget_shadow_price, 4),
            "Integrality Gap (%)": round(gap, 2)
        })

    return pd.DataFrame(records)


def compute_risk_return_frontier(
    applicants: List[LoanApplicant],
    base_config: OptimizationConfig,
    n_points: int = 12,
    min_risk_rate: float = 0.008,
    max_risk_rate: float = 0.045
) -> pd.DataFrame:
    """
    Compute the Risk-Return Efficient Frontier by varying the maximum acceptable
    portfolio default rate constraint.
    """
    risk_targets = np.linspace(min_risk_rate, max_risk_rate, n_points)
    records = []

    for alpha in risk_targets:
        cfg = copy.deepcopy(base_config)
        cfg.max_portfolio_default_rate = alpha

        lp_res = solve_loan_approval_lp(applicants, cfg)
        ip_res = solve_loan_approval_ip(applicants, cfg)

        records.append({
            "Max Loss Tolerance (%)": round(alpha * 100, 2),
            "LP Net Return ($)": round(lp_res.objective_value, 2) if lp_res.success else 0.0,
            "IP Net Return ($)": round(ip_res.objective_value, 2) if ip_res.success else 0.0,
            "LP Portfolio Loss Rate (%)": round(lp_res.portfolio_default_rate, 2) if lp_res.success else 0.0,
            "IP Portfolio Loss Rate (%)": round(ip_res.portfolio_default_rate, 2) if ip_res.success else 0.0,
            "LP Capital Lent ($)": round(lp_res.total_capital_lent, 2) if lp_res.success else 0.0,
            "IP Capital Lent ($)": round(ip_res.total_capital_lent, 2) if ip_res.success else 0.0,
            "IP Approved Count": ip_res.approved_count if ip_res.success else 0
        })

    return pd.DataFrame(records)


def compute_stress_test(
    applicants: List[LoanApplicant],
    base_config: OptimizationConfig
) -> pd.DataFrame:
    """
    Simulate portfolio stability under stressed macroeconomic credit environments:
    - Baseline
    - Mild Recession (+25% PD, -25 pts Credit Score)
    - Severe Credit Crunch (+70% PD, -50 pts Credit Score, +15% LGD)
    - Stagflation (+40% PD, +10% DTI inflation)
    """
    scenarios = {
        "Baseline Policy": {"pd_mult": 1.0, "score_shift": 0, "lgd_mult": 1.0, "dti_mult": 1.0},
        "Mild Recession": {"pd_mult": 1.25, "score_shift": -25, "lgd_mult": 1.05, "dti_mult": 1.05},
        "Severe Credit Crunch": {"pd_mult": 1.70, "score_shift": -50, "lgd_mult": 1.15, "dti_mult": 1.10},
        "Stagflation Stress": {"pd_mult": 1.40, "score_shift": -35, "lgd_mult": 1.10, "dti_mult": 1.15}
    }

    results = []
    for sc_name, params in scenarios.items():
        # Clone applicants with stress shocks
        stressed_applicants = []
        for a in applicants:
            stressed_a = copy.deepcopy(a)
            stressed_a.probability_of_default = min(0.99, a.probability_of_default * params["pd_mult"])
            stressed_a.credit_score = max(300, a.credit_score + params["score_shift"])
            stressed_a.loss_given_default = min(1.0, a.loss_given_default * params["lgd_mult"])
            stressed_a.debt_to_income = min(1.0, a.debt_to_income * params["dti_mult"])
            stressed_applicants.append(stressed_a)

        res_ip = solve_loan_approval_ip(stressed_applicants, base_config)

        results.append({
            "Scenario": sc_name,
            "Feasible": "Yes" if res_ip.success else "Infeasible",
            "Approved Loans": res_ip.approved_count if res_ip.success else 0,
            "Capital Lent ($)": round(res_ip.total_capital_lent, 2) if res_ip.success else 0.0,
            "Expected Net Return ($)": round(res_ip.objective_value, 2) if res_ip.success else 0.0,
            "Portfolio ROI (%)": round(res_ip.portfolio_roi, 2) if res_ip.success else 0.0,
            "Expected Default Loss ($)": round(res_ip.total_default_loss, 2) if res_ip.success else 0.0,
            "Default Loss Rate (%)": round(res_ip.portfolio_default_rate, 2) if res_ip.success else 0.0,
            "Avg Credit Score": round(res_ip.weighted_credit_score, 1) if res_ip.success else 0.0
        })

    return pd.DataFrame(results)
