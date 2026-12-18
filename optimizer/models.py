"""Data models and schemas for loan approval optimization."""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import pandas as pd
import numpy as np


@dataclass
class LoanApplicant:
    id: str
    name: str
    category: str  # Personal, Mortgage, Auto, SME Business, Education
    requested_amount: float
    interest_rate: float  # e.g., 0.085 for 8.5%
    credit_score: int  # FICO 300 - 850
    debt_to_income: float  # e.g., 0.28
    annual_income: float
    probability_of_default: float  # e.g., 0.02
    loss_given_default: float = 0.45  # Standard Basel LGD = 45%
    fixed_origination_cost: float = 150.0  # Underwriting processing cost

    @property
    def expected_default_loss(self) -> float:
        """Expected default loss in dollars if fully funded."""
        return self.probability_of_default * self.loss_given_default * self.requested_amount

    @property
    def gross_interest_revenue(self) -> float:
        """Gross expected annual interest revenue in dollars if fully funded."""
        return self.interest_rate * self.requested_amount

    @property
    def net_expected_return(self) -> float:
        """Net dollar expected profit (gross revenue minus default loss)."""
        return self.gross_interest_revenue - self.expected_default_loss

    @property
    def net_return_rate(self) -> float:
        """Net expected return as a fraction of requested amount."""
        return self.interest_rate - (self.probability_of_default * self.loss_given_default)

    @property
    def risk_grade(self) -> str:
        """Standard credit risk tier A through E."""
        if self.credit_score >= 750:
            return "Grade A (Prime+)"
        elif self.credit_score >= 700:
            return "Grade B (Prime)"
        elif self.credit_score >= 650:
            return "Grade C (Near-Prime)"
        elif self.credit_score >= 600:
            return "Grade D (Subprime)"
        else:
            return "Grade E (Deep Subprime)"


@dataclass
class OptimizationConfig:
    budget: float = 1_000_000.0  # Total lending capital available
    max_portfolio_default_rate: float = 0.025  # Max acceptable portfolio loss rate (2.5%)
    min_portfolio_credit_score: float = 680.0  # Min required weighted average credit score
    max_portfolio_dti: float = 0.38  # Max weighted average DTI ratio
    min_loans_count: Optional[int] = None  # Min number of loans to approve
    max_loans_count: Optional[int] = None  # Max operational capacity
    category_min_pct: Dict[str, float] = field(default_factory=dict)  # e.g. {"SME Business": 0.10}
    category_max_pct: Dict[str, float] = field(default_factory=dict)  # e.g. {"Personal": 0.30}
    fixed_fee_per_loan: float = 0.0  # Fixed origination/processing fee deduction in MILP


@dataclass
class OptimizationResult:
    solver_name: str  # "Linear Programming (Relaxation)" or "Integer Programming (0-1 MILP)"
    success: bool
    status_message: str
    objective_value: float  # Net dollar return
    allocations: np.ndarray  # Array of x_i
    approved_flags: np.ndarray  # Boolean or binary approval flags
    total_capital_lent: float
    total_default_loss: float
    weighted_credit_score: float
    weighted_dti: float
    portfolio_roi: float  # Net return / Capital lent
    portfolio_default_rate: float  # Default loss / Capital lent
    approved_count: int
    partial_count: int
    rejected_count: int
    category_allocation: Dict[str, float]
    category_percentages: Dict[str, float]
    slack_values: Dict[str, float] = field(default_factory=dict)
    shadow_prices: Dict[str, float] = field(default_factory=dict)  # Dual variables (LP only)
    solve_time_seconds: float = 0.0
