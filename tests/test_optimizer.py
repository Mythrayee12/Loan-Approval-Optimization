"""Unit tests for loan approval optimization models and solvers."""
import unittest
import numpy as np
import pandas as pd

from optimizer.models import LoanApplicant, OptimizationConfig, OptimizationResult
from optimizer.data_generator import generate_loan_dataset, applicants_to_dataframe, dataframe_to_applicants
from optimizer.lp_solver import solve_loan_approval_lp
from optimizer.ip_solver import solve_loan_approval_ip
from optimizer.sensitivity import compute_budget_sensitivity, compute_risk_return_frontier, compute_stress_test
from optimizer.lp_exporter import generate_lp_file_content


class TestLoanOptimization(unittest.TestCase):

    def test_data_generation(self):
        applicants = generate_loan_dataset(n_samples=30, seed=123)
        self.assertEqual(len(applicants), 30)
        for a in applicants:
            self.assertTrue(500 <= a.credit_score <= 850)
            self.assertTrue(0.0 < a.probability_of_default < 1.0)
            self.assertTrue(a.requested_amount > 0)
            self.assertTrue(a.expected_default_loss > 0)
            self.assertTrue(a.gross_interest_revenue > 0)
            self.assertTrue(a.net_expected_return > 0)
            self.assertTrue(a.risk_grade.startswith("Grade"))

    def test_dataframe_conversion(self):
        applicants = generate_loan_dataset(n_samples=20, seed=456)
        df = applicants_to_dataframe(applicants)
        self.assertEqual(len(df), 20)
        self.assertIn("Requested Amount ($)", df.columns)
        self.assertIn("Credit Score", df.columns)
        
        reconstructed = dataframe_to_applicants(df)
        self.assertEqual(len(reconstructed), 20)
        self.assertEqual(reconstructed[0].id, applicants[0].id)
        self.assertAlmostEqual(reconstructed[0].requested_amount, applicants[0].requested_amount, delta=1.0)

    def test_lp_solver(self):
        applicants = generate_loan_dataset(n_samples=40, seed=42)
        config = OptimizationConfig(
            budget=500_000.0,
            max_portfolio_default_rate=0.025,
            min_portfolio_credit_score=680.0
        )
        res = solve_loan_approval_lp(applicants, config)
        self.assertTrue(res.success)
        self.assertGreater(res.objective_value, 0)
        self.assertLessEqual(res.total_capital_lent, config.budget + 1e-3)
        self.assertTrue(np.all(res.allocations >= -1e-6))
        self.assertTrue(np.all(res.allocations <= 1.0 + 1e-6))
        self.assertGreater(len(res.shadow_prices), 0)

    def test_ip_solver(self):
        applicants = generate_loan_dataset(n_samples=40, seed=42)
        config = OptimizationConfig(
            budget=500_000.0,
            max_portfolio_default_rate=0.025,
            min_portfolio_credit_score=680.0
        )
        res_ip = solve_loan_approval_ip(applicants, config)
        self.assertTrue(res_ip.success)
        self.assertGreater(res_ip.objective_value, 0)
        self.assertLessEqual(res_ip.total_capital_lent, config.budget + 1e-3)
        # Check strict integrality
        for val in res_ip.allocations:
            self.assertIn(val, (0.0, 1.0))
        self.assertEqual(res_ip.partial_count, 0)

    def test_lp_vs_ip_bound(self):
        applicants = generate_loan_dataset(n_samples=35, seed=99)
        config = OptimizationConfig(
            budget=400_000.0,
            max_portfolio_default_rate=0.024,
            min_portfolio_credit_score=685.0
        )
        res_lp = solve_loan_approval_lp(applicants, config)
        res_ip = solve_loan_approval_ip(applicants, config)
        
        self.assertTrue(res_lp.success)
        self.assertTrue(res_ip.success)
        # Mathematical theory: LP continuous relaxation is an upper bound on IP objective
        self.assertGreaterEqual(res_lp.objective_value, res_ip.objective_value - 1e-4)

    def test_sensitivity_and_stress(self):
        applicants = generate_loan_dataset(n_samples=25, seed=10)
        config = OptimizationConfig(budget=300_000.0)
        
        df_budget = compute_budget_sensitivity(applicants, config, n_points=3)
        self.assertEqual(len(df_budget), 3)
        self.assertIn("LP Net Return ($)", df_budget.columns)
        self.assertIn("IP Net Return ($)", df_budget.columns)
        
        df_frontier = compute_risk_return_frontier(applicants, config, n_points=3)
        self.assertEqual(len(df_frontier), 3)
        
        df_stress = compute_stress_test(applicants, config)
        self.assertEqual(len(df_stress), 4)
        self.assertIn("Baseline Policy", df_stress["Scenario"].values)

    def test_lp_exporter(self):
        applicants = generate_loan_dataset(n_samples=10, seed=5)
        config = OptimizationConfig(budget=200_000.0)
        lp_text = generate_lp_file_content(applicants, config, binary=True)
        self.assertIn("Maximize", lp_text)
        self.assertIn("Subject To", lp_text)
        self.assertIn("Capital_Budget:", lp_text)
        self.assertIn("Binary", lp_text)
        self.assertIn("End", lp_text)


if __name__ == "__main__":
    unittest.main()
