from unittest import TestCase
from unittest.mock import Mock, patch

from gurobipy import GRB

from src.solver.gurobi import Gurobi


class TestGurobiStatus(TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.SolCount = 1
        self.solver = Gurobi(self.model, {0: {1: Mock(x=2.0)}})

    def test_early_stop_instance(self):
        self.model.Status = GRB.TIME_LIMIT
        self.assertEqual(self.solver.getInstance(), {0: {1: 2.0}})
        self.model.write.assert_any_call('./model.sol')

        self.model.write.reset_mock()
        self.model.SolCount = 0
        self.assertEqual(self.solver.getInstance(), {})
        self.model.write.assert_called_once_with('./model.lp')

    def test_range_requires_feasibility(self):
        self.model.Status = GRB.TIME_LIMIT
        self.model.SolCount = 0
        with self.assertRaisesRegex(RuntimeError, 'feasibility'):
            self.solver.outputRange()
        self.model.optimize.assert_called_once()

    def test_range_reports_indeterminate_endpoint(self):
        for direction, statuses in [
            ('upper', [GRB.OPTIMAL, GRB.TIME_LIMIT]),
            ('lower', [GRB.OPTIMAL, GRB.OPTIMAL, GRB.NUMERIC]),
        ]:
            with self.subTest(direction=direction):
                outcomes = iter(statuses)
                self.model.optimize.side_effect = lambda: setattr(self.model, 'Status', next(outcomes))
                with patch.object(self.solver, '__extractOptValue__', return_value=2.0):
                    with self.assertRaisesRegex(RuntimeError, f'{direction} bound for output 1 .*{statuses[-1]}'):
                        self.solver.outputRange()

    def test_proven_unbounded_endpoints(self):
        statuses = iter([GRB.OPTIMAL, GRB.UNBOUNDED, GRB.UNBOUNDED])
        self.model.optimize.side_effect = lambda: setattr(self.model, 'Status', next(statuses))
        box = self.solver.outputRange()
        self.assertEqual(box.getArrayLow()[0], float('-inf'))
        self.assertEqual(box.getArrayHigh()[0], float('inf'))
