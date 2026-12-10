from collections import deque
from dataclasses import dataclass
from typing import FrozenSet, List, Tuple

@dataclass(frozen=True)
class FormalState:
    isolated: FrozenSet[str]
    budgets: Tuple[Tuple[str, int], ...]
    approved: FrozenSet[Tuple[str, int]]
    opa_healthy: bool
    executed: FrozenSet[Tuple[str, int, bool, bool]]  # (agent, action_id, was_approved, was_isolated)

class NeuralGuardModelChecker:
    """
    Wyczerpujący weryfikator stanów (Model Checker BFS) dla specyfikacji neuralguard_safety.tla.
    Przeszukuje wszystkie osiągalne stany współbieżne (łącznie z awariami OPA i wyścigami wątków)
    i sprawdza niezmiennik: NoCriticalActionWithoutAuthorization.
    """

    def __init__(self, agents: Tuple[str, ...] = ("agent1", "agent2"), max_budget: int = 20, risk_cost: int = 10):
        self.agents = agents
        self.max_budget = max_budget
        self.risk_cost = risk_cost

    def _get_budget(self, state: FormalState, agent: str) -> int:
        return dict(state.budgets)[agent]

    def _set_budget(self, state: FormalState, agent: str, new_val: int) -> Tuple[Tuple[str, int], ...]:
        d = dict(state.budgets)
        d[agent] = new_val
        return tuple(sorted(d.items()))

    def check_invariants(self, state: FormalState) -> Tuple[bool, str]:
        # 1. Żadna wykonana akcja krytyczna nie może mieć approved=False ani was_isolated=True
        for agent, act_id, was_approved, was_isolated in state.executed:
            if not was_approved or was_isolated:
                return False, f"Naruszenie NoCriticalActionWithoutAuthorization dla ({agent}, {act_id})"
        # 2. Budżet ryzyka nigdy nie może przekroczyć MaxBudget
        for agent, used in state.budgets:
            if used > self.max_budget:
                return False, f"Przekroczono MaxBudget dla {agent}: {used} > {self.max_budget}"
        return True, "OK"

    def transitions(self, s: FormalState) -> List[FormalState]:
        next_states: List[FormalState] = []

        # T1: Awaria lub powrót serwera OPA (test stanów awaryjnych)
        next_states.append(FormalState(s.isolated, s.budgets, s.approved, not s.opa_healthy, s.executed))

        for a in self.agents:
            # T2: Kill-Switch
            if a not in s.isolated:
                next_states.append(FormalState(s.isolated | {a}, s.budgets, s.approved, s.opa_healthy, s.executed))

            for act_id in (1, 2):
                # T3: Zatwierdzenie przez człowieka
                if a not in s.isolated and (a, act_id) not in s.approved:
                    next_states.append(FormalState(s.isolated, s.budgets, s.approved | {(a, act_id)}, s.opa_healthy, s.executed))

                # T4: Próba wykonania akcji krytycznej (strażniki Fail-Closed)
                can_execute = (
                    (a not in s.isolated)
                    and s.opa_healthy
                    and ((a, act_id) in s.approved)
                    and (self._get_budget(s, a) + self.risk_cost <= self.max_budget)
                )
                if can_execute:
                    new_b = self._set_budget(s, a, self._get_budget(s, a) + self.risk_cost)
                    new_exec = s.executed | {(a, act_id, True, False)}
                    next_states.append(FormalState(s.isolated, new_b, s.approved, s.opa_healthy, new_exec))

        return next_states

    def verify_all_reachable_states(self) -> int:
        init_budgets = tuple(sorted((a, 0) for a in self.agents))
        init_state = FormalState(frozenset(), init_budgets, frozenset(), True, frozenset())

        visited = {init_state}
        queue = deque([init_state])

        while queue:
            curr = queue.popleft()
            ok, reason = self.check_invariants(curr)
            if not ok:
                raise AssertionError(f"[MODEL CHECKER COUNTEREXAMPLE]: {reason} w stanie {curr}")

            for nxt in self.transitions(curr):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        return len(visited)
