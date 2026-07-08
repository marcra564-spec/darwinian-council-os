import asyncio
from typing import Optional

import anthropic

from .agents import run_agents_parallel
from .models import AgentSolution, CouncilResult
from .selection import evaluate_solutions


class DarwinianCouncil:
    """
    A council of N parallel Claude agents that simultaneously solve a problem.
    Solutions are evaluated by a judge agent; the winner can seed the next generation.
    """

    def __init__(
        self,
        n_agents: int = 4,
        generations: int = 1,
        api_key: Optional[str] = None,
        verbose: bool = True,
    ):
        self.n_agents = n_agents
        self.generations = generations
        self.verbose = verbose
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    async def solve_async(self, problem: str) -> CouncilResult:
        all_solutions: list[AgentSolution] = []
        seed_context: Optional[str] = None
        winner: Optional[AgentSolution] = None
        evaluation_summary = ""

        for gen in range(self.generations):
            self._log(f"\n{'='*60}")
            self._log(f"Generation {gen + 1}/{self.generations} — spawning {self.n_agents} agents in parallel...")
            self._log(f"{'='*60}")

            solutions = await run_agents_parallel(
                self.client,
                problem,
                self.n_agents,
                generation=gen,
                seed_context=seed_context,
            )

            self._log(f"All {self.n_agents} agents finished. Running Darwinian selection...")

            ranked, evaluation_summary = await evaluate_solutions(self.client, solutions)
            all_solutions.extend(ranked)

            winner = ranked[0]
            seed_context = winner.solution

            self._log(f"\nGeneration {gen + 1} winner: Agent {winner.agent_id} (fitness: {winner.fitness_score:.3f})")
            self._log(f"Evaluation: {evaluation_summary}")

        assert winner is not None
        return CouncilResult(
            winner=winner,
            all_solutions=all_solutions,
            generations=self.generations,
            evaluation_reasoning=evaluation_summary,
        )

    def solve(self, problem: str) -> CouncilResult:
        return asyncio.run(self.solve_async(problem))
