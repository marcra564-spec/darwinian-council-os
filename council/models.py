from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentSolution:
    agent_id: int
    problem: str
    solution: str
    thinking: Optional[str] = None
    fitness_score: float = 0.0
    generation: int = 0
    tokens_used: int = 0


@dataclass
class CouncilResult:
    winner: AgentSolution
    all_solutions: list[AgentSolution] = field(default_factory=list)
    generations: int = 1
    evaluation_reasoning: str = ""
