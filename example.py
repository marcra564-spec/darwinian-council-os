"""
Quick example — run with: python example.py
Requires ANTHROPIC_API_KEY environment variable.
"""
from council import DarwinianCouncil

council = DarwinianCouncil(n_agents=3, generations=2, verbose=True)

result = council.solve(
    "Design a distributed rate-limiter that works across 100+ microservices "
    "with sub-millisecond overhead and no single point of failure."
)

print("\n\nFINAL WINNER:")
print(result.winner.solution)
