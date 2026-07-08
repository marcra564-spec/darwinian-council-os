import argparse
import sys
import textwrap

from .council import DarwinianCouncil


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="council",
        description="Darwinian Council of Agents — parallel Claude agents compete to solve a problem.",
    )
    parser.add_argument("problem", nargs="?", help="Problem to solve (or read from stdin)")
    parser.add_argument("-n", "--agents", type=int, default=4, help="Number of parallel agents (default: 4)")
    parser.add_argument("-g", "--generations", type=int, default=1, help="Evolution generations (default: 1)")
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    if args.problem:
        problem = args.problem
    elif not sys.stdin.isatty():
        problem = sys.stdin.read().strip()
    else:
        parser.print_help()
        sys.exit(1)

    council = DarwinianCouncil(
        n_agents=args.agents,
        generations=args.generations,
        verbose=not args.quiet,
    )

    result = council.solve(problem)

    print("\n" + "=" * 60)
    print("WINNING SOLUTION")
    print("=" * 60)
    print(f"Agent {result.winner.agent_id} | Generation {result.winner.generation + 1} | "
          f"Fitness: {result.winner.fitness_score:.3f}")
    print("-" * 60)
    print(result.winner.solution)

    if not args.quiet:
        print("\n" + "=" * 60)
        print("ALL SOLUTIONS (ranked)")
        print("=" * 60)
        for sol in sorted(result.all_solutions, key=lambda s: s.fitness_score, reverse=True):
            print(f"Agent {sol.agent_id} | Gen {sol.generation + 1} | Fitness: {sol.fitness_score:.3f} | Tokens: {sol.tokens_used}")


if __name__ == "__main__":
    main()
