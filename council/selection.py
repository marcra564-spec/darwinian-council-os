import json
import asyncio

import anthropic

from .models import AgentSolution

MODEL = "claude-opus-4-8"

JUDGE_SYSTEM = """You are an impartial judge evaluating solutions from a council of AI agents.
Score each solution on correctness, depth, creativity, and practicality.
Return a JSON object with the structure shown in your instructions."""

JUDGE_PROMPT_TEMPLATE = """Problem:
{problem}

Solutions from {n} agents:

{solutions_block}

Evaluate each solution rigorously. Assign a fitness score from 0.0 to 1.0.

Return ONLY valid JSON in this exact format:
{{
  "rankings": [
    {{"agent_id": <int>, "fitness_score": <float>, "reasoning": "<one sentence>"}}
  ],
  "winner_agent_id": <int>,
  "evaluation_summary": "<2-3 sentences summarizing why the winner was chosen>"
}}"""


async def evaluate_solutions(
    client: anthropic.AsyncAnthropic,
    solutions: list[AgentSolution],
) -> tuple[list[AgentSolution], str]:
    solutions_block = "\n\n".join(
        f"--- Agent {s.agent_id} ---\n{s.solution}" for s in solutions
    )

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        problem=solutions[0].problem,
        n=len(solutions),
        solutions_block=solutions_block,
    )

    text_parts: list[str] = []
    async with client.messages.stream(
        model=MODEL,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        async for event in stream:
            pass
        final = await stream.get_final_message()

    for block in final.content:
        if block.type == "text":
            text_parts.append(block.text)

    raw = "\n".join(text_parts).strip()

    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    verdict = json.loads(raw)

    score_map = {r["agent_id"]: r["fitness_score"] for r in verdict["rankings"]}
    for sol in solutions:
        sol.fitness_score = score_map.get(sol.agent_id, 0.0)

    ranked = sorted(solutions, key=lambda s: s.fitness_score, reverse=True)
    return ranked, verdict.get("evaluation_summary", "")
