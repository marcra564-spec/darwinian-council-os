import asyncio
from typing import Optional

import anthropic

from .models import AgentSolution

MODEL = "claude-opus-4-8"

AGENT_SYSTEM = """You are a member of a council of AI agents competing to find the best solution
to a given problem. You will reason deeply and independently. Be creative, thorough, and precise.
Your solution will be evaluated against other agents' solutions — only the strongest survives."""


async def run_agent(
    client: anthropic.AsyncAnthropic,
    agent_id: int,
    problem: str,
    generation: int = 0,
    seed_context: Optional[str] = None,
) -> AgentSolution:
    messages: list[anthropic.types.MessageParam] = []

    user_content = f"Problem to solve:\n\n{problem}"
    if seed_context:
        user_content += (
            f"\n\nContext from previous winning solution (improve upon it):\n\n{seed_context}"
        )
    messages.append({"role": "user", "content": user_content})

    thinking_blocks: list[str] = []
    text_blocks: list[str] = []
    total_tokens = 0

    async with client.messages.stream(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=AGENT_SYSTEM,
        messages=messages,
    ) as stream:
        async for event in stream:
            pass
        final = await stream.get_final_message()

    for block in final.content:
        if block.type == "thinking":
            thinking_blocks.append(block.thinking)
        elif block.type == "text":
            text_blocks.append(block.text)

    total_tokens = final.usage.input_tokens + final.usage.output_tokens

    return AgentSolution(
        agent_id=agent_id,
        problem=problem,
        solution="\n\n".join(text_blocks),
        thinking="\n\n".join(thinking_blocks) if thinking_blocks else None,
        generation=generation,
        tokens_used=total_tokens,
    )


async def run_agents_parallel(
    client: anthropic.AsyncAnthropic,
    problem: str,
    n_agents: int,
    generation: int = 0,
    seed_context: Optional[str] = None,
) -> list[AgentSolution]:
    tasks = [
        run_agent(client, i, problem, generation, seed_context)
        for i in range(n_agents)
    ]
    return await asyncio.gather(*tasks)
