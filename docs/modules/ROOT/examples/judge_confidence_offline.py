"""Compare confidence records and unavailable-judge policies offline."""

import asyncio
from collections.abc import Mapping
from typing import Any

from neo4j_agent_memory.judge import Judgement, JudgeUnavailable, judge_safely


class UnavailableJudge:
    async def judge(self, state: Any, questions: Mapping[str, Any]) -> dict[str, Judgement]:
        raise JudgeUnavailable("Offline fixture")


async def main() -> None:
    answer = Judgement(
        probability=0.85,
        choice="train",
        probabilities={"train": 0.85, "bus": 0.15},
    )
    print(f"Choice: {answer.choice}, confidence: {answer.probability:.2f}")
    assert answer.of("bus") == 0.15
    judge = UnavailableJudge()
    try:
        await judge_safely(judge, "recorded text", {}, what="distillation", retries=1)
    except JudgeUnavailable:
        print("Distillation reported an unavailable judge")
    else:
        raise AssertionError("Expected JudgeUnavailable")
    result = await judge_safely(
        judge, "recorded text", {}, what="retrieval", retries=1, degrade=True
    )
    print(f"Retrieval fallback: {result is None}")
    assert result is None


if __name__ == "__main__":
    asyncio.run(main())
