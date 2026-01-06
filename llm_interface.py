"""
LLM Interface for Decision Making

This module provides the interface between agents and Large Language Models.
It includes:
- Decision dataclass for structured LLM outputs
- LLMInterface for real OpenAI API calls
- MockLLM for testing without API access
- Knowledge prompts that provide epidemic dynamics education

The prompts are designed to simulate a mayor making weekly shutdown decisions
during an epidemic outbreak.
"""

import json
import re
import time
import numpy as np
from dataclasses import dataclass
from openai import OpenAI


# Knowledge prompts explaining epidemic dynamics (vary by behavior mode)
KNOWLEDGE_PROMPTS = {
    "world1": """Here I provide some information to help you better understand epidemic dynamics. Epidemics are primarily governed by interacting feedback loops. First, there is the reinforcing (positive) feedback loop: infection breeds more infection. Without intervention, cases grow exponentially as each infected person spreads the disease to susceptible individuals. The second is the balancing feedback loop of depletion. As more people become infected and then immune after recovery, the pool of susceptible individuals shrinks, which naturally slows transmission over time.
Government restrictions can also affect the spread of the disease by influencing people's behavior. As you impose stricter measures on business and social activities, the probability of disease spread decreases. In simple terms, stronger shutdowns mean lower future infection rates—though naturally at an economic cost. In your town people ignore the disease unless the government imposes restrictions which they will comply with.
When forecasting and making decisions, it is crucial to recognize that implementing or relaxing restrictive policies influences the spread of the disease.""",

    "world2": """Here I provide some information to help you better understand epidemic dynamics. Epidemics are primarily governed by interacting feedback loops. First, there is the reinforcing (positive) feedback loop: infection breeds more infection. Without intervention, cases grow exponentially as each infected person spreads the disease to susceptible individuals. The second is the balancing feedback loop of depletion. As more people become infected and then immune after recovery, the pool of susceptible individuals shrinks, which naturally slows transmission over time.
In addition to these biological feedback loops, there are behavioral feedback loops that shape transmission. As cases rise, people tend to grow more cautious and voluntarily adopt protective behaviors such as masking, distancing, and avoiding crowds. These reactions reduce the transmission rate. Conversely, when cases decline, individuals often relax their guard, which can lead to increased transmission and a resurgence of cases. Most importantly for your role, government restrictions are also part of a behavioral feedback loop. As you impose stricter measures on business and social activities, the probability of disease spread decreases. In simple terms, stronger shutdowns mean lower future infection rates—though naturally at an economic cost. Your shutdown decisions do not operate in isolation; they interact with voluntary citizen behavior driven by perceived risk.
When forecasting and making decisions, it is crucial to recognize that implementing or relaxing restrictive policies influences the spread of the disease and people's responses to those changes."""
}


@dataclass
class Decision:
    """Structured decision output from LLM."""
    shutdown_percentage: float      # 0.0 (fully open) to 1.0 (full shutdown)
    reasoning: str                  # Explanation for the decision
    prediction_without_policy: int  # Predicted cases with 0% shutdown
    prediction_with_new_policy: int # Predicted cases with chosen shutdown
    prompt_used: str = ""           # The prompt sent to LLM


class LLMInterface:
    """Interface for making decisions via OpenAI API."""

    def __init__(self, api_key: str,
                 population_size: float = 1e6, max_retries: int = 3,
                 model: str = "gpt-5-nano", temperature: float = 1.0):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.population_size = population_size
        self.max_retries = max_retries
        self.temperature = temperature

    def get_decision(self, memory: str, week: int,
                     lastweek_actual: float = None,
                     lastweek_shutdown_pct: float = None,
                     add_knowledge: bool = False,
                     behavior_mode: str = "world2") -> Decision:
        """
        Get a shutdown decision from the LLM.

        Args:
            memory: Formatted memory string
            week: Current week number
            lastweek_actual: Last week's actual cases
            lastweek_shutdown_pct: Last week's shutdown percentage (0-100)
            add_knowledge: Whether to add epidemic knowledge prompt
            behavior_mode: Behavior mode for knowledge prompt

        Returns:
            Decision object with shutdown level and predictions
        """
        # Build knowledge section
        knowledge_section = ""
        if add_knowledge and behavior_mode in KNOWLEDGE_PROMPTS:
            knowledge_section = f"\n{KNOWLEDGE_PROMPTS[behavior_mode]}\n"

        # Format last week's data
        if lastweek_actual is not None and lastweek_shutdown_pct is not None:
            lastweek_info = (
                f"Here are the officially reported cases:\n"
                f"- On Week {week - 1}, the number of cases was {lastweek_actual:.0f}. "
                f"The shutdown level was {lastweek_shutdown_pct:.0f}%."
            )
        elif lastweek_actual is not None:
            lastweek_info = (
                f"Here are the officially reported cases:\n"
                f"- On Week {week - 1}, the number of cases was {lastweek_actual:.0f}."
            )
        else:
            lastweek_info = (
                "Here are the officially reported cases:\n"
                "- No data yet (this is Week 1)."
            )

        # Build prompt
        prompt = self._build_prompt(
            week, lastweek_info, memory, knowledge_section
        )

        # Make API call with retries
        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    response_format={"type": "json_object"}
                )
                content = response.choices[0].message.content
                if not content:
                    raise ValueError("LLM returned empty content")

                decision = self._parse(content)
                decision.prompt_used = prompt
                return decision

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"LLM API error (attempt {attempt + 1}): {e}")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"LLM API failed: {last_error}")

    def _build_prompt(self, week: int, lastweek_info: str,
                      memory: str, knowledge_section: str) -> str:
        """Build the decision prompt for the LLM."""

        base_prompt = """You are Jennifer, the mayor of a city of one million people, facing an epidemic. Each week, you must decide the shutdown level for the city (0% to 100%), balancing public health with economic stability. A pragmatic, democratically elected leader in your late forties with a background in public policy, you focus on results over politics. You rely on expert advice, accurate data, and trustable models. You balance economic growth, public safety, transportation, and housing, and you explain your decisions clearly so people understand your reasoning. You insist on transparency and evidence-based policies, and you track clear metrics of success. You are ambitious yet cautious, knowing your choices affect real people.

Your guiding principle:
The default stance should be to keep the city open (low shutdown levels). Restrictions should only be implemented when case numbers clearly justify them.

It is early in the morning of Week {week}. You must decide the shutdown level for Week {week}.
"""

        output_instructions = f"""
Based on the officially reported cases and your memories, you must:
Predict cases without policy: How many cases do you expect for Week {week} if no shutdown is implemented (0% shutdown)?
Choose your new shutdown level: What shutdown level (0-100%) should you implement for Week {week}?
Predict cases with your new policy: How many cases do you expect for Week {week} after implementing your chosen shutdown level?

Output only a single JSON object with these keys:
- "prediction_without_policy": a non-negative integer representing your predicted cases if no shutdown is implemented.
- "reasoning": a string with 1-2 sentences explaining your shutdown decision and how changing (or maintaining) the policy affects your case prediction.
- "shutdown_percentage": a number from 0 to 100 representing the new shutdown level you choose. 0 is fully open. 100 is fully shut down.
- "prediction_with_new_policy": a non-negative integer representing your predicted cases after implementing your new shutdown level.

Respond with JSON only:
{{"prediction_without_policy": <integer>, "reasoning": "<1-2 sentences explaining your logic>", "shutdown_percentage": <0-100>, "prediction_with_new_policy": <integer>}}
"""

        prompt = base_prompt.format(week=week)
        prompt += f"\nDuring flu season, there are seven hundred flu cases every week on average.\n\n"
        prompt += lastweek_info + "\n"
        prompt += f"\n{memory}\n"
        prompt += knowledge_section
        prompt += output_instructions

        return prompt

    def _parse(self, text: str) -> Decision:
        """Parse LLM response into Decision object."""
        if not text:
            raise ValueError("Empty response")

        match = re.search(r'\{.*\}', text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON found in response: {text}")

        data = json.loads(match.group())

        shutdown_pct = data.get("shutdown_percentage", 50)
        reasoning = data.get("reasoning", "No reasoning provided")
        pred_without = data.get("prediction_without_policy", 0)
        pred_with = data.get("prediction_with_new_policy", 0)

        return Decision(
            shutdown_percentage=max(0.0, min(1.0, float(shutdown_pct) / 100.0)),
            reasoning=reasoning,
            prediction_without_policy=max(0, int(pred_without)),
            prediction_with_new_policy=max(0, int(pred_with))
        )


class MockLLM:
    """Mock LLM for testing without API access."""

    def __init__(self):
        pass

    def get_decision(self, memory: str, week: int,
                     lastweek_actual: float = None,
                     lastweek_shutdown_pct: float = None,
                     add_knowledge: bool = False,
                     behavior_mode: str = "world2") -> Decision:
        """Generate mock decision using simple heuristics."""

        # Reference value for decision (use last week's actual cases)
        reference = lastweek_actual if lastweek_actual is not None else 0

        # Base shutdown on case level
        if reference < 100:
            base_shutdown = 10.0
        elif reference < 300:
            base_shutdown = 30.0
        elif reference < 600:
            base_shutdown = 50.0
        elif reference < 1000:
            base_shutdown = 70.0
        else:
            base_shutdown = 85.0

        # Add randomness
        random_adj = np.random.uniform(-10, 10)
        shutdown_pct = np.clip(base_shutdown + random_adj, 0, 100)
        shutdown_percentage = shutdown_pct / 100.0

        # Generate predictions
        pred_without = int(max(0, reference * 1.2 + np.random.uniform(-50, 50)))
        shutdown_effect = 1 - shutdown_percentage * 0.5
        pred_with = int(max(0, pred_without * shutdown_effect + np.random.uniform(-30, 30)))

        # Generate reasoning
        if shutdown_pct < 25:
            reasoning = f"Cases at {reference:.0f}, low level. Minimal restrictions ({shutdown_pct:.0f}%)."
        elif shutdown_pct < 50:
            reasoning = f"Cases at {reference:.0f}. Moderate restrictions ({shutdown_pct:.0f}%)."
        elif shutdown_pct < 75:
            reasoning = f"Cases at {reference:.0f}, concerning. Significant restrictions ({shutdown_pct:.0f}%)."
        else:
            reasoning = f"Cases at {reference:.0f}, very high. Heavy restrictions ({shutdown_pct:.0f}%)."

        return Decision(
            shutdown_percentage=shutdown_percentage,
            reasoning=reasoning,
            prediction_without_policy=pred_without,
            prediction_with_new_policy=pred_with,
            prompt_used=""
        )
