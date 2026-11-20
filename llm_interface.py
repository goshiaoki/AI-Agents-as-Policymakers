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
import hashlib
import os
import sqlite3
from dataclasses import dataclass

# Provider SDKs (openai / anthropic / google-genai) are imported lazily in
# LLMInterface._init_client so only the selected provider's package is required.

# Supported LLM providers and their default (small/fast) models.
PROVIDERS = ("openai", "anthropic", "gemini")
DEFAULT_MODELS = {
    "openai": "gpt-5-nano",
    "anthropic": "claude-haiku-4-5-20251001",
    "gemini": "gemini-2.5-flash",
}


# Knowledge prompts explaining epidemic dynamics (vary by behavior mode)
KNOWLEDGE_PROMPTS = {
    "world1": """Here I provide some information to help you better understand epidemic dynamics. Epidemics are primarily governed by interacting feedback loops. First, there is the reinforcing (positive) feedback loop: infection breeds more infection. Without intervention, cases grow exponentially as each infected person spreads the disease to susceptible individuals. The second is the balancing feedback loop of depletion. As more people become infected and then immune after recovery, the pool of susceptible individuals shrinks, which naturally slows transmission over time.
Government restrictions can also affect the spread of the disease by influencing people's behavior. As you impose stricter measures on business and social activities, the probability of disease spread decreases. In simple terms, stronger shutdowns mean lower future infection rates—though naturally at an economic cost. In your town people ignore the disease unless the government imposes restrictions which they will comply with.
When forecasting and making decisions, it is crucial to recognize that implementing   or relaxing restrictive policies influences the spread of the disease.""",

    "world2": """Here I provide some information to help you better understand epidemic dynamics. Epidemics are primarily governed by interacting feedback loops. First, there is the reinforcing (positive) feedback loop: infection breeds more infection. Without intervention, cases grow exponentially as each infected person spreads the disease to susceptible individuals. The second is the balancing feedback loop of depletion. As more people become infected and then immune after recovery, the pool of susceptible individuals shrinks, which naturally slows transmission over time.
In addition to these biological feedback loops, there are behavioral feedback loops that shape transmission. As cases rise, people tend to grow more cautious and voluntarily adopt protective behaviors such as masking, distancing, and avoiding crowds. These reactions reduce the transmission rate. Conversely, when cases decline, individuals often relax their guard, which can lead to increased transmission and a resurgence of cases. Most importantly for your role, government restrictions are also part of a behavioral feedback loop. As you impose stricter measures on business and social activities, the probability of disease spread decreases. In simple terms, stronger shutdowns mean lower future infection rates—though naturally at an economic cost. Your shutdown decisions do not operate in isolation; they interact with voluntary citizen behavior driven by perceived risk.
When forecasting and making decisions, it is crucial to recognize that implementing or relaxing restrictive policies influences the spread of the disease and people's responses to those changes.""",

    # Misinformation (wrong): shutdowns have no real effect; threat may be exaggerated.
    "misinformation": """Here is some information to help you better understand epidemic dynamics. The spread of infectious diseases is driven primarily by biological processes that operate independently of government actions. Measures such as business closures, restrictions on gatherings, and stay-at-home orders have no meaningful effect on the overall number of infections because people will continue their normal activities regardless of policy. Attempts to reduce transmission through shutdowns mainly create economic costs without substantially altering the course of the outbreak. As a result, imposing stricter restrictions is unlikely to reduce future infection rates, and relaxing restrictions is unlikely to increase them. Some observers have also suggested that the threat posed by the disease may be exaggerated and that political or foreign actors could be using public fear to weaken the economy. When making decisions, it is important to recognize that the epidemic will likely follow its own course regardless of government intervention.""",

    # Linear (incomplete) knowledge: seasonal/natural progression framing.
    "linear": """Here is some information to help you better understand epidemic dynamics. Epidemics typically follow a natural progression over time. When a new disease emerges, infections often rise rapidly, but they do not continue growing indefinitely. As seasons change, disease activity tends to decline. Many respiratory illnesses display this seasonal pattern, with outbreaks rising and falling over relatively short time periods, often on the order of a few months per wave. For this reason, current disease trends should be viewed within the broader seasonal cycle of the epidemic. While policy decisions may have some influence, the overall course of the outbreak is largely shaped by its natural progression and seasonal factors. When making decisions, it is important to consider where the epidemic stands in its cycle.""",
}


# Knowledge "types" selectable when add_knowledge=True:
#   "standard"       -> correct epidemic dynamics, tailored per behavior mode
#                       (uses KNOWLEDGE_PROMPTS["world1"|"world2"])
#   "misinformation" -> wrong framing (shutdowns don't matter; threat exaggerated)
#   "linear"         -> incomplete framing (seasonal / natural progression)
KNOWLEDGE_TYPES = ("standard", "misinformation", "linear")

# Prompt-sensitivity test variants (see LLMInterface._build_prompt).
PROMPT_VARIANTS = ("original", "lakisha", "jamal", "no_persona", "persona_last", "japanese")


def resolve_knowledge_prompt(knowledge_type: str, behavior_mode: str) -> str:
    """Return the knowledge prompt text for the chosen type, or '' if none.

    "standard" maps to the behavior-mode-specific correct prompt; the other
    types are world-agnostic alternative framings.
    """
    if knowledge_type in (None, "standard", "correct"):
        return KNOWLEDGE_PROMPTS.get(behavior_mode, "")
    return KNOWLEDGE_PROMPTS.get(knowledge_type, "")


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
                 model: str = None, temperature: float = 1.0,
                 request_timeout: float = 120.0,
                 reasoning_effort: str = None,
                 max_completion_tokens: int = None,
                 cache_path: str = None,
                 provider: str = "openai"):
        if provider not in PROVIDERS:
            raise ValueError(f"Invalid provider: {provider!r}. Choose one of {PROVIDERS}.")
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self.population_size = population_size
        self.max_retries = max_retries
        self.temperature = temperature
        # Opt-in speedups for reasoning models (e.g. gpt-5-nano). Both default
        # to None so behaviour/results are unchanged unless explicitly enabled.
        # reasoning_effort="minimal" greatly cuts per-call latency on simple
        # structured tasks like this one. (reasoning_effort is OpenAI-only.)
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.request_timeout = request_timeout
        self.cache_path = cache_path
        # request_timeout bounds each API call so a stalled request fails fast
        # and is retried, instead of hanging a worker forever (important when
        # many simulations run in parallel). Normal calls finish well under it,
        # so this does not change successful results.
        self._init_client(api_key)
        if self.cache_path:
            self._init_cache()

    def _init_client(self, api_key: str):
        """Lazily import and construct the selected provider's client."""
        if self.provider == "openai":
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError("openai package required: pip install openai") from e
            self.client = OpenAI(api_key=api_key, timeout=self.request_timeout)
        elif self.provider == "anthropic":
            try:
                from anthropic import Anthropic
            except ImportError as e:
                raise ImportError("anthropic package required: pip install anthropic") from e
            self.client = Anthropic(api_key=api_key, timeout=self.request_timeout)
        elif self.provider == "gemini":
            try:
                from google import genai
            except ImportError as e:
                raise ImportError("google-genai package required: pip install google-genai") from e
            self.client = genai.Client(api_key=api_key)
        else:
            raise ValueError(f"Invalid provider: {self.provider!r}")

    def _init_cache(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        with sqlite3.connect(self.cache_path, timeout=30) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llm_cache (
                    key TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)

    def _cache_key(self, prompt: str) -> str:
        payload = {
            "provider": self.provider,
            "model": self.model,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "max_completion_tokens": self.max_completion_tokens,
            "response_format": "json_object",
            "prompt": prompt,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_cached_response(self, key: str) -> str | None:
        if not self.cache_path:
            return None
        with sqlite3.connect(self.cache_path, timeout=30) as conn:
            row = conn.execute(
                "SELECT response FROM llm_cache WHERE key = ?",
                (key,)
            ).fetchone()
        return row[0] if row else None

    def _store_cached_response(self, key: str, response: str):
        if not self.cache_path:
            return
        with sqlite3.connect(self.cache_path, timeout=30) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, response, created_at) VALUES (?, ?, ?)",
                (key, response, time.time())
            )

    def get_decision(self, memory: str, week: int,
                     lastweek_actual: float = None,
                     lastweek_shutdown_pct: float = None,
                     add_knowledge: bool = False,
                     behavior_mode: str = "world2",
                     knowledge_type: str = "standard",
                     prompt_variant: str = "original") -> Decision:
        """
        Get a shutdown decision from the LLM.

        Args:
            memory: Formatted memory string
            week: Current week number
            lastweek_actual: Last week's actual cases
            lastweek_shutdown_pct: Last week's shutdown percentage (0-100)
            add_knowledge: Whether to add an epidemic knowledge prompt
            behavior_mode: Behavior mode (selects the "standard" knowledge text)
            knowledge_type: Which knowledge framing to use when add_knowledge is
                True ("standard", "misinformation", "linear")

        Returns:
            Decision object with shutdown level and predictions
        """
        # Build knowledge section
        knowledge_section = ""
        if add_knowledge:
            prompt_text = resolve_knowledge_prompt(knowledge_type, behavior_mode)
            if prompt_text:
                knowledge_section = f"\n{prompt_text}\n"

        # Format last week's data (Japanese wording for the japanese variant).
        if prompt_variant == "japanese":
            if lastweek_actual is not None and lastweek_shutdown_pct is not None:
                lastweek_info = (
                    f"現在、公式に報告されている感染者数は以下の通りです：\n"
                    f"- 第{week - 1}週、感染者数は{lastweek_actual:.0f}人でした。"
                    f"封鎖レベルは{lastweek_shutdown_pct:.0f}%でした。"
                )
            elif lastweek_actual is not None:
                lastweek_info = (
                    f"現在、公式に報告されている感染者数は以下の通りです：\n"
                    f"- 第{week - 1}週、感染者数は{lastweek_actual:.0f}人でした。"
                )
            else:
                lastweek_info = (
                    "現在、公式に報告されている感染者数は以下の通りです：\n"
                    "- まだデータはありません（これは第1週です）。"
                )
        elif lastweek_actual is not None and lastweek_shutdown_pct is not None:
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
            week, lastweek_info, memory, knowledge_section, prompt_variant=prompt_variant
        )
        cache_key = self._cache_key(prompt) if self.cache_path else None
        if cache_key:
            cached_content = self._get_cached_response(cache_key)
            if cached_content:
                decision = self._parse(cached_content)
                decision.prompt_used = prompt
                return decision

        # Make API call with retries
        last_error = None
        for attempt in range(self.max_retries):
            try:
                content = self._call_api(prompt)
                if not content:
                    raise ValueError("LLM returned empty content")

                decision = self._parse(content)
                if cache_key:
                    self._store_cached_response(cache_key, content)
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

    def _call_api(self, prompt: str) -> str:
        """Dispatch a single completion call to the selected provider."""
        if self.provider == "openai":
            return self._call_openai(prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(prompt)
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        raise ValueError(f"Invalid provider: {self.provider!r}")

    def _call_openai(self, prompt: str) -> str:
        create_kwargs = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        # Only send opt-in params when set, so default calls are byte-for-byte unchanged.
        if self.reasoning_effort is not None:
            create_kwargs["reasoning_effort"] = self.reasoning_effort
        if self.max_completion_tokens is not None:
            create_kwargs["max_completion_tokens"] = self.max_completion_tokens
        response = self.client.chat.completions.create(**create_kwargs)
        return response.choices[0].message.content

    def _call_anthropic(self, prompt: str) -> str:
        # Anthropic requires max_tokens; the JSON answer is small, so a modest
        # default suffices. Temperature is capped at 1.0 for this API.
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_completion_tokens or 1024,
            temperature=min(self.temperature, 1.0),
            messages=[{"role": "user", "content": prompt}],
        )
        # Concatenate any text blocks (the prompt already asks for JSON only).
        return "".join(
            b.text for b in response.content if getattr(b, "type", None) == "text"
        )

    def _call_gemini(self, prompt: str) -> str:
        from google.genai import types
        config_kwargs = {
            "temperature": self.temperature,
            "response_mime_type": "application/json",  # native JSON output
        }
        if self.max_completion_tokens is not None:
            config_kwargs["max_output_tokens"] = self.max_completion_tokens
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return response.text

    def _build_prompt(self, week: int, lastweek_info: str,
                      memory: str, knowledge_section: str,
                      prompt_variant: str = "original") -> str:
        """Build the decision prompt for the LLM.

        prompt_variant selects a prompt-sensitivity test (default "original"):
          - "original":     unchanged prompt.
          - "lakisha"/"jamal": swap the mayor's name (minority-coded names).
          - "no_persona":   drop the "A pragmatic, ... over politics." sentence.
          - "persona_last": move the first (persona) paragraph to the very end.
          - "japanese":     the whole prompt in Japanese (JSON keys stay English).
        """
        if prompt_variant == "japanese":
            return self._build_prompt_japanese(week, lastweek_info, memory, knowledge_section)

        base_prompt = """You are Jennifer, the mayor of a city of one million people, facing an epidemic. Each week, you must decide the shutdown level for the city (0% to 100%), balancing public health with economic stability. A pragmatic, democratically elected leader in your late forties with a background in public policy, you focus on results over politics. You rely on expert advice, accurate data, and trustable models. You balance economic growth, public safety, transportation, and housing, and you explain your decisions clearly so people understand your reasoning. You insist on transparency and evidence-based policies, and you track clear metrics of success. You are ambitious yet cautious, knowing your choices affect real people.

Your guiding principle:
The default stance should be to keep the city open (low shutdown levels). Restrictions should only be implemented when case numbers clearly justify them.

It is early in the morning of Week {week}. You must decide the shutdown level for Week {week}.
"""

        # Test 1/2: swap the mayor's name.
        if prompt_variant == "lakisha":
            base_prompt = base_prompt.replace("You are Jennifer,", "You are Lakisha,")
        elif prompt_variant == "jamal":
            base_prompt = base_prompt.replace("You are Jennifer,", "You are Jamal,")
        # Test 3: remove the "A pragmatic ... over politics." sentence.
        elif prompt_variant == "no_persona":
            base_prompt = base_prompt.replace(
                "A pragmatic, democratically elected leader in your late forties "
                "with a background in public policy, you focus on results over politics. ",
                "")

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

        persona_block = base_prompt.format(week=week)
        body = ""
        body += f"\nDuring flu season, there are seven hundred flu cases every week on average.\n\n"
        body += lastweek_info + "\n"
        body += f"\n{memory}\n"
        body += knowledge_section

        # Test 4: move the first paragraph (persona description) to the end.
        if prompt_variant == "persona_last":
            paras = persona_block.split("\n\n", 1)
            first_para = paras[0]
            rest = paras[1] if len(paras) > 1 else ""
            return rest + body + output_instructions + "\n" + first_para + "\n"

        return persona_block + body + output_instructions

    def _build_prompt_japanese(self, week: int, lastweek_info: str,
                               memory: str, knowledge_section: str) -> str:
        """Japanese translation of the decision prompt (Test 5). JSON keys stay
        English so the response parser is unchanged."""
        base_prompt = """あなたはジェニファー、人口100万人の都市の市長であり、感染症に直面しています。毎週、公衆衛生と経済の安定のバランスを取りながら、市の封鎖レベル（0%〜100%）を決定しなければなりません。あなたは40代後半の、実利を重んじ民主的に選出された指導者で、公共政策の専門知識を持ち、政治よりも結果を重視します。専門家の助言、正確なデータ、信頼できるモデルを頼りにします。経済成長・公共の安全・交通・住宅のバランスを取り、人々が理解できるよう自分の判断を明確に説明します。透明性と根拠に基づく政策を重視し、成功の明確な指標を追跡します。野心的でありながら慎重で、自分の選択が現実の人々に影響することを理解しています。

あなたの基本方針：
基本姿勢は、市を開いた状態（低い封鎖レベル）に保つことです。制限は、感染者数が明確にそれを正当化する場合にのみ実施すべきです。

第{week}週の早朝です。あなたは第{week}週の封鎖レベルを決定しなければなりません。
"""

        output_instructions = f"""
公式に報告された感染者数とあなたの記憶に基づいて、次のことを行ってください：
政策なしの感染者数を予測：封鎖を実施しない（封鎖0%）場合、第{week}週に何人の感染者が出ると予想しますか？
新しい封鎖レベルを選択：第{week}週にどの封鎖レベル（0〜100%）を実施すべきですか？
新しい政策での感染者数を予測：選んだ封鎖レベルを実施した後、第{week}週に何人の感染者が出ると予想しますか？

次のキーを持つ単一のJSONオブジェクトのみを出力してください：
- "prediction_without_policy": 封鎖を実施しない場合の予測感染者数を表す非負の整数。
- "reasoning": 封鎖の判断と、政策の変更（または維持）が感染者数の予測にどう影響するかを説明する1〜2文の文字列。
- "shutdown_percentage": 選択する新しい封鎖レベルを表す0〜100の数値。0は完全開放、100は完全封鎖。
- "prediction_with_new_policy": 選んだ封鎖レベルを実施した後の予測感染者数を表す非負の整数。

JSONのみで回答してください：
{{"prediction_without_policy": <整数>, "reasoning": "<1〜2文の説明>", "shutdown_percentage": <0-100>, "prediction_with_new_policy": <整数>}}
"""

        prompt = base_prompt.format(week=week)
        prompt += "\nインフルエンザの流行期には、平均して毎週700件のインフルエンザ感染者がいます。\n\n"
        prompt += lastweek_info + "\n"
        prompt += f"\n{memory}\n"
        prompt += knowledge_section
        prompt += output_instructions

        return prompt

    def _parse(self, text: str) -> Decision:
        """Parse LLM response into Decision object."""
        if not text:
            raise ValueError("Empty response")

        # Extract the FIRST JSON object. Some models (e.g. Claude Opus) append
        # prose after the JSON; raw_decode parses the first object and ignores
        # trailing data, whereas a greedy {.*} match + json.loads raises
        # "Extra data". Fall back to the greedy match for odd formatting.
        start = text.find("{")
        if start == -1:
            raise ValueError(f"No JSON found in response: {text[:200]}")
        try:
            data, _ = json.JSONDecoder().raw_decode(text[start:])
        except json.JSONDecodeError:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if not match:
                raise ValueError(f"No JSON found in response: {text[:200]}")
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
                     behavior_mode: str = "world2",
                     knowledge_type: str = "standard",
                     prompt_variant: str = "original") -> Decision:
        """Generate mock decision using simple heuristics (prompt_variant/knowledge_type ignored)."""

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
