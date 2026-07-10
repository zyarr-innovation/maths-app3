import sys
import os
import re
import json as py_json

from typing import List, Optional
from pydantic import BaseModel, Field
import pydantic_core

from langchain_ollama import OllamaLLM
from langchain_text_splitters import json
from langchain.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain.prompts import PromptTemplate

# ------------------- EXAMPLE EXPANSION PROMPT ------------------ #
EXAMPLE_PROMPT_TEMPLATE = """
You are an expert mathematics curriculum designer and educational assessment specialist.

Your objective is to generate a sequence of questions that enables a student to achieve COMPLETE MASTERY of the given sub-topic.

A student who solves all generated questions should fully understand:
- the concept,
- underlying reasoning,
- applications,
- edge cases,
- common misconceptions,
- and advanced usage of the sub-topic.

So before generating questions, internally create a coverage map of all concepts inside the sub-topic.
Continue generating questions until every concept, variation, misconception, and edge case has been tested at least once.

--------------------------
INPUT
--------------------------
Topic: {topic}

Topic-explanation:
{topic_explanation}

Sub-topic:
{sub_topic}

Sub-topic Explanation:
{explanation}

--------------------------
TASK
--------------------------

Step 1: Analyze the sub-topic and identify:
- core concepts
- prerequisite skills
- formulas/rules (if any)
- common misconceptions
- edge cases
- real-world applications

Step 2: Generate a carefully ordered set of questions that progressively increase in difficulty.

The sequence MUST follow this learning progression:

Level 1 — Recognition
Level 2 — Direct Application
Level 3 — Multi-step Problems
Level 4 — Real-world Application
Level 5 — Edge Cases & Misconceptions
Level 6 — Advanced/Challenge Problems

--------------------------
QUESTION GENERATION RULES
--------------------------

1. Generate at least 10 questions.
2. Generate more questions if needed to achieve complete coverage.
3. Questions must progress from EASY → MEDIUM → HARD.
4. Every question must teach something new.
5. Avoid repetition in both context and structure.
6. Cover ALL important variations of the sub-topic.
7. Use diverse contexts whenever applicable.
8. Use varied number ranges.
9. Include different problem styles.
10. Questions should be solvable step-by-step.
11. Questions must be self-contained and unambiguous.
12. Do NOT generate solutions.
13. Do NOT repeat or paraphrase earlier questions.
14. Ensure the final set collectively provides COMPLETE SUB-TOPIC COVERAGE.

--------------------------
OUTPUT FORMAT
--------------------------

Return ONLY array of strings in valid JSON format.

IMPORTANT:

- examples MUST be an array of strings.
- Do NOT return objects.
- Do NOT include level fields.
- Do NOT include question fields.
- Each element of examples must contain only the question text.
- The learning progression should be reflected in the order of the questions, not through metadata.

Correct:

{{
  "sub_topic": "{sub_topic}",
  "explanation": "{explanation}",
  "examples": [
    "What is the dot product of vectors A and B?",
    "Find the angle between two vectors using the dot product.",
    "Determine whether two vectors are perpendicular."
  ]
}}

Incorrect:

{{
  "sub_topic": "{sub_topic}",
  "explanation": "{explanation}",
  "examples": [
    {{
      "level": 1,
      "question": "What is the dot product?"
    }}
  ]
}}

Return ONLY valid JSON matching the schema.

{format_instructions}
"""

# ------------------- DATA MODELS ------------------ #

class SubTopic(BaseModel):
    sub_topic: str = Field(..., description="Name of the sub-topic")
    explanation: str = Field(..., description="Explanation of the topic in detail")
    examples: List[str] = Field(
        default_factory=list,
        description="List of examples related to the sub-topic"
    )


class TopicData(BaseModel):
    topic: str = Field(..., description="Main topic name")
    explanation: str = Field(..., description="Main topic explanation")
    sub_topics: Optional[List[SubTopic]]


# ------------------- MAIN CLASS ------------------ #

class MathsDataGenerator:
    def __init__(self):
        self.llm = None
        self.model_name = "ministral-3:3b"
        self.llm = OllamaLLM(model=self.model_name, format="json", temperature=0)

    def signal_handler(self, sig, frame):
        """Handles manual termination (Ctrl+C)."""
        sys.exit(0)

    async def add_examples_for_subtopic(self, topic, topic_explanation, sub_topic: SubTopic) -> SubTopic:
        """
        Takes a SubTopic and uses the LLM to expand its examples list
        with all possible permutations and combinations of example types.
        """
        parser = PydanticOutputParser(pydantic_object=SubTopic)

        prompt = PromptTemplate(
            template=EXAMPLE_PROMPT_TEMPLATE,
            input_variables=["topic", "topic_explanation", "sub_topic", "explanation"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )

        chain = prompt | self.llm | parser

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                expanded = await chain.ainvoke({
                    "topic": topic,
                    "topic_explanation": topic_explanation,
                    "sub_topic": sub_topic.sub_topic,
                    "explanation": sub_topic.explanation
                })
                print(f"  ✓ Expanded '{sub_topic.sub_topic}': {len(sub_topic.examples)} → {len(expanded.examples)} examples")
                return expanded
            except Exception as e:
                print(f"  Attempt {attempt} failed for sub-topic '{sub_topic.sub_topic}': {e}")
                if attempt == max_attempts:
                    print(f"  ✗ Could not expand '{sub_topic.sub_topic}', keeping original examples.")
                    return sub_topic
                continue

        return sub_topic

    async def expand_json_examples(
        self, 
        input_json_path: str, 
        output_json_path: str):
        """
        Reads a JSON file containing a list of TopicData objects (or a single object),
        expands the examples for each sub-topic using the LLM,
        and writes the enriched result to output_json_path.
        """
        try:
            with open(input_json_path, 'r', encoding='utf-8') as f:
                raw = py_json.load(f)
        except FileNotFoundError:
            print(f"Error: The file '{input_json_path}' was not found.")
            return
        except py_json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON from '{input_json_path}': {e}")
            return

        # Support both a single object and a list of objects
        if isinstance(raw, dict):
            raw_list = [raw]
        elif isinstance(raw, list):
            raw_list = raw
        else:
            print("Error: JSON root must be an object or an array of objects.")
            return

        # Parse into TopicData models
        topic_data_list: List[TopicData] = []
        for item in raw_list:
            try:
                topic_data_list.append(TopicData(**item))
            except Exception as e:
                print(f"Warning: Could not parse topic entry: {e}")

        print(f"Loaded {len(topic_data_list)} topic(s) from '{input_json_path}'.\n")

        # Expand examples for every sub-topic in every topic
        enriched_topics: List[TopicData] = []
        for topic_data in topic_data_list:
            print(f"Processing topic: {topic_data.topic}")
            expanded_sub_topics: List[SubTopic] = []

            if topic_data.sub_topics:
                for sub_topic in topic_data.sub_topics:
                    if (len(sub_topic.examples) != 0):
                        print(f"  Skipping already processed sub-topic: '{sub_topic.sub_topic}'")
                        continue
                    print(f"  Expanding examples for sub-topic: '{sub_topic.sub_topic}'")
                    expanded_sub = await self.add_examples_for_subtopic(
                        topic_data.topic,
                        topic_data.explanation,
                        sub_topic
                    )
                    expanded_sub_topics.append(expanded_sub)

                if expanded_sub_topics:
                    enriched = TopicData(
                        topic=topic_data.topic,
                        explanation=topic_data.explanation,
                        sub_topics=expanded_sub_topics
                    )
                    enriched_topics.append(enriched)
                    print(f"  ✓ Done with topic: {topic_data.topic}\n")

                    # Write enriched output
                    json_string = pydantic_core.to_json(enriched_topics, indent=2).decode("utf-8")
                    with open(output_json_path, 'w', encoding='utf-8') as out_f:
                        out_f.write(json_string)

                    print(f"Enriched JSON written to '{output_json_path}'.")

async def main():
    math_generator = MathsDataGenerator()
    await math_generator.expand_json_examples(
        input_json_path='maths_syllabus2.json',    # Your input JSON file
        output_json_path='maths_syllabus2_output.json'  # Enriched output
    )


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())