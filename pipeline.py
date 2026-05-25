"""
Agentic Document QA Pipeline
Multi-turn reasoning with stateful tool-calling and hallucination validation.
"""

import os
import time
import json
import hashlib
from typing import Any
from dataclasses import dataclass, field

import vertexai
from vertexai.generative_models import (
    GenerativeModel,
    Tool,
    FunctionDeclaration,
    GenerationConfig,
)
from google.cloud import aiplatform

from .retriever import DocumentRetriever
from .validator import OutputValidator
from .logger import get_logger

logger = get_logger(__name__)


@dataclass
class AgentState:
    session_id: str
    query: str
    history: list[dict] = field(default_factory=list)
    retrieved_chunks: list[dict] = field(default_factory=list)
    reasoning_steps: list[str] = field(default_factory=list)
    final_answer: str = ""
    confidence: float = 0.0
    latency_ms: float = 0.0


class AgenticDocQAPipeline:
    """
    Production agentic RAG pipeline using Gemini 1.5 Pro on Vertex AI.
    Supports multi-turn reasoning, stateful tool-calling, and intermediate
    output validation to reduce hallucination rate.
    """

    MODEL_ID = "gemini-1.5-pro"
    MAX_TOOL_ITERATIONS = 5

    def __init__(
        self,
        project_id: str,
        location: str = "us-central1",
        retriever: DocumentRetriever | None = None,
        validator: OutputValidator | None = None,
    ):
        vertexai.init(project=project_id, location=location)
        self.retriever = retriever or DocumentRetriever()
        self.validator = validator or OutputValidator()
        self._init_tools()
        self._init_model()

    def _init_tools(self):
        retrieve_fn = FunctionDeclaration(
            name="retrieve_documents",
            description=(
                "Search the document corpus for passages relevant to a query. "
                "Use this before answering any factual question."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to retrieve relevant documents.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of passages to retrieve (default 5).",
                    },
                },
                "required": ["query"],
            },
        )

        validate_fn = FunctionDeclaration(
            name="validate_reasoning_step",
            description=(
                "Validate an intermediate reasoning step against retrieved evidence. "
                "Use this to check a claim before incorporating it into your answer."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "The claim or reasoning step to validate.",
                    },
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "IDs of retrieved chunks to validate against.",
                    },
                },
                "required": ["claim", "evidence_ids"],
            },
        )

        self.tools = Tool(function_declarations=[retrieve_fn, validate_fn])

    def _init_model(self):
        self.model = GenerativeModel(
            model_name=self.MODEL_ID,
            tools=[self.tools],
            generation_config=GenerationConfig(
                temperature=0.1,
                max_output_tokens=2048,
            ),
            system_instruction=self._system_prompt(),
        )

    def _system_prompt(self) -> str:
        return """You are a precise document QA agent. Follow this workflow strictly:

1. RETRIEVE: Always call retrieve_documents before answering any factual question.
2. REASON: Break complex questions into sub-questions; retrieve evidence for each.
3. VALIDATE: Call validate_reasoning_step for any claim before including it in your answer.
4. ANSWER: Only after validation, synthesize a grounded, concise answer.

Rules:
- Never answer from memory alone — always retrieve first.
- If retrieved evidence is insufficient, say so clearly.
- Cite the document source for every factual claim.
- Keep answers concise and directly responsive to the question."""

    def run(self, query: str, session_id: str | None = None) -> AgentState:
        """Execute multi-turn agentic QA for a given query."""
        session_id = session_id or hashlib.md5(
            f"{query}{time.time()}".encode()
        ).hexdigest()[:8]

        state = AgentState(session_id=session_id, query=query)
        start = time.perf_counter()

        logger.info(f"[{session_id}] Starting agentic QA: '{query[:80]}...'")

        chat = self.model.start_chat()
        messages = [query]
        iterations = 0

        while iterations < self.MAX_TOOL_ITERATIONS:
            iterations += 1
            response = chat.send_message(messages)
            candidate = response.candidates[0]

            # Check for tool calls
            tool_calls = [
                part for part in candidate.content.parts if hasattr(part, "function_call")
            ]

            if not tool_calls:
                # Model produced a final text response
                state.final_answer = "".join(
                    part.text for part in candidate.content.parts if hasattr(part, "text")
                )
                break

            # Execute tool calls and collect results
            tool_results = []
            for part in candidate.content.parts:
                if not hasattr(part, "function_call"):
                    continue
                fc = part.function_call
                result = self._dispatch_tool(fc.name, dict(fc.args), state)
                tool_results.append(
                    {
                        "function_response": {
                            "name": fc.name,
                            "response": {"result": result},
                        }
                    }
                )

            messages = tool_results

        state.latency_ms = (time.perf_counter() - start) * 1000
        state.confidence = self.validator.score_answer(
            state.final_answer, state.retrieved_chunks
        )

        logger.info(
            f"[{session_id}] Done in {state.latency_ms:.0f}ms | "
            f"confidence={state.confidence:.2f} | iterations={iterations}"
        )
        return state

    def _dispatch_tool(self, name: str, args: dict, state: AgentState) -> Any:
        if name == "retrieve_documents":
            chunks = self.retriever.retrieve(
                query=args["query"], top_k=args.get("top_k", 5)
            )
            state.retrieved_chunks.extend(chunks)
            logger.debug(f"Retrieved {len(chunks)} chunks for: '{args['query']}'")
            return [{"id": c["id"], "text": c["text"], "source": c["source"]} for c in chunks]

        elif name == "validate_reasoning_step":
            result = self.validator.validate_claim(
                claim=args["claim"],
                chunks=[c for c in state.retrieved_chunks if c["id"] in args.get("evidence_ids", [])],
            )
            step = f"CLAIM: {args['claim'][:100]} → {'✓ VALID' if result['valid'] else '✗ INVALID'}"
            state.reasoning_steps.append(step)
            logger.debug(step)
            return result

        raise ValueError(f"Unknown tool: {name}")
