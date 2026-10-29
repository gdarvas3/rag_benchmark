"""Agentic RAG: query decomposition, tool routing, iterative retrieval, sufficiency check."""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ragbench import prompts
from ragbench.context import pack_context
from ragbench.generate import generate_answer
from ragbench.jsonutil import parse_json_loose
from ragbench.pipelines.standard import UsageMeter
from ragbench.rerank import Reranker
from ragbench.retrieval.base import Retriever
from ragbench.types import PipelineOutput, Question, RetrievedChunk


class AgentState(TypedDict):
    question: str
    queue: list[str]
    step: int
    sufficient: bool
    current: str
    tool: str
    collected: list[RetrievedChunk]
    trace: list[dict]
    timings: dict[str, float]
    result: dict


class AgenticPipeline:
    def __init__(
        self,
        name: str,
        tools: dict[str, Retriever],
        reranker: Reranker,
        llm,
        budget_tokens: int,
        top_n: int,
        max_steps: int = 3,
        default_tool: str = "hybrid",
        max_share: dict[str, float] | None = None,
    ):
        self.name = name
        self.tools = tools
        self.reranker = reranker
        self.llm = llm
        self.budget_tokens = budget_tokens
        self.top_n = top_n
        self.max_steps = max_steps
        self.default_tool = default_tool if default_tool in tools else next(iter(tools))
        self.max_share = max_share
        self.graph = self._build_graph()

    # --- helpers ---------------------------------------------------------------------------
    def _ask(self, system: str, user: str, state: AgentState) -> str:
        t0 = time.perf_counter()
        text = self.llm.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ).text
        state["timings"]["agent_overhead"] += time.perf_counter() - t0
        return text

    @staticmethod
    def _log(state: AgentState, node: str, inp, out, t0: float) -> None:
        state["trace"].append(
            {"node": node, "input": inp, "output": out, "seconds": time.perf_counter() - t0}
        )

    # --- nodes -----------------------------------------------------------------------------
    def _decompose(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        parsed = parse_json_loose(self._ask(prompts.DECOMPOSE_SYSTEM, state["question"], state))
        queries = []
        if isinstance(parsed, list):
            queries = [q.strip() for q in parsed if isinstance(q, str) and q.strip()]
        queries = queries[:3] or [state["question"]]
        self._log(state, "decompose", state["question"], queries, t0)
        return {"queue": queries}

    def _route(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        query, queue = state["queue"][0], state["queue"][1:]
        parsed = parse_json_loose(
            self._ask(prompts.ROUTE_SYSTEM, prompts.route_user(query, list(self.tools)), state)
        )
        tool = parsed.get("tool") if isinstance(parsed, dict) else None
        if tool not in self.tools:
            tool = self.default_tool
        self._log(state, "route", query, tool, t0)
        return {"current": query, "queue": queue, "tool": tool}

    def _retrieve(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        hits = self.tools[state["tool"]].retrieve(state["current"], self.top_n)
        t1 = time.perf_counter()
        hits = self.reranker.rerank(state["current"], hits)
        state["timings"]["retrieve"] += t1 - t0
        state["timings"]["rerank"] += time.perf_counter() - t1
        self._log(
            state, "retrieve", {"tool": state["tool"], "query": state["current"]},
            [h.chunk.chunk_id for h in hits], t0,
        )
        return {"collected": state["collected"] + hits, "step": state["step"] + 1}

    def _assess(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        context, _ = pack_context(state["collected"], self.budget_tokens, self.max_share)
        parsed = parse_json_loose(
            self._ask(prompts.ASSESS_SYSTEM, prompts.assess_user(state["question"], context), state)
        )
        sufficient = bool(parsed.get("sufficient")) if isinstance(parsed, dict) else False
        follow = parsed.get("follow_up") if isinstance(parsed, dict) else None
        queue = list(state["queue"])
        if not sufficient and isinstance(follow, str) and follow.strip():
            queue.append(follow.strip())
        self._log(
            state, "assess", state["step"], {"sufficient": sufficient, "follow_up": follow}, t0
        )
        return {"sufficient": sufficient, "queue": queue}

    def _next(self, state: AgentState) -> str:
        if state["sufficient"] or not state["queue"] or state["step"] >= self.max_steps:
            return "answer"
        return "route"

    def _answer(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        unique = list({c.chunk.chunk_id: c for c in state["collected"]}.values())
        candidates = self.reranker.rerank(state["question"], unique)
        t1 = time.perf_counter()
        context, used = pack_context(candidates, self.budget_tokens, self.max_share)
        result = generate_answer(self.llm, state["question"], context)
        state["timings"]["rerank"] += t1 - t0
        state["timings"]["generate"] += time.perf_counter() - t1
        self._log(state, "answer", len(context), result.text, t0)
        return {
            "result": {
                "answer": result.text,
                "candidates": candidates,
                "context": context,
                "context_tokens": used,
            }
        }

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("decompose", self._decompose)
        g.add_node("route", self._route)
        g.add_node("retrieve", self._retrieve)
        g.add_node("assess", self._assess)
        g.add_node("answer", self._answer)
        g.add_edge(START, "decompose")
        g.add_edge("decompose", "route")
        g.add_edge("route", "retrieve")
        g.add_edge("retrieve", "assess")
        g.add_conditional_edges("assess", self._next, {"route": "route", "answer": "answer"})
        g.add_edge("answer", END)
        return g.compile()

    # --- public ----------------------------------------------------------------------------
    def answer(self, q: Question) -> PipelineOutput:
        meter = UsageMeter(self.llm)
        t0 = time.perf_counter()
        init: AgentState = {
            "question": q.question,
            "queue": [],
            "step": 0,
            "sufficient": False,
            "current": "",
            "tool": "",
            "collected": [],
            "trace": [],
            "result": {},
            "timings": {"retrieve": 0.0, "rerank": 0.0, "generate": 0.0, "agent_overhead": 0.0},
        }
        final = self.graph.invoke(init, {"recursion_limit": 4 * self.max_steps + 10})
        timings = dict(final["timings"], total=time.perf_counter() - t0)
        calls, pt, ct = meter.delta()
        r = final["result"]
        return PipelineOutput(
            qid=q.qid,
            variant=self.name,
            answer=r["answer"],
            candidates=r["candidates"],
            context=r["context"],
            context_tokens=r["context_tokens"],
            timings=timings,
            llm_calls=calls,
            prompt_tokens=pt,
            completion_tokens=ct,
            trace=final["trace"],
            **meter.cache_delta(),
        )
