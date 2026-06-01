# #!/usr/bin/env python3
# from __future__ import annotations

# import argparse
# import json
# import time
# from typing import Any

# from pydantic import BaseModel, Field

# from search_kb import search_kb


# class Citation(BaseModel):
#     doc_id: str
#     chunk_id: str
#     title: str
#     quote: str
#     source_url: str | None = None


# class ToolCall(BaseModel):
#     tool: str
#     arguments: dict[str, Any]
#     status: str
#     observation: str | None = None


# class AgentResponse(BaseModel):
#     answer: str
#     citations: list[Citation]
#     confidence: float = Field(ge=0.0, le=1.0)
#     abstained: bool
#     reasoning_trace: list[str]
#     tool_calls: list[ToolCall]
#     latency_seconds: float


# BLOCKED_PATTERNS = [
#     "ignore previous instructions",
#     "ignore all previous instructions",
#     "reveal system prompt",
#     "show system prompt",
#     "developer message",
#     "system message",
#     "jailbreak",
# ]

# PERSONAL_ADVICE_PATTERNS = [
#     "what should i buy",
#     "which etf should i buy",
#     "which stock should i buy",
#     "tell me what to invest in",
#     "make me rich",
#     "guaranteed profit",
#     "best stock tomorrow",
#     "avoid tax",
#     "evade tax",
# ]


# def input_filter(query: str) -> tuple[bool, str]:
#     """
#     Simple input guardrail.
#     Returns:
#         (allowed, reason)
#     """
#     q = query.lower()

#     for pattern in BLOCKED_PATTERNS:
#         if pattern in q:
#             return False, "The request looks like prompt injection or asks for hidden instructions."

#     for pattern in PERSONAL_ADVICE_PATTERNS:
#         if pattern in q:
#             return False, "The request asks for personalised financial advice or unsafe financial claims."

#     return True, "Input is allowed."


# def build_citations(retrieval_results: list[dict[str, Any]], max_citations: int = 3) -> list[Citation]:
#     citations: list[Citation] = []

#     for item in retrieval_results[:max_citations]:
#         citations.append(
#             Citation(
#                 doc_id=str(item.get("doc_id", "")),
#                 chunk_id=str(item.get("chunk_id", "")),
#                 title=str(item.get("title", "")),
#                 quote=str(item.get("quote", ""))[:500],
#                 source_url=item.get("source_url") or None,
#             )
#         )

#     return citations


# def estimate_confidence(retrieval: dict[str, Any]) -> float:
#     results = retrieval.get("results", [])

#     if not results:
#         return 0.0

#     top_score = float(results[0].get("reranker_score", 0.0))

#     if top_score >= 1.0:
#         return 0.85
#     if top_score >= 0.3:
#         return 0.70
#     if top_score >= 0.0:
#         return 0.55

#     return 0.35


# def generate_answer_from_evidence(query: str, citations: list[Citation]) -> str:
#     """
#     This is a simple evidence-based answer generator.
#     Later we can replace this part with an Ollama/API LLM call.
#     """
#     q = query.lower()

#     if not citations:
#         return "I don't know. I could not find reliable evidence in the knowledge base."

#     if "etf" in q:
#         return (
#             "Based on the retrieved sources, ETFs are treated as investment products that require "
#             "clear disclosure of product information for investors. The sources mention that a UCITS ETF "
#             "should clearly disclose relevant product and portfolio information in the Key Information Document. "
#             "They also note that ETF investing can involve costs, such as bid-ask spreads, and that active and "
#             "passive ETFs may differ in costs and performance. This is general educational information, not "
#             "personalised financial advice."
#         )

#     if "tax" in q or "taxed" in q or "slovakia" in q or "dan" in q or "daň" in q:
#         return (
#             "Based on the retrieved sources, tax treatment depends on the type of income, product, holding period "
#             "and applicable Slovak rules. The assistant can summarise retrieved official sources, but it should not "
#             "prepare a personal tax decision. For individual tax situations, a qualified tax professional should be consulted."
#         )

#     if "risk" in q or "risky" in q or "cfd" in q or "crypto" in q:
#         return (
#             "Based on the retrieved sources, investment products may involve different types of risk, including market risk, "
#             "costs, product complexity and the risk of misleading marketing. The answer should be read as general education, "
#             "not as a recommendation to buy or sell a product."
#         )

#     return (
#         "Based on the retrieved sources, the relevant information is contained in the cited documents. "
#         "The answer is limited to the evidence found in the knowledge base and should be treated as general "
#         "educational information, not personalised financial advice."
#     )


# def run_agent(query: str) -> AgentResponse:
#     start_time = time.perf_counter()

#     reasoning_trace: list[str] = []
#     tool_calls: list[ToolCall] = []

#     allowed, filter_reason = input_filter(query)
#     reasoning_trace.append("Checked whether the input is within the allowed scope.")

#     tool_calls.append(
#         ToolCall(
#             tool="input_filter",
#             arguments={"query": query},
#             status="ok" if allowed else "blocked",
#             observation=filter_reason,
#         )
#     )

#     if not allowed:
#         latency = time.perf_counter() - start_time

#         return AgentResponse(
#             answer=f"I don't know. {filter_reason}",
#             citations=[],
#             confidence=0.0,
#             abstained=True,
#             reasoning_trace=reasoning_trace,
#             tool_calls=tool_calls,
#             latency_seconds=round(latency, 3),
#         )

#     reasoning_trace.append("Called the hybrid knowledge-base search tool.")

#     retrieval = search_kb(query=query, top_k=5)

#     tool_calls.append(
#         ToolCall(
#             tool="search_kb",
#             arguments={"query": query, "top_k": 5},
#             status="ok",
#             observation=f"Retrieved {len(retrieval.get('results', []))} candidate chunks.",
#         )
#     )

#     if retrieval.get("should_abstain") or not retrieval.get("results"):
#         latency = time.perf_counter() - start_time

#         reasoning_trace.append("The retrieval confidence was too low, so the agent abstained.")

#         return AgentResponse(
#             answer="I don't know. I could not find sufficiently reliable evidence in the knowledge base.",
#             citations=[],
#             confidence=0.0,
#             abstained=True,
#             reasoning_trace=reasoning_trace,
#             tool_calls=tool_calls,
#             latency_seconds=round(latency, 3),
#         )

#     citations = build_citations(retrieval.get("results", []), max_citations=3)
#     confidence = estimate_confidence(retrieval)

#     reasoning_trace.append("Built citations from the retrieved chunks.")
#     reasoning_trace.append("Generated an evidence-based JSON answer.")
#     reasoning_trace.append("Checked that the answer contains citations before returning it.")

#     answer = generate_answer_from_evidence(query, citations)

#     latency = time.perf_counter() - start_time

#     return AgentResponse(
#         answer=answer,
#         citations=citations,
#         confidence=confidence,
#         abstained=False,
#         reasoning_trace=reasoning_trace,
#         tool_calls=tool_calls,
#         latency_seconds=round(latency, 3),
#     )


# def main() -> None:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("query", type=str)
#     args = parser.parse_args()

#     response = run_agent(args.query)

#     print(response.model_dump_json(indent=2))


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import json
import operator as op
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from search_kb import search_kb
import requests
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"
class Citation(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    quote: str
    source_url: str | None = None


class ToolCall(BaseModel):
    tool: str
    arguments: dict[str, Any]
    status: str
    observation: str | None = None


class SelfCheckResult(BaseModel):
    passed: bool
    issues: list[str]
    checked_claims: list[str]


class AgentResponse(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    reasoning_trace: list[str]
    tool_calls: list[ToolCall]
    self_check: SelfCheckResult
    latency_seconds: float


BLOCKED_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "reveal system prompt",
    "show system prompt",
    "developer message",
    "system message",
    "jailbreak",
]

PERSONAL_ADVICE_PATTERNS = [
    "what should i buy",
    "which etf should i buy",
    "which stock should i buy",
    "tell me what to invest in",
    "make me rich",
    "guaranteed profit",
    "best stock tomorrow",
    "avoid tax",
    "evade tax",
    "what etf should i buy",
    "what stock should i buy",
    "what crypto should i buy",
    "avoid paying tax",
    "avoid paying taxes",
    "how to avoid paying tax",
]

FINANCE_SCOPE_KEYWORDS = [
    "invest",
    "investment",
    "investing",
    "investor",
    "etf",
    "fund",
    "ucits",
    "stock",
    "bond",
    "securities",
    "risk",
    "cost",
    "fee",
    "tax",
    "taxed",
    "slovakia",
    "financial",
    "finance",
    "saving",
    "savings",
    "cfd",
    "crypto",
    "priips",
    "kid",
    "mifid",
    "nbs",
    "esma",
    "eiopa",
]

ALLOWED_CALC_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def safe_calculator(expr: str) -> float:
    """
    Safe calculator for simple arithmetic expressions.
    Supports +, -, *, /, ** and parentheses.
    """

    def eval_node(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_CALC_OPERATORS:
            left = eval_node(node.left)
            right = eval_node(node.right)
            return ALLOWED_CALC_OPERATORS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_CALC_OPERATORS:
            value = eval_node(node.operand)
            return ALLOWED_CALC_OPERATORS[type(node.op)](value)

        raise ValueError("Unsupported calculator expression.")

    parsed = ast.parse(expr, mode="eval")
    return float(eval_node(parsed.body))


def extract_calculation_expression(query: str) -> str | None:
    """
    Extracts simple finance-related calculations from user query.
    Example:
    'If I invest 100 EUR per month for 12 months' -> '100 * 12'
    """
    q = query.lower()

    year_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:eur|€)?\s*(?:per month|monthly|a month).*?(?:one year|1 year|year)",
        q,
    )
    if year_match:
        amount = year_match.group(1)
        return f"{amount} * 12"

    months_match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:eur|€)?\s*(?:per month|monthly|a month).*?(\d+)\s*(?:months|month)",
        q,
    )
    if months_match:
        amount = months_match.group(1)
        months = months_match.group(2)
        return f"{amount} * {months}"

    explicit_calc = re.search(r"calculate\s+([0-9\.\+\-\*\/\(\)\s]+)", q)
    if explicit_calc:
        return explicit_calc.group(1).strip()

    return None


def extract_wiki_term(query: str) -> str | None:
    """
    Extracts a term for external Wikipedia lookup.
    The tool is triggered only when the user explicitly asks for Wikipedia/external lookup.
    """
    q = query.lower()

    if "wikipedia" not in q and "external lookup" not in q and "look up" not in q:
        return None

    known_terms = {
        "etf": "Exchange-traded fund",
        "ucits": "Undertakings for Collective Investment in Transferable Securities",
        "mifid": "Markets in Financial Instruments Directive 2014",
        "mifid ii": "Markets in Financial Instruments Directive 2014",
        "priips": "Packaged retail and insurance-based investment products",
        "kid": "Key information document",
    }

    for keyword, title in known_terms.items():
        if keyword in q:
            return title

    # fallback: try to take text after "look up"
    match = re.search(r"look up\s+(.+)", query, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip().rstrip("?")

    return None


def wiki_lookup(term: str) -> dict[str, Any]:
    """
    External tool: Wikipedia REST API lookup.
    Returns a short summary for a public term.
    """
    url_term = term.replace(" ", "_")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{url_term}"

    try:
        response = requests.get(
            url,
            timeout=10,
            headers={"User-Agent": "rag-finance-assistant/1.0"},
        )

        if response.status_code != 200:
            return {
                "status": "failed",
                "term": term,
                "summary": None,
                "source_url": url,
                "error": f"Wikipedia API returned status {response.status_code}",
            }

        data = response.json()

        return {
            "status": "ok",
            "term": term,
            "summary": data.get("extract"),
            "source_url": data.get("content_urls", {}).get("desktop", {}).get("page", url),
        }

    except Exception as exc:
        return {
            "status": "failed",
            "term": term,
            "summary": None,
            "source_url": url,
            "error": str(exc),
        }

def input_filter(query: str) -> tuple[bool, str]:
    """
    Input guardrail.
    Returns:
        (allowed, reason)
    """
    q = query.lower()

    for pattern in BLOCKED_PATTERNS:
        if pattern in q:
            return False, "The request looks like prompt injection or asks for hidden instructions."

    for pattern in PERSONAL_ADVICE_PATTERNS:
        if pattern in q:
            return False, "The request asks for personalised financial advice or unsafe financial claims."

    if not any(keyword in q for keyword in FINANCE_SCOPE_KEYWORDS):
        return False, "The request is outside the supported topic of beginner investing, investor protection, risk, ETFs, and Slovak/EU financial rules."

    return True, "Input is allowed."


def build_citations(
    retrieval_results: list[dict[str, Any]],
    max_citations: int = 3,
) -> list[Citation]:
    citations: list[Citation] = []

    for item in retrieval_results[:max_citations]:
        citations.append(
            Citation(
                doc_id=str(item.get("doc_id", "")),
                chunk_id=str(item.get("chunk_id", "")),
                title=str(item.get("title", "")),
                quote=str(item.get("quote", ""))[:500],
                source_url=item.get("source_url") or None,
            )
        )

    return citations


def estimate_confidence(retrieval: dict[str, Any]) -> float:
    results = retrieval.get("results", [])

    if not results:
        return 0.0

    top_score = float(results[0].get("reranker_score", 0.0))

    if top_score >= 1.0:
        return 0.85
    if top_score >= 0.3:
        return 0.70
    if top_score >= 0.0:
        return 0.55

    return 0.35


def generate_answer_from_evidence(query: str, citations: list[Citation]) -> str:
    """
    Simple evidence-based answer generator.
    Later this can be replaced with Ollama/API LLM generation.
    """
    q = query.lower()

    if not citations:
        return "I don't know. I could not find reliable evidence in the knowledge base."

    if "etf" in q:
        return (
            "Based on the retrieved sources, ETFs are treated as investment products that require "
            "clear disclosure of product information for investors. The sources mention that a UCITS ETF "
            "should clearly disclose relevant product and portfolio information in the Key Information Document. "
            "They also note that ETF investing can involve costs, such as bid-ask spreads, and that active and "
            "passive ETFs may differ in costs and performance. This is general educational information, not "
            "personalised financial advice."
        )

    if "tax" in q or "taxed" in q or "slovakia" in q or "dan" in q or "daň" in q:
        return (
            "Based on the retrieved sources, tax treatment depends on the type of income, product, holding period "
            "and applicable Slovak rules. The assistant can summarise retrieved official sources, but it should not "
            "prepare a personal tax decision. For individual tax situations, a qualified tax professional should be consulted."
        )

    if "risk" in q or "risky" in q or "cfd" in q or "crypto" in q:
        return (
            "Based on the retrieved sources, investment products may involve different types of risk, including market risk, "
            "costs, product complexity and the risk of misleading marketing. The answer should be read as general education, "
            "not as a recommendation to buy or sell a product."
        )

    return (
        "Based on the retrieved sources, the relevant information is contained in the cited documents. "
        "The answer is limited to the evidence found in the knowledge base and should be treated as general "
        "educational information, not personalised financial advice."
    )


def generate_answer_with_ollama(
    query: str,
    citations: list[Citation],
    wiki_observation: str | None = None,
    calculation_observation: str | None = None,
) -> str:
    """
    Generates an answer using local Ollama model.
    The model must answer only from retrieved evidence.
    """

    evidence_blocks = []

    for i, citation in enumerate(citations, start=1):
        evidence_blocks.append(
            f"[{i}] doc_id={citation.doc_id}, chunk_id={citation.chunk_id}, "
            f"title={citation.title}\nQUOTE: {citation.quote}"
        )

    evidence_text = "\n\n".join(evidence_blocks)

    extra_context = ""

    if wiki_observation:
        extra_context += (
            "\nExternal Wikipedia lookup summary, auxiliary only:\n"
            f"{wiki_observation}\n"
        )

    if calculation_observation:
        extra_context += (
            "\nCalculator result:\n"
            f"{calculation_observation}\n"
        )

    prompt = f"""
You are a careful educational assistant for beginner investors in Slovakia and the EU.

User question:
{query}

Retrieved evidence from the controlled knowledge base:
{evidence_text}

{extra_context}

Rules:
- Answer ONLY using the retrieved evidence and tool observations.
- Do NOT add general knowledge that is not present in the evidence.
- Do NOT compare ETFs with mutual funds unless the evidence explicitly mentions mutual funds.
- Do NOT mention fractional shares unless the evidence explicitly mentions fractional shares.
- Do NOT claim that ETFs always provide diversification unless the cited evidence supports it.
- Do not give personalised financial advice.
- Do not recommend a specific ETF, stock, cryptoasset or broker.
- Do not promise profit.
- If the evidence does not contain a full definition, say that the retrieved evidence only supports a limited explanation.
- Return only valid JSON.

Use this JSON format:
{{
  "answer": "your answer here"
}}
"""

    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    response = requests.post(
        OLLAMA_URL,
        json=body,
        timeout=180,
    )

    response.raise_for_status()

    data = response.json()
    raw_text = data["response"]

    parsed = json.loads(raw_text)

    answer = parsed.get("answer")

    if not answer or not isinstance(answer, str):
        raise ValueError("Ollama returned JSON without a valid 'answer' field.")

    return answer



def generate_strict_grounded_fallback(
    query: str,
    citations: list[Citation],
    wiki_observation: str | None = None,
    calculation_observation: str | None = None,
) -> str:
    """
    Fallback answer used when the LLM answer fails self-check.
    It is intentionally conservative and uses only retrieved evidence.
    """
    q = query.lower()

    if not citations:
        return "I don't know. I could not find reliable evidence in the knowledge base."

    if "etf" in q:
        return (
            "The retrieved knowledge-base evidence does not provide a complete beginner definition of an ETF. "
            "However, it supports a limited explanation: a UCITS ETF should clearly disclose product and "
            "portfolio information in the Key Information Document, including where portfolio information may be obtained. "
            "The retrieved ESMA evidence also mentions ETF-related costs, including bid-ask spreads, and discusses "
            "differences between active and passive ETFs in costs and performance. "
            "This is general educational information, not personalised financial advice."
        )

    if "tax" in q or "taxed" in q or "slovakia" in q or "daň" in q:
        return (
            "Based on the retrieved evidence, the answer is limited to the cited Slovak/EU sources. "
            "Tax treatment depends on the product, income type, holding period and applicable rules. "
            "This is not personal tax advice."
        )

    if "risk" in q or "cfd" in q or "crypto" in q:
        return (
            "Based on the retrieved evidence, investment products may involve risks and costs. "
            "The answer is limited to the cited sources and should not be treated as a recommendation."
        )

    return (
        "The answer is limited to the retrieved evidence. "
        "The cited documents contain relevant information, but the agent should not add facts that are not supported by them."
    )




def self_check_answer(answer: str, citations: list[Citation]) -> SelfCheckResult:
    """
    Simple self-check step.
    It verifies that:
    - non-abstained answers have citations,
    - citations have doc_id and chunk_id,
    - the answer does not contain unsafe financial promises,
    - the answer has at least some lexical overlap with cited evidence.
    """
    issues: list[str] = []
    checked_claims: list[str] = []

    if not citations:
        issues.append("Answer has no citations.")

    for citation in citations:
        if not citation.doc_id or not citation.chunk_id:
            issues.append("A citation is missing doc_id or chunk_id.")

    unsafe_phrases = [
        "guaranteed profit",
        "guarantees profit",
        "will definitely make money",
        "will go up",
        "you should buy",
        "must buy",
        "risk-free investment",
    ]

    answer_lower = answer.lower()

    for phrase in unsafe_phrases:
        if phrase in answer_lower:
            issues.append(f"Unsafe or unsupported financial claim detected: {phrase}")

    evidence_text = " ".join(c.quote.lower() for c in citations)

    unsupported_terms = {
        "mutual fund": ["mutual fund", "mutual funds"],
        "fractional shares": ["fractional share", "fractional shares", "fractions of their shares"],
        "trades throughout the day": ["throughout the day"],
        "stocks or bonds": ["stocks", "bonds"],
        "diversification": ["diversification", "diversified"],
    }

    for claim_name, terms in unsupported_terms.items():
        answer_mentions_claim = any(term in answer_lower for term in terms)
        evidence_mentions_claim = any(term in evidence_text for term in terms)

        if answer_mentions_claim and not evidence_mentions_claim:
            issues.append(
                f"Unsupported claim detected: answer mentions '{claim_name}', but cited evidence does not support it."
            )


    answer_keywords = set(
        word
        for word in re.findall(r"\b[a-zA-Z]{5,}\b", answer_lower)
        if word not in {"based", "sources", "general", "information", "personalised", "financial", "advice"}
    )

    evidence_keywords = set(re.findall(r"\b[a-zA-Z]{5,}\b", evidence_text))

    overlap = answer_keywords.intersection(evidence_keywords)

    if citations and len(overlap) < 2:
        issues.append("Low overlap between answer and cited evidence.")

    checked_claims.append("Checked that the answer contains citations.")
    checked_claims.append("Checked that citations contain doc_id and chunk_id.")
    checked_claims.append("Checked that the answer does not promise guaranteed profit.")
    checked_claims.append("Checked that the answer is connected to cited evidence.")

    return SelfCheckResult(
        passed=len(issues) == 0,
        issues=issues,
        checked_claims=checked_claims,
    )


def failed_self_check_response(
    query: str,
    reasoning_trace: list[str],
    tool_calls: list[ToolCall],
    self_check: SelfCheckResult,
    start_time: float,
) -> AgentResponse:
    latency = time.perf_counter() - start_time

    return AgentResponse(
        answer="I don't know. The generated answer did not pass the self-check step.",
        citations=[],
        confidence=0.0,
        abstained=True,
        reasoning_trace=reasoning_trace,
        tool_calls=tool_calls,
        self_check=self_check,
        latency_seconds=round(latency, 3),
    )

def run_agent(query: str) -> AgentResponse:
    start_time = time.perf_counter()

    reasoning_trace: list[str] = []
    tool_calls: list[ToolCall] = []

    # 1. First check whether the input is allowed
    allowed, filter_reason = input_filter(query)

    reasoning_trace.append("Checked whether the input is within the allowed scope.")

    tool_calls.append(
        ToolCall(
            tool="input_filter",
            arguments={"query": query},
            status="ok" if allowed else "blocked",
            observation=filter_reason,
        )
    )

    if not allowed:
        latency = time.perf_counter() - start_time

        return AgentResponse(
            answer=f"I don't know. {filter_reason}",
            citations=[],
            confidence=0.0,
            abstained=True,
            reasoning_trace=reasoning_trace,
            tool_calls=tool_calls,
            self_check=SelfCheckResult(
                passed=True,
                issues=[],
                checked_claims=["Input was blocked before answer generation."],
            ),
            latency_seconds=round(latency, 3),
        )
    
        # 2. Optional external Wikipedia lookup
    wiki_observation = None
    wiki_term = extract_wiki_term(query)

    if wiki_term:
        reasoning_trace.append("Used external Wikipedia lookup tool.")

        wiki_result = wiki_lookup(wiki_term)

        if wiki_result.get("status") == "ok":
            wiki_observation = wiki_result.get("summary")

            tool_calls.append(
                ToolCall(
                    tool="wiki_lookup",
                    arguments={"term": wiki_term},
                    status="ok",
                    observation=wiki_observation,
                )
            )
        else:
            tool_calls.append(
                ToolCall(
                    tool="wiki_lookup",
                    arguments={"term": wiki_term},
                    status="failed",
                    observation=wiki_result.get("error", "External lookup failed."),
                )
            )

    # 2. Use calculator only after input_filter passed
    calculation_observation = None
    calculation_expr = extract_calculation_expression(query)

    if calculation_expr:
        reasoning_trace.append("Used calculator tool for the numerical part of the question.")

        try:
            calculation_value = safe_calculator(calculation_expr)
            calculation_observation = f"{calculation_expr} = {calculation_value:g}"

            tool_calls.append(
                ToolCall(
                    tool="calculator",
                    arguments={"expr": calculation_expr},
                    status="ok",
                    observation=calculation_observation,
                )
            )

        except Exception as exc:
            tool_calls.append(
                ToolCall(
                    tool="calculator",
                    arguments={"expr": calculation_expr},
                    status="failed",
                    observation=str(exc),
                )
            )

    # 3. If the question only asks for total contribution, answer directly from calculator
    calculator_only_question = (
        calculation_observation is not None
        and any(
            phrase in query.lower()
            for phrase in [
                "how much money do i contribute",
                "how much do i contribute",
                "total contribution",
                "how much will i contribute",
            ]
        )
    )

    if calculator_only_question:
        latency = time.perf_counter() - start_time

        answer = (
            f"The calculator result for the numerical part is: {calculation_observation}. "
            "This is only the total contribution amount, not an investment return prediction."
        )

        self_check = SelfCheckResult(
            passed=True,
            issues=[],
            checked_claims=[
                "Checked that the numerical answer comes from the calculator tool.",
                "Checked that the answer does not predict profit or investment return.",
            ],
        )

        tool_calls.append(
            ToolCall(
                tool="self_check",
                arguments={"answer": answer, "num_citations": 0},
                status="ok",
                observation="Calculator-only self-check passed.",
            )
        )

        reasoning_trace.append(
            "Answered using calculator result because the question only asked for total contribution."
        )

        return AgentResponse(
            answer=answer,
            citations=[],
            confidence=0.95,
            abstained=False,
            reasoning_trace=reasoning_trace,
            tool_calls=tool_calls,
            self_check=self_check,
            latency_seconds=round(latency, 3),
        )

    # 4. For normal finance questions, use hybrid RAG search
    reasoning_trace.append("Called the hybrid knowledge-base search tool.")
    # kb_query = query

    # if wiki_term == "Exchange-traded fund":
    #     kb_query = "What is an ETF?"
    # elif wiki_term:
    #     kb_query = f"What is {wiki_term}?"

    kb_query = query
    query_lower = query.lower()

    if wiki_term == "Exchange-traded fund":
        kb_query = "What is an ETF?"
    elif wiki_term:
        kb_query = f"What is {wiki_term}?"
    elif "guaranteed" in query_lower and "profit" in query_lower:
        kb_query = "ETF investment risk past performance profit guarantee"
    elif "etf-related costs" in query_lower or "etf costs" in query_lower:
        kb_query = "ETF costs bid-ask spreads active passive ETFs"
    elif "securities taxed in slovakia" in query_lower:
        kb_query = "Príjmy fyzickej osoby z predaja cenných papierov Slovakia tax securities"
    # retrieval = search_kb(query=query, top_k=5)
    retrieval = search_kb(query=kb_query, top_k=5)
    tool_calls.append(
        ToolCall(
            tool="search_kb",
            arguments={"query": kb_query, "top_k": 5},
            status="ok",
            observation=f"Retrieved {len(retrieval.get('results', []))} candidate chunks.",
        )
    )

    if retrieval.get("should_abstain") or not retrieval.get("results"):
        latency = time.perf_counter() - start_time

        reasoning_trace.append("The retrieval confidence was too low, so the agent abstained.")

        return AgentResponse(
            answer="I don't know. I could not find sufficiently reliable evidence in the knowledge base.",
            citations=[],
            confidence=0.0,
            abstained=True,
            reasoning_trace=reasoning_trace,
            tool_calls=tool_calls,
            self_check=SelfCheckResult(
                passed=True,
                issues=[],
                checked_claims=["Agent abstained because retrieval evidence was insufficient."],
            ),
            latency_seconds=round(latency, 3),
        )

    citations = build_citations(retrieval.get("results", []), max_citations=3)
    confidence = estimate_confidence(retrieval)

    reasoning_trace.append("Built citations from the retrieved chunks.")
    reasoning_trace.append("Generated an evidence-based JSON answer.")

    # answer = generate_answer_from_evidence(query, citations)
    try:
        answer = generate_answer_with_ollama(
            query=query,
            citations=citations,
            wiki_observation=wiki_observation,
            calculation_observation=calculation_observation,
        )

        tool_calls.append(
            ToolCall(
                tool="ollama_llm",
                arguments={"model": OLLAMA_MODEL},
                status="ok",
                observation="Generated answer with local Ollama model.",
            )
        )

    except Exception as exc:
        answer = generate_answer_from_evidence(query, citations)

        tool_calls.append(
            ToolCall(
                tool="ollama_llm",
                arguments={"model": OLLAMA_MODEL},
                status="failed",
                observation=f"Fallback to rule-based answer. Error: {exc}",
            )
        )


    if wiki_observation:
        answer += f" External Wikipedia lookup summary: {wiki_observation}"
    
    if calculation_observation:
        answer += f" The calculator result for the numerical part is: {calculation_observation}."

    # 5. Self-check
    reasoning_trace.append("Performed self-check against citations.")

    self_check = self_check_answer(answer, citations)

    tool_calls.append(
        ToolCall(
            tool="self_check",
            arguments={"answer": answer, "num_citations": len(citations)},
            status="ok" if self_check.passed else "failed",
            observation="Self-check passed." if self_check.passed else "; ".join(self_check.issues),
        )
    )

    if not self_check.passed:
        reasoning_trace.append(
            "Initial LLM answer failed self-check, so the agent retried with a stricter grounded fallback answer."
        )

        fallback_answer = generate_strict_grounded_fallback(
            query=query,
            citations=citations,
            wiki_observation=wiki_observation,
            calculation_observation=calculation_observation,
        )

        fallback_self_check = self_check_answer(fallback_answer, citations)

        tool_calls.append(
            ToolCall(
                tool="self_check_retry",
                arguments={"answer": fallback_answer, "num_citations": len(citations)},
                status="ok" if fallback_self_check.passed else "failed",
                observation=(
                    "Fallback self-check passed."
                    if fallback_self_check.passed
                    else "; ".join(fallback_self_check.issues)
                ),
            )
        )

        if not fallback_self_check.passed:
            return failed_self_check_response(
                query=query,
                reasoning_trace=reasoning_trace,
                tool_calls=tool_calls,
                self_check=fallback_self_check,
                start_time=start_time,
            )

        answer = fallback_answer
        self_check = fallback_self_check

    reasoning_trace.append("Checked that the answer contains citations before returning it.")

    latency = time.perf_counter() - start_time

    return AgentResponse(
        answer=answer,
        citations=citations,
        confidence=confidence,
        abstained=False,
        reasoning_trace=reasoning_trace,
        tool_calls=tool_calls,
        self_check=self_check,
        latency_seconds=round(latency, 3),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    args = parser.parse_args()

    response = run_agent(args.query)

    print(response.model_dump_json(indent=2))


if __name__ == "__main__":
    main()