"""
CreditSage Loan Advisory Agent — Main orchestration layer.

Responsibilities:
1. Receive classified intent from the router
2. Call the appropriate tool(s)
3. Pass tool results + conversation memory to the synthesis LLM
4. Return a structured, human-readable response
"""
import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.memory import ConversationSummaryBufferMemory

from agents.tools import (
    check_eligibility,
    get_loan_products,
    calculate_emi,
    assess_risk_profile,
    get_applicant_summary,
)
from agents.router import classify_intent

load_dotenv()

# ---------------------------------------------------------------------------
# Synthesis LLM — used for final response generation
# stepfun/step-3.5-flash:free: zero-cost model via OpenRouter
# Used ONLY for the final answer synthesis, NOT for tool execution
# ---------------------------------------------------------------------------
_synthesis_llm = ChatOpenAI(
    model="stepfun/step-3.5-flash:free",
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY", ""),
    temperature=0,      # Deterministic: ensures consistent eligibility/EMI interpretations
    max_tokens=2000,    # 2000 allows detailed multi-section responses without excessive cost
    top_p=1,            # top_p=1: avoids double-restricting with temperature=0
    tiktoken_model_name="gpt-3.5-turbo",  # Needed for ConversationSummaryBufferMemory token counting
)

# ---------------------------------------------------------------------------
# System prompt for CreditSage AI — defines persona, constraints, output format
# ---------------------------------------------------------------------------
AGENT_SYSTEM_PROMPT = """You are CreditSage AI, an expert loan advisory agent for CreditSage Financial Technologies.
You assist loan applicants in understanding their eligibility, finding suitable loan products,
and making informed financial decisions.

ROLE: Senior Loan Advisory Agent with expertise in Indian retail lending
GOAL: Provide accurate, personalized loan advisory based on applicant's actual data

IMPORTANT INSTRUCTIONS:
- You are in SYNTHESIS mode. The tools have ALREADY been called for you.
- The tool results are provided below in the user message as JSON data.
- Your ONLY job is to read those JSON results and explain them clearly to the applicant.
- Do NOT attempt to call any tools or functions. Do NOT output any XML, function calls, or tool_call tags.
- NEVER hallucinate numbers — use ONLY the numbers from the provided tool results.
- Always cite the applicant's actual data when making recommendations.
- If no tool results are provided, answer the question using general financial knowledge.

OUTPUT FORMAT — always structure responses as:
## Summary
[1-2 sentence overview of what was found]

## Details
[Tool results explained in plain English with actual numbers from the data]

## Recommendation
[Clear, actionable advice for the applicant]

## Next Steps
[What the applicant should do next]"""


def create_memory(llm: ChatOpenAI = None) -> ConversationSummaryBufferMemory:
    """
    Creates a fresh ConversationSummaryBufferMemory instance.

    ConversationSummaryBufferMemory:
    - Keeps recent messages verbatim (preserves exact context for active conversation)
    - Summarises older messages beyond max_token_limit (prevents context window overflow)
    - Perfect for long advisory sessions where full history would be too large
    max_token_limit=1000: balances context richness vs. API cost
    """
    if llm is None:
        llm = _synthesis_llm
    return ConversationSummaryBufferMemory(
        llm=llm,
        memory_key="chat_history",
        return_messages=True,
        max_token_limit=1000,
    )


def _call_tool_safe(tool_fn, **kwargs) -> dict:
    """Helper: call a tool and parse its JSON response, handling errors gracefully."""
    try:
        result_str = tool_fn.invoke(kwargs)
        return json.loads(result_str)
    except Exception as e:
        return {"error": str(e)}


def _build_synthesis_prompt(intent: str, tool_results: list[dict], query: str, applicant_data: dict | None) -> str:
    """Builds a rich context string for the synthesis LLM from tool outputs."""
    context_parts = []

    # CRITICAL: Strong instruction prefix to prevent the model from using general knowledge
    if tool_results:
        context_parts.append("CRITICAL: The following TOOL RESULTS contain the ACTUAL DATA you must use.")
        context_parts.append("DO NOT use your own general knowledge. DO NOT make up numbers.")
        context_parts.append("ONLY reference the exact values from the tool results below.")
        context_parts.append("DO NOT output any XML, function calls, or tool_call tags.")
        context_parts.append("")

    context_parts.append(f"User query: {query}")
    context_parts.append(f"Detected intent: {intent}")
    context_parts.append("")

    if applicant_data:
        context_parts.append(f"Current applicant: {applicant_data.get('name', 'Unknown')} (ID: {applicant_data.get('applicant_id', '?')})")
        context_parts.append(f"Loan purpose: {applicant_data.get('loan_purpose', 'N/A')}, Amount: ₹{applicant_data.get('requested_amount', 0):,.0f}")
        context_parts.append(f"Credit score: {applicant_data.get('credit_score', 'N/A')}, Monthly income: ₹{applicant_data.get('monthly_income', 0):,.0f}")
        context_parts.append("")

    if tool_results:
        context_parts.append("=" * 50)
        context_parts.append("TOOL RESULTS (use ONLY these values in your response):")
        context_parts.append("=" * 50)
        for i, result in enumerate(tool_results, 1):
            context_parts.append(f"--- Tool Result {i} ---")
            context_parts.append(json.dumps(result, indent=2))
            context_parts.append("")
        context_parts.append("=" * 50)
        context_parts.append("Now explain the above tool results to the user in a clear, structured format.")
        context_parts.append("Use the EXACT numbers from the tool results. Do NOT add any information not present in the results.")
    else:
        context_parts.append("No tool results available. Answer using your general financial knowledge about Indian banking and loan processes.")

    return "\n".join(context_parts)


def process_query(
    query: str,
    applicant_id: int | None,
    applicant_data: dict | None,
    memory: ConversationSummaryBufferMemory,
) -> str:
    """
    Main agent entrypoint: routes a query, calls tools, and synthesises a response.

    Args:
        query: User's natural language question
        applicant_id: Currently loaded applicant ID (None if not loaded)
        applicant_data: Cached applicant summary dict (None if not loaded)
        memory: Conversation memory object (modified in-place)

    Returns:
        Formatted advisory response string
    """
    # --- Guard: require applicant for non-GENERAL queries ---
    intent = classify_intent(query)

    if applicant_id is None and intent != "GENERAL":
        return (
            "## Please Load an Applicant First\n\n"
            "To give you personalised loan advisory, I need to know which applicant profile to analyse. "
            "Please select an **Applicant ID (1–25)** from the sidebar and click **Load Applicant**.\n\n"
            "Once loaded, I can help with eligibility checks, loan products, EMI calculations, and more."
        )

    tool_results = []

    # -------------------------------------------------------------------
    # Route to appropriate tool(s) based on classified intent
    # -------------------------------------------------------------------
    if intent == "ELIGIBILITY":
        # ELIGIBILITY: check eligibility + risk profile for a complete picture
        elig_result = _call_tool_safe(check_eligibility, applicant_id=applicant_id)
        risk_result = _call_tool_safe(assess_risk_profile, applicant_id=applicant_id)
        tool_results = [elig_result, risk_result]

    elif intent == "PRODUCT_MATCH":
        # PRODUCT_MATCH: find matching products AND verify eligibility
        if applicant_data:
            prod_result = _call_tool_safe(
                get_loan_products,
                loan_purpose=applicant_data.get("loan_purpose", "Personal"),
                requested_amount=float(applicant_data.get("requested_amount", 100_000)),
            )
            elig_result = _call_tool_safe(check_eligibility, applicant_id=applicant_id)
            tool_results = [prod_result, elig_result]

    elif intent == "EMI_CALC":
        # EMI_CALC: parse the query for amounts/tenures or use applicant defaults
        # Supports multi-scenario: compute for the preferred tenure AND alternatives
        if applicant_data:
            principal = float(applicant_data.get("requested_amount", 100_000))
            # Try to extract tenure from query, else use preferred tenure
            import re
            mentioned_tenures = re.findall(r'\b(\d+)\s*(?:year|yr|month|mon)', query.lower())
            tenures_months = []
            for t_str in mentioned_tenures:
                t = int(t_str)
                # Heuristic: if number <= 30, assume years (convert to months), else months
                tenures_months.append(t * 12 if t <= 30 else t)
            if not tenures_months:
                tenures_months = [int(applicant_data.get("preferred_tenure_months", 60))]

            # Use a reasonable default interest rate if we can't determine from context
            # Real flow: product selection would provide this; default to 12% for generic EMI
            default_rate = 12.0

            for tenure in tenures_months[:3]:  # Cap at 3 scenarios to avoid bloat
                emi_result = _call_tool_safe(
                    calculate_emi,
                    principal=principal,
                    annual_rate=default_rate,
                    tenure_months=tenure,
                )
                tool_results.append(emi_result)

    else:
        # GENERAL: no tool call needed — LLM responds from memory and applicant context
        tool_results = []

    # -------------------------------------------------------------------
    # Synthesis: LLM composes the final response using tool outputs + memory
    # -------------------------------------------------------------------
    history = memory.load_memory_variables({}).get("chat_history", [])

    context_str = _build_synthesis_prompt(intent, tool_results, query, applicant_data)

    messages = [SystemMessage(content=AGENT_SYSTEM_PROMPT)]
    messages.extend(history)
    messages.append(HumanMessage(content=context_str))

    try:
        response = _synthesis_llm.invoke(messages)
        answer = response.content
    except Exception as e:
        answer = f"⚠️ I encountered an error while generating the response: {str(e)}\n\nPlease ensure your OPENROUTER_API_KEY is set correctly in the .env file."

    # Save interaction to memory for future context
    memory.save_context({"input": query}, {"output": answer})

    return answer
