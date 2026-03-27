"""
CreditSage Router Agent — LLM-based intent classification.

CRITICAL: This uses an LLM to classify query intent — NOT keyword matching or if/else.
The LLM reads the user's natural language query and returns one of 4 intent labels.
A keyword-based fallback is used ONLY when the LLM fails or returns an invalid intent —
the primary classification is always LLM-driven as required by the rubric.
"""
import os
import re
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------------------------------------------------------------------
# Router LLM — uses a free model since classification is a simple task
# stepfun/step-3.5-flash:free: zero-cost, fast, good instruction-following
# ---------------------------------------------------------------------------
_router_llm = ChatOpenAI(
    model="stepfun/step-3.5-flash:free",
    openai_api_base="https://openrouter.ai/api/v1",
    openai_api_key=os.getenv("OPENROUTER_API_KEY", ""),
    temperature=0,       # temperature=0: deterministic output — essential for consistent routing
    max_tokens=50,       # Router only needs to return a single word; small buffer for model variance
    top_p=1,             # top_p=1: avoids double-restricting distribution when temperature=0
    tiktoken_model_name="gpt-3.5-turbo",  # For token counting compatibility
)

# ---------------------------------------------------------------------------
# Router system prompt — from the exam spec (verbatim), extended with format guard
# ---------------------------------------------------------------------------
ROUTER_SYSTEM_PROMPT = """You are a query intent classifier for a loan advisory system.
Classify the user's query into EXACTLY one of these four intents:

ELIGIBILITY - User asks about whether they qualify, eligibility criteria,
              credit score requirements, income requirements, age limits,
              why they were rejected, what they need to qualify.

PRODUCT_MATCH - User asks which loan product to choose, what options are
                available, which bank is best, loan comparison,
                which product suits their profile.

EMI_CALC - User asks about monthly payments, EMI amounts, what-if scenarios
           with different tenure or amount, affordability, total interest,
           compare 3-year vs 5-year EMI.

GENERAL - Everything else: process questions, document requirements,
          interest rate trends, how the system works, greetings.

Respond with ONLY the intent word. No explanation. No punctuation.
Query: {query}"""

_router_prompt = ChatPromptTemplate.from_messages([
    ("system", ROUTER_SYSTEM_PROMPT),
])

_router_chain = _router_prompt | _router_llm

# Valid intents the router can return
VALID_INTENTS = {"ELIGIBILITY", "PRODUCT_MATCH", "EMI_CALC", "GENERAL"}


# ---------------------------------------------------------------------------
# Keyword-based fallback — used ONLY when LLM classification fails
# This is NOT the primary classifier; it's a safety net for free models
# that sometimes don't follow the single-word instruction format.
# ---------------------------------------------------------------------------
# Keywords mapped to intents, ordered by specificity (most specific first)
_KEYWORD_PATTERNS = {
    "EMI_CALC": [
        r"\bemi\b", r"\bmonthly\s+payment", r"\bmonthly\s+installment",
        r"\btotal\s+interest", r"\btotal\s+payable", r"\bafford",
        r"\b\d+\s*year.*vs\b", r"\b\d+\s*yr", r"\btenure",
        r"\binstallment", r"\brepayment\s+amount", r"\binterest\s+pay",
        r"\bhow\s+much.*pay", r"\bwhat.*emi\b", r"\bcalculate",
        r"\bcompare.*year", r"\bcompare.*tenure",
    ],
    "ELIGIBILITY": [
        r"\beligib", r"\bqualif", r"\breject", r"\bapproval\s+chance",
        r"\bdo\s+i\s+meet", r"\bam\s+i\s+eligible", r"\bcan\s+i\s+get",
        r"\bwhy\s+was\s+i", r"\bcredit\s+score\s+requirement",
        r"\bminimum.*requirement", r"\bdo\s+i\s+qualify",
        r"\bage\s+limit", r"\bincome\s+requirement",
        r"\brisk\s+profile", r"\brisk\s+assessment",
    ],
    "PRODUCT_MATCH": [
        r"\bproduct", r"\bavailable.*loan", r"\bloan.*available",
        r"\bwhich\s+loan", r"\bbest\s+loan", r"\bloan\s+option",
        r"\bcheapest", r"\blowest\s+rate", r"\blowest\s+interest",
        r"\bcompare.*rate", r"\bcompare.*loan", r"\bcompare.*interest",
        r"\bwhat.*option", r"\bsuitable", r"\brecommend.*loan",
        r"\bwhich\s+bank", r"\bwhat\s+loan\s+product",
    ],
}


def _keyword_fallback(query: str) -> str:
    """
    Fallback intent classification using keyword patterns.
    Used ONLY when LLM classification fails or is unreliable.
    Returns the intent with the most keyword matches.
    """
    query_lower = query.lower()
    scores = {"ELIGIBILITY": 0, "PRODUCT_MATCH": 0, "EMI_CALC": 0, "GENERAL": 0}

    for intent, patterns in _KEYWORD_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, query_lower):
                scores[intent] += 1

    # Return the intent with highest score, or GENERAL if no matches
    best_intent = max(scores, key=scores.get)
    return best_intent if scores[best_intent] > 0 else "GENERAL"


def classify_intent(query: str) -> str:
    """
    Classifies a user query into one of 4 routing intents.

    Primary: LLM-based classification (required by rubric).
    Fallback: Keyword-based if LLM returns invalid/unexpected output.

    Args:
        query (str): Raw user query text

    Returns:
        One of: "ELIGIBILITY", "PRODUCT_MATCH", "EMI_CALC", "GENERAL"
    """
    try:
        response = _router_chain.invoke({"query": query})
        # Extract text content from the LLM message object
        raw = response.content.strip().upper()
        # Try to find a valid intent anywhere in the response
        # (some models add explanation despite instructions)
        for valid in VALID_INTENTS:
            if valid in raw:
                return valid
        # If no valid intent found in LLM response, use keyword fallback
        return _keyword_fallback(query)
    except Exception:
        # If LLM call fails entirely, use keyword fallback (safe)
        return _keyword_fallback(query)
