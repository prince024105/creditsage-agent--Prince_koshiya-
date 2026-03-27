"""Test router classification for the 10 sample queries."""
import sys, os
os.chdir(r"c:\Users\koshi\mid term exam\creditsage-agent")
sys.path.insert(0, ".")
from agents.router import classify_intent, _keyword_fallback

queries = [
    ("Am I eligible for this loan?", "ELIGIBILITY"),
    ("What loan products are available for me?", "PRODUCT_MATCH"),
    ("What would my EMI be for 5 years vs 7 years?", "EMI_CALC"),
    ("What documents do I need to apply?", "GENERAL"),
    ("Why was my application rejected?", "ELIGIBILITY"),
    ("Compare the interest rates of available loans", "PRODUCT_MATCH"),
    ("How much total interest will I pay?", "EMI_CALC"),
    ("Hello, how does this system work?", "GENERAL"),
    ("Do I meet the minimum credit score requirement?", "ELIGIBILITY"),
    ("What is the cheapest loan option for me?", "PRODUCT_MATCH"),
]

print("=== KEYWORD FALLBACK TEST (instant, no LLM) ===")
correct_kw = 0
for q, expected in queries:
    result = _keyword_fallback(q)
    match = "OK" if result == expected else "MISS"
    if result == expected:
        correct_kw += 1
    print("  [%s] %-50s => %-15s (expected: %s)" % (match, q, result, expected))
print("Keyword score: %d/10" % correct_kw)

print()
print("=== FULL ROUTER (LLM + fallback) ===")
correct_full = 0
for q, expected in queries:
    result = classify_intent(q)
    match = "OK" if result == expected else "MISS"
    if result == expected:
        correct_full += 1
    print("  [%s] %-50s => %-15s (expected: %s)" % (match, q, result, expected))
print("Full router score: %d/10" % correct_full)
