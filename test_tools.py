"""Quick sanity test for all 5 tools — run from project root."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from agents.tools import check_eligibility, calculate_emi, get_loan_products, assess_risk_profile, get_applicant_summary
import json

print("=== Testing all 5 tools ===\n")

# Tool 3: EMI — purely mathematical, no LLM
r = json.loads(calculate_emi.invoke({"principal": 500000, "annual_rate": 13.5, "tenure_months": 60}))
print(f"[TOOL 3 calculate_emi] EMI={r['emi']}  total_interest={r['total_interest']}")
assert "emi" in r and r["emi"] > 0

# Tool 5: summary
r2 = json.loads(get_applicant_summary.invoke({"applicant_id": 1}))
print(f"[TOOL 5 get_applicant_summary] Applicant 1: {r2['name']}, Income={r2['monthly_income']}")
assert r2["name"] == "Arjun Sharma"

# Tool 1: eligibility
r3 = json.loads(check_eligibility.invoke({"applicant_id": 9}))
print(f"[TOOL 1 check_eligibility] ID9 eligible={r3['eligible']}, reason={r3['reason'][:70]}")
assert "eligible" in r3

# Tool 4: risk
r4 = json.loads(assess_risk_profile.invoke({"applicant_id": 9}))
print(f"[TOOL 4 assess_risk_profile] ID9 risk_tier={r4['risk_tier']}")
assert r4["risk_tier"] in ("Low", "Medium", "High")

# Tool 2: products
r5 = json.loads(get_loan_products.invoke({"loan_purpose": "Personal", "requested_amount": 500000}))
print(f"[TOOL 2 get_loan_products] count={r5['count']}, first={r5['products'][0]['name']}")
assert r5["count"] > 0

# Edge case: invalid ID
r6 = json.loads(check_eligibility.invoke({"applicant_id": 99}))
print(f"[EDGE CASE bad ID] error={r6.get('error','')}")
assert "error" in r6

print("\n=== ALL 5 TOOLS PASSED ===")
