"""Compute expected eligibility and EMI results - writes to file."""
import sys, os, json
os.chdir(r"c:\Users\koshi\mid term exam\creditsage-agent")
sys.path.insert(0, ".")
from agents.tools import check_eligibility, calculate_emi, assess_risk_profile

lines = []

lines.append("=== ELIGIBILITY FOR ALL 25 ===")
for i in range(1, 26):
    r = json.loads(check_eligibility.invoke({"applicant_id": i}))
    status = "ELIGIBLE" if r.get("eligible") else "NOT ELIGIBLE"
    failed = r.get("failed_criteria", [])
    name = r.get("applicant_name", "?")
    purpose = r.get("loan_purpose", "?")
    score = r.get("credit_score", "?")
    income = r.get("monthly_income", 0)
    age = r.get("age", "?")
    failed_short = "; ".join([f.split(" is ")[0] for f in failed]) if failed else "ALL PASS"
    lines.append("ID %2d | %-20s | %s | age=%s score=%s income=%.0f purpose=%-8s | %s" % (
        i, name, status, age, score, income, purpose, failed_short))

lines.append("")
lines.append("=== EMI TEST CASES ===")
tests = [
    (500000, 13.5, 60),    (500000, 13.5, 36),
    (3500000, 8.5, 240),   (3500000, 8.5, 120),
    (800000, 10.5, 84),    (800000, 10.5, 48),
    (350000, 12.0, 24),    (200000, 13.5, 12),
]
for p, rate, t in tests:
    r = json.loads(calculate_emi.invoke({"principal": p, "annual_rate": rate, "tenure_months": t}))
    lines.append("P=%d rate=%.1f%% tenure=%dmo => EMI=%.2f interest=%.2f payable=%.2f" % (
        p, rate, t, r["emi"], r["total_interest"], r["total_payable"]))

lines.append("")
lines.append("=== RISK PROFILES ===")
for i in range(1, 26):
    r = json.loads(assess_risk_profile.invoke({"applicant_id": i}))
    bd = r["score_breakdown"]
    lines.append("ID %2d | tier=%-6s | credit_risk=%-6s dti_risk=%-6s lti_risk=%-6s emp_risk=%-6s" % (
        i, r["risk_tier"],
        bd["credit_score_risk"]["risk"],
        bd["debt_to_income_risk"]["risk"],
        bd["loan_to_income_risk"]["risk"],
        bd["employment_stability_risk"]["risk"]))

output = "\n".join(lines)
with open("test_results.txt", "w", encoding="utf-8") as f:
    f.write(output)
print("DONE - wrote test_results.txt")
