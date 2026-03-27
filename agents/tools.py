"""
CreditSage Loan Advisory Agent — Tool Layer
All 5 tool functions the LLM can call.
CSV is loaded once at module level for efficiency — avoids repeated I/O on every tool call.
"""
import json
import pandas as pd
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Load dataset once at module level
# ---------------------------------------------------------------------------
# Using relative path — NEVER hardcode absolute paths (eval machine will differ)
df = pd.read_csv("creditsage_loan_applications.csv")

# ---------------------------------------------------------------------------
# Hardcoded loan products catalogue (3–4 products per category)
# Real lenders have fixed product tiers; we mimic that structure here.
# ---------------------------------------------------------------------------
LOAN_PRODUCTS = {
    "personal": [
        {
            "name": "QuickCash Personal Loan",
            "interest_rate": 13.5,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.5,
            "min_amount": 50_000,
            "max_amount": 1_500_000,
        },
        {
            "name": "FlexPay Loan",
            "interest_rate": 15.0,
            "max_tenure_months": 48,
            "processing_fee_pct": 1.0,
            "min_amount": 10_000,
            "max_amount": 800_000,
        },
        {
            "name": "SalariedPro Loan",
            "interest_rate": 11.9,
            "max_tenure_months": 72,
            "processing_fee_pct": 2.0,
            "min_amount": 100_000,
            "max_amount": 2_000_000,
        },
    ],
    "home": [
        {
            "name": "HomeFirst Loan",
            "interest_rate": 8.5,
            "max_tenure_months": 240,
            "processing_fee_pct": 0.5,
            "min_amount": 500_000,
            "max_amount": 50_000_000,
        },
        {
            "name": "SmartHome Loan",
            "interest_rate": 9.0,
            "max_tenure_months": 300,
            "processing_fee_pct": 0.75,
            "min_amount": 1_000_000,
            "max_amount": 100_000_000,
        },
        {
            "name": "HomeSaver Loan",
            "interest_rate": 8.75,
            "max_tenure_months": 180,
            "processing_fee_pct": 1.0,
            "min_amount": 300_000,
            "max_amount": 30_000_000,
        },
    ],
    "vehicle": [
        {
            "name": "AutoDrive Loan",
            "interest_rate": 10.5,
            "max_tenure_months": 84,
            "processing_fee_pct": 1.0,
            "min_amount": 100_000,
            "max_amount": 3_000_000,
        },
        {
            "name": "VehiclePlus",
            "interest_rate": 11.0,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.25,
            "min_amount": 50_000,
            "max_amount": 2_000_000,
        },
        {
            "name": "TwoWheeler Easy",
            "interest_rate": 12.0,
            "max_tenure_months": 48,
            "processing_fee_pct": 1.0,
            "min_amount": 30_000,
            "max_amount": 500_000,
        },
    ],
    "business": [
        {
            "name": "BizGrow Loan",
            "interest_rate": 14.0,
            "max_tenure_months": 84,
            "processing_fee_pct": 2.0,
            "min_amount": 200_000,
            "max_amount": 10_000_000,
        },
        {
            "name": "MSME Boost",
            "interest_rate": 12.5,
            "max_tenure_months": 120,
            "processing_fee_pct": 1.5,
            "min_amount": 500_000,
            "max_amount": 20_000_000,
        },
        {
            "name": "StartupFund Loan",
            "interest_rate": 13.0,
            "max_tenure_months": 60,
            "processing_fee_pct": 2.5,
            "min_amount": 100_000,
            "max_amount": 5_000_000,
        },
    ],
}

# Credit score floors by loan type (CIBIL-based thresholds used by Indian lenders)
CREDIT_SCORE_FLOOR = {
    # Personal: >=650 — unsecured but smaller amounts, standard CIBIL benchmark
    "personal": 650,
    # Home: >=700 — large ticket size, long tenure (20-30yr), lender needs strong credit history
    "home": 700,
    # Vehicle: >=650 — secured by vehicle collateral, so same floor as personal is acceptable
    "vehicle": 650,
    # Business: >=700 — business income is variable; lenders need confidence in repayment capacity
    "business": 700,
}

# Minimum monthly income floors (INR) by loan type
INCOME_FLOOR = {
    # Personal: >=25000 — minimum to service a personal loan EMI alongside living expenses
    "personal": 25_000,
    # Home: >=50000 — home loans are large; need substantial income for 30-40% EMI-to-income ratio
    "home": 50_000,
    # Vehicle: >=30000 — mid-range; vehicle is both collateral and depreciating asset
    "vehicle": 30_000,
    # Business: >=40000 — business owners need buffer for revenue fluctuations
    "business": 40_000,
}


# ===========================================================================
# TOOL 1: check_eligibility
# ===========================================================================
@tool
def check_eligibility(applicant_id: int) -> str:
    """
    Checks whether a loan applicant meets CreditSage's minimum eligibility criteria.

    Use this tool when:
    - User asks if they qualify or are eligible for a loan
    - User asks why they were rejected
    - User wants to know what criteria they meet or fail
    - User asks about credit score or income requirements

    Do NOT use this for EMI calculations or product recommendations.

    Args:
        applicant_id (int): Applicant's unique ID (1–25)

    Returns:
        JSON string with keys:
        - eligible (bool): Whether the applicant passes ALL criteria
        - reason (str): Human-readable summary
        - failed_criteria (list): List of specific criteria the applicant failed
        - applicant_name (str): Name for personalised responses
    """
    try:
        # Validate applicant_id range — IDs outside 1-25 are invalid
        row = df[df["applicant_id"] == applicant_id]
        if row.empty:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found. Valid range: 1–25."})

        row = row.iloc[0]
        failed = []

        # --- Age check ---
        # RBI mandate: borrowers must be 21–60 years old at loan sanction
        age = int(row["age"])
        if not (21 <= age <= 60):
            failed.append(f"Age {age} is outside the eligible range of 21–60 years")

        # --- Loan type normalisation ---
        loan_purpose = str(row["loan_purpose"]).strip().lower()

        # --- Credit score check ---
        credit_score = int(row["credit_score"])
        floor = CREDIT_SCORE_FLOOR.get(loan_purpose, 650)
        if credit_score < floor:
            failed.append(
                f"Credit score {credit_score} is below the minimum {floor} required for a {loan_purpose.capitalize()} loan"
            )

        # --- Monthly income check ---
        monthly_income = float(row["monthly_income"])
        income_min = INCOME_FLOOR.get(loan_purpose, 25_000)
        if monthly_income < income_min:
            failed.append(
                f"Monthly income ₹{monthly_income:,.0f} is below the minimum ₹{income_min:,.0f} required for a {loan_purpose.capitalize()} loan"
            )

        eligible = len(failed) == 0
        reason = (
            f"{row['name']} meets all eligibility criteria for a {loan_purpose.capitalize()} loan."
            if eligible
            else f"{row['name']} does not meet {len(failed)} eligibility criterion/criteria: {'; '.join(failed)}."
        )

        return json.dumps({
            "eligible": eligible,
            "reason": reason,
            "failed_criteria": failed,
            "applicant_name": str(row["name"]),
            "loan_purpose": loan_purpose.capitalize(),
            "credit_score": credit_score,
            "monthly_income": monthly_income,
            "age": age,
        })

    except Exception as e:
        return json.dumps({"error": f"check_eligibility failed: {str(e)}"})


# ===========================================================================
# TOOL 2: get_loan_products
# ===========================================================================
@tool
def get_loan_products(loan_purpose: str, requested_amount: float) -> str:
    """
    Returns up to 3 matching loan products for a given loan purpose and amount.

    Use this tool when:
    - User asks which loan product to choose
    - User wants to see available options or compare products
    - User asks which bank or product suits their profile best

    Do NOT use this for eligibility checks or EMI calculations.

    Args:
        loan_purpose (str): Type of loan — "Personal", "Home", "Vehicle", or "Business" (case-insensitive)
        requested_amount (float): Loan amount requested in INR

    Returns:
        JSON string with keys:
        - products (list): Up to 3 matching products with name, interest_rate, max_tenure_months, processing_fee_pct
        - count (int): Number of matching products found
        - loan_purpose (str): Normalised loan purpose used for matching
    """
    try:
        purpose_key = loan_purpose.strip().lower()

        if purpose_key not in LOAN_PRODUCTS:
            return json.dumps({
                "error": f"Unknown loan purpose '{loan_purpose}'. Valid options: Personal, Home, Vehicle, Business"
            })

        # Filter products by amount range — applicant must fall within min-max band
        matching = [
            p for p in LOAN_PRODUCTS[purpose_key]
            if p["min_amount"] <= requested_amount <= p["max_amount"]
        ]

        # If no products match the amount range, return all products with a note
        if not matching:
            matching = LOAN_PRODUCTS[purpose_key]
            note = f"No products perfectly match ₹{requested_amount:,.0f}; showing all {purpose_key} products."
        else:
            note = None

        # Return top 3
        top_products = matching[:3]
        result_products = [
            {
                "name": p["name"],
                "interest_rate_pa": p["interest_rate"],
                "max_tenure_months": p["max_tenure_months"],
                "processing_fee_pct": p["processing_fee_pct"],
                "min_amount": p["min_amount"],
                "max_amount": p["max_amount"],
            }
            for p in top_products
        ]

        response = {
            "products": result_products,
            "count": len(result_products),
            "loan_purpose": purpose_key.capitalize(),
        }
        if note:
            response["note"] = note

        return json.dumps(response)

    except Exception as e:
        return json.dumps({"error": f"get_loan_products failed: {str(e)}"})


# ===========================================================================
# TOOL 3: calculate_emi
# ===========================================================================
@tool
def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> str:
    """
    Calculates the monthly EMI using the standard reducing-balance formula.

    Use this tool when:
    - User asks about monthly payment amounts
    - User wants to run what-if scenarios (different tenure or amount)
    - User asks how much total interest they will pay
    - User wants to compare 3-year vs 5-year EMI

    NEVER calculate EMI mentally — always use this tool for accuracy.

    Args:
        principal (float): Loan principal amount in INR
        annual_rate (float): Annual interest rate as a percentage (e.g., 13.5 for 13.5% p.a.)
        tenure_months (int): Repayment tenure in months

    Returns:
        JSON string with keys:
        - emi (float): Monthly EMI amount in INR (rounded to 2 decimal places)
        - total_payable (float): Total amount payable over the full tenure
        - total_interest (float): Total interest paid
        - principal (float): Original loan amount
        - annual_rate (float): Annual interest rate used
        - tenure_months (int): Tenure used
    """
    try:
        if principal <= 0:
            return json.dumps({"error": "Principal must be greater than 0"})
        if tenure_months <= 0:
            return json.dumps({"error": "Tenure must be at least 1 month"})
        if annual_rate < 0:
            return json.dumps({"error": "Annual rate cannot be negative"})

        # Edge case: 0% interest rate — pure principal amortisation
        if annual_rate == 0:
            emi = round(principal / tenure_months, 2)
            total_payable = round(emi * tenure_months, 2)
            return json.dumps({
                "emi": emi,
                "total_payable": total_payable,
                "total_interest": 0.0,
                "principal": round(principal, 2),
                "annual_rate": annual_rate,
                "tenure_months": tenure_months,
            })

        # Standard reducing balance formula:
        # r = monthly interest rate
        # EMI = P * r * (1+r)^n / ((1+r)^n - 1)
        r = annual_rate / (12 * 100)  # Convert annual % to monthly decimal
        n = tenure_months
        power = (1 + r) ** n
        emi = round(principal * r * power / (power - 1), 2)
        total_payable = round(emi * n, 2)
        total_interest = round(total_payable - principal, 2)

        return json.dumps({
            "emi": emi,
            "total_payable": total_payable,
            "total_interest": total_interest,
            "principal": round(principal, 2),
            "annual_rate": annual_rate,
            "tenure_months": tenure_months,
        })

    except Exception as e:
        return json.dumps({"error": f"calculate_emi failed: {str(e)}"})


# ===========================================================================
# TOOL 4: assess_risk_profile
# ===========================================================================
@tool
def assess_risk_profile(applicant_id: int) -> str:
    """
    Assesses the risk profile of a loan applicant across 4 dimensions.

    Use this tool when:
    - User wants to know their loan approval chances
    - User asks for a risk assessment
    - Combined with check_eligibility for ELIGIBILITY queries

    Args:
        applicant_id (int): Applicant's unique ID (1–25)

    Returns:
        JSON string with keys:
        - risk_tier (str): Overall risk tier — "Low", "Medium", or "High"
        - score_breakdown (dict): Individual scores for each of the 4 dimensions
        - recommendation (str): Actionable advice based on the risk profile
        - applicant_name (str): Name for personalised responses
    """
    try:
        row = df[df["applicant_id"] == applicant_id]
        if row.empty:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found. Valid range: 1–25."})

        row = row.iloc[0]
        breakdown = {}

        # --- Dimension 1: Credit Score Risk ---
        # Thresholds based on Indian CIBIL scoring norms used by PSBs and NBFCs
        credit_score = int(row["credit_score"])
        if credit_score >= 750:
            cs_risk = "Low"   # Excellent credit — banks compete for these borrowers
        elif credit_score >= 700:
            cs_risk = "Medium"  # Acceptable but may attract slightly higher rates
        else:
            cs_risk = "High"  # Below prime — limited product access, higher rates
        breakdown["credit_score_risk"] = {"score": credit_score, "risk": cs_risk}

        # --- Dimension 2: Debt-to-Income Ratio ---
        # RBI guideline: total EMI obligations should stay under 40-50% of monthly income
        monthly_income = float(row["monthly_income"])
        existing_emi = float(row["existing_emi"])
        dti = existing_emi / monthly_income if monthly_income > 0 else 1.0
        if dti < 0.3:
            dti_risk = "Low"    # Still well within safe lending territory
        elif dti <= 0.5:
            dti_risk = "Medium" # Approaching the upper limit — new loan may push into risky territory
        else:
            dti_risk = "High"   # Over-leveraged — more than half income already going to EMIs
        breakdown["debt_to_income_risk"] = {
            "ratio": round(dti, 3),
            "existing_emi": existing_emi,
            "monthly_income": monthly_income,
            "risk": dti_risk,
        }

        # --- Dimension 3: Loan-to-Income Ratio ---
        # Expresses how large the loan is relative to the borrower's annual earning power
        requested_amount = float(row["requested_amount"])
        annual_income = monthly_income * 12
        lti = requested_amount / annual_income if annual_income > 0 else 99.0
        if lti < 3:
            lti_risk = "Low"    # Loan is within 3x annual income — comfortably serviceable
        elif lti <= 5:
            lti_risk = "Medium" # Stretching — depends on tenure and interest rate
        else:
            lti_risk = "High"   # Loan significantly exceeds annual income — high default risk
        breakdown["loan_to_income_risk"] = {
            "ratio": round(lti, 3),
            "requested_amount": requested_amount,
            "annual_income": round(annual_income, 2),
            "risk": lti_risk,
        }

        # --- Dimension 4: Employment Stability ---
        # Years at current job is the most widely used proxy for income continuity
        years_at_job = float(row["years_at_current_job"])
        if years_at_job > 3:
            emp_risk = "Low"    # Stable employment — low flight risk, proven income continuity
        elif years_at_job >= 1:
            emp_risk = "Medium" # Still settling in — moderate confidence
        else:
            emp_risk = "High"   # New or job-hopping — income continuity uncertain
        breakdown["employment_stability_risk"] = {
            "years_at_current_job": years_at_job,
            "risk": emp_risk,
        }

        # --- Final Risk Tier ---
        # Conservative approach: the worst single dimension determines overall tier.
        # Rationale: one weak area (e.g., high DTI) can still cause default even if others are fine.
        risk_levels = {"Low": 0, "Medium": 1, "High": 2}
        all_risks = [cs_risk, dti_risk, lti_risk, emp_risk]
        worst_risk = max(all_risks, key=lambda r: risk_levels[r])

        # Build actionable recommendation based on the weakest areas
        weak_areas = [r for r in all_risks if r == "High"]
        if worst_risk == "Low":
            recommendation = (
                f"{row['name']} has a strong financial profile. Likely to receive competitive interest rates. "
                f"Recommend proceeding with the loan application confidently."
            )
        elif worst_risk == "Medium":
            recommendation = (
                f"{row['name']} has a moderate risk profile. May receive standard rates. "
                f"Consider reducing existing debt or increasing down payment to improve approval chances."
            )
        else:
            recommendation = (
                f"{row['name']} has one or more high-risk factors. Loan approval is uncertain. "
                f"Recommend improving credit score, reducing existing EMIs, or applying for a smaller amount. "
                f"High-risk areas: {', '.join([k for k, v in breakdown.items() if v['risk'] == 'High'])}."
            )

        return json.dumps({
            "risk_tier": worst_risk,
            "score_breakdown": breakdown,
            "recommendation": recommendation,
            "applicant_name": str(row["name"]),
        })

    except Exception as e:
        return json.dumps({"error": f"assess_risk_profile failed: {str(e)}"})


# ===========================================================================
# TOOL 5: get_applicant_summary
# ===========================================================================
@tool
def get_applicant_summary(applicant_id: int) -> str:
    """
    Retrieves and formats the complete profile of a loan applicant from the CSV dataset.

    Use this tool when:
    - An applicant is first loaded into the session (to set context)
    - The full applicant profile is needed for personalised responses
    - User asks to see their profile details

    Args:
        applicant_id (int): Applicant's unique ID (1–25)

    Returns:
        JSON string with all applicant fields plus computed debt_to_income_ratio.
        Keys: applicant_id, name, age, gender, city, employment_type, employer_name,
              monthly_income, credit_score, existing_emi, loan_purpose, requested_amount,
              preferred_tenure_months, down_payment, collateral, years_at_current_job,
              debt_to_income_ratio (computed)
    """
    try:
        row = df[df["applicant_id"] == applicant_id]
        if row.empty:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found. Valid range: 1–25."})

        row = row.iloc[0]
        monthly_income = float(row["monthly_income"])
        existing_emi = float(row["existing_emi"])

        # Compute debt-to-income ratio on-the-fly — key underwriting metric
        dti = round(existing_emi / monthly_income, 4) if monthly_income > 0 else 0.0

        return json.dumps({
            "applicant_id": int(row["applicant_id"]),
            "name": str(row["name"]),
            "age": int(row["age"]),
            "gender": str(row["gender"]),
            "city": str(row["city"]),
            "employment_type": str(row["employment_type"]),
            "employer_name": str(row["employer_name"]),
            "monthly_income": monthly_income,
            "credit_score": int(row["credit_score"]),
            "existing_emi": existing_emi,
            "loan_purpose": str(row["loan_purpose"]),
            "requested_amount": float(row["requested_amount"]),
            "preferred_tenure_months": int(row["preferred_tenure_months"]),
            "down_payment": float(row["down_payment"]),
            "collateral": str(row["collateral"]),
            "years_at_current_job": float(row["years_at_current_job"]),
            "debt_to_income_ratio": dti,
        })

    except Exception as e:
        return json.dumps({"error": f"get_applicant_summary failed: {str(e)}"})
