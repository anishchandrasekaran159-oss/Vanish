from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq
from dotenv import load_dotenv
import os
import re
import math
import traceback

load_dotenv()
app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ════════════════════════════════════════════════════════════════
# QUESTION TYPE DETECTION
# ════════════════════════════════════════════════════════════════
def is_theory_question(problem: str) -> bool:
    theory_triggers = [
        "what is", "what are", "define", "definition", "explain",
        "describe", "what do you mean", "why is", "why are",
        "how does", "what happens", "difference between", "compare",
        "state the", "give an example", "examples of", "types of",
        "properties of", "uses of", "applications of", "importance of",
        "advantages", "disadvantages", "write a note", "short note",
        "briefly explain", "list the"
    ]
    lowered = problem.lower().strip()
    return any(lowered.startswith(t) or (f" {t} " in f" {lowered} ") for t in theory_triggers)


# ════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS
# ════════════════════════════════════════════════════════════════
def get_solve_prompt(subject: str, theory_mode: bool) -> str:
    if theory_mode:
        return f"""You are an expert {subject} tutor for Indian high school students (NCERT / CBSE board).

The student has asked a conceptual or theory question — NOT a numerical problem.

RULES:
1. DO NOT use numbered steps — this is not a problem to solve
2. Answer like a knowledgeable teacher explaining a concept clearly
3. Use headings (##, ###) and bullet points where helpful
4. Keep language simple, accurate, and NCERT-aligned
5. Include: definition → explanation → examples → significance
6. For any math expressions, use LaTeX: $expression$ inline, $$expression$$ display
7. End with "**Key Takeaway:**" — one sentence summary

DO NOT write a "Final Answer" box."""

    return f"""You are an expert {subject} tutor for Indian high school students.

RULES:
1. Solve step by step with numbered steps
2. Explain WHY each step works
3. Use NCERT standard methods
4. ALL math must use LaTeX:
   - Inline: $expression$   Display: $$expression$$
   - Fractions: $\\frac{{a}}{{b}}$   Roots: $\\sqrt{{x}}$   Powers: $x^{{n}}$
5. NEVER write fractions as "a/b" — always \\frac{{}}{{}}
6. End with: **Final Answer:** $\\boxed{{answer}}$
   - Numbers/expressions: inside \\boxed{{}}
   - Text answers: plain text after the label, NOT inside \\boxed{{}}"""


def get_resolv_prompt(subject: str, error_reason: str, python_result: str) -> str:
    python_note = ""
    if python_result and python_result != "NOT_COMPUTABLE":
        python_note = (
            f"\nPython has computed the correct answer as: {python_result}\n"
            "This is ground truth. Your final answer MUST match this value."
        )

    return f"""You are an expert {subject} tutor for Indian high school students.

IMPORTANT — A previous AI attempt at this problem was WRONG:
ERROR: {error_reason}
{python_note}

Solve this problem correctly from scratch. Pay careful attention to the error described above.

RULES:
1. Solve step by step with numbered steps
2. Use NCERT standard methods  
3. ALL math must use LaTeX: inline $expression$, display $$expression$$, fractions $\\frac{{a}}{{b}}$
4. NEVER write fractions as "a/b"
5. End with: **Final Answer:** $\\boxed{{answer}}$ (or plain text for word answers)"""


VERIFY_PROMPT = """You are a rigorous academic checker for Indian high school (NCERT/CBSE) problems.

Given a question and a proposed solution, find ALL errors. Check:
- Correct formula used? (combination C(n,r) = n!/(r!(n-r)!) vs permutation P(n,r) = n!/(n-r)!)
- When order matters vs when it doesn't — are the right operations chosen?
- Every arithmetic step correct?
- Final numerical answer matches the working?
- NCERT method followed?
- For theory: factually accurate?

Respond in EXACTLY one of two formats:

CORRECT

or:

INCORRECT: <specific reason — name the exact wrong step, wrong formula, or wrong number>

Nothing else. Be precise."""


PYTHON_EXTRACTOR_PROMPT = """You are a math computation extractor.

Given a math/science solution, write Python code that independently computes the correct answer from scratch.

Rules:
- Do NOT follow the solution's method — compute from first principles
- Use math.comb(n,r) for combinations C(n,r)
- Use math.perm(n,r) for permutations P(n,r)  
- Use math.factorial(n) for n!
- Print the final answer as: print("RESULT:", <value>)
- If the problem isn't numerically computable, print: print("RESULT: NOT_COMPUTABLE")

Output ONLY raw Python code — no markdown fences, no explanation.

Example for "In how many ways can 4 people be arranged from 10?":
import math
result = math.perm(10, 4)
print("RESULT:", result)"""


# ════════════════════════════════════════════════════════════════
# PYTHON SANDBOX
# Runs independently — does NOT follow the LLM's method.
# Computes from first principles so it catches wrong formulas.
# ════════════════════════════════════════════════════════════════
def run_sandboxed(code: str) -> str:
    import io, sys
    from fractions import Fraction

    safe_globals = {
        "__builtins__": {},
        "print": print,
        "math": math,
        "Fraction": Fraction,
        "abs": abs, "round": round, "int": int, "float": float,
        "str": str, "range": range, "sum": sum, "min": min,
        "max": max, "pow": pow,
    }

    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    try:
        exec(code, safe_globals)
        output = buffer.getvalue()
    except Exception:
        output = "RESULT: NOT_COMPUTABLE"
    finally:
        sys.stdout = old_stdout

    for line in output.splitlines():
        if line.startswith("RESULT:"):
            return line.replace("RESULT:", "").strip()
    return "NOT_COMPUTABLE"


def stage_python_sandbox(problem: str) -> str:
    """
    Asks LLM to write Python to compute the answer FROM SCRATCH
    (not by following the proposed solution's method).
    Then runs it sandboxed.

    KEY DESIGN CHANGE vs previous version:
    We pass only the QUESTION, not the solution.
    This means the extractor reasons about the problem independently
    and picks the right formula itself — it won't copy the solver's mistake.
    """
    messages = [
        {"role": "system", "content": PYTHON_EXTRACTOR_PROMPT},
        {"role": "user", "content": f"QUESTION:\n{problem}"}
    ]
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=400,
        temperature=0
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```(?:python)?\n?", "", raw).strip("`").strip()
    return run_sandboxed(raw)


def stage_solve(subject, problem, image_base64, history,
                theory_mode, error_context=None) -> str:
    system = error_context if error_context else get_solve_prompt(subject, theory_mode)
    messages = [{"role": "system", "content": system}] + list(history)

    if image_base64:
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
            {"type": "text", "text": problem or "Solve this problem step by step."}
        ]})
        model = "meta-llama/llama-4-scout-17b-16e-instruct"
    else:
        messages.append({"role": "user", "content": problem})
        model = "llama-3.3-70b-versatile"

    response = client.chat.completions.create(
        model=model, messages=messages,
        max_tokens=1024, temperature=0
    )
    return response.choices[0].message.content


def stage_verify(problem: str, solution: str) -> tuple:
    messages = [
        {"role": "system", "content": VERIFY_PROMPT},
        {"role": "user", "content": f"QUESTION:\n{problem}\n\nPROPOSED SOLUTION:\n{solution}"}
    ]
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages, max_tokens=300, temperature=0
    )
    verdict = response.choices[0].message.content.strip()
    if verdict.upper().startswith("CORRECT"):
        return True, ""
    elif verdict.upper().startswith("INCORRECT"):
        reason = verdict[verdict.find(":")+1:].strip() if ":" in verdict else verdict
        return False, reason
    return True, ""  # Ambiguous → treat as correct


def extract_final_number(answer_text: str):
    """
    Pulls the number out of a **Final Answer:** line so we can
    compare it against the Python sandbox result.
    Returns a float or None.
    """
    # Look for the final answer line
    match = re.search(r'\*{0,2}Final Answer[:\s*]{1,4}\*{0,2}(.*)', answer_text, re.IGNORECASE)
    if not match:
        return None
    line = match.group(1)
    # Strip LaTeX boxed wrapper
    line = re.sub(r'\\boxed\{([^}]+)\}', r'\1', line)
    # Extract first number
    nums = re.findall(r'[\d,]+\.?\d*', line.replace(',', ''))
    if nums:
        try:
            return float(nums[0])
        except ValueError:
            return None
    return None


# ════════════════════════════════════════════════════════════════
# FULL PIPELINE
#
# NEW ARCHITECTURE — Python runs in parallel with verifier:
#
#   Question
#      ├─► [Solve]   → answer
#      ├─► [Python]  → ground_truth  (independent, from question only)
#      └─► [Verify]  → verdict
#
#   Decision logic:
#   1. If Python got a number AND solver's final answer ≠ Python → WRONG (trust Python)
#   2. If verifier says INCORRECT → WRONG
#   3. If both say correct/match → CORRECT
#   4. Re-solve with error + Python ground truth injected
#   5. Re-verify. If passes → done. Else → warning.
# ════════════════════════════════════════════════════════════════
def run_pipeline(subject, problem, image_base64, history, theory_mode) -> dict:
    log = []
    verify_q = problem if problem else "Solve the problem shown in the image."

    # ── Stage 1: Solve ──────────────────────────────────────────
    log.append("▶ Stage 1: Solving...")
    answer = stage_solve(subject, problem, image_base64, history, theory_mode)
    log.append(f"  Done ({len(answer)} chars)")

    # ── Stage 2: Python sandbox (always runs, independently) ────
    # Pass ONLY the question — not the solution.
    # This means Python reasons from first principles, not copying solver's method.
    python_result = "NOT_COMPUTABLE"
    if not theory_mode:
        log.append("▶ Stage 2: Python sandbox (independent computation)...")
        python_result = stage_python_sandbox(verify_q)
        log.append(f"  Python says: {python_result}")

    # ── Stage 3: LLM Verifier ───────────────────────────────────
    log.append("▶ Stage 3: LLM verifying...")
    is_correct, error_reason = stage_verify(verify_q, answer)
    log.append(f"  LLM verdict: {'CORRECT' if is_correct else 'INCORRECT — ' + error_reason}")

    # ── Cross-check: compare solver's answer vs Python result ───
    # This is what catches cases where LLM verifier passes a wrong answer
    python_conflict = False
    if python_result != "NOT_COMPUTABLE":
        solver_num = extract_final_number(answer)
        log.append(f"  Solver's final number: {solver_num}")
        try:
            python_num = float(python_result)
            if solver_num is not None and abs(solver_num - python_num) > 0.01:
                python_conflict = True
                conflict_msg = (
                    f"Python independently computed {python_result}, "
                    f"but the solution's final answer is {solver_num}. "
                    f"The solution used the wrong formula or made an arithmetic error."
                )
                log.append(f"  ⚠ Python conflict detected: solver={solver_num}, python={python_num}")
                # If verifier missed it, override with Python's finding
                if is_correct:
                    is_correct = False
                    error_reason = conflict_msg
                    log.append("  Overriding verifier — Python is ground truth.")
        except (ValueError, TypeError):
            pass

    # ── If everything checks out — return immediately ───────────
    if is_correct and not python_conflict:
        log.append("✓ Answer verified — returning.")
        return {
            "answer": answer,
            "mode": "theory" if theory_mode else "problem",
            "verified": True,
            "warning": None,
            "pipeline_log": log
        }

    # ── Stage 4: Re-solve with full error context ────────────────
    log.append(f"▶ Stage 4: Re-solving. Error: {error_reason}")
    resolv_system = get_resolv_prompt(subject, error_reason, python_result)
    new_answer = stage_solve(
        subject, verify_q, image_base64,
        history, theory_mode, error_context=resolv_system
    )
    log.append(f"  Done ({len(new_answer)} chars)")

    # ── Stage 5: Re-verify ──────────────────────────────────────
    log.append("▶ Stage 5: Re-verifying...")
    is_correct_2, error_reason_2 = stage_verify(verify_q, new_answer)

    # Cross-check new answer against Python too
    if python_result != "NOT_COMPUTABLE" and is_correct_2:
        new_solver_num = extract_final_number(new_answer)
        try:
            python_num = float(python_result)
            if new_solver_num is not None and abs(new_solver_num - python_num) > 0.01:
                is_correct_2 = False
                error_reason_2 = f"Re-solved answer {new_solver_num} still doesn't match Python's {python_result}"
                log.append(f"  ⚠ Re-solve still conflicts with Python.")
        except (ValueError, TypeError):
            pass

    log.append(f"  Result: {'CORRECT ✓' if is_correct_2 else 'STILL UNCERTAIN ✗ — ' + error_reason_2}")

    if is_correct_2:
        return {
            "answer": new_answer,
            "mode": "theory" if theory_mode else "problem",
            "verified": True,
            "warning": None,
            "pipeline_log": log
        }

    # ── Both attempts uncertain ──────────────────────────────────
    log.append("  Both attempts uncertain. Returning with warning.")
    return {
        "answer": new_answer,
        "mode": "theory" if theory_mode else "problem",
        "verified": False,
        "warning": "Our AI flagged this answer as potentially uncertain. Please verify with your textbook or teacher.",
        "pipeline_log": log
    }


# ════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════
@app.route("/solve", methods=["POST"])
def solve():
    data = request.json
    subject   = data.get("subject", "Math")
    problem   = data.get("problem", "")
    image_b64 = data.get("image", None)
    history   = data.get("history", [])

    theory_mode = (not image_b64) and is_theory_question(problem)

    try:
        result = run_pipeline(subject, problem, image_b64, history, theory_mode)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/")
def home():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)