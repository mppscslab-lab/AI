import ast
import base64
import json
import math
import os
import re
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)

# Use /tmp on serverless platforms (Vercel has a read-only deployment filesystem)
NOTES_FILE = Path("/tmp/echo_ai_notes.json") if os.getenv("VERCEL") else Path("agent_notes.json")
MAX_AGENT_STEPS = 8
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")

SYSTEM_INSTRUCTION = """You are Echo AI, a helpful, resourceful AI Agent.
You have access to tools:
- calculate: evaluate math expressions accurately.
- get_current_time: get the current local date and time.
- save_note: save a persistent note.
- read_notes: search or list saved notes.
- fetch_webpage: fetch and read text from a public URL.
- generate_image: generate an image from a text prompt when the user asks for a picture, illustration, or art.

Formatting rules:
- For math powers, superscripts, subscripts, and formulas, use LaTeX ($x^2$, $H_2O$, $\\frac{a}{b}$, $$E = mc^2$$) so the web UI renders them cleanly.
- When you generate an image with generate_image, briefly describe what you created—the UI displays the image automatically."""


# ---------------------------------------------------------------------------
# Agent Tools
# ---------------------------------------------------------------------------

_SAFE_MATH_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
}

_SAFE_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_NAMES:
        return _SAFE_MATH_NAMES[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        return _SAFE_BIN_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_NAMES.get(node.func.id)
        if callable(fn):
            args = [_eval_ast(arg) for arg in node.args]
            return fn(*args)
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression (e.g. '5000 * (1 + 0.07)**10')."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return str(_eval_ast(tree))
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


def get_current_time() -> str:
    """Return the current date, weekday, and time."""
    return datetime.now().strftime("%A, %B %d, %Y at %I:%M:%S %p")


def _load_notes() -> list[dict[str, str]]:
    if not NOTES_FILE.exists():
        return []
    try:
        return json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_note(title: str, content: str) -> str:
    """Save a note with a title and content."""
    notes = _load_notes()
    notes.append(
        {
            "title": title.strip(),
            "content": content.strip(),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    NOTES_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return f"Saved note '{title}' (total notes: {len(notes)})."


def read_notes(query: str = "") -> str:
    """Read saved notes, optionally filtering by a keyword query."""
    notes = _load_notes()
    if not notes:
        return "No notes saved yet."
    q = query.strip().lower()
    matched = [
        n for n in notes if not q or q in n["title"].lower() or q in n["content"].lower()
    ]
    return json.dumps(matched, indent=2) if matched else f"No notes matched '{query}'."


def fetch_webpage(url: str) -> str:
    """Fetch and return a plain-text excerpt from a public http/https URL."""
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "EchoAI/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:2500] if cleaned else "Page returned no readable text."
    except Exception as exc:
        return f"Error fetching '{url}': {exc}"


def generate_image(prompt: str) -> str:
    """Generate an image from a descriptive text prompt."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return "Error: GEMINI_API_KEY is not configured on the server."
    try:
        client = genai.Client(api_key=api_key)
        res = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["TEXT", "IMAGE"]
            ),
        )
        for part in res.candidates[0].content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                mime = part.inline_data.mime_type or "image/png"
                b64 = base64.b64encode(part.inline_data.data).decode("ascii")
                return f"DATA_URI:data:{mime};base64,{b64}"
        return "No image was returned by the model."
    except Exception as exc:
        return f"Image generation error (note: image models require a paid Gemini API tier): {exc}"


TOOLS = [
    calculate,
    get_current_time,
    save_note,
    read_notes,
    fetch_webpage,
    generate_image,
]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}


# ---------------------------------------------------------------------------
# Stateless Agent Loop (Vercel-safe)
# ---------------------------------------------------------------------------

def run_agent_turn(
    user_message: str,
    client_history: list[dict[str, str]],
    model_name: str,
) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set on the server. Add it in Vercel Project Settings -> Environment Variables."
        )

    client = genai.Client(api_key=api_key)

    contents: list[types.Content] = []
    for item in client_history[-20:]:
        role = "model" if item.get("role") == "model" else "user"
        text = str(item.get("text") or "")
        if text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.3,
    )

    trace: list[dict[str, Any]] = []
    images: list[str] = []

    for step in range(1, MAX_AGENT_STEPS + 1):
        response = client.models.generate_content(
            model=model_name or DEFAULT_MODEL,
            contents=contents,
            config=config,
        )

        candidate_content = response.candidates[0].content
        contents.append(candidate_content)

        if not response.function_calls:
            final_text = response.text or "(No response text returned.)"
            return {
                "reply": final_text,
                "trace": trace,
                "images": images,
                "steps": step,
            }

        function_response_parts: list[types.Part] = []
        for fc in response.function_calls:
            tool_name = fc.name
            tool_args = dict(fc.args) if fc.args else {}
            fn = TOOL_MAP.get(tool_name)

            if fn is None:
                tool_result = f"Error: unknown tool '{tool_name}'"
            else:
                try:
                    tool_result = str(fn(**tool_args))
                except Exception as exc:
                    tool_result = f"Tool execution error: {exc}"

            if tool_result.startswith("DATA_URI:"):
                data_uri = tool_result.split("DATA_URI:", 1)[1].strip()
                images.append(data_uri)
                logged_result = "[Generated PNG Image]"
                model_result = "Image generated successfully and displayed to the user."
            else:
                logged_result = tool_result
                model_result = tool_result

            trace.append(
                {
                    "step": step,
                    "tool": tool_name,
                    "args": tool_args,
                    "result": logged_result,
                }
            )
            function_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": model_result},
                )
            )

        contents.append(types.Content(role="user", parts=function_response_parts))

    return {
        "reply": "I reached the maximum number of reasoning steps for this turn.",
        "trace": trace,
        "images": images,
        "steps": MAX_AGENT_STEPS,
    }


# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", default_model=DEFAULT_MODEL)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    history = data.get("history") or []
    model_name = (data.get("model") or DEFAULT_MODEL).strip()

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        result = run_agent_turn(message, history, model_name)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
