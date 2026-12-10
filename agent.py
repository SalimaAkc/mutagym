"""
Mutagym - the AI agent (LangChain + Ollama, as in the class 3 tutorial).

How the agent works (the loop of reason -> act -> observe):

  1. The user's message, the system prompt and the recent conversation go to a
     local LLM running in Ollama.
  2. The LLM either answers directly, or asks to call one or more tools
     (native tool calling: the tool names, descriptions and argument schemas
     come from the @tool functions in tools.py).
  3. The agent runs those tools and sends their results back to the LLM.
  4. Steps 2-3 repeat until the LLM gives a final answer (max MAX_STEPS rounds).

Compared with the tutorial:
  - The tutorial's OllamaLLM + ReAct text prompt + phi3 no longer works with
    current LangChain, and phi3 does not support tool calling in Ollama.
    We use ChatOllama with native tool calling, which small models follow
    more reliably than a ReAct text format.
  - Memory has two levels: the recent conversation (short-term, trimmed to fit
    the context window) and remembered facts in data/memory.json (long-term).
  - Every error (Ollama not running, model not installed, a model that cannot
    use tools, a broken tool call) becomes a friendly message: no crash.
"""

import re
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import tools as T

DEFAULT_MODEL = "qwen2.5:3b"
MAX_STEPS = 5          # tool-calling rounds per user message
MAX_HISTORY = 16       # messages of short-term memory kept in the context
NUM_CTX = 8192        # context window in tokens
KEEP_ALIVE = "30m"    # keep the model loaded in Ollama between answers
NUM_PREDICT = 600      # max tokens per answer (a full 6-day plan explanation needs ~230)

KNOWLEDGE = """Training knowledge you can use in explanations:
- Strength: 3-5 reps, 4-5 sets, 2-3 min rest. Hypertrophy (muscle): 8-12 reps, 3-4 sets,
  60-90 s rest. Endurance: 15-20 reps, short rest.
- Beginners progress best with 2-4 full-body sessions per week and mostly compound lifts.
- A muscle needs about 48 hours to recover after hard training.
- Increase weight or reps a little when all sets feel controlled (progressive overload).
- Warm up 5-10 minutes before training. Sharp pain means stop."""


def build_system_prompt():
    memory = T.load_memory()
    remembered = "\n".join(f"- {f}" for f in memory) if memory else "- (nothing yet)"
    if T.STATE.plan:
        current = T.plan_as_text(T.STATE.plan, T.STATE.fitness)
        if T.STATE.name and T.STATE.unsaved_changes:
            current = (f"Opened from the saved plan '{T.STATE.name}', but changed since then: "
                       "the changes are NOT saved yet.\n" + current)
        elif T.STATE.name:
            current = f"Saved as '{T.STATE.name}'.\n" + current
        else:
            current = "NOT saved yet.\n" + current
    else:
        current = "(no plan yet)"
    return f"""You are Mutagym, a friendly personal-trainer agent. Today is {date.today():%d %B %Y}.
You help the user build a weekly workout plan that fits their goal, level, time and equipment.

How you work:
- To make a plan you need 5 things: goal, experience level, days per week, minutes per
  session, and equipment. If some are missing, ask for them in ONE short question.
  Don't ask again for things you already know (see memory below).
- Never invent a workout plan yourself. Always call create_workout_plan: it uses a genetic
  algorithm that balances muscles, recovery and session length.
- After a plan is made, summarise it in a few short sentences (what each day trains, the
  fitness score). The full plan is shown to the user next to the chat, so don't list
  every exercise unless the user asks for it.
- Offer to save a plan only when the current plan below is NOT saved yet or has unsaved
  changes. If it says "Saved as", it is already saved: never offer to save it again.
- If an exercise is disliked, too hard or painful, call swap_exercise. For pain, also advise
  seeing a doctor or physiotherapist.
- If the user has an injury or pain (now or in the memory below), pass the body part as
  `injuries` to create_workout_plan or swap_exercise: they then leave out exercises that
  stress that body part.
- Use save_plan, list_saved_plans and load_plan for saving and viewing plans. Use
  delete_plan only when the user clearly asks to delete a saved plan.
- When the user tells you a lasting fact about themselves (goal, injury, equipment,
  schedule), call remember_user so you know it next time.
- Never mention tool or function names (such as save_plan or list_saved_plans) to the user,
  and never tell them to type commands. Describe what you did or can do in plain words,
  e.g. "Just ask me to show your saved plans."
- Keep answers short and practical. You are not a doctor: give no medical advice.

{KNOWLEDGE}

What you remember about this user:
{remembered}

The current plan:
{current}"""


def friendly_error(err, model):
    text = str(err)
    low = text.lower()
    if "does not support tools" in low:
        return (f"The model '{model}' can't use tools, so it can't run Mutagym. "
                "Pick another model, such as qwen2.5:3b or llama3.2:3b.")
    if "not found" in low and "model" in low:
        return f"The model '{model}' isn't installed. Run `ollama pull {model}` in a terminal."
    if any(w in low for w in ("connect", "connection", "refused", "failed to establish")):
        return "I can't reach Ollama. Start the Ollama app (or run `ollama serve`) and try again."
    return f"Something went wrong talking to the model: {text[:200]}"


TOOL_NAMES = [t.name for t in T.TOOLS]


def hide_tool_names(text):
    """Small models sometimes tell the user to 'use the save_plan function'. The user
    never needs tool names, so drop every sentence that mentions one. If that would
    leave nothing, keep the text but write the names as plain words."""
    if not any(n in text for n in TOOL_NAMES):
        return text
    lines = []
    for line in text.split("\n"):
        if not any(n in line for n in TOOL_NAMES):
            lines.append(line)
            continue
        kept = [s for s in re.split(r"(?<=[.!?])\s+", line)
                if not any(n in s for n in TOOL_NAMES)]
        if kept:
            lines.append(" ".join(kept))
    cleaned = "\n".join(lines).strip()
    if cleaned:
        return cleaned
    for n in TOOL_NAMES:
        text = text.replace(f"`{n}`", n).replace(n, n.replace("_", " "))
    return text


class MutagymAgent:
    def __init__(self, model=DEFAULT_MODEL, temperature=0.2, llm=None, num_ctx=NUM_CTX):
        self.model = model
        if llm is None:
            from langchain_ollama import ChatOllama
            llm = ChatOllama(model=model, temperature=temperature, num_ctx=num_ctx,
                             keep_alive=KEEP_ALIVE, num_predict=NUM_PREDICT)
        self.llm = llm.bind_tools(T.TOOLS)
        self.history = []          # short-term memory: Human / AI / Tool messages

    def reset(self):
        self.history = []

    def _recent_history(self):
        """Keep the last MAX_HISTORY messages, cut at a user message so a tool result
        is never separated from the tool call it belongs to."""
        h = self.history[-MAX_HISTORY:]
        while h and not isinstance(h[0], HumanMessage):
            h = h[1:]
        return h

    def chat(self, user_text, on_tool=None):
        """Send one user message. `on_tool(name, args, result)` is called for every tool
        call, so the interface can show what the agent is doing. Returns the reply text."""
        new = [HumanMessage(user_text)]
        steps = 0
        reply = ""
        while True:
            messages = [SystemMessage(build_system_prompt())] + self._recent_history() + new
            try:
                ai = self.llm.invoke(messages)
            except Exception as err:   # noqa: BLE001 - never crash the demo
                reply = friendly_error(err, self.model)
                new.append(AIMessage(reply))
                break

            new.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                reply = (hide_tool_names(ai.content or "")
                         or "(The model returned an empty answer. Try asking again.)")
                new[-1] = AIMessage(reply)   # keep the cleaned text in memory too
                break

            steps += 1
            for call in calls:
                args = dict(call.get("args") or {})
                if call["name"] == "swap_exercise" and not args.get("injuries"):
                    # Small models often leave out this optional argument: if the user
                    # says something hurts, pass that body part so the swap avoids it.
                    said = T.injuries_mentioned(user_text)
                    if said:
                        args["injuries"] = ", ".join(said)
                result = T.run_tool(call["name"], args)
                if on_tool:
                    on_tool(call["name"], args, result)
                new.append(ToolMessage(result, tool_call_id=call.get("id") or call["name"]))
            if steps >= MAX_STEPS:
                reply = ("I used my tools several times without finishing. "
                         "Could you rephrase what you'd like?")
                new.append(AIMessage(reply))
                break
        self.history.extend(new)
        return reply
