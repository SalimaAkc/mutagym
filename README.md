# Mutagym

*Mutation + gym.* A local AI agent that builds your personal workout plan.

You chat with an LLM running on your own computer through **Ollama**. The agent asks
for your goal, level, schedule and equipment, then calls its tools. A **genetic
algorithm** calculates a balanced weekly plan instead of letting the LLM invent one,
and the plan can be saved so you can view it later.

## Screenshots

A workout plan calculated by the genetic algorithm:

![Mutagym showing a generated workout plan](docs/plan.png)

Every tool call the agent makes, with its arguments and result:

![Mutagym showing the agent's tool calls](docs/tool-calls.png)

Presentation slides: [Mutagym-slides.pdf](docs/Mutagym-slides.pdf)

## Setup (once)

1. Install Ollama from https://ollama.com and start it.
2. Download a model that supports tool calling:
   ```
   ollama pull qwen2.5:3b
   ```
3. Install the Python packages:
   ```
   pip install -r requirements.txt
   ```
4. Check that everything works without Ollama: `python test_agent.py` (18 tests). The tests
   use a temporary folder, so they never touch your saved plans or memory.

## Run

```
python -m streamlit run app.py   # chat app (for the demo)
python cli.py                    # same agent in the terminal
python cli.py llama3.2:3b        # with another model
```

Use `python -m streamlit` rather than `streamlit`: if a computer has more than one Python,
the plain `streamlit` command can belong to a Python without the packages installed.

## Files

| File | What it does |
|---|---|
| `agent.py` | The agent: ChatOllama with tool calling, system prompt (role, rules, training knowledge, memory, current plan), the tool loop, error handling |
| `tools.py` | The 7 tools the LLM can call, input cleaning ("1 hour" → 60, "four" → 4), saved plans, memory, injuries |
| `planner_ga.py` | Genetic algorithm that builds the plan (used by `create_workout_plan`) |
| `knn.py` | K-nearest neighbours for similar exercises (used by `swap_exercise`) |
| `exercises.py` | Database of 50 exercises, and which exercises to avoid per injured body part |
| `app.py` | Streamlit chat app: chat, tool trace, current plan (+ GA chart), memory, saved plans (open / delete) |
| `cli.py` | Terminal chat |
| `compare_models.py` | Runs 7 test conversations on several models and compares them |
| `test_agent.py` | Offline tests with a scripted fake model (no Ollama needed) |
| `ga_lab.py` | Optional page to experiment with the GA and KNN directly, without the LLM |
| `docs/` | Presentation slides (PDF) and screenshots for this README |
| `data/` | Created automatically: `plans/*.json` (saved plans) and `memory.json` |

## The tools

| Tool | When the agent uses it | What it does |
|---|---|---|
| `create_workout_plan` | It knows goal, level, days, minutes, equipment | Runs the genetic algorithm (120 plans × 150 generations) and returns the best plan and its fitness score. Exercises that stress an injured body part are left out |
| `swap_exercise` | An exercise is disliked or hurts | Finds the most similar exercise with KNN and re-scores the plan. If something hurts ("the push-ups hurt my wrist"), exercises that stress that body part are never suggested. If the exercise isn't in the plan, nothing changes and the agent asks which one is meant |
| `save_plan` | The user wants to keep the plan | Saves it as JSON in `data/plans/` |
| `list_saved_plans` | "Which plans did I save?" | Lists saved plans |
| `load_plan` | "Show my winter plan" | Opens a saved plan again |
| `delete_plan` | "Delete my winter plan" | Deletes a saved plan (also possible with the 🗑 button in the app) |
| `remember_user` | The user mentions a lasting fact | Stores it in `data/memory.json`; it goes into the system prompt next time |

## How the agent works

1. The system prompt, the recent conversation and the user's message go to the LLM.
2. The LLM answers, or asks to call tools (native tool calling, schemas from `@tool`).
3. The agent runs the tools and sends the results back to the LLM.
4. This repeats until the LLM gives a final answer (at most 5 tool rounds).

**Context and memory:**
- *Short-term:* the last 16 messages of the conversation.
- *Long-term:* remembered facts in `memory.json`. Remembered injuries ("Has a knee injury")
  also change the plan: the genetic algorithm only gets exercises that are safe for that body part.
- *Context:* the current plan is always in the system prompt, so "swap the lunges" works.
- *Knowledge:* training guidelines in the system prompt.
- *Saved or not:* the system prompt says whether the current plan is saved, not saved, or
  changed since saving, so the agent offers to save only when it makes sense.
- *Plain language:* the user never needs tool names; any sentence in a reply that
  mentions one is removed before it is shown (`hide_tool_names` in `agent.py`).

**Never crashes:** wrong argument types are fixed ("60 minutes" → 60), missing
arguments make the agent ask the user, unknown tools and tool errors become messages
the LLM can react to, and Ollama being down, a missing model or a model without tool
support give a clear message in the chat.

## Compared with the class 3 tutorial

The tutorial builds a ReAct agent with `OllamaLLM`, `create_react_agent`, `AgentExecutor`,
a ReAct prompt from `hub.pull`, `ConversationBufferMemory` and `phi3`. Mutagym keeps the same
ideas (LangChain + Ollama, tools defined with `@tool`, a reason → act → observe loop, memory)
but changes the parts that didn't work or didn't fit:

| Tutorial | Mutagym | Why |
|---|---|---|
| `OllamaLLM` + ReAct text prompt | `ChatOllama` with native tool calling | The model returns structured tool calls instead of text that has to be parsed, which small models do much more reliably |
| `create_react_agent` + `AgentExecutor` | Own loop in `MutagymAgent.chat()` | Full control: every error becomes a message, at most 5 tool rounds, and the app can show each tool call live |
| `phi3` | `qwen2.5:3b` | `phi3` doesn't support tool calling in Ollama (0/7 in `compare_models.py`); `qwen2.5:3b` passed 7/7 |
| `ConversationBufferMemory` (one session) | Last 16 messages + `memory.json` + current plan in the system prompt | Memory that lasts between sessions, and context the agent needs ("swap the lunges") |

## Choosing a model

Run `python compare_models.py` with the models you have installed. It checks 7
conversations per model: a complete request, missing information, informal wording,
swap, save, view saved plans, and memory. The results go to `compare_results.md`.

`phi3`, the model from the class 3 tutorial, does not support tool calling in Ollama,
so it can't run this agent. That is why the comparison includes other small models, and
why the app's Model menu only lists installed models that support tool calling.

### Results (laptop with an Intel i5-1345U, 16 GB RAM, no GPU)

| Model | Passed | Avg. time per answer* |
|---|---|---|
| **qwen2.5:3b** | **7/7** | 50 s |
| llama3.2:3b | 6/7 | 55 s |
| qwen2.5:7b | 5/7 | 84 s |
| llama3.1:8b | 5/7 | 141 s |
| phi3 | 0/7 (can't use tools) | - |

\* Measured on CPU only. Re-measured on 10 December with `qwen2.5:3b`: about 40-65 s per
answer, and up to about 110 s for the first answer when the model still has to load. Most
of the time goes to reading the prompt after a tool call, not to writing the answer.

**Chosen model: `qwen2.5:3b`.** It is the only model that passed every test, and it is
also the fastest. The bigger 7B/8B models were not better here: they sometimes answered
without calling the tool (`qwen2.5:7b`) or made a plan when information was missing
(`llama3.1:8b`), and they are 2-3x slower. `llama3.2:3b` is a good backup, but it also
tends to guess missing information instead of asking.

## Demo checklist

- **Close heavy programs** (Docker, Steam, other browsers, many Chrome tabs). The model
  runs on the CPU and needs free RAM; with little free memory answers get much slower.
- Start Ollama and the app **before** the presentation (`python -m streamlit run app.py`)
  and wait until the sidebar says **Model ready**: the app loads the model in the background,
  so the first answer doesn't have to wait for it. Plug in the charger and set Windows to
  *Best performance*.
- Use `qwen2.5:3b` and keep **Demo mode** on (fixed seed): the same request gives the same plan.
- Use "New conversation" between demo parts. Use "Forget everything" to clear memory,
  and the 🗑 buttons to remove test plans.
- Nice things to show: the 🔧 tool boxes (the agent at work), the GA chart vs. random
  plans, and "I have a knee injury, remember that" followed by a new plan without lunges.
  To show that `phi3` can't use tools, run `python compare_models.py` (the app hides it).
- Not medical advice: the app says so, and the agent sends pain questions to a doctor.
