# Copilot instructions for Mutagym

Mutagym is a LangChain + Ollama agent that builds personalised workout plans through a chat interface.

## Main files

- `agent.py`: the agent loop (ChatOllama with native tool calling, system prompt, short-term memory, error handling).
- `tools.py`: the tools the agent can call. All tools are registered in the `TOOLS` list.
- `planner_ga.py`: genetic algorithm that generates and optimises workout plans.
- `knn.py`: k-nearest-neighbours over exercise feature vectors, used to swap an exercise for a similar one.
- `exercises.py`: the exercise database and which exercises to avoid per injured body part.
- `app.py`: the Streamlit chat app. `cli.py`: the same agent in the terminal.
- `compare_models.py`: runs the same test conversations on several Ollama models; results in `compare_results.md`.
- `ga_lab.py`: Streamlit page to try the genetic algorithm and KNN without the LLM.
- `test_agent.py`: offline tests with a scripted fake model (no Ollama needed).

## Run

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
python -m streamlit run app.py
```

## Test

```bash
python test_agent.py
```

All tests must pass before committing.

## Conventions

- Every tool returns a text message and never raises. Catch errors and return a friendly message instead.
- New tools go in the `TOOLS` list in `tools.py`.
- Keep the code compatible with Python 3.10+.
- `data/` holds personal saved plans and memory and is not committed.
