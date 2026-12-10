"""
Mutagym in the terminal.

Run with:   python cli.py                 (default model)
            python cli.py llama3.2:3b     (another model)
Type 'quit' to stop, 'reset' to start a new conversation.
"""

import sys

from agent import DEFAULT_MODEL, MutagymAgent


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    agent = MutagymAgent(model=model)
    print(f"Mutagym agent ({model}). Tell me your goal, level, schedule and equipment.\n")

    def show_tool(name, args, result):
        print(f"  [tool] {name}({args})")
        print("         " + result.splitlines()[0][:110])
        for line in result.splitlines():       # the app shows the plan in a panel;
            if line.startswith("Day "):        # in the terminal we print it here
                print("         " + line)

    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit"):
            break
        if text.lower() == "reset":
            agent.reset()
            print("New conversation.\n")
            continue
        if text:
            print("\nMutagym: " + agent.chat(text, on_tool=show_tool) + "\n")


if __name__ == "__main__":
    main()
