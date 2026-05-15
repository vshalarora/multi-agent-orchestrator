"""
Main entry point — CLI conversation loop using the LangGraph app.

Flow (handled inside the graph):
  1. scope_check   → out of scope? → END with canned response
  2. extract_info  → missing fields? → clarification → END
  3. delegate      → call GitHub or Linear agent → END
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="\033[90m%(message)s\033[0m",   # grey — keeps agent output readable
    stream=sys.stdout,
)

from agents.graph import app


def handle_query(query: str) -> str:
    """Run a single query through the LangGraph and return the response."""
    result = app.invoke({"query": query})
    return result.get("response", "Something went wrong. Please try again.")


def main():
    print("=" * 60)
    print("  StackGen Multi-Agent System")
    print("  Supported: GitHub & Linear queries for Vishal and Ashish")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        response = handle_query(query)
        print(f"\nAssistant: {response}")


if __name__ == "__main__":
    main()
