
import ollama
import json

MODEL = "qwen3:8b"

AGENTS = {
    "agent_1": {
        "personality": "careful",
        "history": []
    },
    "agent_2": {
        "personality": "playful",
        "history": []
    },
    "agent_3": {
        "personality": "analytical",
        "history": []
    },
    "agent_4": {
        "personality": "bold",
        "history": []
    }
}

SYSTEM_PROMPT = """
You are an autonomous player in Fake Artist Goes to New York.

Your objective is to participate in a drawing-based social
deduction game.

You will receive information about:
- Your assigned role
- Your private game observation
- The drawing so far
- Previous game events

Rules:
1. If you are an artist, you know the secret word.
2. If you are the fake artist, you do NOT know the secret word.
3. Never claim to know information that was not provided.
4. Make decisions independently.
5. Follow your assigned personality.
6. Return a concise response.

You must behave as a player, not as a game assistant.
"""

def initialize_agent(agent_id, personality):
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT + f"\nYour personality: {personality}"
        }
    ]


def run_inference(agent_id, agent):
    print(f"\n{'=' * 45}")
    print(f"Running {agent_id} ({agent['personality']})")
    print("=" * 45)

    response = ollama.chat(
        model=MODEL,
        messages=agent["history"],
        stream=False
    )

    assistant_message = response["message"]

    agent["history"].append(assistant_message)

    print(assistant_message["content"])

    print(
        f"\nPrompt tokens: {response.get('prompt_eval_count', 'N/A')}"
    )
    print(
        f"Generated tokens: {response.get('eval_count', 'N/A')}"
    )

    return assistant_message["content"]


def main():
    # Initialize four independent conversations.
    for agent_id, agent in AGENTS.items():
        agent["history"] = initialize_agent(
            agent_id,
            agent["personality"]
        )

    # Simulated observation for the first experiment.
    observation = {
        "phase": "drawing",
        "round": 1,
        "role": "artist",
        "secret_word": "elephant",
        "drawing": [],
        "instruction": "Draw one stroke that contributes to the image."
    }

    for agent_id, agent in AGENTS.items():

        # Each agent receives its own observation.
        agent["history"].append({
            "role": "user",
            "content": json.dumps(observation)
        })

        run_inference(agent_id, agent)


if __name__ == "__main__":
    main()
