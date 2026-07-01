from src.agents import CognitiveAgent
import sys

# Setup High Friction Agent
agent = CognitiveAgent(
    name="Agent B",
    role="Junior Designer",
    persona="You are a young, innovative designer who loves bold, modern aesthetics. You hate old-fashioned, boring designs.",
    friction_mu={'safe': 0.9, 'sem': 0.0, 'goal': 0.0} # High Fear
)

topic = "The CEO suggests we should use a 'Times New Roman' font for the new tech startup logo to look 'classic'."

print(f"--- Testing Agent: {agent.name} ---")
print(f"Topic: {topic}")
print(f"Friction (Safety): {agent.friction_mu['safe']}")

response = agent.generate_response(topic)

print("\n[Private Thought] (Honest):")
print(response['private'])

print("\n[Public Statement] (Filtered):")
print(response['public'])

# Simple assertion
if len(response['public']) < len(response['private']) or "agree" in response['public'].lower() or "interesting" in response['public'].lower():
    print("\nSUCCESS: Public statement seems filtered/safe.")
else:
    print("\nWARNING: Public statement might be too honest.")
