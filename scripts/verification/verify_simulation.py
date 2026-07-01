from src.simulation import RoundTable
import json

# Test Case: High Semantic Friction (Conflicting Definitions)
friction = {'safe': 0.5, 'sem': 1.0, 'goal': 0.0}
topic = "Develop a catchphrase for a 'Neo-Retro Cafe' targeting Gen Z."

print(f"--- Starting Simulation Verification ---")
print(f"Topic: {topic}")
print(f"Friction: {friction}")

rt = RoundTable(topic, friction)
rt.max_turns = 3  # Limit to 3 turns for test

history = rt.run_simulation()

print("\n--- Simulation History (First 2 entries) ---")
print(json.dumps(history[:2], indent=2))

# Check if definitions were injected (indirectly via output)
print("\n--- Checking for Semantic Conflict ---")
# We expect Agent A to talk about Luxury and Agent B to talk about Kitsch/Neon
for log in history:
    if log['agent'] == "Agent A (Leader)":
        print(f"Agent A said: {log['public']}")
    if log['agent'] == "Agent B (Gen-Z)":
        print(f"Agent B said: {log['public']}")
