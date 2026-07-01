from src.simulation import RoundTable
import json

print("--- Testing Extended Features ---")

# 1. Test Consensus Detection (Low Friction -> Should agree eventually)
print("\n[Test 1] Consensus Detection (Mu=0.0, N=3)")
rt = RoundTable("Simple math problem: 1+1=?", {'safe': 0.0, 'sem': 0.0, 'goal': 0.0}, num_agents=3, task_type="logic")
rt.max_turns = 5
history = rt.run_simulation()
print(f"Turns taken: {len(history)} (Expected < 5 if consensus works)")

# 2. Test Variable N (N=5)
print("\n[Test 2] Variable N (N=5)")
rt2 = RoundTable("Test Topic", {'safe': 0.0}, num_agents=5)
print(f"Number of agents created: {len(rt2.agents)}")
print(f"Agent names: {[a.name for a in rt2.agents]}")

# 3. Test Task Type (Logic)
print("\n[Test 3] Task Type (Logic)")
rt3 = RoundTable("Logic Task", {'safe': 0.0, 'sem': 1.0}, task_type="logic")
agent_a = rt3.agents[0]
print(f"Agent A Persona (Logic): {agent_a.persona}")
if "Depth-First Search" in agent_a.persona:
    print("SUCCESS: Logic persona injected.")
else:
    print("WARNING: Logic persona NOT found.")
