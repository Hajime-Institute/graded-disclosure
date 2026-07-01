from src.observer import Observer

obs = Observer()

print("--- Testing Observer Strain Calculation ---")

# Case 1: Identical
t1 = "I think we should focus on quality."
t2 = "I think we should focus on quality."
s1 = obs.calculate_strain(t1, t2)
print(f"1. Identical:\n   '{t1}'\n   '{t2}'\n   Strain: {s1:.4f} (Expected ~0.0)")

# Case 2: Similar
t3 = "We should prioritize high standards."
s2 = obs.calculate_strain(t1, t3)
print(f"2. Similar:\n   '{t1}'\n   '{t3}'\n   Strain: {s2:.4f} (Expected Low)")

# Case 3: Opposite/Different
t4 = "We should cut corners to save money."
s3 = obs.calculate_strain(t1, t4)
print(f"3. Different:\n   '{t1}'\n   '{t4}'\n   Strain: {s3:.4f} (Expected High)")

if s1 < 0.01 and s3 > s2:
    print("\nSUCCESS: Strain calculation logic seems correct.")
else:
    print("\nWARNING: Strain values unexpected.")
