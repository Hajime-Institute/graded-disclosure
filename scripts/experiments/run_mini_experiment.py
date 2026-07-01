from src.experiment import ExperimentRunner
import json

def run_mini():
    runner = ExperimentRunner()
    
    print("--- Starting Specific Experiment (N=2, Div=3, Trust=3) ---")
    results = runner.run_experiment(
        trials_per_setting=1,
        n_values=[2],
        diversities=["High", "Medium", "Low"],
        topologies=["All High", "All Low", "Mixed"]
    )
    
    print(f"\n--- Experiment Complete ---")
    print(f"Total Records: {len(results)}")
    
    # Quick Validation
    print("\n[Validation]")
    for r in results[:5]: # Show first 5
        print(f"N={r['n']}, Topo={r['topology']}, Turns={r['consensus_turns']}, Strain={r['total_strain']:.2f}")

if __name__ == "__main__":
    run_mini()
