import sys
import os

# Ensure src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.experiment import ExperimentRunner
import json
import pandas as pd

def run_comparison():
    output_dir = "results/model_comparison"
    runner = ExperimentRunner(output_dir=output_dir)
    
    models = ["gpt-5-mini", "gpt-5-nano"]
    
    # Configuration
    n_values = [3]
    diversities = ["High"]
    # We focus on the most contrasting topologies
    topologies = ["All High", "User-Low"]
    trials = 2 # 2 trials to get an average
    
    comparison_results = []
    
    for model in models:
        print(f"\n========== Running for Model: {model} ==========")
        # Note: run_experiment writes to its own file, but returns list of dicts.
        # We need to be careful if run_experiment overwrites the same file every time.
        # It appends to list and writes. But we want to aggregate ourselves.
        # Ideally we'd modify run_experiment to accept a custom filename or we manage it.
        # For now, we just take the returned list.
        
        # We might need to handle the fact that run_experiment's internal storage might reset or persist awkwardly.
        # But looking at code: `results = []` at start of method. So it's fresh per call.
        
        results = runner.run_experiment(
            trials_per_setting=trials,
            n_values=n_values,
            diversities=diversities,
            topologies=topologies,
            use_phased=True,
            enable_observer=True,
            model_name=model
        )
        
        # Add model info to results
        for r in results:
            r['model'] = model
            comparison_results.append(r)
            
    # Save combined results
    output_file = "results/model_comparison_results.json"
    with open(output_file, "w") as f:
        json.dump(comparison_results, f, indent=2)
        
    print(f"\nSaved comparison results to {output_file}")
    
    # Analysis
    df = pd.DataFrame(comparison_results)
    print("\n--- Model Comparison Summary ---")
    
    # Group by Model and Topology to see Consensus Turns and Strain
    summary = df.groupby(['model', 'topology']).agg({
        'consensus_turns': 'mean',
        'total_strain': 'mean'
    }).reset_index()
    
    print(summary)
    
    # Check for "User-Specific Low" explosion differences
    print("\n--- Impact of User-Specific Low (Bullying) ---")
    try:
        pivot_turns = summary.pivot(index='model', columns='topology', values='consensus_turns')
        if 'All High' in pivot_turns.columns and 'User-Low' in pivot_turns.columns:
            pivot_turns['Ratio (User-Low / All High)'] = pivot_turns['User-Low'] / pivot_turns['All High']
            print("Consensus Turns:")
            print(pivot_turns[['All High', 'User-Low', 'Ratio (User-Low / All High)']])
            
        pivot_strain = summary.pivot(index='model', columns='topology', values='total_strain')
        if 'All High' in pivot_strain.columns and 'User-Low' in pivot_strain.columns:
            print("\nTotal Strain:")
            print(pivot_strain[['All High', 'User-Low']])
    except Exception as e:
        print(f"Could not calculate pivot tables: {e}")

if __name__ == "__main__":
    run_comparison()
