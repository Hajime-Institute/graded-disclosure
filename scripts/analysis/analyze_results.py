import json
import pandas as pd

def analyze():
    try:
        with open('data/logs/experiment_results.json', 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("No results file found.")
        return

    rows = []
    for entry in data:
        rows.append({
            'Topic': entry['topic'],
            'Diversity': entry['diversity'],
            'Topology': entry['topology'],
            'Turns': entry['consensus_turns'],
            'Strain': entry['total_strain']
        })

    df = pd.DataFrame(rows)
    
    print("\n--- Summary by Topology ---")
    print(df.groupby('Topology')[['Turns', 'Strain']].mean())

    print("\n--- Summary by Diversity ---")
    print(df.groupby('Diversity')[['Turns', 'Strain']].mean())

    print("\n--- Summary by Topic ---")
    print(df.groupby('Topic')[['Turns', 'Strain']].mean())
    
    print("\n--- Detailed Breakdown ---")
    print(df.groupby(['Topic', 'Diversity', 'Topology'])[['Turns', 'Strain']].mean())

if __name__ == "__main__":
    analyze()
