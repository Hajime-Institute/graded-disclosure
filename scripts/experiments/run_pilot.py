from src.experiment import ExperimentRunner

runner = ExperimentRunner()

# Pilot Configuration
mu_values = [0.0, 0.5, 0.9]
trials = 1

print("--- Starting Pilot Study ---")
runner.run_experiment(mu_values, trials_per_mu=trials)
print("--- Pilot Study Complete ---")
