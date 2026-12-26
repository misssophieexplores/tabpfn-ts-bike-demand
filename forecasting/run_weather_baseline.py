"""
Runs the models of one city in the weather scenarios of config.py. Called by main.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from run_experiments import ForecastingExperiment, build_models, load_and_prepare_data


def main(config=None, no_confirm=False, model_keys=None):
    """Run the models of one city.

    Parameters
    ----------
    config : ForecastConfig
        City config (get_config() of config_<city>.py). Required.
    no_confirm : bool, optional
        Skip the confirmation prompt (main.py sets True).
    model_keys : list of str, optional
        Only these models (keys of run_experiments.MODEL_KEYS). None = PAPER_MODEL_KEYS.
    """

    if config is None:
        raise ValueError(
            "run_weather_baseline.main() requires a city config "
            "(use get_config() from config_<city>.py)"
        )


    df, dataset_name = load_and_prepare_data(config)
    if config.dataset_name is None:
        config.dataset_name = dataset_name
    if config.experiment_name is None or config.experiment_name.startswith("None"):
        config.experiment_name = f"{config.dataset_name}_{config.results_version}"

    all_models = build_models(config, model_keys)

    scenarios = ["clean_only"] + list(config.degradation_scales)
    if config.only_scenarios:          # ONLY_SCENARIOS
        unknown = [s for s in config.only_scenarios if s not in scenarios]
        if unknown:
            raise ValueError(f"ONLY_SCENARIOS: unknown scenarios {unknown}; available {scenarios}")
        scenarios = [s for s in scenarios if s in config.only_scenarios]

    # Confirm before starting (skipped when called programmatically)
    if not no_confirm:
        response = input("Start baseline run? [y/N]: ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    
    experiment = ForecastingExperiment(
        config=config,
        output_dir=config.output_dir,
        experiment_name=config.experiment_name
    )
    
    try:
        results_df = experiment.run_all_experiments(
            models=all_models,
            df=df,
            scenarios=scenarios,
            verbose=config.verbose
        )
        
        if config.verbose and len(results_df) > 0:
            print("\nBy Model and Scenario:")
            summary = results_df.groupby(['model', 'weather_scenario'])[
                ['MAE_mean', 'RMSE_mean', 'MASE_mean']
            ].mean().round(2)
            print(summary)
            
            print("\nBy Scenario:")
            scenario_summary = results_df.groupby('weather_scenario')[
                ['MAE_mean', 'RMSE_mean', 'MASE_mean']
            ].mean().round(2)
            print(scenario_summary)
            
            # Degradation impact analysis (for models with covariates)
            cov_results = results_df[results_df['model_uses_covariates'] == True]
            
            if len(cov_results) > 0:
                print("\nDegradation Impact (models with covariates only):")
                
                for model_name in cov_results['model'].unique():
                    model_data = cov_results[cov_results['model'] == model_name]
                    
                    clean_data = model_data[model_data['weather_scenario'] == 'clean_only']
                    deg_data = model_data[model_data['weather_scenario'] == 'degraded']
                    
                    if len(clean_data) > 0 and len(deg_data) > 0:
                        clean_mae = clean_data['MAE_mean'].mean()
                        deg_mae = deg_data['MAE_mean'].mean()
                        impact = deg_mae - clean_mae
                        impact_pct = (impact / clean_mae) * 100
                        
                        print(f"  {model_name:20s}: {clean_mae:6.1f} → {deg_mae:6.1f} "
                              f"({impact:+6.1f}, {impact_pct:+5.1f}%)")
        
        output_file = experiment.save_results(results_df)
        print(f"\nResults saved to: {output_file}")
        detailed = f"{config.output_dir}/detailed_results_master_{config.results_version}.csv"
        print(f"Detailed results saved to: {detailed}")
        
    except KeyboardInterrupt:
        print("\n\nInterrupted - Progress saved to checkpoint")
        print("Restart with same experiment name to resume")
        raise
    except Exception as e:
        import traceback
        error_log_path = Path(config.output_dir) / f"errors_{config.results_version}.log"
        error_log_path.parent.mkdir(exist_ok=True)
        print(f"\n[FAILED] {config.dataset_name}: {e}")
        print(f"  See {error_log_path} for details")
        with open(error_log_path, "a") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"[{__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] FAILED: {config.dataset_name}\n")
            f.write(f"{'='*80}\n")
            traceback.print_exc(file=f)
        raise
    finally:
        if hasattr(experiment, "finish"):
            experiment.finish()
