
"""Execute the MLflow model registration pipeline."""

from src.model_registry.register import register_model


def main():

    print("Starting MLflow model registration...")

    results = register_model()

    print("\nMODEL REGISTRATION REPORT")
    print("=" * 45)

    print(f"Model name:    {results['model_name']}")
    print(f"Model version: {results['model_version']}")
    print(f"Selected candidate: {results['selected_candidate']}")
    print(f"F1 score:           {results['f1_score']:.4f}")
    print(f"Run ID:        {results['run_id']}")
    print(f"Model URI:     {results['model_uri']}")

    print("\nMLflow Tracking")
    print("-" * 45)
    print(results["tracking_uri"])

    print("\nModel registered successfully!")


if __name__ == "__main__":
    main()
