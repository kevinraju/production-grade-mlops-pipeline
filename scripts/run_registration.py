
"""Execute the MLflow model registration pipeline."""

from src.model_registry.register import register_model


def main():
    print("Starting MLflow model registration...")

    results = register_model()

    print("\nMODEL REGISTRATION REPORT")
    print("=" * 50)

    print(f"Model name:          {results['model_name']}")
    print(f"Model version:       {results['model_version']}")
    print(f"Selected candidate:  {results['selected_candidate']}")

    print("\nMODEL PERFORMANCE")
    print("-" * 50)

    print(
        f"Validation F1:       "
        f"{results['validation_f1_score']:.4f}"
    )
    print(
        f"Final test F1:       "
        f"{results['test_f1_score']:.4f}"
    )

    print("\nMLFLOW DETAILS")
    print("-" * 50)

    print(f"Run ID:              {results['run_id']}")
    print(f"Model URI:           {results['model_uri']}")
    print(f"Tracking URI:        {results['tracking_uri']}")

    print("\nModel registered successfully!")


if __name__ == "__main__":
    main()
