
"""Run the customer churn data-ingestion stage."""

from src.data_ingestion.ingest import (
    load_dataset,
    print_dataset_summary,
)


def main():
    dataframe = load_dataset()
    print_dataset_summary(dataframe)


if __name__ == "__main__":
    main()
