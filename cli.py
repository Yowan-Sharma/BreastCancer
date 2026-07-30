import argparse
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from pipeline.train_ieee_pipeline import run_full_ieee_pipeline

def main():
    parser = argparse.ArgumentParser(description="Biology-Driven Explainable AI Framework for Organ-Specific Breast Cancer Metastasis Prediction (IEEE Version)")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Command: train
    train_parser = subparsers.add_parser("train", help="Run end-to-end IEEE pipeline, AMSOE model search, & ablation studies")
    train_parser.add_argument("--config", type=str, default="./config/config.yaml", help="Path to config yaml")

    # Command: predict
    predict_parser = subparsers.add_parser("predict", help="Predict organ metastasis risk for a sample")
    predict_parser.add_argument("--sample-id", type=str, help="Sample ID or gene vector")

    # Command: test
    test_parser = subparsers.add_parser("test", help="Run pytest unit test suite")

    args = parser.parse_args()

    if args.command == "train" or args.command is None:
        run_full_ieee_pipeline()
    elif args.command == "predict":
        print(f"Sample prediction mode initialized for sample: {args.sample_id}")
    elif args.command == "test":
        import pytest
        sys.exit(pytest.main(["tests/"]))

if __name__ == "__main__":
    main()
