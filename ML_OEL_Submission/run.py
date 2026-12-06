#!/usr/bin/env python
"""Main entry point for ML Predictive Analytics project."""

import argparse
import sys
from pathlib import Path

from src.ml_pipeline import MLPipeline, PipelineConfig


def run_pipelines(args):
    """Run ML pipelines."""
    config = PipelineConfig(
        random_state=args.random_state,
        test_size=args.test_size,
        tune_hyperparameters=args.tune,
        feature_selection=args.feature_selection,
        n_features_to_select=args.n_features,
        scaling_method=args.scaling,
        generate_visualizations=not args.no_viz,
        save_models=not args.no_save_models,
        save_reports=not args.no_save_reports
    )

    pipeline = MLPipeline(config)

    if args.dataset == 'all' or args.dataset == 'wine_quality':
        print("Running Wine Quality pipeline...")
        pipeline.run_wine_quality_pipeline(tune=args.tune, generate_viz=not args.no_viz)

    if args.dataset == 'all' or args.dataset == 'breast_cancer':
        print("Running Breast Cancer pipeline...")
        pipeline.run_breast_cancer_pipeline(tune=args.tune, generate_viz=not args.no_viz)

    if args.dataset == 'all' or args.dataset == 'iris':
        print("Running Iris pipeline...")
        pipeline.run_iris_pipeline(tune_kmeans=args.tune, generate_viz=not args.no_viz)

    if args.save:
        pipeline.save_pipeline(args.save)
        print(f"Pipeline saved to {args.save}")

    # Print summary
    print("\nPipeline Summary:")
    print(pipeline.get_summary().to_string())


def run_api(args):
    """Run FastAPI server."""
    import uvicorn
    uvicorn.run("api.main:app", host=args.host, port=args.port, reload=args.reload)


def test_model(args):
    """Test a trained model with new data."""
    pipeline = MLPipeline.load_pipeline(args.model_path)

    # Create sample data based on dataset
    import pandas as pd
    import numpy as np

    if args.dataset == 'wine_quality':
        X_new = pd.DataFrame({
            'fixed_acidity': [7.0, 8.0, 7.5],
            'volatile_acidity': [0.5, 0.6, 0.55],
            'citric_acid': [0.2, 0.3, 0.25],
            'residual_sugar': [2.0, 3.0, 2.5],
            'chlorides': [0.05, 0.06, 0.055],
            'free_sulfur_dioxide': [10, 15, 12],
            'total_sulfur_dioxide': [30, 40, 35],
            'density': [0.995, 0.996, 0.9955],
            'pH': [3.2, 3.3, 3.25],
            'sulphates': [0.5, 0.6, 0.55],
            'alcohol': [10.0, 11.0, 10.5],
        })
    elif args.dataset == 'breast_cancer':
        X_new = pd.DataFrame({
            'mean_radius': [15.0, 20.0, 18.0],
            'mean_texture': [12.0, 25.0, 18.0],
            'mean_perimeter': [100.0, 130.0, 115.0],
            'mean_area': [800.0, 1200.0, 1000.0],
            'mean_smoothness': [0.1, 0.15, 0.12],
            'mean_compactness': [0.1, 0.2, 0.15],
            'mean_concavity': [0.05, 0.15, 0.1],
            'mean_concave_points': [0.03, 0.1, 0.06],
            'mean_symmetry': [0.18, 0.25, 0.2],
            'mean_fractal_dimension': [0.06, 0.08, 0.07],
            'radius_error': [0.5, 0.8, 0.6],
            'texture_error': [0.3, 0.5, 0.4],
            'perimeter_error': [2.0, 3.0, 2.5],
            'area_error': [20.0, 30.0, 25.0],
            'smoothness_error': [0.005, 0.01, 0.007],
            'compactness_error': [0.01, 0.02, 0.015],
            'concavity_error': [0.005, 0.01, 0.007],
            'concave_points_error': [0.003, 0.006, 0.004],
            'symmetry_error': [0.01, 0.02, 0.015],
            'fractal_dimension_error': [0.002, 0.003, 0.0025],
            'worst_radius': [18.0, 25.0, 22.0],
            'worst_texture': [15.0, 30.0, 22.0],
            'worst_perimeter': [120.0, 160.0, 140.0],
            'worst_area': [1000.0, 1500.0, 1250.0],
            'worst_smoothness': [0.12, 0.18, 0.15],
            'worst_compactness': [0.2, 0.3, 0.25],
            'worst_concavity': [0.15, 0.25, 0.2],
            'worst_concave_points': [0.1, 0.2, 0.15],
            'worst_symmetry': [0.22, 0.3, 0.25],
            'worst_fractal_dimension': [0.08, 0.1, 0.09],
        })
    elif args.dataset == 'iris':
        X_new = pd.DataFrame({
            'sepal_length': [5.1, 6.2, 5.5],
            'sepal_width': [3.5, 2.8, 3.2],
            'petal_length': [1.4, 4.5, 3.0],
            'petal_width': [0.2, 1.5, 1.0],
        })
    else:
        print(f"Unknown dataset: {args.dataset}")
        return

    predictions = pipeline.predict(args.dataset, X_new)
    print(f"Predictions: {predictions}")


def main():
    parser = argparse.ArgumentParser(description="ML Predictive Analytics")
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Run pipelines
    run_parser = subparsers.add_parser('run', help='Run ML pipelines')
    run_parser.add_argument('--dataset', choices=['wine_quality', 'breast_cancer', 'iris', 'all'],
                           default='all', help='Dataset to run')
    run_parser.add_argument('--random-state', type=int, default=42)
    run_parser.add_argument('--test-size', type=float, default=0.2)
    run_parser.add_argument('--tune', action='store_true', help='Enable hyperparameter tuning')
    run_parser.add_argument('--feature-selection', action='store_true')
    run_parser.add_argument('--n-features', type=int, default=None)
    run_parser.add_argument('--scaling', choices=['standard', 'minmax', 'robust'], default='standard')
    run_parser.add_argument('--no-viz', action='store_true')
    run_parser.add_argument('--no-save-models', action='store_true')
    run_parser.add_argument('--no-save-reports', action='store_true')
    run_parser.add_argument('--save', type=str, help='Save pipeline path')

    # Run API
    api_parser = subparsers.add_parser('api', help='Run API server')
    api_parser.add_argument('--host', default='0.0.0.0')
    api_parser.add_argument('--port', type=int, default=8000)
    api_parser.add_argument('--reload', action='store_true')

    # Test model
    test_parser = subparsers.add_parser('predict', help='Test trained model')
    test_parser.add_argument('--model-path', required=True)
    test_parser.add_argument('--dataset', required=True,
                            choices=['wine_quality', 'breast_cancer', 'iris'])

    args = parser.parse_args()

    if args.command == 'run':
        run_pipelines(args)
    elif args.command == 'api':
        run_api(args)
    elif args.command == 'predict':
        test_model(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()