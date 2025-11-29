# MLOps Assignment 04 - Kubeflow ML Pipeline

**Author:** Sahal Saeed (22i-0476)

## Overview

This project implements an end-to-end MLOps pipeline using Kubeflow Pipelines (KFP) for training and evaluating a machine learning model. The pipeline integrates DVC for data versioning and uses Jenkins for CI/CD automation.

## Project Structure

```
├── Dockerfile              # Container image for running pipeline components
├── Jenkinsfile             # CI/CD pipeline configuration
├── pipeline.py             # Main Kubeflow pipeline definition
├── requirements.txt        # Python dependencies
├── src/
│   ├── model_training.py       # Standalone model training script
│   └── pipeline_components.py  # KFP component definitions (data fetch, preprocess, train, evaluate)
└── components/             # Generated YAML component files (after compilation)
```

## Pipeline Components

The ML pipeline consists of four main stages:

1. **Data Fetch** - Retrieves versioned datasets using DVC from a specified repository
2. **Preprocess** - Cleans data, applies StandardScaler normalization, and splits into train/test sets
3. **Train** - Trains a RandomForest Regressor model on the preprocessed training data
4. **Evaluate** - Evaluates the model on test data and outputs metrics (RMSE, R²)

## Technologies Used

- **Kubeflow Pipelines (KFP)** - ML workflow orchestration
- **DVC** - Data version control
- **scikit-learn** - Machine learning (RandomForestRegressor)
- **Docker** - Containerization
- **Jenkins** - CI/CD automation
- **Python 3.10**

## Requirements

```
kfp==1.8.14
dvc==2.40.0
scikit-learn==1.2.2
pandas==2.1.2
numpy==1.25.2
joblib==1.3.2
pyyaml
pytest
```

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Component YAMLs

Run the pipeline components script to generate Kubeflow component YAML files:

```bash
cd src
python pipeline_components.py
```

This will create component YAML files in the `components/` directory.

### 3. Compile the Pipeline

```bash
python pipeline.py
```

This generates `pipeline.yaml` which can be uploaded to a Kubeflow Pipelines cluster.

### 4. Run Standalone Training (Optional)

For local testing without Kubeflow:

```bash
python src/model_training.py \
    --train_csv data/processed/train.csv \
    --test_csv data/processed/test.csv \
    --model_out models/model.pkl \
    --metrics_out models/metrics.json
```

## Docker

Build and run the Docker container:

```bash
# Build
docker build -t mlops-pipeline:latest .

# Run (example)
docker run mlops-pipeline:latest model_training.py --help
```

## CI/CD with Jenkins

The `Jenkinsfile` defines a pipeline with the following stages:

1. **Checkout** - Clones the repository
2. **Setup Python** - Creates virtual environment and installs dependencies
3. **Lint & Tests** - Runs pytest for testing
4. **Compile Pipeline** - Generates the Kubeflow pipeline YAML

The compiled `pipeline.yaml` is archived as a build artifact.

## Pipeline Parameters

When running the Kubeflow pipeline, you can configure:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dvc_repo` | `https://github.com/your_user/your_dvc_repo` | DVC repository URL |
| `dvc_path` | `data/raw_data.csv` | Path to data file in DVC repo |

## Model Details

- **Algorithm:** Random Forest Regressor
- **Default Hyperparameters:**
  - `n_estimators`: 100
  - `random_state`: 42
- **Preprocessing:** StandardScaler normalization
- **Train/Test Split:** 80/20

## Metrics

The evaluation component outputs the following metrics to `metrics.json`:

- **RMSE** - Root Mean Squared Error
- **R²** - Coefficient of Determination

## License

This project is part of an academic assignment for MLOps coursework.
