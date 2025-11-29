# pipeline.py
import kfp
from kfp import dsl
from kfp.components import load_component_from_file

# load compiled YAML components
data_fetch_op = load_component_from_file("components/data_fetch_component.yaml")
preprocess_op = load_component_from_file("components/preprocess_component.yaml")
train_op = load_component_from_file("components/train_component.yaml")
evaluate_op = load_component_from_file("components/evaluate_component.yaml")


@dsl.pipeline(
    name="mlops-kubeflow-boston-pipeline",
    description="Simple pipeline: dvc fetch -> preprocess -> train -> evaluate",
)
def ml_pipeline(repo_url: str = "https://github.com/your_user/your_dvc_repo",
                dataset_path: str = "data/raw_data.csv") -> None:
    """Kubeflow pipeline wiring: fetch -> preprocess -> train -> evaluate.

    Args:
        repo_url: URL to the DVC repository containing the dataset.
        dataset_path: Path to the dataset file inside the DVC repo.
    """
    # fetch
    fetched_task = data_fetch_op(repo_url=repo_url, data_path=dataset_path, destination_csv="/tmp/raw_data.csv")

    # preprocess
    preprocess_task = preprocess_op(in_csv=fetched_task.output, train_out="/tmp/train.csv", test_out="/tmp/test.csv")

    # train
    train_task = train_op(train_csv=preprocess_task.outputs['train_csv'], model_out="/tmp/model.pkl")

    # evaluate
    evaluate_task = evaluate_op(test_csv=preprocess_task.outputs['test_csv'], model_in=train_task.output, metrics_out="/tmp/metrics.json")


if __name__ == "__main__":
    # compile pipeline to YAML
    kfp.compiler.Compiler().compile(ml_pipeline, "pipeline.yaml")
    print("pipeline.yaml generated")
