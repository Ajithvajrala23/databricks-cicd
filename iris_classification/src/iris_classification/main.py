
import argparse

import mlflow
import mlflow.sklearn
from databricks.sdk.runtime import spark
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(
        description="Iris flower classification training job"
    )
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    args = parser.parse_args()

    # Read the dataset created by the Databricks ETL pipeline
    table_name = (
        f"`{args.catalog}`.`{args.schema}`.`iris_dataset`"
    )
    df = spark.table(table_name).toPandas()

    # Prepare features and target
    feature_columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    X = df[feature_columns]
    y = df["target"]

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Train Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )

    # Set an explicit MLflow workspace experiment
    mlflow.set_experiment(
        "/Users/ajith.vajrala@gmail.com/iris_classification"
    )

    with mlflow.start_run():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="macro")

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 5)
        mlflow.log_param("test_size", 0.2)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1)

        mlflow.set_tags({
            "project": "iris_classification",
            "catalog": args.catalog,
            "schema": args.schema,
            "training_table": table_name,
        })

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="iris_model",
            input_example=X_test.head(5),
        )

        print(f"Training records: {len(X_train)}")
        print(f"Testing records: {len(X_test)}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {f1:.4f}")

    print("Iris classification training completed successfully.")


if __name__ == "__main__":
    main()
