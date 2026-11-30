from pyspark import pipelines as dp
from sklearn.datasets import load_iris


@dp.table(
    name="iris_dataset",
    comment="Iris flower dataset prepared for classification"
)
def iris_dataset():
    iris = load_iris(as_frame=True)

    pdf = iris.frame.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )

    pdf["species"] = pdf["target"].map(
    lambda target: str(iris.target_names[int(target)])
    )

    return spark.createDataFrame(pdf)
