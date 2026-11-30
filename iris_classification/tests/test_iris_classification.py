
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def test_iris_dataset():
    iris = load_iris()

    assert iris.data.shape == (150, 4)
    assert len(iris.target) == 150
    assert len(set(iris.target)) == 3


def test_random_forest_training():
    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    assert accuracy >= 0.80
