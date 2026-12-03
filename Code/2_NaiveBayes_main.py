import os
import numpy as np

from utils.utils import CSVReader, split_to_x_y
from models.NaiveBayesClassifier import GaussianNaiveBayes

np.random.seed(100)


def main():
    # ========================= EDIT HERE =========================
    """
    Choose dataset to use.

    [Dataset1]
    Input features | Feature1,Feature2,Feature3,Feature4,Feature5,Feature6
    Category features | Feature6
    output feature | Label 

    [Dataset2]
    Input features | Feature1,Feature2,Feature3,Feature4,Feature5,Feature6
    Category features | Feature1,Feature2,Feature3,Feature4
    output feature | Label 

    """
    
    DATA_NAME = "Dataset1"  # 'Dataset1', 'Dataset2'
    # =============================================================

    data_dir = {"Dataset1": "data1", "Dataset2": "data2" }

    # Load data
    dir_name = data_dir[DATA_NAME]
    path = os.path.join("./data", dir_name)

    data_reader = CSVReader(os.path.join(path, "train.csv"), "utf-8")
    train_data = data_reader.df.dropna()

    data_reader = CSVReader(os.path.join(path, "test.csv"), "utf-8")
    test_data = data_reader.df.dropna()

    # Split data
    train_x, train_y = split_to_x_y(train_data, train_data.columns.values)
    test_x, test_y = split_to_x_y(test_data, test_data.columns.values)
    num_data, num_features = train_x.shape

    print(f"> Dataset : {DATA_NAME}")
    print(f"> Number of data: {num_data}, Number of features: {num_features}")

    # Build model
    model = GaussianNaiveBayes(dir_name, num_features, num_data)

    # Train model
    model.fit(train_data)

    # Predict on train data
    pred_y = model.predict(train_x)
    train_y = train_y.values
    train_acc = np.sum((pred_y == train_y)) / len(train_y)
    print(f"Accuracy on Train Data : {train_acc:.4f}")

    # Predict on test data
    pred_y = model.predict(test_x)
    test_y = test_y.values
    test_acc = np.sum((pred_y == test_y)) / len(test_y)
    print(f"Accuracy on Test Data : {test_acc:.4f}")


if __name__ == "__main__":
    main()
