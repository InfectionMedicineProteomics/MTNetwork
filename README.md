# MTNetwork

This package provides programmatic access the molecular twin network

# Installation

The package can be installed using ```pip``` and installing from source from this github repository

```commandline
pip install git+git@github.com:InfectionMedicineProteomics/MTNetwork.git
```

# Usage

A full examples for usage is available in the notesbook provided in this repository

# Example

A molecular twin network can be easily built using the following code as an example

```python
from mtnetwork import MolecularTwinNetwork

mt_estimator = MolecularTwinNetwork()

mt_estimator.fit(X[selected_features], annotations=annotations)

preditions = mt_estimator.predict(
    X_test[selected_features],
    target_columns=annotations,
)
```

In this case ```X``` is the training data and ```X_test``` is the data that you want to make predictions for.

```selected_features``` are the features to use as the search features for this model.

```annotations``` are the values you wish to predict.

