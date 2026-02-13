# Classification and Synthetic Data Generation in Julia

This repository contains Julia implementations for creating complex synthetic datasets and performing classification using both non-parametric (K-NN) and linear (Least Squares) methods.

---

## 1. Synthetic Dataset Generation

These functions generate challenging distributions used to test the limits of linear and non-linear classifiers.

* **Double Moon (`doublemoon`):** Generates two interlocking semi-circular "moons." This is a classic benchmark for non-linear classification, as the classes are not linearly separable when the vertical distance `d` is small or negative.

* **Concentric Gaussian (`concentGauss`):** Creates a central Gaussian cluster surrounded by a secondary "ring" distribution. This tests a model's ability to handle radially distributed data.
* **XOR Gaussian (`GaussX`):** Generates a single Gaussian distribution but labels points based on their quadrant (Q1/Q3 vs Q2/Q4). This creates a classic XOR problem where classes are interleaved.

---

## 2. Classification Algorithms

### K-Nearest Neighbors (K-NN)
The `predict_k_nn` function implements a classic non-parametric classifier that makes predictions based on local data density:
1.  **Distance Calculation:** Computes the squared Euclidean distance from a new point to all training points.
2.  **Neighbor Selection:** Uses `partialsortperm` for efficient retrieval of the $K$ closest points.
3.  **Majority Vote:** Predicts the label based on the sign of the sum of the $K$ nearest labels ($+1$ or $-1$).


### Least Squares Classification
The Least Squares approach treats classification as a regression problem using the **Normal Equation**:

* **One-Hot Encoding:** Categorical labels are converted into binary vectors using `myOneHot`.
* **Weight Fitting:** Computes the optimal weight matrix $\tilde{W}$ using:
    $$\tilde{W} = (\tilde{X}^T \tilde{X})^{-1} \tilde{X}^T T$$
* **Evaluation:** New data is projected onto the weight matrix to generate decision scores, which are then mapped back to original labels.

---

## 3. Implementation Details

### Data Structures
* **Feature Vectors:** Most functions use `Vector{Vector{Float64}}` to represent datasets, where each inner vector is a single observation.
* **Bias Term:** The Least Squares functions automatically handle the bias term by augmenting the feature matrix $\tilde{X}$ with a leading column of ones (the $x_0 = 1$ intercept).

### Key Utilities
* **`myOneHot` / `invOneHot`:** Essential tools for converting between scalar labels and binary classification matrices.
* **`circGauss`:** A utility for generating $D$-dimensional circular Gaussian samples by scaling and shifting standard normal noise.

---

## Technical Dependencies

* **Julia v1.6+**
* **LinearAlgebra**: For `norm()`, matrix multiplication, and solving systems of equations using the backslash (`\`) operator.
* **Random**: For stochastic data generation and dataset shuffling.
* **Plots**: For visualizing generated datasets and decision boundaries.

---

## Usage Example

```julia
# 1. Generate XOR Data
X, labels = GaussX(500, σ²=1.0)

# 2. Fit a Least Squares Classifier
W_tilde = LSclassify_fit(X, labels)

# 3. Predict using K-NN
new_point = [0.5, -0.5]
prediction = predict_k_nn(new_point, X, labels, 5)
