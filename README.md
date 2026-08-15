# Neural Network From Scratch

## Overview
This repository contains a complete, from-scratch implementation of a simple **Feedforward Neural Network with one hidden layer** in Python and NumPy. The network is trained and evaluated on the classic Iris flower dataset for multi-class classification.

**This project is a practice lab assignment for CSE AIML (T.Y. Tech) under the Course: Generative AI Lab.**

---

## Objective
The objective of this assignment is to understand the mathematical and programmatic inner workings of artificial neural networks. We implement all elements of the network manually, without relying on high-level deep learning frameworks (like TensorFlow, Keras, or PyTorch) or utility libraries (like scikit-learn).

The implementation focuses on:
- Manual feedforward propagation.
- Implementation of activation functions (ReLU, Softmax) and their derivatives.
- Manual derivation and implementation of backpropagation using the chain rule.
- Parameter updates using Gradient Descent optimization.
- Multi-class classification evaluation (accuracy, predictions comparison).
- Data leakage prevention by partitioning train/test splits before standardizing features.

---

## Dataset
We use the classic **Iris Dataset** from the UCI Machine Learning Repository:
- **150 samples** in total (50 for each of the three species).
- **4 numerical input features**:
  1. Sepal Length (Cm)
  2. Sepal Width (Cm)
  3. Petal Length (Cm)
  4. Petal Width (Cm)
- **3 target classes** (species):
  1. `Iris-setosa` (Class 0)
  2. `Iris-versicolor` (Class 1)
  3. `Iris-virginica` (Class 2)

---

## Neural Network Architecture
The network uses a 3-layer architecture:

$$\text{Input Layer (4 neurons)} \rightarrow \text{Hidden Layer (8 neurons + ReLU)} \rightarrow \text{Output Layer (3 neurons + Softmax)}$$

```text
       Input Layer
        4 neurons
            ↓
      [Weights: W1 (4x8)]
      [Biases:  b1 (1x8)]
            ↓
       Hidden Layer
        8 neurons
          ReLU
            ↓
      [Weights: W2 (8x3)]
      [Biases:  b2 (1x3)]
            ↓
       Output Layer
        3 neurons
         Softmax
            ↓
     Predicted Class
```

- **Input Layer**: 4 neurons, one for each standardized physical feature. It performs no computation.
- **Hidden Layer**: 8 neurons, using the **ReLU** activation function to introduce non-linearity.
- **Output Layer**: 3 neurons, using the **Softmax** activation function to produce a probability distribution representing the classification likelihood for each Iris species.

There are **two sets of trainable weights and biases**:
1. **Input $\rightarrow$ Hidden**: Weights $W_1 \in \mathbb{R}^{4 \times 8}$ and bias $b_1 \in \mathbb{R}^{1 \times 8}$
2. **Hidden $\rightarrow$ Output**: Weights $W_2 \in \mathbb{R}^{8 \times 3}$ and bias $b_2 \in \mathbb{R}^{1 \times 3}$

---

## Technologies Used
- **Python** (Standard Library)
- **NumPy** (Scientific Computing & Matrix operations)
- **Pandas** (Data loading and tabular analysis)
- **Matplotlib** (Data visualization & plots)
- **Jupyter Notebook** (Interactive lab documentation)

---

## Concepts Implemented
- **Data Preprocessing**: Target label one-hot encoding and separation of inputs and targets.
- **Train-Test Split**: Custom NumPy-based random shuffling and split (80% train / 20% test) using raw features with a fixed seed (`42`) for reproducibility.
- **Feature Standardization**: Prevented **data leakage** by standardizing features *after* train-test split. The mean ($\mu_{\text{train}}$) and standard deviation ($\sigma_{\text{train}}$) are computed *only* on the training set, and the same parameters are used to standardize both sets.
- **Activation Functions**: ReLU, ReLU derivative, and numerically stable Softmax functions.
- **Forward Pass**: Multi-layer matrix multiplications, bias additions, and activations.
- **Loss Function**: Categorical Cross-Entropy Loss (with log clipping).
- **Backpropagation**: Explicit derivation and code implementation of error gradients ($dZ_2, dW_2, db_2, dA_1, dZ_1, dW_1, db_1$) using the chain rule.
- **Gradient Descent**: Parameter updates ($\theta = \theta - \alpha \nabla_{\theta} J$).
- **Model Training**: A manual training loop tracking training loss over epochs.
- **Evaluation**: Custom calculation of test set classification accuracy.

---

## Project Structure
```text
Neural-Network-From-Scratch/
│
├── Dhanashri_Khatavkar_GenerativeAILabAssignment.ipynb
│
├── dataset/
│   └── iris.csv
│
├── screenshots/
│   ├── loss_plot.png
│   └── prediction_distribution.png
│
└── README.md
```

---

## How to Run
1. Ensure Python 3.10+ is installed on your system.
2. Install the required scientific packages if they are not already available:
   ```bash
   pip install numpy pandas matplotlib jupyter
   ```
3. Clone this repository and navigate to its directory:
   ```bash
   git clone https://github.com/Dhanashri1010/Neural-Network-From-Scratch
   cd Neural-Network-From-Scratch
   ```
4. Start the Jupyter notebook server:
   ```bash
   jupyter notebook
   ```
5. Open the notebook `Dhanashri_Khatavkar_GenerativeAILabAssignment.ipynb` and run all cells sequentially.

---

## Results
Below are the actual results obtained from executing the notebook with a seed of `42`, learning rate $\alpha = 0.1$, and $1000$ training epochs:

- **Initial Training Loss (Epoch 1)**: `1.551613`
- **Final Training Loss (Epoch 1000)**: `0.055204`
- **Final Test Set Accuracy**: `93.33%` (28 out of 30 test samples classified correctly)

### Loss Convergence Plot
The training loss decreased smoothly and stably, showing successful gradient descent convergence:

![Training Loss Curve](screenshots/loss_plot.png)

### Test Set Prediction Distribution
The distribution of correct vs incorrect predictions on the 20% test set is shown below:

![Test Set Predictions](screenshots/prediction_distribution.png)

---

## GitHub Repository
The source code and notebook are hosted at:
[https://github.com/Dhanashri1010/Neural-Network-From-Scratch](https://github.com/Dhanashri1010/Neural-Network-From-Scratch)
