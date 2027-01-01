# Reading old Japanese with little data (Kuzushiji-MNIST)

**Question:** how far can a model get on cursive Japanese characters with only a few
examples? Compared: k-NN, perceptron, decision tree, logistic regression (scikit-learn)
and a small CNN (PyTorch), with and without augmentation, plus two clustering methods.

Author: Daniil Tadevosian

## Run

    pip install -r requirements.txt
    python run.py

Tested with Python 3.11 and NumPy 1.x.

The data is downloaded on first run.

## Method

- Hyperparameters are chosen on a validation set taken from the training data.
  The test set is used only to report results.
- Each training size is repeated with three random samples.

## Results

![Test accuracy against training images per class](learning_curves.png)

The full story is in `dashboard.html` (download it and open it in a browser).

- With 50 images per class, augmentation raised CNN accuracy from 69.6% to 75.2%.
  The gain shrank as data grew and was gone at 1000 per class.
- The augmented CNN with 100 images per class (80.9%) came close to k-NN
  with 500 (81.9%).
- Augmentation barely helped logistic regression with little data and hurt it
  with more. A likely reason, not tested here, is that a linear model cannot
  absorb shifts and rotations.
- k-NN was the strongest classical method.
- Clusters matched the true classes only partly (ARI: k-means 0.32,
  k-medoids 0.20).

Limits: three training samples per size. The CNN was always trained for 1500 steps,
so it may be undertrained on large augmented sets. Classical models were tuned once,
at 500 images per class without augmentation, and those settings were reused everywhere,
which may disadvantage them at other sizes.

## Background and credits

This project grew out of a university project on Fashion-MNIST. A classmate
helped with the presentation of that project. This version was restructured
with the help of an AI assistant.

Dataset: Kuzushiji-MNIST (KMNIST), created by CODH, licensed CC BY-SA 4.0.
