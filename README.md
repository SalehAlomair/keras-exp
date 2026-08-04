# Fashion-MNIST Classification Report

## 1. Overview

This project trains a neural network to classify clothing images from the Fashion-MNIST
dataset into 10 categories. The dataset has 60,000 training images and 10,000 test images,
all 28x28 grayscale. A baseline model and three experiments were built and compared to find
the best architecture.

## 2. Data Preparation

- Checked the shapes: 60,000 training images and 10,000 test images, all 28x28.
- Checked class balance: exactly 6,000 images per class in training, so the dataset is
  balanced.
- Checked pixel values before preprocessing: range was 0 to 255.
- Normalized pixel values to 0 to 1 by dividing by 255.
- Split the training data into train (90%) and validation (10%) sets using stratified
  sampling, so class balance is kept in both. Random state was fixed at 42 for
  reproducibility.
- Labels were kept as plain integers since sparse_categorical_crossentropy was used as the
  loss function, so one-hot encoding was not needed.

## 3. Model Architectures

All models were trained for 20 epochs with batch size 32 on the same train/validation split.

| Model | Architecture | Activation | Regularization | Optimizer | Trainable Params |
|---|---|---|---|---|---|
| Baseline | 1 hidden layer (512 units) | ReLU | None | Adam | 407,050 |
| Experiment 1 | 3 hidden layers (512, 256, 128) | ReLU | None | Adam | 567,434 |
| Experiment 2 | 3 hidden layers (512, 256, 128) | ReLU | BatchNorm + Dropout | SGD | 568,970 |
| Experiment 3 (Final) | 3 hidden layers (512, 256, 128) | Sigmoid | BatchNorm + Dropout | Adam | 568,970 |

**Experiment 1** tested if adding more layers improves accuracy, keeping everything else the
same as the baseline.

**Experiment 2** added BatchNormalization and Dropout to the same architecture as Experiment
1, to see if it reduces overfitting. The optimizer was also changed to SGD.

**Experiment 3** kept the regularization from Experiment 2 but switched to sigmoid activation
and Adam optimizer. This was chosen as the final model.

## 4. Results

### 4.1 Training and Validation Results (last epoch)

| Model | Train Acc | Val Acc | Train-Val Gap |
|---|---|---|---|
| Baseline | 93.9% | 90.7% | 3.2% |
| Experiment 1 | 93.6% | 89.7% | 3.9% |
| Experiment 2 | 88.1% | 88.8% | -0.7% |
| Experiment 3 (Final) | 90.3% | 88.6% | 1.7% |

The baseline and Experiment 1 have the biggest gap between train and validation accuracy,
which means they are overfitting a bit. Adding more layers alone (Experiment 1) did not
actually improve validation accuracy compared to the baseline, it just made the gap bigger.

Experiment 2 removed almost all of the gap, which shows BatchNorm and Dropout work well for
reducing overfitting here. Experiment 3 keeps most of that benefit while still training well,
which is why it was picked as the final model.

### 4.2 Final Model Test Results

Tested once on the 10,000 test images, after training was finished:

- Test accuracy: 88%
- Macro avg F1: 0.87
- Weighted avg F1: 0.87

Per class results:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| T-shirt/top | 0.77 | 0.90 | 0.83 |
| Trouser | 0.98 | 0.97 | 0.98 |
| Pullover | 0.70 | 0.88 | 0.78 |
| Dress | 0.92 | 0.88 | 0.90 |
| Coat | 0.79 | 0.76 | 0.78 |
| Sandal | 0.99 | 0.95 | 0.97 |
| Shirt | 0.77 | 0.52 | 0.62 |
| Sneaker | 0.91 | 0.99 | 0.95 |
| Bag | 0.98 | 0.97 | 0.98 |
| Ankle boot | 0.97 | 0.94 | 0.96 |

Shirt was the worst class by far (F1 = 0.62). The model mixed it up mostly with T-shirt/top,
Pullover and Coat. These are all upper body clothes that look similar in shape at low
resolution. Trouser, Sandal, Bag, Sneaker and Ankle boot did the best, since they have more
distinct shapes.

### 4.3 Error Analysis

Looking at misclassified images, most mistakes were between T-shirt/top, Pullover, Shirt and
Coat. This matches the per class table above. These classes look similar at 28x28 resolution
because the model only sees a flat array of pixels, not the actual shape structure, so small
details like collar or sleeve length get lost.

## 5. Discussion Questions

**Why this final architecture?**
Experiment 3 gave the best balance between accuracy and overfitting. The train-val gap was
only 1.7%, much better than the baseline's 3.2%, while still training to a good accuracy.

**What evidence shows it is better than the baseline?**
The baseline had higher validation accuracy (90.7% vs 88.6%) but a bigger gap between train
and validation accuracy, meaning it generalizes worse. Experiment 3 gives up a small amount
of accuracy in exchange for a model that is more stable and less likely to overfit on new
data.

**Which classes were hardest to tell apart, and why?**
Shirt, T-shirt/top, Pullover and Coat. They are all upper body garments with similar shapes,
and small details that separate them get lost at 28x28 resolution.

**Did the model overfit?**
The baseline and Experiment 1 overfit a bit, since train accuracy was noticeably higher than
validation accuracy. Adding BatchNorm and Dropout in Experiment 2 and 3 fixed most of this.
