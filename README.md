# Deep Learning Homework 12

Student: Alexander Klusa

This repository duplicates and tests the example programs from Joseph Lee's
Intuitive Deep Learning coding companion:

- Original repository: https://github.com/josephlee94/intuitive-deep-learning
- Part 1 article: https://medium.com/intuitive-deep-learning/build-your-first-neural-network-to-predict-house-prices-with-keras-eb5db60232c
- Part 2 article: https://medium.com/intuitive-deep-learning/build-your-first-convolutional-neural-network-to-recognize-images-84b9c78fe0ce

Credit: the original notebooks, dataset, images, and trained CIFAR-10 model were
created by Joseph Lee / Intuitive Deep Learning. I copied the examples for class
practice and added Windows-safe file names, this documentation, and runnable
Python scripts for verification.

## Contents

- `Deep_Learning_Assignment.ipynb`: notebook-format written summary and assignment overview.
- `part1_predicting_house_prices/`: Keras neural-network house price example.
- `part2_image_recognition_cifar10/`: Keras CNN image-recognition example.
- `web_app/`: Original image-recognition web app files.
- `README_original.md`: Original project README.

The primary Python/Jupyter notebook files are:

- `part1_predicting_house_prices/predict_house_prices.ipynb`
- `part2_image_recognition_cifar10/cnn_cifar10.ipynb`

The `.py` files contain the same workflows for command-line verification.

## Setup

Use Python 3.12. TensorFlow is not currently compatible with the Python 3.14
alpha interpreter installed as the default `python` on this machine.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run Part 1

Open this notebook in Jupyter:

```text
part1_predicting_house_prices/predict_house_prices.ipynb
```

Or run the command-line version:

```powershell
.\.venv\Scripts\python part1_predicting_house_prices\predict_house_prices.py --epochs 10
```

The script loads `housepricedata.csv`, scales the input features, splits the
records into training, validation, and test sets, trains the neural network, and
prints the final test accuracy.

## Run Part 2

Open this notebook in Jupyter:

```text
part2_image_recognition_cifar10/cnn_cifar10.ipynb
```

Quick verification mode trains on a small CIFAR-10 subset so the program can be
tested on a normal laptop:

```powershell
.\.venv\Scripts\python part2_image_recognition_cifar10\cnn_cifar10.py --quick --epochs 1
```

To verify the original trained model included with the repository:

```powershell
.\.venv\Scripts\python part2_image_recognition_cifar10\cnn_cifar10.py --quick --pretrained
```

To run the full tutorial workflow, omit `--quick` and increase the epoch count:

```powershell
.\.venv\Scripts\python part2_image_recognition_cifar10\cnn_cifar10.py --epochs 20
```

The script loads CIFAR-10, normalizes the images, builds a convolutional neural
network, trains it, evaluates the test set, saves `my_cifar10_model_generated.h5`,
and predicts the class of `cat.jpg`.

## Push to GitHub

After creating an empty GitHub repository named `intuitive-deep-learning-aklus`,
run these commands from this folder:

```powershell
git remote add origin https://github.com/YOUR-USERNAME/intuitive-deep-learning-aklus.git
git push -u origin main
```

