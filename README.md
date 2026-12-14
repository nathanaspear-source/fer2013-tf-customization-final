# DSCI 419 Final Project: FER-2013 Facial Recognition with TensorFlow/Keras Customization
### By Nathan Spear

## Grading Commit Hash
583eba49e314ec87f35e925f52bafa02c289415b

Tag: `v1.0-submission`

## Project Overview
This is my submission of the DSCI 419 Final Project. In this project, I took on the hypothetical role of an ML Engineer building an on-device facial expression recognizer for assistive HCI and kiosk analytics. The seven facial expression emotions I recognized in this project are those defined in the FER-2013 dataset: angry, disgust, fear, happy, sad, surprise, and neutral. To complete this task, I designed reusable modules to define convolutional neural network (CNN) models, some with custom activation and loss functions, train the models using a CLI terminal input, and honestly evaluate and compare their performance so the best model for the task can be chosen. I also wrote unit tests for this project so errors in the training, model architecture, gradient flow, and the custom layers, activations, and loss functions could be caught before deployment, or before doing a time-consuming full training run. In the report.pdf file linked in this README, I explained and justified my design choices, ablation tables, error analysis, and practical recommendations for the models I created.

## Repository Structure
### SRC
#### preprocessing.py
- Sets seed for determinism and reproducibility for Python, NumPy, and TensorFlow
- Runs machine learning (ML) preprocessing pipeline for FER-2013 dataset (CSV version) including NumPy array conversion, pixel value normalization to [0, 1] or [0, 255] for transfer learning, dataset splitting (train, validation, and test sets), and image standardization.

#### activations_and_losses.py
- Defines custom activations, losses, layers, and metrics

- Activations:
    Swish
    Hard Swish

- Losses:
    Label Smoothing Cross-Entropy
    Focal Loss Multi-Class

- Layers:
    Residual Convolution
    Squeeze and Excitation

- Metrics
    Macro-F1

#### models.py
- Defines the architecture for every model in the project:

- Baseline CNN (also used for Augmented CNN)
- CustomNet
- Transfer Learning with and without learnable base (EfficientNetB0)

#### train.py
- Runs training run for models based on the arguments you enter into CLI terminal.

#### evaluation.py
- Evaluates a trained run for a model on the test set and saves its error samples, confusion matrix, metrics, size, and latency in milliseconds.

#### summarize.py
- Generates model comparison tables, ablation tables, and training curve plot from saved model results.

#### data_loader.py
- Loads FER-2013 CSV dataset as tf.data.Dataset.

### Tests
- Unit tests for all modules in src.py.

## Setup and Running
### Data
- Download the FER-2013 CSV dataset from Kaggle here: https://www.kaggle.com/datasets/nicolejyt/facialexpressionrecognition

- Create a new directory called "data" just inside the root directory of the project and store the CSV file you downloaded from Kaggle here. Ensure its name is exactly "fer2013.csv".

- Run the following commands in a CLI terminal window in the root directory of this project:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

These commands source the Python environment and install all of the packages you need to run this project.

- Enter the following commands in the same CLI terminal window to run each of the four models.

```bash
python src/train.py --model baseline

python src/train.py --model augmented

python src/train.py --model custom

python src/train.py --model transfer --epochs 8 --batch-size 64

python src/train.py --model transfer --fine-tune --epochs 8 --batch-size 64 --lr 0.00001
```

## Artifacts
Every model training run is saved in the file name built based on its settings:

Custom Models: `custom_{activation}_{loss}_{block}_{se/no_se}`

Other Models: `{model}_{loss}`

Fine-Tuned Transfer Model: `transfer_finetune_{loss}`

The model checkpoints and logs are not committed to the GitHub repository because of their large file sizes. They can be recreated by training the models and running:

`tensorboard --logdir logs`

The results folder stores the training results, evaluation results, and all tables and plots. The exports folder saves the exported best-performing model. The checkpoints folder saves the best model weights. The logs folder saves the TensorBoard logs.

## Ablation Tables
![Albation Tables](albation_tables.png)

## Report
[View the Report](report.pdf)

## Evaluate and Recommend the Best Model
When deciding which model to recommend, I primarily considered test macro-F1 score, latency (time the model takes to classify one image), and model size (in megabytes). Both transfer learning models were very large in size due to their architectural complexity, but only performed modestly compared to the other models. The custom model with ReLU activation, cross-entropy loss, and residual convolution and squeeze-and-excitation layers performed the best in terms of test macro-F1 score, with a score of 0.545 compared to 0.510 with the best-performing transfer learning model (fine-tuned). The best-performing custom model also took up considerably less storage at only 0.43 megabytes compared to 16.23 megabytes of the fine-tuned transfer learning model, and had a slower per-image classification latency. Latency and storage may be particularly important for kiosk devices, which may not have particularly powerful hardware to run the model. For these reasons, I would recommend using the custom model with ReLU activation, cross-entropy loss, and residual convolution and squeeze-and-excitation layers.

## AI Use Disclosure
For this project, I was permitted to use GenAI for some parts of the project such as debugging, documentation, and unit test function drafting. The parts of this project I actually used AI to assist me were:

- Explaining the basics of unit tests and giving me suggestions on tests I may have missed.
    Note: This was the first project I have extensively used unit tests on, so a refresher on the basics helped me get up to speed on this coding practice.

- Documentation, Comments, and Docstring Typos/Wording Issues
    Note: All documentation, including the README, the report, docstrings, and comments, was originally drafted in its entirety by me. Only awkward wording issues and typos were recommended to be fixed by Copilot, and I hand-made the changes to ensure the fixes were correct. Copilot never saw the report or README.

- Debugging help, particularly with difficult-to-trace, non-code-breaking logical errors.

All of the code for this project was human-reviewed by me, and all bug fixes recommended by Copilot were implemented by hand and extensively tested to ensure they were correct.

## References
Nicole. (2018). *FER2013*. Kaggle. https://www.kaggle.com/datasets/nicolejyt/facialexpressionrecognition

Keras. (n.d.). *Probabilistic losses*. https://keras.io/api/losses/probabilistic_losses/#categoricalcrossentropy-class

TensorFlow. (2026, November 5). *Data Augmentation*. https://www.tensorflow.org/tutorials/images/data_augmentation

TensorFlow. (2026, November 6). *tfm.vision.augment.RandomErasing*. https://www.tensorflow.org/api_docs/python/tfm/vision/augment/RandomErasing

TensorFlow. (2026, December 4). *tf.keras.layers.RandomTranslation*. https://www.tensorflow.org/api_docs/python/tf/keras/layers/RandomTranslation

TensorFlow (2026, December 2). *tf.function*. https://www.tensorflow.org/api_docs/python/tf/function?version=stable

Hu. J., Shen, L., Albanie, S., Sun, G. & Wu, E. (2019). Squeeze-and-Excitation Networks. arXiv. https://doi.org/10.48550/arXiv.1709.01507

Wong. W. (2021, December 18). *What is residual connection?* Towards Data Science. https://towardsdatascience.com/what-is-residual-connection-efb07cab0d55/
