# Subatomic Particle Jet Classification with Deep Learning

Multiclass classification of subatomic particle jets from the [JetClass](https://arxiv.org/abs/2202.03772) dataset using a fully connected deep neural network (DNN) implemented with TensorFlow/Keras.

Bachelor's thesis (Trabajo Fin de Grado) in Physics, Facultad de Ciencias, Universidad de Granada, academic year 2023/2024. The thesis was originally titled *Detección de obstáculos en tiempo real mediante técnicas de Machine Learning*.

---

## Table of contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Requirements](#requirements)
- [License](#license)
- [References](#references)
- [Author](#author)

---

## Overview

When high-energy particles collide, they produce *jets*: sprays of collimated particles. Identifying the physical process that produced each jet (jet tagging) is a central task in particle physics. Traditionally this is done by hand from QCD theory; this project explores whether a neural network can learn to do it from the jet's features.

The goal is to analyse the performance and efficiency of a DNN that assigns each jet to one of ten categories, and to find a configuration that is both accurate and reasonably fast to train.

---

## Dataset

The project uses **JetClass**, a large-scale public dataset for deep learning in jet physics, containing:

- **100 million** jets for training
- **20 million** jets for testing
- **5 million** jets for validation

Each jet is labelled with one of ten classes:

| Label | Description |
|---|---|
| QCD | Jets from quarks and gluons |
| H→bb | Higgs boson decaying into two bottom quarks |
| H→cc | Higgs boson decaying into two charm quarks |
| H→gg | Higgs boson decaying into two gluons |
| H→4q | Higgs boson decaying into four quarks |
| H→qqℓν | Higgs boson decaying into quarks and a lepton-neutrino pair |
| Z→qq | Z boson decaying into two quarks |
| W→qq | W boson decaying into two quarks |
| t→bqq | Top quark decaying into a bottom quark and two light quarks |
| t→bℓν | Top quark decaying into a bottom quark, a lepton and a neutrino |

Data are stored in ROOT files (`.root`) and read with [uproot](https://github.com/scikit-hep/uproot5). Each file contains 41 branches: 10 label branches and 31 feature branches, which are scalar values (jet properties such as `jet_pt`, `jet_eta`, `jet_sdmass`, `jet_tau1`–`jet_tau4`) or per-particle vectors.

The dataset is not included in this repository. It can be obtained from the JetClass release.

---

## Method

1. **Inspect the ROOT branches** to separate labels from features.
2. **Build feature vectors.** Scalar features are used directly. Per-particle vectors (momentum components, energy, angular coordinates, impact parameters, charge and particle-type flags) are summed over the particles in each jet.
3. **Stack labels** into a 10-column array (one column per class).
4. **Normalise** the features with `StandardScaler`, fitted on the training set only and applied to validation and test sets.
5. **Train a fully connected network** with:
   - Three hidden layers of 40 neurons each, with ReLU activation
   - A Dropout layer (rate 0.5) after each hidden layer to reduce overfitting
   - A 10-neuron Softmax output layer, one neuron per class
   - Adam optimiser and categorical cross-entropy loss
6. **Evaluate** on the held-out test set, which the model never sees during training.

The thesis also studies how performance and training time change when varying the number of neurons per layer, the number of hidden layers and the activation function.

---

## Results

Final model (3 hidden layers × 40 neurons, ReLU):

| | Loss | Standard deviation of the error |
|---|---|---|
| Training | 0.104 | 0.0102 |
| Test | 0.151 | 0.0162 |

The test loss is close to zero, so the network generalises reasonably well, but it is higher than the training loss, which indicates some residual overfitting despite the Dropout layers.

The thesis compares these results with the ones reported by the JetClass authors (section 5.3 of the report).

---

## Repository structure

```text
.
├── README.md          Project overview (this file)
├── LICENSE            MIT license
├── requirements.txt   Python dependencies
├── code/              Jupyter notebook with the reconstructed implementation
│   └── TFG_jetclass_DNN.ipynb
├── presentation/      Slides summarising the project
└── report/            Full thesis (in Spanish)
```

---

## Getting started

1. Clone the repository and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the JetClass ROOT files and place them in local folders for training, validation and testing.

3. Open the notebook and set the three directory variables (`dir_entreno`, `dir_val`, `dir_test`) to point to those folders:

   ```bash
   jupyter notebook code/TFG_jetclass_DNN.ipynb
   ```

The notebook reads the files, trains the model and reports the loss and standard deviation on the training and test sets.

---

## Requirements

- Python 3.10 or higher
- See [`requirements.txt`](requirements.txt) for the packages

---

## License

This repository uses two licenses, described in [LICENSE](LICENSE):

- **Code** (`code/`): [MIT License](LICENSE).
- **Written and visual content** (README files, presentation, report and figures): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).

The JetClass dataset is governed by its own license and is not redistributed here.

---

## References

- Qu, H., Li, C., & Gouskos, L. (2022). *JetClass: A large-scale dataset for deep learning in jet physics*. arXiv:2202.03772. https://arxiv.org/abs/2202.03772
- Abadi, M. et al. *TensorFlow: Large-scale machine learning on heterogeneous systems*. https://www.tensorflow.org
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

---

## Author

**Ana Fuentes Rodríguez**
BSc in Physics
