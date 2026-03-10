# Abstraction and Reasoning Corpus (ARC) - Pre-LLM Experiments

This repository contains a collection of experiments and tools developed for the [Abstraction and Reasoning Corpus (ARC)](https://github.com/fchollet/ARC). 

> [!NOTE]
> **Historical Context**: These experiments were conducted in the **pre-LLM era** (circa 2020-2021), focusing on deep learning architectures, convolutional neural networks (CNNs), and structured parsing before the dominance of Large Language Models in reasoning tasks.

## Project Overview

The core objective of this project was to explore automated solvers for ARC tasks using discrete program synthesis and neural network architectures. The repository includes:

- **Main Training Loop**: `main.py` serves as the entry point for training ARC solvers.
- **Evaluation Pipeline**: `docker_run_script.py` and `utils/eval.py` provide tools for evaluating model performance on the ARC evaluation set.
- **Neural Architectures**: Custom modules in `utils/network.py` and `utils/net.py` define various architectures used for feature extraction and task processing.
- **Logging System**: A TCP-based logging server (`utils/tcp_logging.py`) allowed for real-time monitoring of distributed training runs.

## Repository Structure

- `configs/`: JSON configuration files for various training stages (e.g., input sizes mapping to different hidden layers).
- `data/`: Contains `training/` and `evaluation/` directories with ARC task JSON files.
- `utils/`: Core library for the project:
    - `training.py`: Handles the Torch-based training logic.
    - `tcp_logging.py`: A robust logging server for distributed environments.
    - `cfg_util.py`: Utility for merging and managing JSON configurations.
    - `network.py`: Building blocks for the neural solvers.
- `Dockerfile_base` & `Dockerfile_update`: Docker configurations for reproducible environments.

## Getting Started

### Installation
1. Ensure you have Python 3.9+ and PyTorch installed.
2. Clone the repository.
3. Install dependencies (requires `ray`, `tqdm`, `numpy`, `scikit-learn`, `matplotlib`).

### Running Training
To start a training run with a specific configuration:
```bash
python main.py -c configs/train_128.json -n "experiment_name" -gpus 2
```

### Logging
Start the TCP logger server before initiating training:
```bash
python utils/tcp_logging.py -lh 127.0.0.1 -lp 12345
```

## Legacy and Motivation
These experiments represent a phase of ARC research focused on direct neural perception and structured symbolic manipulation. In the current era of LLMs, the insights from these "from-scratch" architectures highlight the persistent challenge of few-shot abstraction and the boundaries of purely connectionist approaches to reasoning.
