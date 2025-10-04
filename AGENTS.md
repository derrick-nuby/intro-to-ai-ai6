# Project Context for Qwen Code

## Project Overview

This repository contains materials for an **Introduction to Artificial Intelligence** course. It's designed as a hands-on learning experience covering key machine learning concepts through weekly sessions that include slides, live coding notebooks, and assignments.

The course focuses on practical implementation using Python and popular ML libraries like scikit-learn, PyTorch, numpy, pandas, and matplotlib.

## Directory Structure

- `lectures/` - Contains weekly lecture materials organized by topic:
  - Week 01: Machine Learning Landscape
  - Week 02: Training Machine Learning Algorithms for Classification
  - Week 03: Logistic Regression and Decision Trees
  - Week 04: Sentiment Analysis
  - Week 05: Multilayer Perceptron
  - Week 06: Neural Network with PyTorch
  - Week 07: Convolutional Neural Networks
  - Week 08: Modern ConvNets
  - And more...

- `assignments/` - Contains course assignments:
  - hw01_style_transfer: An audio style transfer assignment using linear transformations

## Technology Stack

Based on the requirements.txt and assignment materials, this project uses:

- Python as the primary programming language
- Jupyter Notebooks for interactive coding
- Key libraries:
  - numpy (numerical computing)
  - pandas (data manipulation)
  - matplotlib & seaborn (visualization)
  - scikit-learn (traditional ML algorithms)
  - torch & torchvision (PyTorch for deep learning)

## Assignment Details

The first assignment (hw01_style_transfer) involves implementing audio style transfer using linear transformations:

1. Students work with audio files (Synth.wav, Piano.wav, BlindingLights.wav) to compute spectrograms
2. The goal is to find a transformation matrix T such that T * M_A ≈ M_B
3. This matrix is then applied to transform the style of a third audio file
4. The implementation involves:
   - Computing Short-Time Fourier Transforms (STFT) of audio signals
   - Matrix operations including pseudo-inverse calculations
   - Reconstructing audio signals from modified spectrograms

## Development Workflow

This is primarily an educational repository with:
- Jupyter notebooks for interactive learning
- Python scripts for assignments
- Audio files for data processing tasks

## Key Files

- `README.md` - Main project documentation
- `requirements.txt` - Python dependencies
- `assignments/hw01_style_transfer/hw01_starter.ipynb` - Starter notebook for first assignment
- `assignments/hw01_style_transfer/hw01_instructions.md` - Detailed instructions for first assignment
- Audio files in `assignments/hw01_style_transfer/data/` - Data for the style transfer assignment

## Building and Running

To set up the environment for this course:

1. Install the required Python packages:
   ```
   pip install -r requirements.txt
   ```

2. For the first assignment, you'll also need librosa and soundfile:
   ```
   pip install librosa soundfile
   ```

3. Open the Jupyter notebooks to work through the assignments:
   ```
   jupyter notebook
   ```

Note: Some notebooks include Google Colab integration for cloud-based execution.