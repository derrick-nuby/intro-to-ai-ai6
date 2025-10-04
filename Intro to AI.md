# Introduction to Artificial Intelligence - Comprehensive Course Summary

## Course Overview

This course provides a hands-on introduction to key machine learning and artificial intelligence concepts through weekly sessions that include theoretical foundations, practical coding exercises, and real-world assignments. The course uses Python as the primary programming language with libraries like scikit-learn, PyTorch, NumPy, Pandas, and Matplotlib.

## Weekly Topics Covered

### Week 1: Introduction to Machine Learning and Python Fundamentals

**Key Concepts:**
- Overview of artificial intelligence and machine learning
- Types of machine learning: supervised, unsupervised, and reinforcement learning
- Python basics for data science
- Introduction to NumPy for numerical computing
- Introduction to Pandas for data manipulation

**Libraries/Tools:**
- Python
- NumPy
- Pandas
- Jupyter Notebooks

### Week 2: Exploratory Data Analysis (EDA)

**Key Concepts:**
- Understanding datasets through statistical analysis
- Data visualization techniques
- Identifying patterns, outliers, and relationships in data
- Preprocessing and cleaning data

**Libraries/Tools:**
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebooks

### Week 3: Machine Learning Landscape

**Key Concepts:**
- Comprehensive overview of ML algorithms
- Understanding when to apply different types of algorithms
- Bias-variance tradeoff
- Model evaluation techniques
- Overfitting and underfitting

### Week 4: Simple ML Classification

**Key Concepts:**
- Binary classification fundamentals
- Perceptron algorithm
- Gradient descent optimization
- Stochastic gradient descent (SGD)
- Working with the MNIST dataset for digit recognition

**Libraries/Tools:**
- Scikit-learn
- NumPy
- Matplotlib

**Assignment:**
- Binary classifier to detect digit 5 in MNIST dataset
- Implementation of SGD classifier
- Model evaluation using cross-validation

### Week 5: Logistic Regression and Decision Trees

**Key Concepts:**
- Logistic regression for classification
- Decision tree algorithms
- Handling imbalanced datasets
- Feature engineering techniques
- Working with real-world data

**Libraries/Tools:**
- Scikit-learn
- Pandas
- Matplotlib

**Assignment:**
- Fraud detection in electricity and gas consumption
- Working with client and invoice data
- Feature engineering on time-series data
- Label encoding for categorical variables
- Model evaluation using AUC metric

### Week 6: Sentiment Analysis

**Key Concepts:**
- Natural Language Processing (NLP) fundamentals
- Text preprocessing techniques
- Feature extraction from text (TF-IDF)
- Sentiment classification
- Handling class imbalance in text data

**Libraries/Tools:**
- Scikit-learn
- Pandas
- NumPy
- Regular expressions (re)
- Matplotlib

**Assignment:**
- Vaccination sentiment analysis on social media data
- Multi-class sentiment classification (-1, 0, 1)
- Text cleaning and preprocessing
- TF-IDF vectorization
- Model evaluation using RMSE (regression metric for classification)

### Week 7: Multilayer Perceptron (MLP)

**Key Concepts:**
- Neural network fundamentals
- Multilayer perceptron architecture
- Forward and backward propagation
- Activation functions (Sigmoid)
- Loss functions (Mean Squared Error)
- Gradient descent optimization
- Building neural networks from scratch with NumPy

**Libraries/Tools:**
- NumPy
- Scikit-learn
- Matplotlib

**Assignment:**
- Implementing an MLP on MNIST dataset without deep learning frameworks
- Building linear layers and activation functions from scratch
- Implementing mini-batch gradient descent
- Training and evaluation loops
- Model evaluation on test set

### Week 8: Neural Networks with PyTorch

**Key Concepts:**
- Introduction to PyTorch framework
- Tensors and automatic differentiation
- Building neural networks with PyTorch modules
- Training loops in PyTorch
- GPU acceleration

**Libraries/Tools:**
- PyTorch
- Torchvision
- NumPy
- Matplotlib

### Week 9: Convolutional Neural Networks (CNNs)

**Key Concepts:**
- Computer vision fundamentals
- Convolutional layers and their purpose
- Pooling operations
- CNN architectures for image classification
- Data augmentation techniques
- Transfer learning concepts

**Libraries/Tools:**
- PyTorch
- Torchvision
- PIL (Python Imaging Library)

**Assignment:**
- Smile classification using CNNs on CelebA dataset
- Building CNN architectures from scratch
- Data augmentation for improved generalization
- Binary classification of facial expressions
- Model evaluation and visualization

### Week 10: Modern CNN Architectures

**Key Concepts:**
- Advanced CNN architectures (ResNet, DenseNet, etc.)
- Batch normalization
- Dropout regularization
- Advanced optimization techniques
- Transfer learning with pretrained models
- Fine-tuning strategies

**Libraries/Tools:**
- PyTorch
- Torchvision
- Pretrained models (ResNet, MobileNet, etc.)

## Core Libraries and Tools Used

### Programming Language
- **Python**: Primary programming language for all implementations

### Core ML Libraries
- **NumPy**: Fundamental package for scientific computing
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Traditional machine learning algorithms
- **PyTorch**: Deep learning framework
- **Torchvision**: Computer vision datasets and models

### Visualization and Analysis
- **Matplotlib**: 2D plotting library
- **Seaborn**: Statistical data visualization

### Specialized Libraries
- **Librosa**: Audio analysis (used in assignments)
- **Soundfile**: Audio file I/O
- **Regular expressions (re)**: Text processing

### Development Environment
- **Jupyter Notebooks**: Interactive development environment
- **Google Colab**: Cloud-based Jupyter environment

## Major Assignments and Projects

### 1. Audio Style Transfer
**Objective**: Implement audio style transfer using linear transformations
**Key Techniques**:
- Short-Time Fourier Transform (STFT)
- Spectrogram analysis
- Matrix operations and pseudo-inverse calculations
- Linear transformation for style transfer
- Audio signal reconstruction

**Skills Developed**:
- Audio signal processing
- Matrix mathematics
- Spectral analysis
- Linear algebra applications

### 2. MNIST Binary Classification
**Objective**: Build a binary classifier to detect digit 5 in MNIST dataset
**Key Techniques**:
- Data preprocessing and splitting
- Stochastic Gradient Descent (SGD)
- Model evaluation with cross-validation
- Confusion matrices

**Skills Developed**:
- Classification fundamentals
- Model evaluation
- Working with image data

### 3. Fraud Detection
**Objective**: Detect fraudulent behavior in utility consumption data
**Key Techniques**:
- Feature engineering with time-series data
- Label encoding for categorical variables
- Data aggregation techniques
- Handling data type inconsistencies
- AUC-based model evaluation

**Skills Developed**:
- Real-world data preprocessing
- Feature engineering
- Working with imbalanced datasets

### 4. Sentiment Analysis
**Objective**: Classify sentiment of social media posts about vaccinations
**Key Techniques**:
- Text preprocessing and cleaning
- TF-IDF vectorization
- Multi-class classification
- Converting classification to regression metrics (RMSE)

**Skills Developed**:
- Natural Language Processing
- Text feature extraction
- Handling class imbalance

### 5. MLP Implementation
**Objective**: Build a Multilayer Perceptron from scratch for digit recognition
**Key Techniques**:
- Neural network implementation without frameworks
- Forward and backward propagation
- Gradient descent optimization
- Mini-batch training

**Skills Developed**:
- Deep understanding of neural network mechanics
- Matrix operations
- Optimization algorithms

### 6. CNN for Smile Detection
**Objective**: Classify facial expressions using Convolutional Neural Networks
**Key Techniques**:
- CNN architecture design
- Data augmentation
- Image preprocessing
- Binary classification of images
- Transfer learning concepts

**Skills Developed**:
- Computer vision fundamentals
- CNN implementation
- Working with image datasets

## Key Learning Outcomes

### Technical Skills
1. **Programming**: Proficiency in Python for data science and ML
2. **Mathematics**: Understanding of linear algebra, calculus, and statistics as applied to ML
3. **Data Handling**: Data preprocessing, cleaning, and transformation
4. **Model Development**: Building, training, and evaluating ML models
5. **Deep Learning**: Neural networks, CNNs, and modern architectures
6. **Natural Language Processing**: Text processing and sentiment analysis
7. **Computer Vision**: Image processing and classification

### Conceptual Understanding
1. **ML Fundamentals**: Understanding of supervised, unsupervised, and deep learning
2. **Model Evaluation**: Techniques for assessing model performance
3. **Feature Engineering**: Methods for creating meaningful input features
4. **Optimization**: Gradient descent and its variants
5. **Overfitting/Underfitting**: Recognition and mitigation strategies

### Practical Applications
1. **Real-world Problem Solving**: Applying ML to practical challenges
2. **Data Pipeline Development**: Building end-to-end ML workflows
3. **Model Deployment Considerations**: Understanding model limitations and requirements

## Tools and Frameworks Mastery

By completing this course, students gain experience with:

### Development Tools
- Jupyter Notebooks for interactive development
- Google Colab for cloud-based computing
- Version control concepts

### ML Frameworks
- Scikit-learn for traditional ML algorithms
- PyTorch for deep learning
- Specialized libraries for specific tasks

### Data Handling
- Pandas for data manipulation
- NumPy for numerical computing
- Domain-specific libraries (Librosa for audio, etc.)

## Course Progression

The course follows a logical progression from fundamentals to advanced topics:

1. **Foundations**: Python, NumPy, Pandas
2. **Traditional ML**: Classification, regression, evaluation
3. **Deep Learning Basics**: Neural networks from scratch
4. **Deep Learning Frameworks**: PyTorch implementation
5. **Specialized Applications**: NLP, Computer Vision

This progression ensures students understand both the theoretical concepts and practical implementation of AI/ML techniques.