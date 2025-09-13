# Support Vector Machine (SVM) for Sentiment Analysis

A comprehensive machine learning pipeline for binary sentiment classification using Support Vector Machines with TF-IDF feature extraction.

## Author
**Michael Obuma**

## Overview

This project implements a complete sentiment analysis system using Support Vector Machine (SVM) algorithms to classify text data into positive and negative sentiments. The system includes data preprocessing, feature extraction using TF-IDF vectorization, model training with hyperparameter optimization, and comprehensive evaluation with visualizations.

## Features

- **Data Preprocessing**: Automated text cleaning, normalization, and preparation
- **Feature Engineering**: TF-IDF vectorization with unigrams and bigrams
- **Model Training**: SVM implementation with both Linear and RBF kernels
- **Hyperparameter Optimization**: Grid search with cross-validation
- **Performance Evaluation**: Multiple metrics including accuracy, precision, recall, F1-score, and ROC-AUC
- **Visualizations**: Confusion matrices, decision boundaries, and performance comparisons
- **Model Persistence**: Save and load trained models for future use

## Dataset

The project uses a sentiment dataset containing social media posts with the following structure:
- **Text**: Raw text content for sentiment analysis
- **Sentiment**: Sentiment labels (Positive/Negative)
- **Additional metadata**: Timestamps, platforms, user information, etc.

## Project Structure

```
├── main.py                     # Main pipeline orchestrator
├── data_preprocessing.py       # Data loading and text preprocessing
├── feature_extraction.py       # TF-IDF feature extraction
├── svm_model.py               # SVM model training and evaluation
├── visualization.py           # Results visualization
├── requirements.txt           # Project dependencies
├── 3) Sentiment dataset.csv   # Input dataset
└── Generated Files:
    ├── confusion_matrix.png
    ├── decision_boundary_linear.png
    ├── decision_boundary_rbf.png
    ├── metrics_comparison.png
    ├── svm_linear_model.pkl
    ├── svm_rbf_model.pkl
    └── tfidf_vectorizer.pkl
```

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MEO37th/Codveda-Support-vector-machine-L3-Task-2.git
   cd Codveda-Support-vector-machine-L3-Task-2
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv svm_env
   
   # On Windows:
   svm_env\Scripts\activate
   
   # On macOS/Linux:
   source svm_env/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

Run the complete pipeline with a single command:

```bash
python main.py
```

This will execute the entire workflow:
1. Load and preprocess the dataset
2. Extract TF-IDF features
3. Train SVM models with different kernels
4. Generate performance metrics
5. Create visualizations

### Individual Components

You can also run individual components separately:

```bash
# Data preprocessing only
python data_preprocessing.py

# Feature extraction only
python feature_extraction.py

# Model training only
python svm_model.py

# Visualization only
python visualization.py
```

### Using Trained Models

```python
import joblib
import pandas as pd

# Load trained model and vectorizer
svm_model = joblib.load('svm_linear_model.pkl')
tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Predict new text
new_text = ["This movie is absolutely amazing!"]
features = tfidf_vectorizer.transform(new_text)
prediction = svm_model.predict(features)
probability = svm_model.predict_proba(features)

print(f"Prediction: {'Positive' if prediction[0] == 1 else 'Negative'}")
print(f"Confidence: {max(probability[0]):.2f}")
```

## Results

### Model Performance

| Kernel | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------|----------|-----------|--------|----------|---------|
| Linear | 90.00%   | 90.00%    | 100.00%| 94.74%   | -       |
| RBF    | 90.00%   | 90.00%    | 100.00%| 94.74%   | -       |

### Key Findings

- Both Linear and RBF kernels achieved identical performance on this dataset
- Excellent recall (100%) ensures no positive sentiments are missed
- High precision (90%) minimizes false positive classifications
- F1-score of 94.74% indicates excellent overall performance

### Generated Visualizations

1. **Confusion Matrix**: Shows classification accuracy breakdown
2. **Decision Boundaries**: 2D visualization of SVM decision regions using PCA
3. **Metrics Comparison**: Bar charts comparing kernel performance

## Technical Details

### Text Preprocessing Pipeline

1. **Normalization**: Convert to lowercase
2. **Cleaning**: Remove special characters and digits
3. **Tokenization**: Split text into individual words
4. **Stop Word Removal**: Filter out common English stop words
5. **Stemming**: Reduce words to their root forms using Porter Stemmer

### Feature Extraction

- **Algorithm**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **N-grams**: Unigrams and bigrams (1-2 word combinations)
- **Max Features**: 5000 most important features
- **Output**: Sparse matrix representation for memory efficiency

### Model Configuration

- **Algorithms**: Linear SVM and RBF SVM
- **Hyperparameter Optimization**: Grid search with 5-fold cross-validation
- **Parameters Tested**:
  - C (regularization): [0.1, 1, 10, 100]
  - Gamma (RBF kernel): ['scale', 'auto', 0.1, 0.01]
- **Evaluation**: Stratified train-test split (80/20)

## Dependencies

- **pandas** (≥1.3.0): Data manipulation and analysis
- **numpy** (≥1.21.0): Numerical computing
- **scikit-learn** (≥1.0.0): Machine learning algorithms
- **matplotlib** (≥3.4.0): Plotting and visualization
- **seaborn** (≥0.11.0): Statistical data visualization
- **nltk** (≥3.6.0): Natural language processing
- **joblib** (≥1.0.0): Model serialization

## File Descriptions

### Core Scripts

- **`main.py`**: Orchestrates the complete machine learning pipeline
- **`data_preprocessing.py`**: Handles data loading, cleaning, and preparation
- **`feature_extraction.py`**: Implements TF-IDF vectorization
- **`svm_model.py`**: Contains SVM training, evaluation, and comparison functions
- **`visualization.py`**: Generates plots and charts for result analysis

### Generated Artifacts

- **Model Files**: `svm_linear_model.pkl`, `svm_rbf_model.pkl`
- **Vectorizer**: `tfidf_vectorizer.pkl`
- **Visualizations**: `confusion_matrix.png`, `decision_boundary_*.png`, `metrics_comparison.png`
- **Data Files**: Processed datasets and feature matrices

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

This project is open source and available under the [MIT License](LICENSE).

## Contact

**Michael Obuma**
- GitHub: [@MEO37th](https://github.com/MEO37th)
- Repository: [Codveda-Support-vector-machine-L3-Task-2](https://github.com/MEO37th/Codveda-Support-vector-machine-L3-Task-2)

## Acknowledgments

- Dataset provided for educational and research purposes
- Built using scikit-learn machine learning library
- Visualization powered by matplotlib and seaborn
- Text preprocessing using NLTK natural language toolkit

---

*This project demonstrates the application of Support Vector Machines for sentiment analysis, showcasing the complete machine learning workflow from data preprocessing to model deployment.*