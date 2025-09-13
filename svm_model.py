from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

def train_svm_models(X_train, y_train):
    """
    Train SVM models with hyperparameter optimization using grid search.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        tuple: best_svm_model, best_parameters
    """
    # Define parameter grid for grid search
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'kernel': ['linear', 'rbf']
    }
    
    # Initialize SVM classifier
    svm = SVC(probability=True, random_state=42)
    
    # Perform grid search with cross-validation
    grid_search = GridSearchCV(
        svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
    )
    
    # Fit the model
    print("Performing grid search for SVM...")
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    best_svm = grid_search.best_estimator_
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return best_svm, grid_search.best_params_

def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance using multiple metrics.
    
    Args:
        model: Trained SVM model
        X_test: Testing features
        y_test: Testing labels
        
    Returns:
        dict: Dictionary containing all calculated metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    # Print metrics
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }

def compare_kernels(X_train, y_train, X_test, y_test):
    """
    Compare SVM performance with different kernels.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Testing features
        y_test: Testing labels
        
    Returns:
        dict: Results for each kernel type
    """
    kernels = ['linear', 'rbf']
    results = {}
    
    for kernel in kernels:
        print(f"\nTraining SVM with {kernel} kernel...")
        
        # Train SVM with specific kernel
        svm = SVC(kernel=kernel, probability=True, random_state=42)
        svm.fit(X_train, y_train)
        
        # Evaluate model
        results[kernel] = evaluate_model(svm, X_test, y_test)
        
        # Save model
        joblib.dump(svm, f'svm_{kernel}_model.pkl')
        print(f"Model saved as 'svm_{kernel}_model.pkl'")
    
    return results

if __name__ == "__main__":
    # Load features
    X_train_tfidf = joblib.load('X_train_tfidf.pkl')
    X_test_tfidf = joblib.load('X_test_tfidf.pkl')
    y_train = joblib.load('y_train.pkl')
    y_test = joblib.load('y_test.pkl')
    
    # Compare different kernels
    results = compare_kernels(X_train_tfidf, y_train, X_test_tfidf, y_test)
    
    # Print comparison
    print("\nComparison of SVM kernels:")
    for kernel, metrics in results.items():
        print(f"\n{kernel.upper()} Kernel:")
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")