import pandas as pd
import joblib
import numpy as np
from data_preprocessing import load_and_preprocess_data, prepare_features
from feature_extraction import extract_features
from svm_model import compare_kernels
from visualization import plot_decision_boundary, plot_metrics_comparison

def main():
    """
    Main pipeline for SVM sentiment analysis.
    Orchestrates the complete workflow from data loading to visualization.
    """
    try:
        print("="*60)
        print("SVM SENTIMENT ANALYSIS PIPELINE")
        print("="*60)
        
        print("\nStep 1: Loading and preprocessing data...")
        df = load_and_preprocess_data('3) Sentiment dataset.csv')
        
        print("\nStep 2: Preparing features...")
        X_train, X_test, y_train, y_test = prepare_features(df)
        
        print("\nStep 3: Extracting features with TF-IDF...")
        X_train_tfidf, X_test_tfidf, tfidf = extract_features(X_train, X_test)
        
        # Save features for later use
        joblib.dump(X_train_tfidf, 'X_train_tfidf.pkl')
        joblib.dump(X_test_tfidf, 'X_test_tfidf.pkl')
        joblib.dump(y_train, 'y_train.pkl')
        joblib.dump(y_test, 'y_test.pkl')
        print("Feature matrices and labels saved.")
        
        print("\nStep 4: Training and comparing SVM models with different kernels...")
        results = compare_kernels(X_train_tfidf, y_train, X_test_tfidf, y_test)
        
        # Save results
        joblib.dump(results['linear'], 'results_linear.pkl')
        joblib.dump(results['rbf'], 'results_rbf.pkl')
        print("Model results saved.")
        
        print("\nStep 5: Generating visualizations...")
        # Load models for visualization
        svm_linear = joblib.load('svm_linear_model.pkl')
        svm_rbf = joblib.load('svm_rbf_model.pkl')
        
        # Use a subset for visualization to avoid memory issues
        n_samples = min(1000, X_train_tfidf.shape[0])
        indices = np.random.choice(range(X_train_tfidf.shape[0]), n_samples, replace=False)
        X_subset = X_train_tfidf[indices]
        y_subset = y_train.iloc[indices]
        
        plot_decision_boundary(X_subset, y_subset, svm_linear, 'linear')
        plot_decision_boundary(X_subset, y_subset, svm_rbf, 'rbf')
        plot_metrics_comparison(results)
        
        print("\n" + "="*60)
        print("PROCESS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        print("\nGenerated files:")
        print("- processed_sentiment_data.csv")
        print("- tfidf_vectorizer.pkl")
        print("- svm_linear_model.pkl")
        print("- svm_rbf_model.pkl")
        print("- confusion_matrix.png")
        print("- decision_boundary_linear.png")
        print("- decision_boundary_rbf.png")
        print("- metrics_comparison.png")
        print("- X_train_tfidf.pkl, X_test_tfidf.pkl")
        print("- y_train.pkl, y_test.pkl")
        print("- results_linear.pkl, results_rbf.pkl")
        
        print("\nFinal Results Summary:")
        print("-" * 40)
        for kernel, metrics in results.items():
            print(f"\n{kernel.upper()} Kernel Performance:")
            for metric, value in metrics.items():
                print(f"  {metric.capitalize()}: {value:.4f}")
        
        # Determine best performing model
        linear_f1 = results['linear']['f1']
        rbf_f1 = results['rbf']['f1']
        best_kernel = 'linear' if linear_f1 > rbf_f1 else 'rbf'
        print(f"\nBest performing model: {best_kernel.upper()} kernel (F1-Score: {results[best_kernel]['f1']:.4f})")
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        print("Pipeline execution failed. Please check the error message above.")
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 SVM sentiment analysis completed successfully!")
        print("Check the generated visualization files to see the results.")
    else:
        print("\n❌ Pipeline execution failed.")