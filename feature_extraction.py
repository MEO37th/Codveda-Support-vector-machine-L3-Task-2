from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
import joblib

def extract_features(X_train, X_test, max_features=5000):
    """
    Extract TF-IDF features from text data.
    
    Args:
        X_train: Training text data
        X_test: Testing text data
        max_features (int): Maximum number of features to extract
        
    Returns:
        tuple: X_train_tfidf, X_test_tfidf, tfidf_vectorizer
    """
    # Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(
        max_features=max_features,
        stop_words='english',
        ngram_range=(1, 2)  # Use both unigrams and bigrams
    )
    
    print(f"Extracting TF-IDF features with max_features={max_features}")
    print("Using unigrams and bigrams (ngram_range=(1,2))")
    
    # Fit and transform the training data
    X_train_tfidf = tfidf.fit_transform(X_train)
    
    # Transform the testing data
    X_test_tfidf = tfidf.transform(X_test)
    
    print(f"Training features shape: {X_train_tfidf.shape}")
    print(f"Testing features shape: {X_test_tfidf.shape}")
    print(f"Feature density: {X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.4f}")
    
    # Save the vectorizer for later use
    joblib.dump(tfidf, 'tfidf_vectorizer.pkl')
    print("TF-IDF vectorizer saved to 'tfidf_vectorizer.pkl'")
    
    return X_train_tfidf, X_test_tfidf, tfidf

if __name__ == "__main__":
    # Load processed data
    df = pd.read_csv('processed_sentiment_data.csv')
    
    # Prepare features
    from data_preprocessing import prepare_features
    X_train, X_test, y_train, y_test = prepare_features(df)
    
    # Extract features
    X_train_tfidf, X_test_tfidf, tfidf = extract_features(X_train, X_test)
    
    print(f"\nTraining features shape: {X_train_tfidf.shape}")
    print(f"Testing features shape: {X_test_tfidf.shape}")