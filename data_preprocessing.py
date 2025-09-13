import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
import nltk

# Download NLTK stopwords (run once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def load_and_preprocess_data(file_path):
    """
    Load the dataset and perform comprehensive preprocessing.
    
    Args:
        file_path (str): Path to the CSV dataset
        
    Returns:
        pd.DataFrame: Preprocessed dataset with binary sentiment labels
    """
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        
        # Validate required columns
        required_columns = ['Text', 'Sentiment']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Display basic info
        print("Dataset shape:", df.shape)
        print("\nColumns:", df.columns.tolist())
        print("\nSentiment value counts:")
        print(df['Sentiment'].value_counts())
        
        # Clean sentiment labels (remove extra spaces)
        df['Sentiment'] = df['Sentiment'].str.strip()
        
        # For binary classification, let's focus on Positive and Negative sentiments
        # Filter only Positive and Negative sentiments
        df_binary = df[df['Sentiment'].isin(['Positive', 'Negative'])].copy()
        
        if df_binary.empty:
            raise ValueError("No Positive or Negative sentiments found in dataset")
        
        print(f"\nFiltered dataset shape (Positive/Negative only): {df_binary.shape}")
        
        # Map sentiments to binary values (Positive=1, Negative=0)
        df_binary['Sentiment'] = df_binary['Sentiment'].map({'Positive': 1, 'Negative': 0})
        
        # Text preprocessing
        stop_words = set(stopwords.words('english'))
        ps = PorterStemmer()
        
        def preprocess_text(text):
            """
            Clean and preprocess text data.
            
            Args:
                text (str): Raw text to preprocess
                
            Returns:
                str: Cleaned and preprocessed text
            """
            if pd.isna(text):
                return ""
            
            # Convert to lowercase
            text = text.lower()
            # Remove special characters and digits
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text).strip()
            # Remove stopwords and apply stemming
            text = ' '.join([ps.stem(word) for word in text.split() if word not in stop_words])
            return text
        
        # Apply preprocessing to text column
        print("\nPreprocessing text data...")
        df_binary['Cleaned_Text'] = df_binary['Text'].apply(preprocess_text)
        
        # Remove empty texts after preprocessing
        df_binary = df_binary[df_binary['Cleaned_Text'].str.len() > 0].copy()
        
        print(f"Final dataset shape after preprocessing: {df_binary.shape}")
        print(f"Final sentiment distribution:")
        print(df_binary['Sentiment'].value_counts())
        
        return df_binary
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading and preprocessing data: {str(e)}")

def prepare_features(df):
    """
    Split the dataset into training and testing sets.
    
    Args:
        df (pd.DataFrame): Preprocessed dataset
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    # Split into features and target
    X = df['Cleaned_Text']
    y = df['Sentiment']
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    print(f"Train set sentiment distribution:")
    print(y_train.value_counts())
    print(f"Test set sentiment distribution:")
    print(y_test.value_counts())
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Load and preprocess data
    df = load_and_preprocess_data('3) Sentiment dataset.csv')
    
    # Prepare features
    X_train, X_test, y_train, y_test = prepare_features(df)
    
    # Save processed data
    df.to_csv('processed_sentiment_data.csv', index=False)
    print(f"\nProcessed data saved. Shape: {df.shape}")