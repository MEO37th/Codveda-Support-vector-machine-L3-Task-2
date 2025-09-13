import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import numpy as np
import joblib

def plot_decision_boundary(X, y, model, kernel_name):
    """
    Plot SVM decision boundary using PCA for 2D visualization.
    
    Args:
        X: Feature matrix (sparse)
        y: Target labels
        model: Trained SVM model
        kernel_name (str): Name of the kernel for plot title
    """
    print(f"Creating decision boundary plot for {kernel_name} kernel...")
    
    # Reduce dimensions to 2D using PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.toarray())
    
    # Train a new SVM on the reduced data
    svm_2d = SVC(kernel=model.kernel, C=model.C, gamma=model.gamma, probability=True)
    svm_2d.fit(X_pca, y)
    
    # Create a mesh to plot in
    h = 0.02  # step size in the mesh
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Plot the decision boundary
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)
    
    # Plot the training points
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.colorbar(scatter)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title(f'SVM Decision Boundary with {kernel_name.upper()} Kernel (2D PCA projection)')
    plt.savefig(f'decision_boundary_{kernel_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Decision boundary plot saved as 'decision_boundary_{kernel_name}.png'")

def plot_metrics_comparison(results):
    """
    Create bar charts comparing metrics across different kernels.
    
    Args:
        results (dict): Dictionary containing metrics for each kernel
    """
    print("Creating metrics comparison plot...")
    
    kernels = list(results.keys())
    metrics = list(results[kernels[0]].keys())
    
    # Set up the matplotlib figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    colors = ['blue', 'orange']
    
    for i, metric in enumerate(metrics):
        values = [results[kernel][metric] for kernel in kernels]
        bars = axes[i].bar(kernels, values, color=colors[:len(kernels)])
        axes[i].set_title(metric.upper())
        axes[i].set_ylim(0, 1)
        
        # Add value labels on top of bars
        for j, v in enumerate(values):
            axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center')
    
    # Remove empty subplots
    for i in range(len(metrics), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Metrics comparison plot saved as 'metrics_comparison.png'")

if __name__ == "__main__":
    # Load data and models
    X_train_tfidf = joblib.load('X_train_tfidf.pkl')
    y_train = joblib.load('y_train.pkl')
    
    # Load models
    svm_linear = joblib.load('svm_linear_model.pkl')
    svm_rbf = joblib.load('svm_rbf_model.pkl')
    
    # Plot decision boundaries (using a subset for better visualization)
    n_samples = min(1000, X_train_tfidf.shape[0])
    indices = np.random.choice(range(X_train_tfidf.shape[0]), n_samples, replace=False)
    X_subset = X_train_tfidf[indices]
    y_subset = y_train.iloc[indices]
    
    plot_decision_boundary(X_subset, y_subset, svm_linear, 'linear')
    plot_decision_boundary(X_subset, y_subset, svm_rbf, 'rbf')
    
    # Load results and plot comparison
    results = {
        'linear': joblib.load('results_linear.pkl'),
        'rbf': joblib.load('results_rbf.pkl')
    }
    
    plot_metrics_comparison(results)