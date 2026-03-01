"""
================================================================================
CUSTOMER CHURN PREDICTION - SINGLE MODEL, SINGLE FILE PROJECT
================================================================================

Project: Customer Churn Prediction using Random Forest
Model: Random Forest Classifier (single model only)
Dataset: IBM Telco Customer Churn

This script demonstrates a complete ML pipeline with ONE model and includes
detailed documentation of what each function does and where it is called.

EXECUTION FLOW:
  main() 
    ↓
    ├─→ load_data() [Load CSV file]
    │
    ├─→ preprocess_data() [Clean and prepare data]
    │
    ├─→ apply_smote() [Handle class imbalance]
    │
    ├─→ train_model() [Train Random Forest]
    │
    ├─→ evaluate_model() [Test and print metrics]
    │
    ├─→ plot_confusion_matrix() [Visualize confusion matrix]
    │
    ├─→ plot_smote_comparison() [Visualize SMOTE effect]
    │
    ├─→ plot_feature_importance() [Visualize features]
    │
    ├─→ plot_roc_curve() [Visualize ROC curve]
    │
    └─→ predict_customer() [Interactive predictions]

================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, accuracy_score, recall_score, precision_score, f1_score
)
from imblearn.over_sampling import SMOTE

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# =====================================================================
# FUNCTION 1: LOAD DATA
# =====================================================================
# WHAT IT DOES:
#   Reads the CSV file and loads it into a pandas DataFrame
#   Prints basic information about the dataset (shape, columns)
#
# WHERE IT'S CALLED:
#   Called in main() as the first step of the pipeline
#
# RETURNS:
#   df (DataFrame) - The loaded dataset
#
def load_data(filepath):
    """
    Load the Telco Customer Churn dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file (e.g., 'Telco-Customer-Churn.csv')
    
    Returns:
    --------
    df : pd.DataFrame
        The loaded dataset
    """
    print("\n" + "="*70)
    print("FUNCTION 1: LOAD DATA")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Reads CSV file")
    print("  • Loads data into pandas DataFrame")
    print("  • Prints dataset statistics")
    
    try:
        df = pd.read_csv(filepath)
        print(f"\n[RESULT]")
        print(f"  ✓ Data loaded successfully!")
        print(f"  • Total rows: {df.shape[0]}")
        print(f"  • Total columns: {df.shape[1]}")
        print(f"{df.head()}")
        print(f"  • First few column names: {list(df.columns[:5])}")
        return df
    except FileNotFoundError:
        print(f"\n✗ ERROR: File '{filepath}' not found")
        exit(1)


# =====================================================================
# FUNCTION 2: PREPROCESS DATA
# =====================================================================
# WHAT IT DOES:
#   Cleans and prepares the data for machine learning:
#   - Drops customerID (not useful for prediction)
#   - Converts TotalCharges to numbers (handles errors)
#   - Removes rows with missing values
#   - Converts Churn to binary (Yes=1, No=0)
#   - One-hot encodes categorical variables (creates dummy variables)
#   - Standardizes numerical features (makes them on same scale)
#
# WHERE IT'S CALLED:
#   Called in main() after load_data()
#
# RETURNS:
#   X (DataFrame) - Features (ready for model)
#   y (Series) - Target variable (Churn: 0 or 1)
#   scaler (StandardScaler) - Fitted scaler (needed for future predictions)
#   feature_names (list) - Names of all features
#   numerical_cols (list) - Names of numerical columns
#
def preprocess_data(df):
    """
    Comprehensive data preprocessing pipeline.
    
    Transformations applied:
    1. Drop customerID (non-predictive)
    2. Convert TotalCharges to numeric
    3. Remove rows with missing values
    4. Binary encode target variable (Churn)
    5. One-hot encode categorical variables
    6. Standardize numerical features
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset from load_data()
    
    Returns:
    --------
    X : pd.DataFrame
        Feature matrix (preprocessed, ready for model)
    y : pd.Series
        Target variable (binary: 0 or 1)
    scaler : StandardScaler
        Fitted scaler for numerical features
    feature_names : list
        Names of all features
    numerical_cols : list
        Names of numerical columns
    """
    print("\n" + "="*70)
    print("FUNCTION 2: PREPROCESS DATA")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  Step 1: Drop customerID (not useful for prediction)")
    print("  Step 2: Convert TotalCharges to numeric (handle errors)")
    print("  Step 3: Remove rows with missing values")
    print("  Step 4: Convert Churn to binary (Yes=1, No=0)")
    print("  Step 5: One-hot encode categorical variables")
    print("  Step 6: Standardize numerical features (scale 0-1)")
    
    df = df.copy()
    
    # Step 1: Drop customerID
    print("\n[STEP 1] Dropping customerID...")
    print(df.head())
    df = df.drop('customerID', axis=1)
    print(df.head())
    print(f"  ✓ Dropped customerID column")
    
    # Step 2: Convert TotalCharges to numeric
    print("\n[STEP 2] Converting TotalCharges to numeric...")
    print(df.info())
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    missing_before = df['TotalCharges'].isna().sum()
    print(df.info())
    print(f"  ✓ Converted. Found {missing_before} missing values")
    
    # Step 3: Remove missing values
    print("\n[STEP 3] Removing rows with missing values...")
    initial_rows = len(df)
    df = df.dropna()
    removed = initial_rows - len(df)
    print(f"  ✓ Removed {removed} rows with NaN values")
    print(f"  ✓ Remaining rows: {len(df)}")
    
    # Step 4: Convert Churn to binary
    print(df.head())
    print("\n[STEP 4] Converting Churn to binary...")
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    no_churn = (df['Churn'] == 0).sum()
    yes_churn = (df['Churn'] == 1).sum()
    print(f"  ✓ Converted Churn to binary")
    print(f"    - No Churn (0): {no_churn} customers ({no_churn/len(df)*100:.1f}%)")
    print(f"    - Churn (1): {yes_churn} customers ({yes_churn/len(df)*100:.1f}%)")
    print(f"    - Class Imbalance Ratio: {no_churn/yes_churn:.2f}:1")
    print(df.head())

    # Step 5: One-hot encode categorical variables
    print(df.head())
    print("\n[STEP 5] One-hot encoding categorical variables...")
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    print(f"  ✓ Encoded {len(categorical_cols)} categorical columns")
    print(f"  ✓ New total columns: {df.shape[1]}")
    print(df.head())
    # Separate features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    feature_names = X.columns.tolist()
    
    # Identify numerical columns
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    # Step 6: Standardize numerical features
    print("\n[STEP 6] Standardizing numerical features...")
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    print(f"  ✓ Standardized {len(numerical_cols)} numerical features")
    print(f"    - Features scaled to mean=0, std=1")
    
    print(f"\n[RESULT]")
    print(f"  ✓ Preprocessing complete!")
    print(f"  • Feature matrix shape: {X.shape}")
    print(f"  • Target variable shape: {y.shape}")
    print(f"  • Features ready for model: {len(feature_names)}")
    
    return X, y, scaler, feature_names, numerical_cols


# =====================================================================
# FUNCTION 3: APPLY SMOTE
# =====================================================================
# WHAT IT DOES:
#   Handles class imbalance using SMOTE (Synthetic Minority Over-sampling)
#   - Creates synthetic copies of minority class (customers who churn)
#   - Balances the two classes
#   - Applied ONLY to training data (not test data) to avoid data leakage
#
# WHERE IT'S CALLED:
#   Called in main() after train_test_split
#
# RETURNS:
#   X_train_smote (array) - SMOTE-balanced training features
#   y_train_smote (array) - SMOTE-balanced training target
#
def apply_smote(X_train, y_train):
    """
    Apply SMOTE to balance training data.
    
    SMOTE creates synthetic samples of the minority class (churners)
    to balance the dataset. This is only applied to TRAINING data.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    
    Returns:
    --------
    X_train_smote : np.ndarray
        SMOTE-balanced training features
    y_train_smote : np.ndarray
        SMOTE-balanced training target
    """
    print("\n" + "="*70)
    print("FUNCTION 3: APPLY SMOTE (Handle Class Imbalance)")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Applies SMOTE to training data ONLY")
    print("  • Creates synthetic minority class samples")
    print("  • Balances classes 1:1 (equal ratio)")
    print("  • Prevents training bias toward majority class")
    print("\n[IMPORTANT]")
    print("  SMOTE is ONLY applied to training data, NOT test data")
    print("  This prevents data leakage and ensures realistic evaluation")
    
    print(f"\n[BEFORE SMOTE]")
    print(f"  Training set class distribution:")
    print(f"    - No Churn (0): {(y_train==0).sum()}")
    print(f"    - Churn (1): {(y_train==1).sum()}")
    
    # Apply SMOTE
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    print(f"\n[AFTER SMOTE]")
    print(f"  Training set class distribution:")
    print(f"    - No Churn (0): {(y_train_smote==0).sum()}")
    print(f"    - Churn (1): {(y_train_smote==1).sum()}")
    print(f"    - Ratio: 1:1 (perfectly balanced)")
    
    print(f"\n[RESULT]")
    print(f"  ✓ SMOTE successfully applied to training data")
    print(f"  • Synthetic samples created: {len(X_train_smote) - len(X_train)}")
    print(f"  • Original training size: {len(X_train)}")
    print(f"  • New training size: {len(X_train_smote)}")
    
    return X_train_smote, y_train_smote


# =====================================================================
# FUNCTION 4: TRAIN MODEL
# =====================================================================
# WHAT IT DOES:
#   Trains a Random Forest Classifier on the SMOTE-balanced training data
#   - Uses 5-fold cross-validation to evaluate
#   - Uses class_weight='balanced' for additional imbalance handling
#
# WHERE IT'S CALLED:
#   Called in main() after apply_smote()
#
# RETURNS:
#   model (RandomForestClassifier) - Trained model
#
def train_model(X_train_smote, y_train_smote):
    """
    Train Random Forest Classifier on SMOTE-balanced data.
    
    Uses 5-fold cross-validation for robust evaluation during training.
    
    Parameters:
    -----------
    X_train_smote : np.ndarray
        SMOTE-balanced training features
    y_train_smote : np.ndarray
        SMOTE-balanced training target
    
    Returns:
    --------
    model : RandomForestClassifier
        Trained Random Forest model
    """
    print("\n" + "="*70)
    print("FUNCTION 4: TRAIN MODEL (Random Forest)")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Trains a Random Forest Classifier")
    print("  • Uses 5-fold cross-validation")
    print("  • Uses balanced class weights")
    
    print(f"\n[MODEL CONFIGURATION]")
    print(f"  • Algorithm: Random Forest Classifier")
    print(f"  • Number of trees: 100")
    print(f"  • Max depth: 15 (controls tree complexity)")
    print(f"  • Min samples split: 5 (min samples to split a node)")
    print(f"  • Min samples leaf: 2 (min samples in leaf)")
    print(f"  • Class weight: balanced (handle remaining imbalance)")
    
    # Create model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    # Train model
    print(f"\n[TRAINING]")
    print(f"  Training on {len(X_train_smote)} SMOTE-balanced samples...")
    model.fit(X_train_smote, y_train_smote)
    print(f"  ✓ Model training complete!")
    
    # 5-fold cross-validation
    print(f"\n[5-FOLD CROSS-VALIDATION]")
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train_smote, y_train_smote, 
                                cv=kfold, scoring='roc_auc')
    print(f"  5-Fold CV ROC-AUC Scores: {[f'{score:.4f}' for score in cv_scores]}")
    print(f"  Mean CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    print(f"\n[RESULT]")
    print(f"  ✓ Random Forest model trained successfully!")
    
    return model


# =====================================================================
# FUNCTION 5: EVALUATE MODEL
# =====================================================================
# WHAT IT DOES:
#   Tests the model on test data and prints detailed metrics
#   - Confusion matrix (how many correct/incorrect predictions)
#   - Classification metrics (Accuracy, Precision, Recall, F1)
#   - ROC-AUC score (measure of discrimination ability)
#   - Explains why Recall is critical for churn prediction
#
# WHERE IT'S CALLED:
#   Called in main() after train_model()
#
# RETURNS:
#   metrics (dict) - Dictionary containing all evaluation metrics
#
def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test data and print metrics.
    
    Calculates and displays:
    - Confusion matrix
    - Classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
    - ROC curve and AUC
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained model from train_model()
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test target
    
    Returns:
    --------
    metrics : dict
        Dictionary with all calculated metrics
    """
    print("\n" + "="*70)
    print("FUNCTION 5: EVALUATE MODEL")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Makes predictions on test data")
    print("  • Calculates confusion matrix")
    print("  • Prints classification metrics")
    print("  • Explains importance of Recall")
    
    # Make predictions
    print(f"\n[PREDICTIONS]")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    print(f"  ✓ Predictions made on {len(X_test)} test samples")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    # Print confusion matrix
    print(f"\n[CONFUSION MATRIX]")
    print(f"  Interpretation:")
    print(f"    • TN (top-left): Correctly predicted No Churn")
    print(f"    • FP (top-right): Wrongly predicted Churn")
    print(f"    • FN (bottom-left): Wrongly predicted No Churn")
    print(f"    • TP (bottom-right): Correctly predicted Churn")
    print(f"\n  Actual Results:")
    print(f"                 Predicted No Churn    Predicted Churn")
    print(f"  Actual No Churn      {cm[0,0]:>6d}              {cm[0,1]:>6d}")
    print(f"  Actual Churn         {cm[1,0]:>6d}              {cm[1,1]:>6d}")
    
    # Print metrics
    print(f"\n[CLASSIFICATION METRICS]")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"    - What % of ALL predictions are correct?")
    print(f"    - Less useful when classes are imbalanced")
    
    print(f"\n  Precision: {precision:.4f}")
    print(f"    - Of customers we predict will churn, how many actually churn?")
    print(f"    - Lower precision = more false alarms")
    
    print(f"\n  Recall:    {recall:.4f}")
    print(f"    - Of customers who ACTUALLY churn, how many do we catch?")
    print(f"    - THIS IS THE MOST IMPORTANT METRIC FOR CHURN!")
    
    print(f"\n  F1-Score:  {f1:.4f}")
    print(f"    - Balanced measure between Precision and Recall")
    
    print(f"\n  ROC-AUC:   {roc_auc:.4f}")
    print(f"    - Model's ability to distinguish between classes (0 to 1)")
    print(f"    - Closer to 1.0 is better")
    
    # WHY RECALL IS CRITICAL
    print(f"\n[⚠️  WHY RECALL IS CRITICAL FOR CHURN PREDICTION]")
    print(f"  False Negatives (FN) = Missing actual churners")
    print(f"    • Cost: Customer leaves, company loses revenue")
    print(f"    • Revenue lost: Lifetime value of customer (~${500}-${5000})")
    print(f"\n  False Positives (FP) = Offering incentive to loyal customers")
    print(f"    • Cost: Discount/incentive (~${50}-${200})")
    print(f"    • Customer stays anyway (good for business)")
    print(f"\n  Conclusion:")
    print(f"    • False Negative cost >> False Positive cost")
    print(f"    • We MUST maximize Recall")
    print(f"    • Better to over-identify as churn than miss one")
    
    # Detailed classification report
    print(f"\n[DETAILED CLASSIFICATION REPORT]")
    print(classification_report(y_test, y_pred, 
                              target_names=['No Churn', 'Churn'], 
                              digits=4))
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    
    print(f"\n[RESULT]")
    print(f"  ✓ Model evaluation complete!")
    
    # Store metrics
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'fpr': fpr,
        'tpr': tpr
    }
    
    return metrics


# =====================================================================
# FUNCTION 5B: PLOT CONFUSION MATRIX
# =====================================================================
# WHAT IT DOES:
#   Creates a visual heatmap of the confusion matrix
#   - Shows True Negatives, False Positives, False Negatives, True Positives
#   - Saves as PNG file
#
# WHERE IT'S CALLED:
#   Called in main() after evaluate_model()
#
# RETURNS:
#   None (but saves PNG file)
#
def plot_confusion_matrix(metrics):
    """
    Plot confusion matrix as a heatmap.
    
    Parameters:
    -----------
    metrics : dict
        Metrics dictionary from evaluate_model()
    """
    print("\n" + "="*70)
    print("FUNCTION 5B: PLOT CONFUSION MATRIX")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Creates a heatmap of the confusion matrix")
    print("  • Shows True Positives, True Negatives, False Positives, False Negatives")
    print("  • Saves visualization as PNG")
    
    print(f"\n[CREATING CONFUSION MATRIX HEATMAP]")
    
    cm = metrics['confusion_matrix']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'],
                cbar_kws={'label': 'Count'},
                annot_kws={'size': 14, 'weight': 'bold'},
                linewidths=2,
                linecolor='black')
    
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('Actual Label', fontsize=12, fontweight='bold')
    plt.title('Confusion Matrix - Random Forest Classifier', 
             fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved as 'confusion_matrix.png'")
    plt.show()
    
    print(f"\n[RESULT]")
    print(f"  ✓ Confusion matrix visualization complete!")


# =====================================================================
# FUNCTION 5C: PLOT SMOTE BEFORE AND AFTER
# =====================================================================
# WHAT IT DOES:
#   Creates side-by-side comparison of class distribution
#   - Before SMOTE: Shows class imbalance
#   - After SMOTE: Shows balanced classes
#   - Saves as PNG file
#
# WHERE IT'S CALLED:
#   Called in main() after apply_smote()
#
# RETURNS:
#   None (but saves PNG file)
#
def plot_smote_comparison(y_train, y_train_smote):
    """
    Plot SMOTE before and after comparison.
    
    Parameters:
    -----------
    y_train : pd.Series
        Original training target (before SMOTE)
    y_train_smote : np.ndarray
        SMOTE-balanced training target (after SMOTE)
    """
    print("\n" + "="*70)
    print("FUNCTION 5C: PLOT SMOTE BEFORE AND AFTER")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Creates side-by-side comparison")
    print("  • Shows class imbalance before SMOTE")
    print("  • Shows balanced classes after SMOTE")
    print("  • Saves visualization as PNG")
    
    print(f"\n[CREATING SMOTE COMPARISON CHART]")
    
    # Count classes
    before_counts = pd.Series(y_train).value_counts().sort_index()
    after_counts = pd.Series(y_train_smote).value_counts().sort_index()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # BEFORE SMOTE
    colors_before = ['#3498db', '#e74c3c']
    axes[0].bar(['No Churn (0)', 'Churn (1)'], before_counts.values, 
               color=colors_before, edgecolor='black', linewidth=2, alpha=0.8)
    axes[0].set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
    axes[0].set_title('BEFORE SMOTE\n(Imbalanced)', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add count labels on bars
    for i, v in enumerate(before_counts.values):
        axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold', fontsize=11)
    
    # Add ratio text
    ratio_before = before_counts[0] / before_counts[1]
    axes[0].text(0.5, max(before_counts.values) * 0.9, 
                f'Imbalance Ratio: {ratio_before:.2f}:1',
                transform=axes[0].transData, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontweight='bold')
    
    # AFTER SMOTE
    colors_after = ['#2ecc71', '#f39c12']
    axes[1].bar(['No Churn (0)', 'Churn (1)'], after_counts.values, 
               color=colors_after, edgecolor='black', linewidth=2, alpha=0.8)
    axes[1].set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
    axes[1].set_title('AFTER SMOTE\n(Balanced)', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add count labels on bars
    for i, v in enumerate(after_counts.values):
        axes[1].text(i, v + 50, str(v), ha='center', fontweight='bold', fontsize=11)
    
    # Add ratio text
    ratio_after = after_counts[0] / after_counts[1]
    axes[1].text(0.5, max(after_counts.values) * 0.9, 
                f'Balance Ratio: {ratio_after:.2f}:1',
                transform=axes[1].transData, ha='center', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                fontweight='bold')
    
    # Overall title
    fig.suptitle('SMOTE: Handling Class Imbalance', fontsize=14, fontweight='bold', y=1.00)
    
    plt.tight_layout()
    plt.savefig('smote_comparison.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved as 'smote_comparison.png'")
    plt.show()
    
    print(f"\n[SMOTE IMPACT SUMMARY]")
    print(f"  Before SMOTE:")
    print(f"    - No Churn: {before_counts[0]} samples")
    print(f"    - Churn: {before_counts[1]} samples")
    print(f"    - Imbalance Ratio: {ratio_before:.2f}:1")
    print(f"\n  After SMOTE:")
    print(f"    - No Churn: {after_counts[0]} samples")
    print(f"    - Churn: {after_counts[1]} samples")
    print(f"    - Balance Ratio: {ratio_after:.2f}:1")
    print(f"    - Synthetic samples created: {len(y_train_smote) - len(y_train)}")
    
    print(f"\n[RESULT]")
    print(f"  ✓ SMOTE comparison visualization complete!")


# =====================================================================
# FUNCTION 6: PLOT FEATURE IMPORTANCE
# =====================================================================
# WHAT IT DOES:
#   Extracts which features are most important for predictions
#   - Creates a visualization of top 10 features
#   - Saves as PNG file
#   - Prints top 10 features in terminal
#
# WHERE IT'S CALLED:
#   Called in main() after evaluate_model()
#
# RETURNS:
#   None (but saves PNG file and prints to terminal)
#
def plot_feature_importance(model, feature_names):
    """
    Extract and visualize feature importance from Random Forest.
    
    Random Forest tells us which features matter most for predictions.
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained model from train_model()
    feature_names : list
        Names of all features from preprocess_data()
    """
    print("\n" + "="*70)
    print("FUNCTION 6: PLOT FEATURE IMPORTANCE")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Extracts feature importance from Random Forest")
    print("  • Identifies top 10 most important features")
    print("  • Prints rankings in terminal")
    print("  • Creates visualization (saved as PNG)")
    
    # Extract importances
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    # Print top 10
    print(f"\n[TOP 10 MOST IMPORTANT FEATURES]")
    print(f"  These features drive the model's churn predictions:")
    print(f"\n  Rank  Feature                           Importance")
    print(f"  " + "-"*55)
    for idx, row in feature_importance_df.head(10).iterrows():
        rank = feature_importance_df.index.get_loc(idx) + 1
        print(f"   {rank:2d}  {row['Feature']:<30s}  {row['Importance']:.6f}")
    
    # Plot
    print(f"\n[CREATING VISUALIZATION]")
    top_10 = feature_importance_df.head(10)
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(top_10)))
    
    plt.barh(range(len(top_10)), top_10['Importance'].values, 
            color=colors, edgecolor='black', linewidth=1.5)
    plt.yticks(range(len(top_10)), top_10['Feature'].values, fontsize=10)
    plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
    plt.title('Top 10 Most Important Features (Random Forest)', 
             fontsize=13, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved as 'feature_importance.png'")
    plt.show()
    
    print(f"\n[RESULT]")
    print(f"  ✓ Feature importance analysis complete!")


# =====================================================================
# FUNCTION 7: PLOT ROC CURVE
# =====================================================================
# WHAT IT DOES:
#   Creates a visualization of the ROC curve
#   - Shows model's discrimination ability
#   - Saves as PNG file
#
# WHERE IT'S CALLED:
#   Called in main() after evaluate_model()
#
# RETURNS:
#   None (but saves PNG file)
#
def plot_roc_curve(metrics):
    """
    Plot ROC curve from evaluation metrics.
    
    Parameters:
    -----------
    metrics : dict
        Metrics dictionary from evaluate_model()
    """
    print("\n" + "="*70)
    print("FUNCTION 7: PLOT ROC CURVE")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Creates ROC (Receiver Operating Characteristic) curve")
    print("  • Shows model's ability to distinguish between classes")
    print("  • Saves visualization as PNG")
    
    print(f"\n[CREATING ROC CURVE]")
    
    plt.figure(figsize=(9, 7))
    
    plt.plot(metrics['fpr'], metrics['tpr'], 
            label=f"Random Forest (AUC = {metrics['roc_auc']:.4f})",
            color='#2ecc71', linewidth=2.5)
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
    
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curve - Random Forest Classifier', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved as 'roc_curve.png'")
    plt.show()
    
    print(f"\n[INTERPRETING ROC CURVE]")
    print(f"  • Curve further from diagonal = Better model")
    print(f"  • AUC (Area Under Curve) ranges from 0.5 to 1.0")
    print(f"  • 0.5 = Random classifier")
    print(f"  • 1.0 = Perfect classifier")
    print(f"  • Your model AUC: {metrics['roc_auc']:.4f}")


# =====================================================================
# FUNCTION 8: PREDICT CUSTOMER
# =====================================================================
# WHAT IT DOES:
#   Interactive terminal program that:
#   - Asks user for customer information
#   - Preprocesses the input data
#   - Makes a churn prediction
#   - Shows probability and risk level
#   - Provides business recommendations
#
# WHERE IT'S CALLED:
#   Called in main() after all training and evaluation
#
# RETURNS:
#   None (but displays predictions interactively)
#
def predict_customer(model, scaler, numerical_cols, feature_names):
    """
    Interactive terminal-based customer churn prediction.
    
    Prompts user to enter customer data, then makes predictions.
    
    Parameters:
    -----------
    model : RandomForestClassifier
        Trained model from train_model()
    scaler : StandardScaler
        Fitted scaler from preprocess_data()
    numerical_cols : list
        Names of numerical columns from preprocess_data()
    feature_names : list
        Names of all features from preprocess_data()
    """
    print("\n" + "="*70)
    print("FUNCTION 8: PREDICT CUSTOMER CHURN")
    print("="*70)
    print("\n[WHAT THIS FUNCTION DOES]")
    print("  • Prompts user for customer information")
    print("  • Preprocesses input using training scaler")
    print("  • Makes churn prediction")
    print("  • Shows probability (0-100%)")
    print("  • Shows risk level (Low/Medium/High)")
    print("  • Provides business recommendations")
    
    while True:
        print("\n" + "-"*70)
        print("ENTER CUSTOMER INFORMATION FOR PREDICTION")
        print("-"*70)
        
        try:
            # Get input
            tenure = float(input("\nTenure (months, 0-72): "))
            monthly_charges = float(input("Monthly Charges ($, 0-120): "))
            total_charges = float(input("Total Charges ($, 0-9000): "))
            
            print("\nContract Type:")
            print("  0 = Month-to-Month")
            print("  1 = One Year")
            print("  2 = Two Year")
            contract_choice = int(input("Enter choice (0/1/2): "))
            
            print("\nInternet Service:")
            print("  0 = Fiber Optic")
            print("  1 = DSL")
            print("  2 = No Internet")
            internet_choice = int(input("Enter choice (0/1/2): "))
            
            print("\nTech Support:")
            print("  0 = No")
            print("  1 = Yes")
            tech_support = int(input("Enter choice (0/1): "))
            
        except ValueError:
            print("\n✗ Invalid input. Please enter valid numbers.")
            continue
        
        # Create feature vector
        customer_data = np.zeros(len(feature_names))
        
        # Fill numerical features
        tenure_idx = feature_names.index('tenure')
        monthly_idx = feature_names.index('MonthlyCharges')
        total_idx = feature_names.index('TotalCharges')
        
        customer_data[tenure_idx] = tenure
        customer_data[monthly_idx] = monthly_charges
        customer_data[total_idx] = total_charges
        
        # Fill categorical features
        if contract_choice == 1:
            try:
                contract_1y = feature_names.index('Contract_One year')
                customer_data[contract_1y] = 1
            except ValueError:
                pass
        elif contract_choice == 2:
            try:
                contract_2y = feature_names.index('Contract_Two year')
                customer_data[contract_2y] = 1
            except ValueError:
                pass
        
        if internet_choice == 1:
            try:
                internet_dsl = feature_names.index('InternetService_DSL')
                customer_data[internet_dsl] = 1
            except ValueError:
                pass
        elif internet_choice == 2:
            try:
                internet_no = feature_names.index('InternetService_No')
                customer_data[internet_no] = 1
            except ValueError:
                pass
        
        if tech_support == 1:
            try:
                tech_idx = feature_names.index('TechSupport_Yes')
                customer_data[tech_idx] = 1
            except ValueError:
                pass
        
        # Scale numerical features
        numerical_indices = [feature_names.index(col) for col in numerical_cols 
                           if col in feature_names]
        customer_data_scaled = customer_data.copy()
        customer_data_scaled[numerical_indices] = scaler.transform(
            customer_data[[numerical_indices]].reshape(1, -1)
        )[0]
        
        # Make prediction
        customer_df = pd.DataFrame([customer_data_scaled], columns=feature_names)
        churn_probability = model.predict_proba(customer_df)[0][1]
        
        # Determine risk
        if churn_probability < 0.3:
            risk = "LOW RISK 🟢"
            emoji = "🟢"
        elif churn_probability < 0.7:
            risk = "MEDIUM RISK 🟡"
            emoji = "🟡"
        else:
            risk = "HIGH RISK 🔴"
            emoji = "🔴"
        
        # Print result
        print("\n" + "="*70)
        print("PREDICTION RESULT")
        print("="*70)
        print(f"\n{emoji} {risk}")
        print(f"\nChurn Probability: {churn_probability*100:.2f}%")
        
        if churn_probability > 0.5:
            print("\n⚠️  CUSTOMER IS AT RISK OF CHURNING")
            print("\nRECOMMENDED ACTIONS:")
            print("  • Offer personalized retention discount (10-20% off)")
            print("  • Schedule proactive customer service call")
            print("  • Highlight loyalty rewards and benefits")
            print("  • Consider service upgrade incentive")
            print("  • Fast-track to premium support team")
        else:
            print("\n✅ CUSTOMER LIKELY TO REMAIN LOYAL")
            print("\nRECOMMENDED ACTIONS:")
            print("  • Continue providing excellent service")
            print("  • Regular satisfaction check-ins (quarterly)")
            print("  • Enroll in loyalty program")
            print("  • Offer exclusive premium features")
        
        # Ask to continue
        print("\n" + "-"*70)
        another = input("\nMake another prediction? (yes/no): ").lower().strip()
        
        if another not in ['yes', 'y']:
            print("\n✓ Thank you for using the Churn Prediction System!")
            break


# =====================================================================
# FUNCTION 9: MAIN (ORCHESTRATOR)
# =====================================================================
# WHAT IT DOES:
#   Calls all other functions in the correct order
#   Orchestrates the entire machine learning pipeline
#
# EXECUTION FLOW:
#   main()
#     ├─ load_data() → df
#     ├─ preprocess_data() → X, y, scaler, feature_names, numerical_cols
#     ├─ train_test_split() → X_train, X_test, y_train, y_test
#     ├─ apply_smote() → X_train_smote, y_train_smote
#     ├─ train_model() → model
#     ├─ evaluate_model() → metrics
#     ├─ plot_confusion_matrix() [NEW]
#     ├─ plot_smote_comparison() [NEW]
#     ├─ plot_roc_curve()
#     ├─ plot_feature_importance()
#     └─ predict_customer() [INTERACTIVE MODE]
#
def main():
    """
    Main orchestrator function.
    
    Calls all functions in order to create complete ML pipeline.
    """
    print("\n" + "="*70)
    print(" "*10 + "CUSTOMER CHURN PREDICTION PROJECT")
    print(" "*15 + "(SINGLE MODEL - RANDOM FOREST)")
    print("="*70)
    print("\n[EXECUTION FLOW]")
    print("  Step 1: Load Data")
    print("  Step 2: Preprocess Data")
    print("  Step 3: Train-Test Split")
    print("  Step 4: Apply SMOTE")
    print("  Step 5: Train Model")
    print("  Step 6: Evaluate Model")
    print("  Step 7: Plot Confusion Matrix [NEW]")
    print("  Step 8: Plot SMOTE Comparison [NEW]")
    print("  Step 9: Plot ROC Curve")
    print("  Step 10: Plot Feature Importance")
    print("  Step 11: Interactive Predictions")
    
    # Step 1: Load data
    print("\n" + "█"*70)
    df = load_data('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    
    # Step 2: Preprocess
    print("\n" + "█"*70)
    X, y, scaler, feature_names, numerical_cols = preprocess_data(df)
    
    # Step 3: Train-test split
    print("\n" + "█"*70)
    print("TRAIN-TEST SPLIT (80-20)")
    print("="*70)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n[RESULT]")
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Testing set: {len(X_test)} samples")
    
    # Step 4: Apply SMOTE
    print("\n" + "█"*70)
    X_train_smote, y_train_smote = apply_smote(X_train, y_train)
    
    # Step 5: Train model
    print("\n" + "█"*70)
    model = train_model(X_train_smote, y_train_smote)
    
    # Step 6: Evaluate model
    print("\n" + "█"*70)
    metrics = evaluate_model(model, X_test, y_test)
    
    # Step 7: Plot confusion matrix [NEW]
    print("\n" + "█"*70)
    plot_confusion_matrix(metrics)
    
    # Step 8: Plot SMOTE comparison [NEW]
    print("\n" + "█"*70)
    plot_smote_comparison(y_train, y_train_smote)
    
    # Step 9: Plot ROC curve
    print("\n" + "█"*70)
    plot_roc_curve(metrics)
    
    # Step 10: Plot feature importance
    print("\n" + "█"*70)
    plot_feature_importance(model, feature_names)
    
    # Step 11: Interactive prediction
    print("\n" + "█"*70)
    predict_customer(model, scaler, numerical_cols, feature_names)
    
    # Final summary
    print("\n" + "="*70)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nGenerated Files:")
    print("  ✓ confusion_matrix.png - Confusion matrix heatmap")
    print("  ✓ smote_comparison.png - SMOTE before/after comparison")
    print("  ✓ roc_curve.png - ROC curve visualization")
    print("  ✓ feature_importance.png - Top 10 features visualization")


# =====================================================================
# ENTRY POINT
# =====================================================================
# This code runs when the script is executed

if __name__ == "__main__":
    main()