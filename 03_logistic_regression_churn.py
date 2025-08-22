import pandas as pd

# --- Action Required: Update these paths ---
train_file_path = 'churn-bigml-80.csv'
test_file_path = 'churn-bigml-20.csv'

# --- Step 1: Loading the Data ---
try:
    # Load the training and testing datasets
    churn_train = pd.read_csv(train_file_path)
    churn_test = pd.read_csv(test_file_path)

    print("--- Loading and Inspecting Training Data ---")
    print(f"Training data shape: {churn_train.shape}")
    print(f"Testing data shape: {churn_test.shape}\n")

    # Display the first 5 rows of the training dataframe
    print("First 5 rows of the training dataset:")
    print(churn_train.head())

    # Display a concise summary of the training dataframe
    print("\nTraining Dataset Information:")
    churn_train.info()

    # Check the distribution of the 'Churn' target variable
    print("\nChurn Distribution in Training Data:")
    print(churn_train['Churn'].value_counts())
    print("-" * 30)

except FileNotFoundError as e:
    print(f"Error: A file was not found. Please check your file paths.")
    print(e)
# --- Step 2: Data Preprocessing ---
print("\n--- Preprocessing Data (Encoding Categorical Features) ---")

# Identify categorical and numerical features
categorical_features = ['State', 'International plan', 'Voice mail plan']
numerical_features = [col for col in churn_train.columns if col not in categorical_features + ['Churn']]
target = 'Churn'

# Apply Label Encoding to binary categorical features
for col in ['International plan', 'Voice mail plan']:
    churn_train[col] = churn_train[col].map({'No': 0, 'Yes': 1})
    churn_test[col] = churn_test[col].map({'No': 0, 'Yes': 1})

# Apply One-Hot Encoding to the 'State' feature
# We use pd.get_dummies which is a simple way to do this
churn_train = pd.get_dummies(churn_train, columns=['State'], drop_first=True)
churn_test = pd.get_dummies(churn_test, columns=['State'], drop_first=True)

# Align columns - crucial for ensuring test set has same columns as train set
train_labels, test_labels = churn_train.align(churn_test, join='inner', axis=1)

# Define our Features (X) and Target (y)
# The target 'Churn' is automatically excluded because it wasn't in the original feature lists
X_train = churn_train.drop(target, axis=1)
y_train = churn_train[target]

X_test = churn_test.drop(target, axis=1)
y_test = churn_test[target]

# Ensure both X_train and X_test have the same columns in the same order
X_train, X_test = X_train.align(X_test, join='inner', axis=1)


print("Data preprocessing complete.")
print("Columns have been encoded and aligned.")
print(f"Shape of X_train after encoding: {X_train.shape}")
print(f"Shape of X_test after encoding: {X_test.shape}")
print("-" * 30)    
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# --- Step 3: Training the Logistic Regression Model ---
print("\n--- Training the Logistic Regression Model ---")

# Initialize the model
# We add class_weight='balanced' to help the model handle the imbalanced dataset
# max_iter is increased to ensure the model has enough iterations to find the best solution
log_reg_model = LogisticRegression(class_weight='balanced', max_iter=1000)

# Train the model
log_reg_model.fit(X_train, y_train)

print("Model training complete.")
print("-" * 30)


# --- Step 4: Evaluating the Model ---
print("\n--- Evaluating the Model ---")

# Make predictions on the testing data
y_pred = log_reg_model.predict(X_test)
y_pred_proba = log_reg_model.predict_proba(X_test)[:, 1] # Probabilities for the ROC curve

# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(class_report)

print("\nConfusion Matrix:")
# Use seaborn for a nicer heatmap visualization of the confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Not Churn', 'Churn'], yticklabels=['Not Churn', 'Churn'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()


# --- Step 5: ROC Curve and AUC ---
print("\n--- Generating ROC Curve ---")

# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

print(f"Area Under Curve (AUC): {roc_auc:.4f}")

# Plot the ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

print("-" * 30)