# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.datasets import fetch_openml


# ----------------------------
# Step 1: Load Dataset
# ----------------------------
def load_vowel_data():
    """
    Load the Deterding "vowel" dataset (Connectionist Bench - Vowel Recognition)
    from OpenML: 990 samples, 10 acoustic features, and 11 vowel classes.

    The 10 raw features are normalized values, so we min-max scale each one into a
    plausible formant frequency range (in Hz). This keeps the classification
    information intact while letting the later "synthetic audio" step (Step 2)
    generate meaningful, per-vowel MFCC features for the Formants-vs-MFCC comparison.
    """
    dataset = fetch_openml('vowel', version=2, as_frame=True)
    frame = dataset.frame

    feature_cols = [c for c in frame.columns if c.startswith('Feature_')]

    df = pd.DataFrame()
    # Scale each feature into a formant-like frequency range (200-3000 Hz).
    for i, col in enumerate(feature_cols, start=1):
        col_min, col_max = frame[col].min(), frame[col].max()
        scaled = (frame[col] - col_min) / (col_max - col_min)  # -> [0, 1]
        df[f'f{i}'] = 200.0 + scaled * (3000.0 - 200.0)         # -> [200, 3000] Hz

    df['vowel'] = frame['Class'].astype(str).values

    return df


print("Loading data...")
df = load_vowel_data()

print(f"Loaded {len(df)} vowel samples.")
print("Available vowels:", df['vowel'].unique())


# ----------------------------
# Step 2: Feature Extraction
# ----------------------------
def generate_audio_features(row):
    # Use formant frequencies to generate synthetic audio
    f1, f2, f3 = row[['f1', 'f2', 'f3']].values

    # Generate composite sine wave
    t = np.linspace(0, 0.1, 1600)  # 0.1 second at 16kHz
    signal = 0.5 * np.sin(2 * np.pi * f1 * t) + \
             0.3 * np.sin(2 * np.pi * f2 * t) + \
             0.2 * np.sin(2 * np.pi * f3 * t)

    return signal


def extract_mfcc(signal, sr=16000, n_mfcc=13):
    # Handle small audio signals
    if len(signal) < 2048:
        signal = np.pad(signal, (0, max(0, 2048 - len(signal))), mode='constant')

    mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc, n_fft=1024, hop_length=256)
    return np.mean(mfccs, axis=1)


print("\nExtracting features...")

# Generate audio signals
df['audio'] = df.apply(generate_audio_features, axis=1)

# Extract MFCC features
df['mfcc'] = df['audio'].apply(lambda x: extract_mfcc(x))
mfcc_columns = [f'mfcc_{i}' for i in range(1, 14)]

for i, col in enumerate(mfcc_columns):
    df[col] = df['mfcc'].apply(lambda x: x[i] if i < len(x) else np.nan)

# Handle any missing values
df = df.dropna(subset=mfcc_columns)

# ----------------------------
# Step 3: Prepare Data
# ----------------------------
# Formants features
X_formants = df[['f1', 'f2', 'f3', 'f4', 'f5', 'f6', 'f7', 'f8', 'f9', 'f10']].values

# MFCC features
X_mfcc = df[mfcc_columns].values

# Combined features
X_combined = np.hstack((X_formants, X_mfcc))

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df['vowel'])
class_names = le.classes_

# Split data
X_formants_train, X_formants_test, y_train, y_test = train_test_split(
    X_formants, y, test_size=0.2, random_state=42
)

X_mfcc_train, X_mfcc_test, _, _ = train_test_split(
    X_mfcc, y, test_size=0.2, random_state=42
)

X_combined_train, X_combined_test, _, _ = train_test_split(
    X_combined, y, test_size=0.2, random_state=42
)

print(f"Training data shape (Formants): {X_formants_train.shape}")
print(f"Training data shape (MFCC): {X_mfcc_train.shape}")
print(f"Training data shape (Combined): {X_combined_train.shape}")

# ----------------------------
# Step 4: Train Models
# ----------------------------
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': make_pipeline(StandardScaler(), SVC(kernel='rbf', random_state=42, probability=True)),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}

print("\nTraining and evaluating models...")

# 1. Models using only Formants
print("\n--- Results using Formants only ---")
for name, model in models.items():
    try:
        model.fit(X_formants_train, y_train)
        y_pred = model.predict(X_formants_test)
        acc = accuracy_score(y_test, y_pred)
        results[f"{name} (Formants)"] = acc
        print(f"{name} - Accuracy: {acc:.4f}")

        print(classification_report(
            y_test, y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        ))
    except Exception as e:
        print(f"Error with {name} (Formants): {str(e)}")
        results[f"{name} (Formants)"] = 0

# 2. Models using only MFCC
print("\n--- Results using MFCC only ---")
for name, model in models.items():
    try:
        model.fit(X_mfcc_train, y_train)
        y_pred = model.predict(X_mfcc_test)
        acc = accuracy_score(y_test, y_pred)
        results[f"{name} (MFCC)"] = acc
        print(f"{name} - Accuracy: {acc:.4f}")

        print(classification_report(
            y_test, y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        ))
    except Exception as e:
        print(f"Error with {name} (MFCC): {str(e)}")
        results[f"{name} (MFCC)"] = 0

# 3. Models using combined features
print("\n--- Results using Combined features ---")
for name, model in models.items():
    try:
        model.fit(X_combined_train, y_train)
        y_pred = model.predict(X_combined_test)
        acc = accuracy_score(y_test, y_pred)
        results[f"{name} (Combined)"] = acc
        print(f"{name} - Accuracy: {acc:.4f}")

        print(classification_report(
            y_test, y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        ))
    except Exception as e:
        print(f"Error with {name} (Combined): {str(e)}")
        results[f"{name} (Combined)"] = 0

# ----------------------------
# Step 5: Visualizations
# ----------------------------
print("\nGenerating visualizations...")

# Create output directory if needed
import os

os.makedirs('output', exist_ok=True)

try:
    # 1. Vowel Space (F1 vs F2)
    plt.figure(figsize=(10, 8))
    for vowel in df['vowel'].unique():
        subset = df[df['vowel'] == vowel]
        plt.scatter(subset['f2'], subset['f1'], label=vowel, s=50)

    plt.xlabel('F2 (Hz)')
    plt.ylabel('F1 (Hz)')
    plt.title('Vowel Space (F1 vs F2)')
    plt.legend()
    plt.grid(True)
    plt.gca().invert_xaxis()
    plt.gca().invert_yaxis()
    plt.savefig('output/vowel_space.png')
    plt.close()

    # 2. Confusion Matrix for best model
    if X_combined_train.shape[0] > 0:
        best_model = RandomForestClassifier(n_estimators=100, random_state=42)
        best_model.fit(X_combined_train, y_train)
        y_pred = best_model.predict(X_combined_test)
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix - Random Forest')
        plt.savefig('output/confusion_matrix.png')
        plt.close()

    # 3. Model Comparison
    if results:
        plt.figure(figsize=(12, 6))
        model_names = list(results.keys())
        acc_values = list(results.values())
        colors = plt.cm.viridis(np.linspace(0, 1, len(model_names)))

        plt.bar(model_names, acc_values, color=colors)
        plt.ylim(0, 1.0)
        plt.ylabel('Accuracy')
        plt.title('Model Comparison')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('output/model_comparison.png')
        plt.close()

    # 4. MFCC Heatmap
    if not df.empty:
        sample_idx = np.random.randint(0, len(df))
        signal = df.iloc[sample_idx]['audio']
        mfccs = librosa.feature.mfcc(y=signal, sr=16000, n_mfcc=13, n_fft=1024, hop_length=256)

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(mfccs, x_axis='time', sr=16000)
        plt.colorbar()
        plt.title(f'MFCC for vowel: {df.iloc[sample_idx]["vowel"]}')
        plt.tight_layout()
        plt.savefig('output/mfcc_heatmap.png')
        plt.close()
except Exception as e:
    print(f"Visualization error: {str(e)}")

# ----------------------------
# Step 6: Save Results
# ----------------------------
if results:
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': list(results.values())
    })
    results_df.to_csv('output/model_results.csv', index=False)

print("\nProject executed successfully!")
print("Output files saved in 'output' directory:")
print("- vowel_space.png (Vowel space plot)")
print("- confusion_matrix.png (Confusion matrix)")
print("- model_comparison.png (Model comparison)")
print("- mfcc_heatmap.png (MFCC heatmap)")
print("- model_results.csv (Model results)")