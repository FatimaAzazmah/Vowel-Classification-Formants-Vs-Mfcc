"""
Vowel classification from REAL speech audio (Google Colab version).

This script was developed in Google Colab. It unzips a Kaggle vowel audio
dataset (.wav files), extracts real formants (F1, F2) with Praat/Parselmouth
and MFCC features with librosa, visualizes them, and trains a Random Forest
to compare formant-based vs MFCC-based classification.

Note: it expects "vowel_data.zip" and uses Colab-only helpers (file upload,
IPython.display.Audio), so it is meant to run in Colab rather than as-is locally.
See vowel_classification.py for the self-contained standalone version.
"""
# Step 1: Download the dataset from Kaggle and upload it to Google Colab
import zipfile
import os

# Uploaded the file to Colab using the file upload button
# After uploading, we unzip the file
with zipfile.ZipFile("vowel_data.zip", 'r') as zip_ref:
    zip_ref.extractall("vowel_data")


# Finally, we print the first 10 rows of the files to check the data
print("Files:", os.listdir("vowel_data")[:10])
import os
print("folders", os.listdir())
# Play the first audio file from the dataset to listen to the vowel sound
import IPython.display as ipd

file_name = os.listdir("vowel_data")[0]
file_path = "vowel_data/" + file_name

ipd.Audio(file_path)
# Extract MFCC features from the audio and display them as a heatmap
import librosa
import librosa.display
import matplotlib.pyplot as plt

y, sr = librosa.load(file_path, sr=16000)

mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

plt.figure(figsize=(10, 4))
librosa.display.specshow(mfccs, x_axis='time')
plt.colorbar()
plt.title(f'MFCC - {file_name}')
plt.tight_layout()
plt.show()
# Extract Formants (F1, F2) and MFCC features from all audio files in the dataset and store them in a DataFrame
# !pip install praat-parselmouth   # (run this in Google Colab to install Praat/Parselmouth)
import parselmouth
import numpy as np
import os
import pandas as pd
import parselmouth
import librosa
import numpy as np

def extract_formants(file_path):
    snd = parselmouth.Sound(file_path)
    formant = snd.to_formant_burg()
    duration = snd.get_total_duration()
    midpoint = duration / 2
    f1 = formant.get_value_at_time(1, midpoint)
    f2 = formant.get_value_at_time(2, midpoint)
    return f1, f2

def extract_mfccs(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    return mfcc_mean

feature_data = []

for file_name in os.listdir("vowel_data"):
    if file_name.endswith(".wav"):
        path = os.path.join("vowel_data", file_name)
        try:
            f1, f2 = extract_formants(path)
            mfccs = extract_mfccs(path)
            vowel_label = file_name.split("_")[0]

            features = {
                "file": file_name,
                "vowel": vowel_label,
                "F1": f1,
                "F2": f2
            }
            for i, val in enumerate(mfccs):
                features[f"MFCC_{i+1}"] = val

            feature_data.append(features)
        except Exception as e:
            print(f"Error {file_name}: {e}")

df_features = pd.DataFrame(feature_data)
df_features.head()
# Visualize the distribution of F1 and F2 formants for all vowels using a scatter plot
import seaborn as sns

plt.figure(figsize=(8,6))
sns.scatterplot(data=df_features, x="F1", y="F2", hue="vowel")
plt.title("Formant Distribution by Vowel")
plt.xlabel("F1")
plt.ylabel("F2")
plt.grid(True)
plt.show()

# Visualize the relationship between MFCC_1 and MFCC_2 for all vowels using a pair plot
sns.pairplot(df_features, vars=["MFCC_1", "MFCC_2"], hue="vowel")
# Train a Random Forest classifier on the extracted features and evaluate its performance
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X = df_features.drop(columns=["file", "vowel"])
y = df_features["vowel"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

df_features.to_csv("vowel_features.csv", index=False)
from sklearn.metrics import accuracy_score, confusion_matrix

X_formants = df_features[['F1', 'F2']]
X_mfcc = df_features[[f"MFCC_{i}" for i in range(1, 14)]]
y = df_features['vowel']


X_train_A, X_test_A, y_train, y_test = train_test_split(X_formants, y, test_size=0.2, random_state=42)
X_train_B, X_test_B, _, _ = train_test_split(X_mfcc, y, test_size=0.2, random_state=42)


model_A = RandomForestClassifier()
model_A.fit(X_train_A, y_train)
y_pred_A = model_A.predict(X_test_A)


model_B = RandomForestClassifier()
model_B.fit(X_train_B, y_train)
y_pred_B = model_B.predict(X_test_B)


acc_A = accuracy_score(y_test, y_pred_A)
acc_B = accuracy_score(y_test, y_pred_B)

print(f"Accuracy using Formants: {acc_A:.2f}")
print(f"Accuracy using MFCCs: {acc_B:.2f}")


models = ['Formants', 'MFCCs']
accuracies = [acc_A, acc_B]

plt.figure(figsize=(6, 4))
bars = plt.bar(models, accuracies, color=['skyblue', 'salmon'])
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Comparison of Model Accuracy: Formants vs MFCCs')

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.2f}', ha='center', fontsize=12)

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
