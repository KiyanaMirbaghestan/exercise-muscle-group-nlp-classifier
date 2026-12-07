# Exercise Target Muscle Group Classifier (NLP)

A short-text classification project using **TF-IDF vectorization** and a **Multi-Layer Perceptron (`MLPClassifier`)** neural network to predict the target muscle group (`bodyPart`) from exercise names.

## Overview & Methodology

1. **Data Preparation:**
   - Filtered and cleaned exercise records (`168` samples across `10` target classes: `upper legs`, `back`, `upper arms`, `chest`, `waist`, `lower legs`, `cardio`, `shoulders`, `lower arms`, and `neck`).
   - Applied an 80/20 stratified train-test split (`stratify=y`) to preserve class proportions.

2. **NLP Modeling Pipeline (`Scikit-Learn`):**
   - **Feature Extraction:** Converted short exercise names into numerical vectors using `TfidfVectorizer(ngram_range=(1, 2))` to capture both single keywords and two-word exercise phrases.
   - **Classification:** Trained a neural network (`MLPClassifier` with a 64-unit hidden layer, ReLU activation, and Adam optimizer).

3. **Evaluation & Error Analysis:**
   - Generated a full classification report, confusion matrix (`confusion_matrix.png`), and exported misclassified test samples (`errors.csv`) for qualitative error analysis.

## Results

| Metric | Score |
| :--- | :---: |
| **Accuracy** | `0.7941` (79.4%) |
| **Macro F1-Score** | `0.7333` |
| **Weighted F1-Score** | `0.7706` |

## Key Findings & Error Analysis
- **Strong Lexical Cues:** The model performed well on classes with distinct terminology such as `upper legs` (F1: 0.93), `cardio` (F1: 1.00), and `back` (F1: 0.80).
- **Overlapping Vocabulary:** Misclassifications occurred primarily among upper-body muscle groups (`shoulders`, `upper arms`, `lower arms`, and `chest`), where shared equipment/action terms like *"barbell"*, *"press"*, and *"curl"* create lexical ambiguity across classes.
- **Future Improvements:** Addressing class imbalance, expanding the dataset size, and benchmarking linear/kernel models (e.g., Logistic Regression, Linear SVM) or subword embeddings.

## Tech Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Scikit-Learn

## Files
- `exercise_bodypart_classifier.py`: Main script for preprocessing, TF-IDF + MLP training, evaluation, and error export.
- `confusion_matrix.png`: Visualized confusion matrix across all 10 muscle group classes.
- `errors.csv`: Detailed log of misclassified test exercises for error analysis.
