import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def main():
    print("==================================================")
    print("     Specific Crop Suitability Model (Binary)     ")
    print("==================================================")

    # Load data
    try:
        df = pd.read_csv("data/Crop_recommendation.csv")
    except FileNotFoundError:
        print("Error: Could not find data/Crop_recommendation.csv")
        sys.exit(1)
        
    crops = df['label'].unique()

    print(f"Available crops ({len(crops)} total):")
    
    # Print crops in a clean grid
    crop_list = list(crops)
    crop_list.sort()
    for i in range(0, len(crop_list), 4):
        chunk = crop_list[i:i+4]
        print("  " + "".join([f"{c:15s}" for c in chunk]))
        
    print("-" * 50)

    target_crop = input("Enter the crop you want to build a Yes/No model for: ").strip().lower()

    if target_crop not in crops:
        print(f"\nError: '{target_crop}' not found in the dataset.")
        print("Please run the script again and type a crop name exactly as shown above.")
        sys.exit(1)

    print(f"\n[1/3] Building Yes/No model specifically for: {target_crop.upper()}")

    # Create binary target (1 if target crop, 0 otherwise)
    df['binary_label'] = (df['label'] == target_crop).astype(int)

    X = df.drop(['label', 'binary_label'], axis=1)
    y = df['binary_label']

    # Stratified split to ensure we get enough of the 1s in train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("[2/3] Training specialized Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print("[3/3] Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "="*50)
    print(f" Model Accuracy: {acc*100:.2f}%")
    print("="*50)
    
    print("\nClassification Report (1 = Suitable, 0 = Not Suitable):")
    print(classification_report(y_test, y_pred))

    # Feature importance
    importances = model.feature_importances_
    feature_names = X.columns
    importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    importance_df = importance_df.sort_values(by='Importance', ascending=False)

    print("\nTop Factors Determining Suitability for this crop:")
    for idx, row in importance_df.iterrows():
        # Scale importance to a visual bar
        bar_len = int(row['Importance'] * 50)
        bar = "█" * bar_len
        print(f"  {row['Feature']:12s} | {row['Importance']:.4f} | {bar}")

    print("\n[Done] You can use this model logic to isolate specific crops!")

if __name__ == "__main__":
    main()
