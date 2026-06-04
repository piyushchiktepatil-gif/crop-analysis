# Project Results & Metrics

## Model Performance Summary
The final model selected is a Tuned RandomForestClassifier with an overall accuracy of **99.55%**.

## Per-Class Evaluation Highlights
- **Top Performing Crops (F1=1.0)**: Apple, Banana, Chickpea, Coconut, Coffee, Cotton, Grapes, Kidneybeans, Lentil, Mango, Mothbeans, Mungbean, Muskmelon, Orange, Papaya, Pigeonpeas, Pomegranate, Watermelon
- **Bottom Performing Crops**: Blackgram (F1=0.974), Rice (F1=0.974), Maize (F1=0.975), Jute (F1=0.975)

## Feature Importance (Permutation / SHAP)
The most important features driving model decisions:
1. **Humidity** (0.29)
2. **Nitrogen (N)** (0.22)
3. **Rainfall** (0.21)
4. **Phosphorus (P)** (0.13)
5. **Potassium (K)** (0.12)
