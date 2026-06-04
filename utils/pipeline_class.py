import os
import pickle
import pandas as pd
import numpy as np

class CropRecommendationPipeline:
    """
    End-to-end pipeline class for Crop Recommendation inference.
    Handles loading artifacts, input validation, and predictions.
    """
    
    def __init__(self, models_dir='models/'):
        self.models_dir = models_dir
        self.artifacts = {}
        
        # Will be populated on load
        self.best_model = None
        self.scaler = None
        self.preprocessor = None
        self.label_mapping = None
        self.feature_columns = None
        
    def load(self):
        """Loads all required artifacts."""
        required_files = [
            'best_model_tuned.pkl', 
            'scaler.pkl', 
            'le.pkl', 
            'label_mapping.pkl', 
            'feature_columns.pkl',
            'crop_preprocessor.pkl'
        ]
        
        for file in required_files:
            path = os.path.join(self.models_dir, file)
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    name = file.replace('.pkl', '')
                    self.artifacts[name] = pickle.load(f)
            else:
                print(f"Warning: {path} not found.")
                
        self.best_model = self.artifacts.get('best_model_tuned')
        self.scaler = self.artifacts.get('scaler')
        self.preprocessor = self.artifacts.get('crop_preprocessor')
        self.label_mapping = self.artifacts.get('label_mapping')
        self.feature_columns = self.artifacts.get('feature_columns')
        
        # Load final features if available from state
        try:
            with open('state/project_state.pkl', 'rb') as f:
                state = pickle.load(f)
                self.final_features = state.get("final_features")
        except:
            self.final_features = None
            
        return self.artifacts
        
    def validate(self, raw_dict):
        """Validates input dictionary constraints."""
        required_keys = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        errors = []
        
        for k in required_keys:
            if k not in raw_dict:
                errors.append(f"Missing feature: {k}")
            else:
                try:
                    val = float(raw_dict[k])
                    if k in ['N', 'P'] and not (0 <= val <= 145):
                        errors.append(f"{k} must be between 0 and 145 (got {val})")
                    elif k == 'K' and not (0 <= val <= 205):
                        errors.append(f"K must be between 0 and 205 (got {val})")
                    elif k == 'temperature' and not (0 <= val <= 50):
                        errors.append(f"Temperature must be between 0 and 50 (got {val})")
                    elif k == 'humidity' and not (0 <= val <= 100):
                        errors.append(f"Humidity must be between 0 and 100 (got {val})")
                    elif k == 'ph' and not (0 <= val <= 14):
                        errors.append(f"pH must be between 0 and 14 (got {val})")
                    elif k == 'rainfall' and not (0 <= val <= 1000):
                        errors.append(f"Rainfall must be between 0 and 1000 (got {val})")
                except ValueError:
                    errors.append(f"Feature {k} must be numeric")
                    
        return len(errors) == 0, errors
        
    def predict(self, raw_dict):
        """Single prediction end-to-end."""
        is_valid, errors = self.validate(raw_dict)
        if not is_valid:
            return {"error": errors}
            
        if self.preprocessor:
            X_scaled = self.preprocessor.preprocess_single_input(raw_dict)
            df_scaled = pd.DataFrame(X_scaled, columns=self.preprocessor.feature_columns)
            
            if self.final_features:
                X_final = df_scaled[self.final_features]
            else:
                X_final = df_scaled
                
            probs = self.best_model.predict_proba(X_final)[0]
            top_3_idx = np.argsort(probs)[-3:][::-1]
            
            return {
                "crop": self.label_mapping[top_3_idx[0]],
                "confidence": float(probs[top_3_idx[0]] * 100),
                "top3_predictions": [
                    {"crop": self.label_mapping[i], "prob": float(probs[i] * 100)}
                    for i in top_3_idx
                ]
            }
        else:
            return {"error": ["Preprocessor not found. Cannot predict."]}
            
    def predict_batch(self, df):
        """Batch prediction from DataFrame."""
        results = []
        for i, row in df.iterrows():
            res = self.predict(row.to_dict())
            if "error" in res:
                results.append({"error": "; ".join(res["error"])})
            else:
                results.append(res)
                
        df_out = df.copy()
        df_out["predicted_crop"] = [r.get("crop", "ERROR") for r in results]
        df_out["confidence"] = [r.get("confidence", 0.0) for r in results]
        return df_out
        
    def explain(self, raw_dict, crop_profile=None):
        """Shows feature contributions (comparing to optimal ranges)."""
        pred_res = self.predict(raw_dict)
        if "error" in pred_res:
            return "Error in prediction"
            
        crop = pred_res["crop"]
        explanation = [f"Predicted: {crop} ({pred_res['confidence']:.1f}% confidence)"]
        
        if crop_profile is not None:
            explanation.append("Compared to optimal means:")
            optimal = crop_profile[crop_profile.index == crop].iloc[0]
            for feat in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
                val = float(raw_dict[feat])
                opt_val = optimal[feat]
                diff = val - opt_val
                direction = "Higher" if diff > 0 else "Lower"
                explanation.append(f"  - {feat}: {val} ({direction} than optimal {opt_val:.1f} by {abs(diff):.1f})")
                
        return "\n".join(explanation)
