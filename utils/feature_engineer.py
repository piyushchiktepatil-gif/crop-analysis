"""
FeatureEngineer class for the Crop Recommendation project.

Encapsulates all feature engineering steps (ratios, categories, 
polynomials, interactions, and log transformations) into a 
reusable pipeline component.
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import PolynomialFeatures


class FeatureEngineer:
    def __init__(self, target_column="label"):
        self.target_column = target_column
        self.top_3_orig_features = None
        self.poly_feat = PolynomialFeatures(degree=2, include_bias=False)
        self.poly_feature_names = None
        self._fitted = False
        self.skewed_cols = ["N", "P", "K", "rainfall"]

    def fit(self, df):
        """
        Identify top 3 original features for polynomial expansion
        using mutual information.
        """
        if self.target_column not in df.columns:
            # If target is missing, fallback to default top 3 (usually K, rainfall, N)
            self.top_3_orig_features = ["K", "rainfall", "N"]
            self._fitted = True
            return self

        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        # Only consider numeric original features
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        mi_scores = mutual_info_classif(X[numeric_cols], y, random_state=42)
        mi_series = pd.Series(mi_scores, index=numeric_cols).sort_values(ascending=False)
        
        self.top_3_orig_features = mi_series.head(3).index.tolist()
        
        # Fit PolynomialFeatures so we know the output names
        self.poly_feat.fit(X[self.top_3_orig_features])
        self.poly_feature_names = self.poly_feat.get_feature_names_out(self.top_3_orig_features)
        
        self._fitted = True
        return self

    def transform(self, df):
        """Apply all feature engineering steps."""
        if not self._fitted:
            raise ValueError("FeatureEngineer must be fitted before calling transform.")
            
        df_out = df.copy()
        
        # 5.1 Basic Ratios & Sums
        df_out["NPK_sum"] = df_out["N"] + df_out["P"] + df_out["K"]
        df_out["NPK_ratio"] = df_out["N"] / (df_out["P"] + df_out["K"] + 1)
        df_out["temp_humidity_index"] = df_out["temperature"] * df_out["humidity"] / 100
        
        # 5.2 Categorical Features (stored as integers)
        df_out["ph_category"] = np.where(df_out["ph"] < 6.5, 0, 
                                         np.where(df_out["ph"] <= 7.5, 1, 2))
        
        df_out["rainfall_category"] = np.where(df_out["rainfall"] < 100, 0,
                                               np.where(df_out["rainfall"] <= 200, 1, 2))
        
        # 5.3 Advanced/Proxy Features
        df_out["GDD_proxy"] = np.clip(df_out["temperature"] - 10, a_min=0, a_max=None)
        df_out["WSI"] = df_out["rainfall"] / (df_out["humidity"] + 1)
        
        # 5.4 Polynomial Features (for top 3)
        poly_data = self.poly_feat.transform(df_out[self.top_3_orig_features])
        poly_df = pd.DataFrame(poly_data, columns=self.poly_feature_names, index=df_out.index)
        
        # Drop original columns from poly_df to avoid duplicates since they are already in df_out
        poly_df = poly_df.drop(columns=self.top_3_orig_features, errors='ignore')
        df_out = pd.concat([df_out, poly_df], axis=1)
        
        # 5.5 Interaction Features
        df_out["N_x_temp"] = df_out["N"] * df_out["temperature"]
        df_out["P_x_rain"] = df_out["P"] * df_out["rainfall"]
        df_out["K_x_humidity"] = df_out["K"] * df_out["humidity"]
        
        # 5.6 Log Transformation for Skewed Features
        for col in self.skewed_cols:
            if col in df_out.columns:
                df_out[f"log_{col}"] = np.log1p(df_out[col])
                
        return df_out

    def fit_transform(self, df):
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def get_feature_names(self):
        """Return list of all feature names (requires calling fit_transform or transform first to know exact names)."""
        pass # Better to just return df.columns after transform.
