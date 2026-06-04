"""
Hyperparameter tuning utility for the Crop Recommendation System.
Provides a unified interface for RandomizedSearchCV and GridSearchCV.
"""

import time
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from colorama import Fore, Style

def tune_model(model, param_grid, X_train, y_train, search_type='random', n_iter=20, cv=5, scoring='f1_weighted', random_state=42):
    """
    Runs hyperparameter tuning using either RandomizedSearchCV or GridSearchCV.
    
    Parameters:
    -----------
    model : sklearn estimator
    param_grid : dict
    X_train, y_train : array-like
    search_type : str ('random' or 'grid')
    n_iter : int (only used if search_type='random')
    cv : int
    scoring : str
    random_state : int
    
    Returns:
    --------
    best_estimator, best_params, best_score
    """
    print(f"  {Fore.CYAN}Starting {search_type.capitalize()} Search...{Style.RESET_ALL}")
    
    t0 = time.time()
    if search_type == 'random':
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            random_state=random_state,
            n_jobs=-1
        )
    elif search_type == 'grid':
        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )
    else:
        raise ValueError("search_type must be 'random' or 'grid'")
        
    search.fit(X_train, y_train)
    t_elapsed = time.time() - t0
    
    print(f"  {Fore.GREEN}Done in {t_elapsed:.2f} seconds.{Style.RESET_ALL}")
    
    return search.best_estimator_, search.best_params_, search.best_score_
