#!/usr/bin/env python
"""
Part 10 - CLI Application
======================================
Crop Recommendation System

Interactive terminal interface for the project.
"""

import sys
import subprocess
import os
import time
import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Auto-install missing CLI deps
def install_deps():
    try:
        import pyfiglet
        import tqdm
    except ImportError:
        print("Installing required CLI dependencies (pyfiglet, tqdm)...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyfiglet", "tqdm", "-q"])
install_deps()

import pyfiglet
from tqdm import tqdm
from colorama import init, Fore, Style, Back
from tabulate import tabulate

init(autoreset=True)

# Import Pipeline
from utils.pipeline_class import CropRecommendationPipeline

# Global State
pipeline = CropRecommendationPipeline()
SESSION_LOG_FILE = "reports/session_log.txt"
SESSION_PREDICTIONS = 0

def log_prediction(input_dict, predicted_crop):
    global SESSION_PREDICTIONS
    os.makedirs("reports", exist_ok=True)
    with open(SESSION_LOG_FILE, "a", encoding="utf-8") as f:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}] Input: {input_dict} | Predicted: {predicted_crop}\n")
    SESSION_PREDICTIONS += 1

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_banner():
    clear_screen()
    ascii_banner = pyfiglet.figlet_format("Crop AI", font="slant")
    print(Fore.GREEN + Style.BRIGHT + ascii_banner)
    print(f" {Fore.YELLOW}Version: 1.0.0 | Author: Antigravity{Style.RESET_ALL}")
    print(f" {Fore.CYAN}AI-Powered Crop Recommendation System{Style.RESET_ALL}")
    print("=" * 60)

def pause():
    input(f"\n{Fore.YELLOW}Press Enter to continue...{Style.RESET_ALL}")

# =====================================================================
# Menus
# =====================================================================

def get_recommendation():
    print(f"\n{Fore.CYAN}[1] Get Crop Recommendation{Style.RESET_ALL}")
    print("Enter the soil and weather conditions:")
    
    features = [
        ('N', 'Nitrogen (0-145)', 90),
        ('P', 'Phosphorus (0-145)', 42),
        ('K', 'Potassium (0-205)', 43),
        ('temperature', 'Temperature in °C (0-50)', 20.8),
        ('humidity', 'Humidity % (0-100)', 82.0),
        ('ph', 'Soil pH (0-14)', 6.5),
        ('rainfall', 'Rainfall in mm (0-1000)', 202.9)
    ]
    
    input_dict = {}
    for key, prompt, ex in features:
        while True:
            try:
                val_str = input(f"  - {prompt} [ex: {ex}]: ")
                if val_str.strip() == "":
                    val_str = str(ex) # use default
                val = float(val_str)
                input_dict[key] = val
                break
            except ValueError:
                print(f"  {Fore.RED}Invalid input. Please enter a number.{Style.RESET_ALL}")
                
    # Validate
    is_valid, errors = pipeline.validate(input_dict)
    if not is_valid:
        print(f"\n{Fore.RED}Validation Errors:{Style.RESET_ALL}")
        for err in errors:
            print(f" - {err}")
        return
        
    # Predict
    print("\nAnalyzing conditions...")
    time.sleep(0.5)
    result = pipeline.predict(input_dict)
    
    if "error" in result:
        print(f"{Fore.RED}Prediction Error: {result['error']}{Style.RESET_ALL}")
        return
        
    crop = result['crop'].upper()
    conf = result['confidence']
    top3 = result['top3_predictions']
    
    # Log it
    log_prediction(input_dict, crop)
    
    # Draw card
    print(f"\n{Fore.GREEN}╔══════════════════════════════════════╗")
    print(f"║  🌾 RECOMMENDED CROP                 ║")
    print(f"║  Crop: {crop:<29} ║")
    print(f"║  Confidence: {conf:<23.1f}% ║")
    print(f"║                                      ║")
    print(f"║  Top 3 Predictions:                  ║")
    for i, t in enumerate(top3, 1):
        line = f"║  {i}. {t['crop'].title():<15} - {t['prob']:.1f}%"
        print(f"{line:<39}║")
    print(f"╚══════════════════════════════════════╝{Style.RESET_ALL}")


def explore_crop_database():
    while True:
        print_banner()
        print(f"{Fore.CYAN}[2] Explore Crop Database{Style.RESET_ALL}")
        print(f"  {Fore.GREEN}[1]{Style.RESET_ALL} View all crops list")
        print(f"  {Fore.GREEN}[2]{Style.RESET_ALL} Get details for a specific crop")
        print(f"  {Fore.GREEN}[3]{Style.RESET_ALL} Find similar crops")
        print(f"  {Fore.GREEN}[4]{Style.RESET_ALL} Back to main menu")
        
        choice = input(f"\n{Fore.YELLOW}Select an option: {Style.RESET_ALL}")
        
        crop_profile = pipeline.artifacts.get("crop_profile")
        crop_list = list(crop_profile.index) if crop_profile is not None else []
        
        if choice == '1':
            print("\nAvailable Crops:")
            # Display in columns
            for i in range(0, len(crop_list), 4):
                print("  ".join([f"{c:<15}" for c in crop_list[i:i+4]]))
            pause()
            
        elif choice == '2':
            crop = input("\nEnter crop name: ").strip().lower()
            if crop in crop_list:
                stats = crop_profile.loc[crop]
                print(f"\n{Fore.GREEN}Average Conditions for {crop.title()}:{Style.RESET_ALL}")
                table = [[k, f"{v:.2f}"] for k, v in stats.items()]
                print(tabulate(table, headers=["Feature", "Mean Value"], tablefmt="fancy_grid"))
            else:
                print(f"{Fore.RED}Crop '{crop}' not found in database.{Style.RESET_ALL}")
            pause()
            
        elif choice == '3':
            crop = input("\nEnter crop name: ").strip().lower()
            sim_matrix = pipeline.artifacts.get("crop_similarity")
            
            if crop in crop_list and sim_matrix is not None:
                mask = (sim_matrix['Crop_A'] == crop) | (sim_matrix['Crop_B'] == crop)
                edges = sim_matrix[mask].sort_values('Distance').head(3)
                
                print(f"\n{Fore.GREEN}Crops most similar to {crop.title()}:{Style.RESET_ALL}")
                for _, row in edges.iterrows():
                    other = row['Crop_B'] if row['Crop_A'] == crop else row['Crop_A']
                    print(f" - {other.title():<15} (Distance: {row['Distance']:.2f})")
            else:
                print(f"{Fore.RED}Crop not found or similarity matrix missing.{Style.RESET_ALL}")
            pause()
            
        elif choice == '4':
            break
        else:
            print(f"{Fore.RED}Invalid option.{Style.RESET_ALL}")
            time.sleep(1)


def compare_crops_menu():
    print(f"\n{Fore.CYAN}[3] Compare Two Crops{Style.RESET_ALL}")
    crop_profile = pipeline.artifacts.get("crop_profile")
    if crop_profile is None:
        print("Crop profile data not available.")
        return
        
    valid_crops = list(crop_profile.index)
    
    def get_crop(prompt):
        while True:
            c = input(prompt).strip().lower()
            if c in valid_crops: return c
            # Simple autocorrect / partial match
            matches = [x for x in valid_crops if c in x]
            if matches:
                conf = input(f"Did you mean {matches[0]}? (y/n): ")
                if conf.lower() == 'y': return matches[0]
            print(f"{Fore.RED}Invalid crop name.{Style.RESET_ALL}")
            
    c1 = get_crop("Enter first crop: ")
    c2 = get_crop("Enter second crop: ")
    
    p1 = crop_profile.loc[c1]
    p2 = crop_profile.loc[c2]
    
    table = []
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    for f in features:
        v1, v2 = p1[f], p2[f]
        if v1 > v2:
            table.append([f, f"{Fore.GREEN}{v1:.2f}{Style.RESET_ALL}", f"{v2:.2f}"])
        else:
            table.append([f, f"{v1:.2f}", f"{Fore.GREEN}{v2:.2f}{Style.RESET_ALL}"])
            
    print(f"\n{Fore.CYAN}Comparison: {c1.title()} vs {c2.title()}{Style.RESET_ALL}")
    print(tabulate(table, headers=["Feature", c1.title(), c2.title()], tablefmt="grid"))


def batch_prediction_menu():
    print(f"\n{Fore.CYAN}[4] Batch Prediction from CSV{Style.RESET_ALL}")
    path = input("Enter path to CSV file: ").strip()
    
    if not os.path.exists(path):
        print(f"{Fore.RED}File not found!{Style.RESET_ALL}")
        return
        
    try:
        df = pd.read_csv(path)
        required = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        if not all(col in df.columns for col in required):
            print(f"{Fore.RED}CSV missing required columns!{Style.RESET_ALL}")
            return
            
        print("\nPredicting...")
        results = []
        for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
            res = pipeline.predict(row.to_dict())
            crop = res.get('crop', 'ERROR')
            conf = res.get('confidence', 0.0)
            results.append({"predicted_crop": crop, "confidence": conf})
            log_prediction(row.to_dict(), crop)
            
        res_df = pd.DataFrame(results)
        final_df = pd.concat([df, res_df], axis=1)
        
        os.makedirs("reports", exist_ok=True)
        out_path = "reports/batch_predictions.csv"
        final_df.to_csv(out_path, index=False)
        
        print(f"\n{Fore.GREEN}First 5 Results:{Style.RESET_ALL}")
        print(tabulate(final_df[['N', 'rainfall', 'predicted_crop', 'confidence']].head(5), headers="keys", tablefmt="pretty"))
        print(f"\n{Fore.GREEN}[SUCCESS]{Style.RESET_ALL} Saved full results to {out_path}")
        
    except Exception as e:
        print(f"{Fore.RED}Error processing batch: {e}{Style.RESET_ALL}")


def what_if_menu():
    print(f"\n{Fore.CYAN}[5] What-If Analysis{Style.RESET_ALL}")
    print("Enter base conditions:")
    
    base_dict = {}
    for feat in ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']:
        while True:
            try:
                val = float(input(f"  - {feat}: "))
                base_dict[feat] = val
                break
            except ValueError:
                print("Invalid number.")
                
    target_feat = input("\nEnter feature to vary (e.g. rainfall, temperature): ").strip().lower()
    if target_feat not in base_dict:
        print(f"{Fore.RED}Invalid feature.{Style.RESET_ALL}")
        return
        
    try:
        min_v = float(input(f"Min {target_feat}: "))
        max_v = float(input(f"Max {target_feat}: "))
        step_v = float(input(f"Step size: "))
    except ValueError:
        print("Invalid numbers.")
        return
        
    values = np.arange(min_v, max_v + step_v, step_v)
    results_table = []
    plot_x, plot_y_crop, plot_y_conf = [], [], []
    
    for val in values:
        test_dict = base_dict.copy()
        test_dict[target_feat] = val
        res = pipeline.predict(test_dict)
        if "error" not in res:
            results_table.append([val, res['crop'], f"{res['confidence']:.1f}%"])
            plot_x.append(val)
            plot_y_crop.append(res['crop'])
            plot_y_conf.append(res['confidence'])
            
    print(f"\n{Fore.GREEN}What-If Results:{Style.RESET_ALL}")
    print(tabulate(results_table, headers=[f"{target_feat.title()}", "Predicted Crop", "Confidence%"], tablefmt="grid"))
    
    # Plot
    if plot_x:
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.plot(plot_x, plot_y_conf, 'b-', marker='o')
        ax1.set_xlabel(target_feat.title())
        ax1.set_ylabel('Confidence %', color='b')
        ax1.tick_params('y', colors='b')
        ax1.set_title(f"What-If Analysis: Varying {target_feat.title()}")
        
        # Add crop labels
        for i, txt in enumerate(plot_y_crop):
            ax1.annotate(txt, (plot_x[i], plot_y_conf[i]), textcoords="offset points", xytext=(0,10), ha='center')
            
        os.makedirs("plots", exist_ok=True)
        fig.savefig("plots/what_if_analysis.png", dpi=150)
        plt.close(fig)
        print(f"\n{Fore.GREEN}[SAVED]{Style.RESET_ALL} Line chart saved to plots/what_if_analysis.png")


def view_model_performance():
    print(f"\n{Fore.CYAN}[6] View Model Performance{Style.RESET_ALL}")
    try:
        with open("reports/final_evaluation_report.txt", "r") as f:
            content = f.read()
            print("\n" + content)
    except FileNotFoundError:
        print(f"{Fore.RED}Evaluation report not found. Run Part 8 first.{Style.RESET_ALL}")
        
    print("\nSaved Plots available in 'plots/' directory:")
    plots = ['correlation_heatmap.png', 'feature_distributions.png', 'baseline_model_comparison.png', 
             'learning_curve.png', 'final_confusion_matrix.png', 'roc_curves.png', 'shap_summary.png']
    for p in plots:
        path = os.path.join("plots", p)
        if os.path.exists(path):
            print(f" - {Fore.GREEN}{p}{Style.RESET_ALL}")
        else:
            print(f" - {Fore.RED}{p} (Missing){Style.RESET_ALL}")


def project_information():
    print(f"\n{Fore.CYAN}[7] Project Information{Style.RESET_ALL}")
    info = f"""
    {Fore.GREEN}Crop Recommendation System{Style.RESET_ALL}
    An AI pipeline to recommend the best agricultural crop based on soil and weather conditions.
    
    {Fore.YELLOW}Dataset:{Style.RESET_ALL}
      - 22 Unique Crops
      - 2200 Data Points
      - 7 Features (N, P, K, Temp, Humidity, pH, Rainfall)
      
    {Fore.YELLOW}Model Architecture:{Style.RESET_ALL}
      - Tuned RandomForestClassifier
      - Advanced Feature Engineering (Polynomials, Ratios)
      - Standard Scaler Normalization
      - Evaluated via 10-Fold CV
      
    {Fore.YELLOW}Tech Stack:{Style.RESET_ALL}
      - Python, Pandas, Numpy
      - Scikit-Learn, LightGBM, XGBoost
      - Matplotlib, Seaborn, Plotly
      
    {Fore.YELLOW}Key Output Files:{Style.RESET_ALL}
      - Model: models/best_model_tuned.pkl
      - Report: reports/final_evaluation_report.txt
      - Logs: reports/session_log.txt
    """
    print(info)


def show_main_menu():
    pipeline.load()
    if not pipeline.best_model:
        print(f"{Fore.RED}CRITICAL: Pipeline failed to load artifacts. Exiting.{Style.RESET_ALL}")
        sys.exit(1)
        
    while True:
        try:
            print_banner()
            print(f"  {Fore.GREEN}[1]{Style.RESET_ALL} Get Crop Recommendation")
            print(f"  {Fore.GREEN}[2]{Style.RESET_ALL} Explore Crop Database")
            print(f"  {Fore.GREEN}[3]{Style.RESET_ALL} Compare Two Crops")
            print(f"  {Fore.GREEN}[4]{Style.RESET_ALL} Batch Prediction from CSV")
            print(f"  {Fore.GREEN}[5]{Style.RESET_ALL} What-If Analysis")
            print(f"  {Fore.GREEN}[6]{Style.RESET_ALL} View Model Performance")
            print(f"  {Fore.GREEN}[7]{Style.RESET_ALL} Project Information")
            print(f"  {Fore.RED}[0]{Style.RESET_ALL} Exit")
            
            choice = input(f"\n{Fore.YELLOW}Select an option: {Style.RESET_ALL}")
            
            if choice == '1':
                get_recommendation()
            elif choice == '2':
                explore_crop_database()
            elif choice == '3':
                compare_crops_menu()
            elif choice == '4':
                batch_prediction_menu()
            elif choice == '5':
                what_if_menu()
            elif choice == '6':
                view_model_performance()
            elif choice == '7':
                project_information()
            elif choice == '0':
                print(f"\nSession ended. {SESSION_PREDICTIONS} predictions made.")
                print(f"Log saved to {SESSION_LOG_FILE}")
                print(f"Exiting... Thank you!\n")
                break
            else:
                print(f"{Fore.RED}Invalid option, try again.{Style.RESET_ALL}")
                time.sleep(1)
                continue
                
            pause()
            
        except KeyboardInterrupt:
            print(f"\n\nSession ended. {SESSION_PREDICTIONS} predictions made.")
            print(f"Log saved to {SESSION_LOG_FILE}")
            print(f"Exiting... Thank you!\n")
            break
        except Exception as e:
            print(f"\n{Fore.RED}An unexpected error occurred: {e}{Style.RESET_ALL}")
            pause()

if __name__ == "__main__":
    show_main_menu()
    print("Part 10 Complete. Run: python part11_github_prep.py")
