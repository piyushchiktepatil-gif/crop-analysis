import pandas as pd
from utils.pipeline_class import CropRecommendationPipeline
from tabulate import tabulate
from colorama import init, Fore, Style

init(autoreset=True)

print("=" * 60)
print(f"  {Fore.GREEN}{Style.BRIGHT}Crop Recommendation - Quick Demo{Style.RESET_ALL}")
print("=" * 60)

# Load pipeline
pipeline = CropRecommendationPipeline()
pipeline.load()

# Load data
df = pd.read_csv("demo_samples.csv")
results = []
correct_count = 0

print("\nRunning Predictions on Demo Data...\n")

for _, row in df.iterrows():
    input_dict = row.drop("expected_crop").to_dict()
    expected = row["expected_crop"]
    
    res = pipeline.predict(input_dict)
    predicted = res.get("crop", "ERROR")
    
    is_correct = (predicted == expected)
    if is_correct:
        correct_count += 1
        
    color = Fore.GREEN if is_correct else Fore.RED
    status = f"{color}{'YES' if is_correct else 'NO'}{Style.RESET_ALL}"
    
    summary = f"N:{input_dict['N']:.0f} P:{input_dict['P']:.0f} K:{input_dict['K']:.0f} T:{input_dict['temperature']:.1f}"
    results.append([summary, expected, predicted, status])

print(tabulate(results, headers=["Input Summary", "Expected", "Predicted", "Correct?"], tablefmt="pretty"))
print(f"\n{Fore.CYAN}Overall Demo Accuracy: {correct_count}/{len(df)} ({(correct_count/len(df))*100:.1f}%){Style.RESET_ALL}\n")
