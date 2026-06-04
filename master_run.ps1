Write-Host "Running Part 1: Setup..."
python part1_setup.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 2: EDA Stats..."
python part2_eda_stats.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 3: EDA Visual..."
python part3_eda_visual.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 4: Preprocessing..."
python part4_preprocessing.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 5: Feature Engineering..."
python part5_features.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 6: Baseline Models..."
python part6_models.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 7: Hyperparameter Tuning..."
python part7_tuning.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 8: Evaluation..."
python part8_evaluation.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 9: Pipeline Integration..."
python part9_pipeline.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n(Skipping Part 10 CLI App as it is interactive)`n"

Write-Host "Running Part 11: GitHub Prep..."
python part11_github_prep.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nRunning Part 12: README Generation..."
python part12_readme.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=========================================="
Write-Host "        MASTER RUN COMPLETE!            "
Write-Host "=========================================="
