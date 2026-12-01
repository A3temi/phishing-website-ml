# Phishing Website Classification and Clustering

Install the dependencies with `python -m pip install -r requirements.txt`. Keep `PhiUSIIL_Phishing_URL_Dataset.csv` beside the code.

- Open `Phishing_Website_Classification_and_Clustering.ipynb` in Jupyter and run all cells to see the main results and plots.
- Run `python phishing_website_ml.py` for the same main analysis in the terminal.
- `outputs_phishing/` contains the saved results used in the report. Run `python generate_assignment_outputs.py` to refresh the folder and regenerate the full set of tables and figures.
- Run `python run_shap_analysis.py PhiUSIIL_Phishing_URL_Dataset.csv` to generate the two bonus SHAP figures.

Dataset: [UCI PhiUSIIL Phishing URL (Website)](https://archive.ics.uci.edu/dataset/967/phiusiil%2Bphishing%2Burl%2Bwebsite%2Bdataset), Prasad and Chandra (2024), CC BY 4.0.
