# Classifying Bank Transactions from Raw Statement Text

CS6140 Machine Learning final project · Ruochen Li, Hao Wang

Bank statements describe purchases with short, noisy text such as SQ *PHILZ COFFEE #4821 SAN JOSE CA. This project trains classifiers that map such descriptions to one of eleven spending categories, evaluates how well they generalize to merchants never seen in training, and wraps the best model in a Streamlit app that summarizes spending, flags uncertain transactions for review, and gives saving tips.

Files
File	Purpose
generate_data.py	Generates the labelled training data and a demo statement with realistic noise
finance_core.py	Text cleaning, keyword baseline, feature pipelines, models and spending analysis
train_evaluate.py	Cross-validation experiments; writes tables and figures to results/ and the final model to models/
app.py	Streamlit web application
.streamlit/config.toml	Colour theme of the application
data/, results/, models/	Generated data, experiment results and the trained model
Setup

Python 3.10 or later.

pip install -r requirements.txt
Run
python generate_data.py     # creates data/
python train_evaluate.py    # creates results/ and models/ (about one minute)
streamlit run app.py        # opens the app at http://localhost:8501

On Windows, if pip or streamlit is not recognized, run them through your Python interpreter: python -m pip install -r requirements.txt and python -m streamlit run app.py.

In the app, tick Use the sample statement in the sidebar, or upload a CSV with date, description and amount columns (spending negative, income positive).

Main results (5-fold cross-validation, macro-F1)
Model	Known merchants	Unseen merchants
Keyword rules (baseline)	0.686	0.615
Complement Naive Bayes	0.954	0.216
Logistic regression	0.950	0.291
Linear SVM (calibrated)	0.954	0.249
Hybrid: logistic regression + keyword features	0.945	0.592

Text-only models memorise merchant names and fail on new merchants; the hybrid model is the only one that does well in both settings. At a confidence threshold of 0.6 it labels about 62% of transactions on unseen merchants automatically with about 93% accuracy and sends the rest to the user for review.

Optional

python train_evaluate.py --embeddings adds a sentence-embedding model (requires pip install sentence-transformers and an internet connection).
