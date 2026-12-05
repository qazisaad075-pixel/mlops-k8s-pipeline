FROM mlops-env:v1
WORKDIR /app
COPY main.py ./
RUN python3 -c "import joblib, numpy as np; from sklearn.ensemble import RandomForestClassifier; rng = np.random.default_rng(42); X = np.vstack([np.column_stack([rng.uniform(10,55,300), rng.uniform(20,60,300), rng.uniform(5,45,300), rng.integers(0,1,300)]), np.column_stack([rng.uniform(56,82,300), rng.uniform(61,84,300), rng.uniform(46,140,300), rng.integers(1,3,300)]), np.column_stack([rng.uniform(83,100,300), rng.uniform(85,99,300), rng.uniform(141,450,300), rng.integers(3,10,300)])]); y = np.array([0]*300 + [1]*300 + [2]*300); joblib.dump(RandomForestClassifier(n_estimators=80, random_state=42).fit(X, y), 'aiops_model.joblib')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
