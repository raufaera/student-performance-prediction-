# 🎓 Student Performance Prediction

An end-to-end **Machine Learning project** that predicts a student's **final grade (G3)** based on demographic, lifestyle, and academic data.  
This repository includes both:  
- A **Jupyter Notebook** for model training, evaluation, and saving artifacts.  
- A **Streamlit web app** for interactive prediction and visualization.  

---

## 👩‍💻 About the Author

**Javeria Jameel** —  
_Data Scientist (Python • SQL • ML & Analytics) based in Pakistan._  

I build practical, portfolio-ready projects that turn raw data into clear insights and deployable models.  
Focus areas: **NLP, Recommender Systems, Predictive Modeling**, and **Data Visualization**.  

---

## 📚 Dataset

Dataset: [UCI Machine Learning Repository – Student Performance](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

Two datasets are available:  
- `student-mat.csv` → **Mathematics** performance (395 rows × 33 cols)  
- `student-por.csv` → **Portuguese** performance (649 rows × 33 cols)  

Target Variable:  
- **G3 (Final Grade)** → 0 to 20  
- Can be used for:
  - **Regression** → Predict exact grade  
  - **Classification** → Pass/Fail (e.g., G3 ≥ 10 → Pass)

---

## ⚙️ Tech Stack

- **Languages & ML:** Python, scikit-learn, NumPy, pandas  
- **Visualization:** matplotlib, seaborn, plotly  
- **Deployment:** Streamlit  
- **Others:** joblib, Jupyter Notebook  

---

## 🧩 Project Workflow

### 🔹 Step 1: Data Preprocessing & EDA
- Loaded `student-mat.csv`  
- Visualized grade distribution, correlations, and study habits  
- Encoded categorical variables and scaled numerics  

### 🔹 Step 2: Model Training
- **Pipeline:** Preprocessing + `RandomForestRegressor`  
- **Best Params (GridSearch):**
  - `max_depth=10`
  - `n_estimators=50`
- **Results:**
  - R² (CV): **0.8768**
  - R² (Test): **0.8141**

### 🔹 Step 3: Save Model Artifact
Saved as `student_performance_model.pkl` containing:
- Trained pipeline  
- Feature schema  
- Defaults for missing values  
- Quick features (`age, studytime, failures, absences, G1, G2`)  

### 🔹 Step 4: Streamlit App
- **Prediction Tab** → Input features & predict `G3`  
- **Visualization Tab** → Distribution, study habits, correlation heatmap  
- Feature importance visualization  

---

## 🚀 How to Run Locally

### 1️⃣ Clone the repo
```bash
git clone https://github.com/JaveriaJameel/student-performance-prediction.git
cd student-performance-prediction
2️⃣ Create virtual environment & install dependencies
pip install -r requirements.txt
3️⃣ Train the model (Jupyter Notebook)
jupyter notebook student_performance.ipynb
This will generate student_performance_model.pkl.
4️⃣ Run the Streamlit app
streamlit run student-performance-app.py


git clone https://github.com/your-username/student-performance-prediction.git
cd student-performance-prediction
