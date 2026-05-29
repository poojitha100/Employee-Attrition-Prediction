import streamlit as st
import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from fpdf import FPDF
import matplotlib.pyplot as plt

# ---------------- DATABASE ----------------
conn = sqlite3.connect("users.db", check_same_thread=False)
c = conn.cursor()
c.execute("""
CREATE TABLE IF NOT EXISTS users(
    username TEXT PRIMARY KEY,
    password TEXT
)
""")
conn.commit()

c.execute("INSERT OR IGNORE INTO users VALUES ('admin','1234')")
c.execute("INSERT OR IGNORE INTO users VALUES ('hr1','hr123')")
conn.commit()

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Attrition AI System", layout="wide")

# ---------------- THEME ----------------
st.markdown("""
<style>
body {background-color:#0e1117;}
h1 {color:#38bdf8; text-align:center;}
.stButton>button {background-color:#2563eb; color:white; border-radius:8px;}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ---------------- LOGIN ----------------
def login():
    st.title("🔐 HR Login")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")
    if st.button("Login"):
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (u,p))
        if c.fetchone():
            st.session_state.logged_in = True
            st.session_state.user = u
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    data = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    data['Attrition'] = data['Attrition'].map({'Yes':1,'No':0})
    data = data.drop(['EmployeeCount','Over18','StandardHours','EmployeeNumber'], axis=1)
    data = pd.get_dummies(data, drop_first=True)

    X = data.drop('Attrition', axis=1)
    y = data['Attrition']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train,y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, X.columns, acc

model, columns, accuracy = load_model()

# ---------------- AI EXPLANATION ----------------
def explanation(age,income,years,job_satisfaction,work_life,overtime):
    reasons = []
    if income < 30000:
        reasons.append("Low salary compared to company standard")
    if years < 2:
        reasons.append("Less experience in company")
    if job_satisfaction <= 2:
        reasons.append("Low job satisfaction")
    if work_life <= 2:
        reasons.append("Poor work-life balance")
    if overtime == "Yes":
        reasons.append("Frequent overtime")
    return reasons

# ---------------- MAIN APP ----------------
def main_app():
    st.sidebar.success(f"Logged in as {st.session_state.user}")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in=False
        st.rerun()

    st.markdown("<h1>EMPLOYEE ATTRITION AI DASHBOARD</h1>", unsafe_allow_html=True)
    st.info(f"Model Accuracy: {round(accuracy*100,2)}%")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age",18,60,30, key="age")
        income = st.number_input("Monthly Income",1000,200000,30000, key="income")
        years = st.number_input("Years at Company",0,40,5, key="years")
        job_satisfaction = st.selectbox("Job Satisfaction",[1,2,3,4], key="job_satisfaction")
        work_life = st.selectbox("Work Life Balance",[1,2,3,4], key="work_life")

    with col2:
        overtime = st.selectbox("OverTime",["Yes","No"], key="overtime")
        gender = st.selectbox("Gender",["Male","Female"], key="gender")
        education = st.selectbox("Education",["Below College","College","Bachelor","Master","Doctor"], key="education")
        jobrole = st.selectbox("Job Role",["Sales Executive","Research Scientist","Laboratory Technician",
                                            "Manufacturing Director","Healthcare Representative","Manager"], key="jobrole")
        department = st.selectbox("Department",["Sales","Research & Development","Human Resources"], key="department")

    overtime_yes = 1 if overtime=="Yes" else 0
    gender_male = 1 if gender=="Male" else 0

    input_data = pd.DataFrame({
        'Age':[age],'MonthlyIncome':[income],'YearsAtCompany':[years],
        'JobSatisfaction':[job_satisfaction],'WorkLifeBalance':[work_life],
        'OverTime_Yes':[overtime_yes],'Gender_Male':[gender_male],
        f'Education_{education}':[1],
        f'JobRole_{jobrole}':[1],
        f'Department_{department}':[1]
    })

    input_data = input_data.reindex(columns=columns, fill_value=0)

    if st.button("🚀 Predict Attrition"):
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]*100

        st.subheader("📊 Risk Meter")
        st.progress(int(prob))

        fig, ax = plt.subplots()
        ax.bar(["Stay","Leave"],[100-prob,prob])
        st.pyplot(fig)

        if prediction==1:
            st.error(f"High Risk Employee ({round(prob,2)}%)")
        else:
            st.success(f"Low Risk Employee ({round(prob,2)}%)")

        st.subheader("🧠 AI Explanation")
        reasons = explanation(age,income,years,job_satisfaction,work_life,overtime)
        for r in reasons:
            st.write("•", r)

        st.subheader("💡 HR Recommendation")
        if prob>60:
            st.warning("Increase salary, improve work-life balance, and conduct counseling.")
        elif prob>30:
            st.info("Monitor employee engagement and performance.")
        else:
            st.success("Employee is stable. Maintain current policies.")

        # -------- FEATURE IMPORTANCE --------
        st.subheader("📈 Feature Importance (Top Factors)")
        importances = model.feature_importances_
        feat_df = pd.DataFrame({"Feature":columns, "Importance":importances})
        feat_df = feat_df.sort_values(by="Importance", ascending=False).head(10)

        fig2, ax2 = plt.subplots()
        ax2.barh(feat_df["Feature"], feat_df["Importance"])
        ax2.invert_yaxis()
        st.pyplot(fig2)

        # -------- PDF --------
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200,10,"Employee Attrition AI Report", ln=True)
        pdf.cell(200,10,f"Risk: {round(prob,2)}%", ln=True)
        for r in reasons:
            pdf.cell(200,10,f"- {r}", ln=True)
        pdf.output("attrition_report.pdf")
        st.success("PDF Generated: attrition_report.pdf")

    # -------- REFRESH FORM (WITHOUT LOGOUT) --------
    if st.button("🔄 Refresh Form"):
        keys = ["age","income","years","job_satisfaction","work_life",
                "overtime","gender","education","jobrole","department"]
        for k in keys:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

# ---------------- RUN ----------------
if not st.session_state.logged_in:
    login()
else:
    main_app()
