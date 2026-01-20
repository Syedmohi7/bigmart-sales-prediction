# 🛒 The Big Mart – Sales Prediction System

A **full-stack Machine Learning web application** that predicts **product sales for BigMart outlets** using historical data and a trained ML model, wrapped in a modern, interactive UI.

> 🚀 Built with **Machine Learning + Flask + Modern UI/UX**

---

## 🌟 Project Highlights

* ✅ End-to-end Machine Learning pipeline
* ✅ Clean & modern glassmorphism UI
* ✅ Real-time sales prediction
* ✅ Flask backend integration
* ✅ Industry-standard project structure
* ✅ Resume & interview ready

---

## 📸 Application Preview

> Full-screen grocery background with an interactive floating prediction card
> (Screenshots can be added here later)

---

## 🧠 Problem Statement

Retail businesses struggle to **accurately predict product sales**, leading to:

* Overstocking
* Understocking
* Poor inventory decisions

This project solves that by using **historical BigMart data** to predict future sales based on **product and outlet attributes**.

---

## ⚙️ Tech Stack

### 🔹 Machine Learning

* Python
* Pandas, NumPy
* Scikit-learn
* Random Forest Regressor

### 🔹 Backend

* Flask
* Pickle (model persistence)

### 🔹 Frontend

* HTML5
* CSS3 (Glassmorphism UI)
* JavaScript

---

## 🧪 Machine Learning Details

* **Algorithm:** Random Forest Regressor
* **Target Variable:** `Item_Outlet_Sales`
* **Categorical Encoding:** Label Encoding
* **Evaluation Metric:** RMSE
* **Achieved RMSE:** ~1082

The trained model and encoders are saved as reusable `.pkl` files.

---

## 📂 Project Structure

```text
Bigmart_Sales_Prediction/
│
├── app/
│   ├── app.py
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css
│   │   ├── images/
│   │   └── js/
│   └── templates/
│       └── index.html
│
├── model/
│   ├── model.pkl
│   ├── encoders.pkl
│   └── train_model.py
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/bigmart-sales-prediction.git
cd Bigmart_Sales_Prediction
```

### 2️⃣ Create & Activate Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Train the Model

```bash
python model/train_model.py
```

### 5️⃣ Run the Flask App

```bash
python app/app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

---

## 🎯 How It Works

1. User enters product & outlet details
2. Input is validated and encoded
3. Trained ML model predicts sales
4. Result is displayed instantly on UI

---

## 💡 Key Learnings

* Handling categorical variables in production
* Model serialization using Pickle
* Flask + ML integration
* UI/UX design for ML applications
* Debugging real-world ML deployment issues

---

## 🧑‍💻 Author

**Syed Mohiuddin Jeelani Jaffri**
🎓 BE – Computer Science (Data Science)
💼 Aspiring Data Scientist / ML Engineer

---

## 📌 Future Enhancements

* 📊 Add sales visualization charts
* 🔄 Auto-populate dropdowns from encoders
* ☁️ Deploy on Render / Railway
* 📱 Improve mobile responsiveness

---

## ⭐ If you like this project

Don’t forget to **star ⭐ the repository** on GitHub!




