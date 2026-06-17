# 🧠 AI Next Word Prediction using LSTM

A modern AI-powered Next Word Prediction application built using TensorFlow, Keras, and Streamlit.

The application uses a custom-trained LSTM (Long Short-Term Memory) neural network to predict the next word based on user input.

---

## 🚀 Features

* Next Word Prediction using LSTM
* Custom-trained language model
* Real-time text prediction
* Clean and responsive Streamlit UI
* Local inference (No external APIs)
* TensorFlow/Keras backend
* Fast predictions
* Easy deployment on Streamlit Community Cloud

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### Machine Learning

* TensorFlow
* Keras
* NumPy

### Model

* LSTM Neural Network

---

## 📂 Project Structure

```text
Next_Word_Prediction_Model/
│
├── app.py
├── quote_lstm_model.h5
├── tokenizer.pkl
├── max_len.pkl
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Next_Word_Prediction_Model.git
```

Move into project folder:

```bash
cd Next_Word_Prediction_Model
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run Locally

```bash
streamlit run app.py
```

Application will start at:

```text
http://localhost:8501
```

---

## 🧠 Model Information

| Parameter        | Value            |
| ---------------- | ---------------- |
| Architecture     | LSTM             |
| Embedding Size   | 50               |
| LSTM Units       | 128              |
| Vocabulary Size  | 8978             |
| Total Parameters | 1.69 Million     |
| Framework        | TensorFlow/Keras |

---

## 🌐 Deployment

This application can be deployed using:

* Streamlit Community Cloud
* Render
* Railway
* Hugging Face Spaces
* AWS EC2

Recommended:

Streamlit Community Cloud

---

## 📜 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

Sadik Rangrej

Built with ❤️ using TensorFlow, Keras, and Streamlit.
