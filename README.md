# 💬 Customer Feedback Pulse — Sentiment Dashboard

A fully interactive sentiment analysis dashboard built with **Streamlit**, **TextBlob**, and **Plotly**. Runs entirely on localhost — no cloud, no API key.

---

## 📁 Project Structure

```
customer_feedback_dashboard/
│
├── app.py                  ← Main Streamlit app (entry point)
├── sentiment_engine.py     ← TextBlob sentiment analysis logic
├── charts.py               ← All Plotly chart builders
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
└── data/
    └── feedback.csv        ← Sample dataset (40 rows, ready to use)
```

---

## ⚡ Step-by-Step Execution in VS Code

### Step 1 — Open the project folder in VS Code
```
File → Open Folder → select customer_feedback_dashboard/
```

### Step 2 — Open the integrated terminal
```
Terminal → New Terminal   (or  Ctrl + ` )
```

### Step 3 — Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```
> You should see `(venv)` at the start of your terminal prompt.

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```
> First install takes ~2 minutes. TextBlob will also download its corpora automatically on first run.

### Step 5 — Run the app
```bash
streamlit run app.py
```

### Step 6 — Open in browser
Streamlit will print:
```
  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```
Open **http://localhost:8501** in your browser. The dashboard loads instantly.

---

## 🛑 To stop the server
Press `Ctrl + C` in the terminal.

---

## 📊 Dashboard Features

| Section | What it shows |
|---|---|
| **KPI Cards** | Total reviews, % Positive, % Negative, Avg Rating, Avg Polarity |
| **Sentiment Donut** | Positive / Neutral / Negative split |
| **Polarity Histogram** | Distribution of sentiment scores |
| **Subjectivity Gauge** | How opinion-heavy the feedback is |
| **Category Breakdown** | Sentiment per product/support/web category |
| **Time Trend** | Monthly sentiment evolution |
| **Rating Bar** | Star rating distribution |
| **Scatter Plot** | Polarity vs star rating correlation |
| **Word Cloud** | Top words (filterable by sentiment) |
| **Feedback Explorer** | Searchable, sortable raw data table |
| **Live Analyser** | Paste any text → instant sentiment score |
| **Export** | Download enriched CSV with sentiment columns |

---

## 📂 Bring Your Own Data

Upload any CSV with these columns via the sidebar uploader:

| Column | Type | Example |
|---|---|---|
| `feedback` | text | "The app is fantastic!" |
| `rating` | integer (1–5) | 4 |
| `category` | text | "App" |
| `date` | YYYY-MM-DD | 2024-03-15 |
| `customer_name` | text | "Amit Sharma" |

---

## 🔧 Troubleshooting

**`ModuleNotFoundError`** → Make sure `(venv)` is active and `pip install -r requirements.txt` completed.

**TextBlob NLTK error** → Run once in Python:
```python
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
```

**Port already in use** → Run on a different port:
```bash
streamlit run app.py --server.port 8502
```

**Slow first load** → Normal — TextBlob downloads corpora on first run. Subsequent runs are fast.
