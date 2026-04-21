
#  SentiScope

### AI-Powered Sentiment-Aware Product Recommendation System

---

##  Overview

**SentiScope** is a full-stack AI-powered web application that provides **real-time sentiment-aware product recommendations** in the electronics domain.

Unlike traditional systems that rely only on ratings, SentiScope uses **Natural Language Processing (NLP)** to analyze user reviews and extract sentiment, enabling more **accurate, human-like recommendations**. 

---

##  Key Features

*  **Browse Products** with category & sentiment filters
*  **Submit Reviews** with real-time sentiment analysis
*  **AI-Based Recommendations** (Content-Based + Collaborative Filtering)
*  **Analytics Dashboard** with performance metrics
*  **My Insights** – personalized user sentiment profile
*  **Product Comparison Tool**
*  **Purchase Tracking System**

---

##  Core Idea

Traditional recommendation systems ignore the **emotional context** of reviews.

SentiScope solves this by:

* Using **VADER NLP** to extract sentiment from text
* Converting sentiment into **continuous scores (-1 to +1)**
* Feeding these scores into recommendation engines

👉 Result: **More accurate & trustworthy recommendations**

---

##  Tech Stack

| Technology        | Purpose                 |
| ----------------- | ----------------------- |
| Python            | Backend logic           |
| Flask             | Web framework           |
| SQLite            | Database                |
| VADER (NLTK)      | Sentiment Analysis      |
| Pandas / NumPy    | Data processing         |
| Scikit-learn      | Collaborative Filtering |
| HTML/CSS + Jinja2 | Frontend                |

---

##  System Architecture

```
User → Flask Backend → VADER NLP → SQLite DB → Recommendation Engine → UI
```

* **Frontend:** HTML + CSS (Jinja Templates)
* **Backend:** Flask (routing + logic)
* **Database:** SQLite
* **AI Layer:** Sentiment Analysis + Recommendation Models

---

##  Recommendation Models

### 1️⃣ Content-Based Model

Hybrid score formula:

```
Score = (Sentiment × 0.5) + (User Affinity × 0.3) + (Rating × 0.2)
```

---

### 2️⃣ Collaborative Filtering (User-Based CF)

* Uses **VADER scores as implicit ratings**
* Builds **User-Item Matrix**
* Applies **Cosine Similarity**

---

##  Performance Metrics

| Metric      | Content-Based | Collaborative Filtering |
| ----------- | ------------- | ----------------------- |
| Precision@5 | 0.38          | 0.45                    |
| Recall@5    | 0.29          | 0.36                    |
| Hit Rate@5  | 0.52          | 0.61                    |

👉 **CF outperforms baseline model** 

---

##  Project Structure

```
SentiScope/
│── app.py                 # Main Flask app
│── sentiment.py           # NLP (VADER)
│── recommendations.py     # Recommendation engine
│── database.py            # DB setup & queries
│
├── templates/             # HTML files
├── static/                # CSS, images
└── data/                  # Dataset (if any)
```

---

##  Installation & Setup

###  Prerequisites

* Python 3.8+
* pip

###  Steps

```bash
# 1. Clone repository
git clone https://github.com/niharika2mathur/SentiScope

# 2. Navigate into project
cd SentiScope

# 3. Install dependencies
pip install flask nltk pandas numpy scikit-learn

# 4. Download VADER model
python -c "import nltk; nltk.download('vader_lexicon')"

# 5. Initialize database
python database.py

# 6. Run application
python app.py
```

---

##  Usage

1. Register/Login
2. Browse products
3. Submit reviews
4. Get personalized recommendations
5. Explore dashboard & insights

Open in browser:
👉 `http://127.0.0.1:5000`

---

##  Results

*  17 Products across categories
*  5000+ Reviews analyzed
*  72% Recommendation coverage
*  Top Product: *Samsung Note 10+*

---

##  Future Improvements

* Matrix Factorization (SVD / NMF)
* Deep Learning Recommendation Models
* Cloud Deployment (AWS / Render)
* Multi-language sentiment analysis
* Real-time streaming (Kafka integration)

---

##  Ethics & Considerations

*  No sensitive user data stored
*  VADER limitations (sarcasm, slang)
*  Transparent recommendation logic

---

##  Author

**Niharika Mathur**

---
##  Acknowledgements

* VADER NLP (NLTK)
* Flask Documentation
* Scikit-learn
* Research papers on recommendation systems




