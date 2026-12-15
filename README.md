# Consumer Complaint Triage

This app uses the CFPB Consumer Complaint Database: 19.8 million complaints about banks, lenders and credit bureaus, from 2011 to 2026.

Filing a complaint is confusing: people often don't know which category fits or which company to name. This app helps them file it right, and shows what to expect. For companies and regulators, it sorts and routes complaints automatically and flags the ones likely to get a late answer, so teams spend less time on manual triage.

The models also explain themselves: the app highlights the sentences that drove each prediction and shows how confident it is, so people can see why it decided what it did, not just what it decided.

It has two parts:
- A server (FastAPI) that runs the models.
- A website (Streamlit) where people use the app.

## 1. What It Does

### Data Exploration
Charts of every complaint sent to the CFPB since April 2017 (19.1 million). You can filter by date, state and product, and see:
- How many complaints came in over time and by state
- Which products people complain about
- How often companies answer late
- The top companies and issues

### AI Triage Agent
A person describes their problem in their own words. The agent then:
- Works out the product and the issue
- Finds the company the complaint is about
- Estimates the chance the company answers late
- Describes the tone of the complaint
- Highlights the sentences that decided the result
- Asks for the company or product when it is not sure
- Shows similar real complaints and how they ended

Each answer shows how confident the agent is and what else it considered.

### The Models

| Task | Model | Approach | Evaluation |
|---|---|---|---|
| Product, sub-product, issue, sub-issue | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) embeddings + multilayer perceptron (PyTorch) | 768-dimensional sentence embeddings feed a network with one hidden layer (1,024 units, dropout 0.5) and four softmax output heads. Trained on 221,254 complaints (2017–2022), early stopping on a later time period, temperature-scaled for calibrated confidence. | 3,054 held-out complaints filed after the training period |
| Company routing | Rule-based entity matching + hierarchical Bayesian model | Company names and aliases in the text are matched first. Otherwise, P(company \| product, sub-product, issue, sub-issue) is estimated from the last 12 months of complaints, with each level smoothed toward its parent. | 3.8M complaints and the 3,054 held-out complaints |
| Late-response risk | [CatBoost](https://catboost.ai) gradient-boosted trees | Categorical complaint fields (product, issue, company, state, channel, tags) plus each company's rolling late-response rate over 120 and 365 days, lagged 60 days to avoid leakage. Depth 6, early stopping. | 3.8M complaints, time-based split |
| Explanation | Occlusion analysis | Each sentence or phrase is removed in turn; the drop in predicted probability measures how much it drove the result. | — |
| Similar complaints | k-nearest neighbors + t-SNE | Cosine similarity on bge embeddings over 79,871 complaints; a t-SNE projection of 19,711 of them forms the map. | 600 held-out complaints |
| Sentiment | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Pretrained RoBERTa, used without fine-tuning. | Unsupervised: no tone labels exist |
| Emotion | [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) | Pretrained DistilRoBERTa, used without fine-tuning. | Unsupervised: no tone labels exist |

## 2. What Is in the Repository

| Folder or file | What it holds |
|---|---|
| client/ | The Streamlit website |
| server/ | The FastAPI server |
| pipelines/ | Scripts that prepare the data, train the models and test them |
| data/ | The complaint data (Parquet files) and the real test set |
| models/ | The trained models |
| reports/ | Results and tables |
| Data Processing.ipynb | Cleaning and exploring the data |
| Modeling.ipynb | How each model works and how well it does |

### Data Sources
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), downloaded December 2026.
- The CFPB no longer publishes complaint text, so the text comes from a public archive: [BEE-spoke-data/consumer-finance-complaints](https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints) (free to use, CC0).

## 3. How to Run It on Your Computer

You need Python 3.12 or newer.

Install:
```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r server/requirements.txt -r client/requirements.txt
```

Start the server in one terminal and the website in another, both from the repository folder:
```bash
uvicorn server.main:app --port 8000
streamlit run client/app.py
```
Then open http://localhost:8501. The first server start downloads about 1.3 GB of models; after that it starts in about 30 seconds. All trained models are already included.

To rebuild the models:
```bash
python pipelines/build_sample.py
python pipelines/eda_pipeline.py
python pipelines/build_real_eval.py
python pipelines/build_text_training.py
python pipelines/issue_pipeline.py
python pipelines/routing_pipeline.py
python pipelines/timely_pipeline.py
python pipelines/filer_sentiment_pipeline.py
python pipelines/complaint_map.py
python pipelines/real_eval.py
```

## 4. Limits

All numbers below come from 3,054 real complaints filed after the training data ends, so the models had never seen them.

### How Accurate It Is

| Prediction | Categories | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Product | 11 | 89% | 73% | 66% |
| Issue | 105 | 61% | 31% | 27% |
| Company | 492 | 48% | 13% | 10% |

### Where It Falls Short

**Uneven data:** Credit reporting makes up about 70% of complaints, so the model knows it best. Smaller products are harder: payday and personal loans are right only 41% of the time, prepaid cards 56%.

**Guessing the company:** Without a company name, the agent does no better than picking the most common company for that product. So we designed the agent to ask the user for the company instead of relying on a guess.

**Late answers are rare:** Only 0.5% of complaints get a late answer. The estimate is good at ranking companies by risk, but much weaker when the company is guessed instead of given. Company late rates also lag by about two months, because outcomes take time to be final.

**Tone cannot be checked:** Tone comes from sentiment analysis: two ready-made sentiment and emotion models read the complaint as is, with no training on our data. This part is unsupervised, because no one labels complaints by tone, so there is no answer key to test it against. The result describes the wording, but it is not a tested prediction

**Explanations are approximate:** The highlighted sentences show what changed the prediction most when removed. They show what the model relied on, not proof of why the problem happened.

**Older text:** The complaint text runs from 2017 to 2024. New categories (such as "Debt or credit management", added in 2023) and newer wording are not learned.

**Who files:** The data only includes people who filed with the CFPB and agreed to share their story, so it may not reflect every consumer.

**Scope:** English language support only. 

### What It Is Not

The results are estimates to guide a person, not legal or financial advice. The app does not file anything with the CFPB.
