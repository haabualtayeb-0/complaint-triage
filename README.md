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

The agent chains several models, each handling one part of the triage. A complaint is first turned into a numeric representation of its meaning, which drives classification, explanation and the similarity search; routing, risk and tone models then build on that result.

| Task | Model | Role |
|---|---|---|
| Product, Sub-Product, Issue, Sub-Issue | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) Embeddings + Multilayer Perceptron (PyTorch) | Reads the complaint and assigns it to the CFPB's categories, with a calibrated confidence for each. |
| Company Routing | Rule-Based Entity Matching + Hierarchical Bayesian Model | Uses the company named in the text; otherwise ranks the companies most often linked to that product and issue. |
| Late-Response Risk | [CatBoost](https://catboost.ai) Gradient-Boosted Trees | Estimates the chance the company answers late, based on the complaint and the company's recent track record. |
| Explanation | Occlusion Analysis | Removes one sentence at a time to find which parts of the text drove the prediction. |
| Similar Complaints | K-Nearest Neighbors + t-SNE | Finds past complaints with the closest meaning and places them on a 2D map. |
| Sentiment | [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Rates the complaint as negative, neutral or positive. |
| Emotion | [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) | Detects the main emotion, such as anger, fear or sadness. |

## 2. Where It Runs

The app currently runs locally only:
- Server (FastAPI): http://localhost:8000, with interactive API docs at http://localhost:8000/docs
- Website (Streamlit): http://localhost:8501

## 3. What Is in the Repository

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

## 4. How to Run It on Your Computer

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

## 5. Limits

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

## 6. AI Use

I used Claude Code (Anthropic) as an assistant throughout the project in the following areas:

- **README:** Drafting and editing this document, and checking its numbers against the saved results.
- **Design:** Choosing the color palette and visual style of the Streamlit app, including accessible, colorblind-safe colors.
- **Code:** Helping me debug the data pipelines, the FastAPI server and the Streamlit client.
- **Testing:** Checking that the app runs from a fresh clone and the README instructions.

The app also relies on pretrained models from Hugging Face: BAAI/bge-base-en-v1.5 for text embeddings, and cardiffnlp/twitter-roberta-base-sentiment-latest and j-hartmann/emotion-english-distilroberta-base for tone. These run as part of the app and were not trained by me.
