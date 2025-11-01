# Social Media Mental Health Detection

A machine learning project that detects mental health issues and classifies their causes from social media text using BERT models trained on Reddit data.

## What is this?

This project uses two BERT models to analyze mental health-related text:

1. **Phase 1 Model**: Detects if text contains mental health issues and classifies the cause:
   - Drug and Alcohol
   - Early Life experiences
   - Personality factors
   - Trauma and Stress

2. **Phase 2 Model**: Classifies mental health text by type/subreddit:
   - Anxiety
   - Lonely
   - SuicideWatch
   - depression
   - mentalhealth

The models were trained on Reddit posts from mental health subreddits and can be applied to analyze text from social media platforms like Twitter/X.

## Installation

```bash
pip install pandas numpy torch scikit-learn transformers tweepy tqdm
```

## How to Use

### Apply Models to Twitter/X Data

Open `main.ipynb` and run **Cell 16** to analyze tweets in real-time:

1. **Set up Twitter API**: 
   - Get a bearer token from Twitter Developer Portal
   - Replace `TWITTER_BEARER_TOKEN` in Cell 16

2. **Configure search parameters**:
   - `SEARCH_QUERY`: Twitter search query (e.g., "depression OR anxiety OR suicidal")
   - `MAX_TWEETS`: Number of tweets to fetch
   - `CONFIDENCE_THRESHOLD`: Minimum confidence for predictions

3. **Run the cell**: The script will:
   - Fetch recent tweets matching your query
   - Apply Phase 1 model to detect mental health issues and causes
   - Apply Phase 2 model to classify by subreddit type
   - Display results with confidence scores

**Example output:**
```
🟢 Tweet 1: I've been struggling with depression lately...
🔍 Cause: Trauma and Stress (0.85)
📌 Type: depression (0.92)
```

### Quick Testing on Your Own Text

Run **Cell 15** in `main.ipynb` to test the model on custom text:

```python
text = "I've been struggling with anxiety lately due to work stress."
print(predict_cause(text))
```

## Project Files

- `main.ipynb` - Complete notebook with Twitter integration
- `saved_model_phase1/` - Pre-trained cause classification model
- `saved_model_phase2/` - Pre-trained subreddit classification model
- `label_mapping_phase1.json` - Maps prediction IDs to cause labels
- `subreddit_mapping_phase2.json` - Maps prediction IDs to subreddit names


## Requirements

```bash
pip install pandas numpy torch scikit-learn transformers tweepy tqdm
```

You'll also need:
- A Twitter/X API bearer token (get from [Twitter Developer Portal](https://developer.twitter.com/))