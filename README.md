# Spam Email Detection System

A machine learning-based spam email detection system with a clean, modern web interface.

## Features

- 🤖 **Naive Bayes Classifier** - Trained on spam/ham dataset
- 🎨 **Beautiful Web UI** - Clean, intuitive Streamlit interface
- 📊 **Real-time Detection** - Instant spam/ham classification
- 📈 **Confidence Scores** - View prediction probabilities
- 🔧 **Text Preprocessing** - Advanced NLP preprocessing pipeline

## Quick Start

### 1. Install Dependencies

```bash
pip3 install -r requirements.txt
```

### 2. Train the Model (First Time)

```bash
python3 main.py
```

This will:

- Load and preprocess the dataset
- Train the Naive Bayes model
- Save model files (`NaiveBayes.pkl` and `CountVectorizer.pkl`)
- Display model accuracy

### 3. Run the Web Application

**Option A: Using the quick start script**

```bash
./run_app.sh
```

**Option B: Direct command**

```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

## Project Structure

```
Supervised/
├── main.py              # Model training script
├── app.py               # Streamlit web application
├── preprocessing.py     # Text preprocessing module
├── requirements.txt     # Python dependencies
├── run_app.sh          # Quick start script
├── NaiveBayes.pkl      # Trained model (generated)
├── CountVectorizer.pkl  # Vectorizer (generated)
└── spam_ham_dataset.csv # Dataset
```

## Usage

### Web Application

1. Start the app: `streamlit run app.py`
2. Paste email content in the text area
3. Click "Detect Spam" button
4. View results with confidence scores

### Model Training

Run `python3 main.py` to:

- Train a new model
- Evaluate performance
- Save model artifacts

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment instructions including:

- Local deployment
- Streamlit Cloud deployment
- Docker deployment

## Requirements

- Python 3.8+
- See `requirements.txt` for all dependencies

## Model Details

- **Algorithm**: Multinomial Naive Bayes
- **Features**: Bag of Words (CountVectorizer)
- **Preprocessing**:
  - Autocorrect
  - Emoji removal
  - Contraction expansion
  - Accent removal
  - Stemming & Lemmatization
  - Stopword removal

## Troubleshooting

### Model Files Not Found

- Run `python3 main.py` first to generate model files

### Permission Errors

- Copy CSV file manually to project directory
- Grant Terminal full disk access if needed

### Import Errors

- Install dependencies: `pip3 install -r requirements.txt`
- Ensure all files are in the same directory

## License

This project is for educational purposes.
