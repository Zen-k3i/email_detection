# Deployment Guide - Spam Email Detector

## Quick Start

### Step 1: Train the Model (First Time Only)

Before running the web app, you need to train and save the model:

```bash
cd /Users/koukimheng/PycharmProjects/Supervised
python3 main.py
```

This will create:
- `NaiveBayes.pkl` - The trained model
- `CountVectorizer.pkl` - The text vectorizer

### Step 2: Run the Web Application

```bash
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

## Features

- 🎨 **Clean, Modern UI** - Beautiful and intuitive interface
- 📊 **Real-time Detection** - Instant spam/ham classification
- 📈 **Confidence Scores** - See prediction probabilities
- 📱 **Responsive Design** - Works on desktop and mobile

## Usage

1. **Start the app**: Run `streamlit run app.py`
2. **Enter email**: Paste email content in the text area
3. **Click "Detect Spam"**: Get instant results
4. **View results**: See prediction and confidence scores

## Deployment Options

### Local Deployment (Current Setup)
- Run `streamlit run app.py` on your local machine
- Access at `http://localhost:8501`

### Cloud Deployment (Streamlit Cloud)

1. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin <your-repo-url>
   git push -u origin main
   ```

2. **Deploy on Streamlit Cloud**:
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Sign in with GitHub
   - Click "New app"
   - Select your repository
   - Set main file to `app.py`
   - Click "Deploy"

### Docker Deployment

Create a `Dockerfile`:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t spam-detector .
docker run -p 8501:8501 spam-detector
```

## File Structure

```
Supervised/
├── main.py              # Model training script
├── app.py               # Streamlit web application
├── preprocessing.py     # Text preprocessing module
├── requirements.txt    # Python dependencies
├── NaiveBayes.pkl      # Trained model (generated)
├── CountVectorizer.pkl # Vectorizer (generated)
└── spam_ham_dataset.csv # Dataset
```

## Troubleshooting

### Model Files Not Found
- Make sure you've run `python3 main.py` first
- Check that `NaiveBayes.pkl` and `CountVectorizer.pkl` exist in the project directory

### Port Already in Use
- Change the port: `streamlit run app.py --server.port 8502`

### Import Errors
- Install dependencies: `pip3 install -r requirements.txt`
- Make sure all files are in the same directory

## Performance Tips

- The model loads once when the app starts (cached)
- Preprocessing is optimized for speed
- For production, consider using a faster web framework (Flask/FastAPI)

