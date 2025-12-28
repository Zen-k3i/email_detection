"""
Streamlit Web Application for Spam Email Detection
"""
import streamlit as st
import pickle
import numpy as np
from preprocessing import text_pre_processing

# Page configuration
st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
    .spam-box {
        background-color: #ffebee;
        border: 2px solid #f44336;
        color: #c62828;
    }
    .ham-box {
        background-color: #e8f5e9;
        border: 2px solid #4caf50;
        color: #2e7d32;
    }
    .confidence-box {
        padding: 1rem;
        background-color: #f5f5f5;
        border-radius: 5px;
        margin-top: 1rem;
    }
    .stTextArea textarea {
        min-height: 200px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model and vectorizer"""
    try:
        with open("NaiveBayes.pkl", "rb") as f:
            model = pickle.load(f)
        with open("CountVectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.info("Please run main.py first to train and save the model.")
        st.stop()

def predict_spam(text, model, vectorizer):
    """
    Predict if the text is spam or ham
    
    Args:
        text: Input text
        model: Trained model
        vectorizer: Trained vectorizer
        
    Returns:
        prediction: 0 (ham) or 1 (spam)
        confidence: Probability scores
    """
    # Preprocess the text
    processed_text = text_pre_processing(text)
    
    # Vectorize
    text_vector = vectorizer.transform([processed_text])
    
    # Predict
    prediction = model.predict(text_vector)[0]
    probabilities = model.predict_proba(text_vector)[0]
    
    return prediction, probabilities

# Main app
def main():
    # Header
    st.markdown('<p class="main-header">📧 Spam Email Detector</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter an email below to check if it\'s spam or genuine</p>', unsafe_allow_html=True)
    
    # Load model
    model, vectorizer = load_model()
    
    # Input section
    st.markdown("### Enter Email Content")
    email_text = st.text_area(
        "Paste the email content here:",
        height=200,
        placeholder="Enter or paste the email text you want to analyze..."
    )
    
    # Predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔍 Detect Spam", type="primary", use_container_width=True)
    
    # Prediction section
    if predict_button:
        if not email_text.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing email..."):
                prediction, probabilities = predict_spam(email_text, model, vectorizer)
                
                # Display results
                st.markdown("---")
                st.markdown("### 📊 Detection Result")
                
                if prediction == 1:  # Spam
                    st.markdown(
                        f'<div class="result-box spam-box">🚨 SPAM DETECTED</div>',
                        unsafe_allow_html=True
                    )
                    spam_prob = probabilities[1] * 100
                    ham_prob = probabilities[0] * 100
                else:  # Ham
                    st.markdown(
                        f'<div class="result-box ham-box">✅ GENUINE EMAIL</div>',
                        unsafe_allow_html=True
                    )
                    spam_prob = probabilities[1] * 100
                    ham_prob = probabilities[0] * 100
                
                # Confidence scores
                st.markdown("### 📈 Confidence Scores")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Genuine Email", f"{ham_prob:.2f}%")
                    st.progress(ham_prob / 100)
                
                with col2:
                    st.metric("Spam Email", f"{spam_prob:.2f}%")
                    st.progress(spam_prob / 100)
                
                # Additional info
                st.info("💡 **Tip:** This model uses Naive Bayes classification. Higher confidence scores indicate more reliable predictions.")
    
    # Sidebar with info
    with st.sidebar:
        st.markdown("### ℹ️ About")
        st.markdown("""
        This spam detection system uses:
        - **Naive Bayes** classifier
        - **Text preprocessing** (autocorrect, emoji removal, lemmatization)
        - **Bag of Words** feature extraction
        
        The model analyzes email content and predicts whether it's spam or genuine.
        """)
        
        st.markdown("### 📝 Instructions")
        st.markdown("""
        1. Paste the email content in the text area
        2. Click "Detect Spam" button
        3. View the prediction and confidence scores
        """)
        
        st.markdown("---")
        st.markdown("**Made with ❤️ using Streamlit**")

if __name__ == "__main__":
    main()

