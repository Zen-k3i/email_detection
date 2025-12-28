# How to Run the Code

## Quick Start

### Option 1: Run from Terminal (Recommended)

1. **Open Terminal** and navigate to the project:
   ```bash
   cd /Users/koukimheng/PycharmProjects/Supervised
   ```

2. **Copy the CSV file** (if not already in the project folder):
   ```bash
   cp ~/Downloads/spam_ham_dataset.csv .
   ```
   
   *Note: If you get a permission error, manually copy the file using Finder*

3. **Run the script**:
   ```bash
   python3 main.py
   ```

### Option 2: Run from PyCharm

1. **Open the project** in PyCharm
2. **Right-click on `main.py`** in the project tree
3. **Select "Run 'main'"** or press `Ctrl+Shift+F10` (Windows/Linux) or `Cmd+Shift+R` (Mac)

## What Happens When You Run

The script will:
1. Load the spam/ham dataset
2. Preprocess the text data
3. Train a Naive Bayes classifier
4. Save the model files (`NaiveBayes.pkl` and `CountVectorizer.pkl`)
5. Print the model accuracy

## Expected Output

You should see:
- Dataset shape information
- Missing values count
- A bar chart showing label distribution (may require closing the window to continue)
- Label statistics
- Model accuracy score

## Troubleshooting

- **Permission Error**: Copy the CSV file manually using Finder
- **Module Not Found**: Run `pip3 install -r requirements.txt`
- **NLTK Data Error**: The script will automatically download required NLTK data

