# SMS Spam Classifier

A machine learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using **TF-IDF Vectorization** and **Multinomial Naive Bayes**.

## Project Overview

The model is trained on an SMS dataset containing labeled messages.

Given a new SMS message, the model predicts whether it is:

* 🚨 **Spam**
* ✅ **Ham (Not Spam)**

### Example

```text
Input:
Congratulations! You have won a free prize. Click the link to claim it.

Output:
Spam
```

```text
Input:
Hey, are you coming to college tomorrow?

Output:
Ham
```

## Machine Learning Workflow

```text
SMS Dataset
     ↓
Data Cleaning
     ↓
Train/Test Split
     ↓
TF-IDF Vectorization
     ↓
Multinomial Naive Bayes
     ↓
Prediction
     ↓
Model Evaluation
```

## Dataset

The project uses the **SMS Spam Collection** dataset.

The dataset contains SMS messages labeled as:

* `ham` — legitimate message
* `spam` — unwanted/spam message

The dataset contains approximately **5,500 SMS messages**, with the majority being ham messages.

The dataset is stored locally in:

```text
data/spam.csv
```

## Technologies Used

* Python
* Pandas
* Scikit-learn
* Joblib

### Machine Learning

* TF-IDF Vectorizer
* Multinomial Naive Bayes
* Train/Test Split

### Evaluation

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

## Project Structure

```text
sms-spam-classifier/
│
├── data/
│   └── spam.csv
│
├── model/
│   └── spam_model.pkl
│
├── train.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/sms-spam-classifier.git
```

Move into the project directory:

```bash
cd sms-spam-classifier
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Requirements

Create a `requirements.txt` file:

```text
pandas
scikit-learn
joblib
```

Install them using:

```bash
pip install -r requirements.txt
```

## Training the Model

Make sure the dataset is located at:

```text
data/spam.csv
```

Run:

```bash
python train.py
```

The script will:

1. Load the dataset
2. Clean the data
3. Convert spam/ham labels into numerical values
4. Split the dataset into training and testing sets
5. Convert SMS text into TF-IDF features
6. Train a Multinomial Naive Bayes classifier
7. Evaluate the model
8. Save the trained model

The trained model will be saved as:

```text
model/spam_model.pkl
```

## Making Predictions

Run:

```bash
python app.py
```

Example:

```text
Enter message:
Congratulations! You won a free iPhone!

🚨 SPAM MESSAGE
```

Another example:

```text
Enter message:
Hey, are you coming to class tomorrow?

✅ NOT SPAM
```

## Why TF-IDF?

Machine learning models cannot directly process raw text.

TF-IDF converts SMS messages into numerical features based on the importance of words in the messages.

```text
SMS Text
   ↓
TF-IDF
   ↓
Numerical Features
   ↓
Machine Learning Model
```

## Why Multinomial Naive Bayes?

Multinomial Naive Bayes is commonly used for text classification because it works well with word-frequency and TF-IDF based features.

It is also lightweight and fast, making it suitable for this type of classification problem.

## Model Evaluation

The model is evaluated using:

### Accuracy

Measures the overall percentage of correct predictions.

### Precision

Measures how many messages predicted as spam were actually spam.

### Recall

Measures how many actual spam messages were correctly detected.

### F1 Score

Provides a balance between precision and recall.

A confusion matrix is also used to understand the model's classification results.

## Future Improvements

Possible improvements include:

* Add a web interface
* Use Flask or FastAPI for an API
* Build a React frontend
* Add text preprocessing
* Compare Naive Bayes with Logistic Regression
* Add more training data
* Deploy the application

## License

This project was created for learning and educational purposes.
