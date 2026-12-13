# Ticket Classification System

## 1. Problem Statement

Organizations receive numerous support tickets every day. Manually reading and categorizing these tickets is time-consuming and can delay issue resolution.

The goal of this project is to build a machine learning system that automatically classifies incoming support tickets into predefined categories such as Password, Hardware, Network, and Software issues.

---

## 2. Business Objective

The system aims to:

- Reduce manual ticket categorization effort
- Improve ticket routing speed
- Assist support teams in ticket management
- Serve as a foundation for future AI-powered automation

Example:

Input:
"My laptop is overheating"

Output:
"Hardware"

---

## 3. Dataset Selection

After creating a prototype dataset for learning purposes, a larger public IT support ticket dataset was selected to better simulate a real-world production environment.

Reasons for selection:

- Large number of ticket records
- Multiple ticket categories
- Realistic support-ticket text
- Suitable for NLP classification tasks
- Supports future GenAI and RAG enhancements

---

## 4. Feature and Target Selection

The ticket body was selected as the input feature, while the department was selected as the prediction target.

- Input feature: `Body`
- Target variable: `Department`

The `Unnamed: 0` column was excluded because it is only a row identifier.

Tags were analyzed during exploratory data analysis but excluded from the primary model. Certain tags closely resembled department labels and could introduce target leakage. Additionally, tags may not be available when a user initially submits a ticket.

Priority was excluded from the department classification model and reserved as a possible target for a separate prediction task.

The resulting baseline system represents a realistic routing scenario in which a new ticket is assigned to a department using only its written description.

---

## 5. Exploratory Data Analysis (EDA)

### Objective

Exploratory Data Analysis was conducted to understand the structure, quality, and distribution of the dataset before feature engineering and model training.

### Dataset Overview

The dataset consists of support tickets along with their associated department, priority level, and tags.

Columns:

- Body
- Department
- Priority
- Tags

An additional column named `Unnamed: 0` was present and was identified as a row identifier rather than a meaningful feature.

### Dataset Dimensions

The dataset contains:

- 29,651 rows
- 5 columns

### Missing Value Analysis

Missing values were checked using:

```python
df.isnull().sum()
```
#### Missing Value Treatment

A missing-value analysis revealed a single record with a null value in the `Body` column.

Since the ticket body serves as the primary input feature for text classification, the missing value could not be meaningfully imputed.

The affected record represented less than 0.01% of the dataset and was therefore removed.

```python
df = df.dropna(subset=["Body"])
```

### Duplicate Analysis
Duplicates were Checked using:

```python
df.duplicated().sum()
```

### Department Distribution Analysis

The target variable for the classification task is `Department`.

To understand the class distribution, the number of tickets belonging to each department was analyzed.

```python
df["Department"].value_counts()
```
A countplot was used to visualize the distribution of tickets across departments.

#### Key Findings
Technical Support contains the highest number of tickets.
General Inquiry contains the fewest tickets.
The dataset is highly imbalanced, with some departments having significantly more examples than others.

#### Implications

Class imbalance may cause the model to perform better on frequently occurring departments while underperforming on minority classes.

For this reason, model evaluation will focus not only on accuracy but also on precision, recall, and F1-score for each department.

### Priority Distribution Analysis

The priority field was analyzed to understand the distribution of ticket urgency levels.

```python
df["Priority"].value_counts()
```

A countplot was used to visualize the frequency of each priority level.

#### Key Findings
Medium priority tickets are the most common.
High priority tickets occur at a similar frequency.
Low priority tickets are less common but still represent a substantial portion of the dataset.

#### Observations

The priority distribution is moderately imbalanced but significantly more balanced than the department distribution.

This suggests that a future priority prediction model may be less affected by class imbalance compared to department classification.

### Ticket Length Analysis

To understand the characteristics of the ticket text, the length of each ticket was measured using character count.

```python
df["char_length"] = df["Body"].str.len()
df["char_length()"].describe()
```
#### Key Findings
-Minimum length: 4 characters
-Average length: approximately 385 characters
-Median length: 372 characters
-75th percentile: 538 characters
-Maximum length: 2422 characters

#### Observations

Most support tickets fall within a few hundred characters in length.

The ticket-length distribution is right-skewed, indicating the presence of a smaller number of unusually long tickets.

These findings suggest that the dataset primarily consists of moderately sized ticket descriptions, with a limited number of long and detailed support requests.

### Data Quality Investigation

During text-length analysis, a small number of anomalous records were identified.

Examples included unusually long strings without spaces, such as text where multiple words appeared concatenated together.

These records were likely the result of data-quality issues and could not be meaningfully tokenized by NLP algorithms.

A data-quality check found only two such records in the entire dataset.

Because they represented an extremely small proportion of the data and provided limited learning value, they were removed before modeling.

Very short tickets consisting of one or two words were retained because they reflect realistic support-ticket submissions and may still contain useful information.

### Ticket Length by Department

A boxplot was created to compare ticket lengths across departments.

#### Key Findings
Ticket-length distributions are broadly similar across departments.
Median ticket lengths do not vary significantly between departments.
Every department contains a number of unusually long tickets.
Most tickets fall within a comparable range regardless of department.

#### Observations

The analysis suggests that the target department is more likely determined by the content of the ticket rather than its length.

This supports the use of text-based NLP features such as TF-IDF for classification.

### Vocabulary Analysis

A frequency analysis was performed using CountVectorizer to identify the most common terms appearing in ticket descriptions.

#### Key Findings

Frequently occurring terms included:

- issue
- support
- assistance
- software
- security
- analytics
- integration
- management

Several generic customer-service phrases such as:

- customer
- provide
- appreciate
- thank
- team

also appeared frequently.

#### Observations

The vocabulary contains a mixture of domain-specific technical terms and generic customer-support language.

Further inspection is required to determine whether common template phrases should be removed during preprocessing to improve model performance.

### Department vs Priority Analysis

To understand the relationship between ticket category and urgency level, a cross-tabulation was performed between the `Department` and `Priority` columns.

```python
pd.crosstab(
    df["Department"],
    df["Priority"]
)
```

#### Objective

This analysis helps identify whether certain departments tend to receive a greater proportion of high-priority tickets compared to others.

#### Observations
Priority levels are distributed across all departments.
Larger departments naturally contain a greater number of tickets in each priority category.
The relationship between department and priority provides useful business insight into workload distribution and ticket urgency patterns.
Understanding this relationship may be useful for future enhancements such as priority prediction and resource allocation.

#### Conclusion

The Department vs Priority analysis provides additional business context for the support-ticket dataset and helps identify how ticket urgency is distributed among support teams.

## Feature Selection

Input Feature:
- Body

Target Variable:
- Department

Excluded Features:
- Unnamed: 0 (identifier)
- Priority (reserved for future prediction task)
- Tags (excluded to avoid potential target leakage)

## Train-Test Split

The dataset is divided into training and testing subsets to evaluate model performance on unseen data.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Configuration
-Training Data: 80%
-Testing Data: 20%
-Random State: 42
-Stratification: Department labels

### Why Stratification?

The dataset contains an imbalanced department distribution. Stratified sampling ensures that each department is represented proportionally in both the training and testing sets.

### Purpose

The train-test split allows model evaluation on previously unseen tickets, providing a realistic estimate of real-world performance.

## TF-IDF Vectorization

Machine learning algorithms cannot directly process text.

TF-IDF (Term Frequency - Inverse Document Frequency) converts ticket descriptions into numerical feature vectors while emphasizing words that are important within a ticket but less common across all tickets.

This representation allows text documents to be used as input for machine learning models.
### TF-IDF Vectorization

Machine learning models require numerical inputs and cannot process raw text directly.

To convert ticket descriptions into numerical features, TF-IDF (Term Frequency–Inverse Document Frequency) vectorization was applied.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    stop_words="english"
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```
### Why TF-IDF?

TF-IDF assigns higher importance to words that occur frequently within a specific document but are less common across the entire dataset.

This helps highlight highly informative terms while reducing the influence of generic words.

### Preventing Data Leakage

The TF-IDF vocabulary was learned only on the training data using:

```python
fit_transform()
```
The same vocabulary was then applied to the test data using:

```python
transform()
```
This ensures that no information from the test set influences the training process.

## Logistic Regression Baseline Model

A Logistic Regression classifier is used as the baseline model for department prediction.

Logistic Regression is widely used for text classification because it performs effectively on high-dimensional sparse TF-IDF features while remaining fast and interpretable.

```python
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
```
### Why Logistic Regression?
Performs well on sparse text features
Fast training and inference
Common baseline model for NLP classification
Easy to interpret and compare with future models

### Evaluation Metrics

The model was evaluated using:

-Accuracy
-Precision
-Recall
-F1-Score
-Confusion Matrix

These metrics provide insight into both overall performance and class-specific behavior.

## Baseline Model Results

The initial Logistic Regression model achieved an accuracy of approximately 48.6%.

### Key Observations

- Billing and Payments achieved strong performance with an F1-score of 0.78.
- Technical Support achieved an F1-score of 0.56.
- Minority classes such as General Inquiry and Human Resources showed low recall.
- The model performed better on majority classes than on minority classes.

### Analysis

This behavior is consistent with the class imbalance identified during EDA. Departments with larger numbers of training examples were predicted more effectively than departments with limited representation.

### Future Improvements

Potential improvements include:

- Class-weight balancing
- Hyperparameter tuning
- N-gram TF-IDF features
- Alternative classification algorithms such as Linear SVM

## Class Weight Experiment

A second Logistic Regression model was trained using:

```python
class_weight="balanced"
```
The objective was to address the significant department imbalance identified during EDA.

### Observations

The balanced model improved recall for several minority departments, including:

-General Inquiry
-Human Resources
-Sales and Pre-Sales
-Returns and Exchanges

However, overall accuracy decreased from approximately 48.6% to 42.7%.

### Conclusion

Class balancing improved minority-class detection but reduced overall predictive performance.

The experiment demonstrated the trade-off between overall accuracy and minority-class recall in imbalanced classification problems.

## N-Gram Feature Engineering

After evaluating the baseline TF-IDF model, a second experiment was conducted using both unigrams and bigrams.

```python
TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)
```
### Motivation

Single words may not fully capture the meaning of a support ticket.

Examples:

technical support
customer service
human resources
service outage
billing payments

Using bigrams allows the model to capture these multi-word expressions.

### Results
Model	Accuracy
TF-IDF (Unigrams) + Logistic Regression	48.6%
TF-IDF (Unigrams + Bigrams) + Logistic Regression	60.3%
Observation

Including bigram features significantly improved classification performance.

The model was better able to distinguish departments using department-specific phrases rather than relying solely on individual words.

### Conclusion

The TF-IDF bigram model was selected as the final Logistic Regression configuration because it achieved the best overall performance.