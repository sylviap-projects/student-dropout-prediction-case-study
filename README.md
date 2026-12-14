# Predicting Student Dropout with Supervised Learning (Case Study)

A staged early-warning model that flags students at risk of dropping out, built for an education provider, comparing XGBoost with a neural network as new data arrives during a course.

**Tools:** Python, pandas, scikit-learn, XGBoost, TensorFlow/Keras, Matplotlib, seaborn, Jupyter

> **About this repository:** this project used confidential client data, so the code, data, outputs and client details are not shared here. This write-up describes the problem, my approach and what I learned, without any confidential information.

## Business problem

Student dropout hurts an education provider's revenue, reputation and student outcomes. The goal was a model that flags at-risk students **early enough for staff to step in**, and that shows how much each new wave of data adds over the course.

## Approach

I built the model in **three stages** that mirror the order in which a provider receives data about each student:

| Stage | Data available | When it's available |
|---|---|---|
| 1 | Applicant and course details | Before enrolment |
| 2 | + Attendance | During the course |
| 3 | + Academic results | Later in the course |

Each stage followed the same pipeline:

1. **EDA and data cleaning:** removed identifiers and high-cardinality fields, dropped features with more than half their values missing (except where a missing value had a clear meaning and could be imputed), standardised inconsistent category labels, and converted date of birth to age.
2. **Encoding:** ordinal encoding for ordered categories and one-hot encoding for the rest.
3. **Handling class imbalance:** dropouts were a small minority, so a model predicting "completes" for everyone would look accurate while catching no one. I used stratified train, validation and test splits and judged models mainly on **dropout recall** and **AUC** rather than accuracy.
4. **Models:** XGBoost (tuned with grid search over learning rate, tree depth and number of trees) and a neural network (tuned on layer sizes, optimiser and activation, with dropout, batch normalisation and early stopping), each compared with its untuned baseline on an untouched test set.
5. **Feature engineering:** at Stage 2, exploration showed that *unauthorised* absences separated dropouts from completers far better than *authorised* ones, so I engineered an unauthorised absence ratio and a total absence count. At Stage 3, I engineered module pass and fail ratios.

## Key findings

- **Each new data stage improved the model.** AUC and dropout recall rose at every stage. Attendance behaviour added clear signal beyond demographics, and academic results gave the largest single improvement.
- **Data mattered more than tuning.** Hyperparameter tuning changed results only marginally at every stage, while new, well-engineered features drove the real gains.
- **XGBoost was the better choice for deployment.** It led the neural network on AUC and precision at every stage, trains faster, gives reproducible results, and its feature importances are easier for non-technical staff to interpret.
- **Accuracy and timing pull in opposite directions.** The most accurate stage arrives latest, when there is least time to act. I recommended a layered early-warning system: light-touch outreach from Stage 1 flags, escalation using attendance in Stage 2, and intensive support for the highest-risk students confirmed at Stage 3.
- **Fairness needs a review before deployment.** Demographic features ranked highly in feature importance, likely as proxies for other factors. I recommended a fairness review so that interventions focus on behaviour rather than background.

## What I learned

- Choosing evaluation metrics that match the business goal (catching dropouts) rather than defaulting to accuracy on imbalanced data.
- Designing the analysis around when data becomes available in practice, so the results map onto real intervention decisions.
- Communicating trade-offs, such as accuracy against time to intervene and predictive power against fairness, to non-technical stakeholders in a written report.

## About

Completed by **Sylvia Poon** as a mini-project for Course 2 (Week 6) of the University of Cambridge Data Science Career Accelerator, using real client data.
