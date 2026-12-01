## Capstone Project: Is Social Media Usage Hurting Mental Wellbeing?

Link to [the notebook](https://github.com/vincentmui/Assignment24.1/blob/main/Capstone-Project-Vincent.ipynb)

### Executive Summary

**Research Question** 

Is social media usage related to a user’s mental wellbeing? For example, are the number of hours spent daily on social media platforms related to the mental wellbeing score?

**Data Source** 

User data (e.g., age, gender, relationship status) and social media usage data (e.g., social media platform used, daily usage hours, time of use), and some mental wellbeing classification (e.g., wellbeing at risk?). A synthetic Kaggle dataset will be used: [Social Media Addiction & Mental Wellbeing Dataset](https://www.kaggle.com/datasets/harpartapsingh13/social-media-addiction-and-mental-wellbeing-dataset)

**Methodology** 

This project will follow the CRISP-DM framework. A subset of critical features will be selected and go through feature engineering. Different models will be applied: logistic regression, decision trees, KNN, random forests, and Support Vector Machine (SVM with Gaussian kernels). Grid search CV will be used to fine-tune hyper parameters, and error metrics will be used to select the best model.

**Expected Results**

The Machine Learning model should be able to tell what factors of social media usage (e.g., number of hours spent, age, night use) are related to a user’s mental wellbeing.

**Why This Question is Important** 

Understanding such factors will help business as well as public institutions:
- Businesses (marketers and advertisers) will understand how to effectively and responsibly use social media channels to advertise to their target audiences, with their mental wellbeing in mind.  E.g., reach target audience without negatively affecting their mental wellbeing.
- Public institutions can use the results to establish policies and guidelines for social media usage, to maintain good mental wellbeing of the general public. E.g., Parents/Social Media platforms may limit the hours spent on social media based on age group or time of use.  

---

### Business Understanding

From a business perspective, we are tasked with identifying key factors related to a social media user’s mental wellbeing;
- User's demographics (e.g., age, gender, relationship status, etc.)
- User's social media usage (e.g., number of hours spent, night use, try to cut down usage, etc.)

#### Data Tasks
The business task can be reframed as the following data tasks:
- Is there one factor e.g., daily social usage hours (the independent variable) that is good for predicting the user's mental wellbeing (the dependent, outcome variable)?
- Which factors or variables (age, number of social platforms, night use, etc.) are the best predictors of the outcome variable (mental wellbeing)?
- How much do these independent variable(s) influence the outcome variable (mental wellbeing)? Can we use an algorithm to model the data to determine the magnitude and sign of such influences?

### Success Criteria
- Independent variable(s) identified for predicting user's mental wellbeing
- A machine learning model successfully selected to fit the data to determine the magnitude and sign of independent variables' influence. (based on objective criteria such as model scores/metrics)
- Business recommendations to businesses and institutions based on the data analysis and selected machine learning model

---
### Data Understanding - Exploratory Data Analysis

#### Data Description

Here are the column descriptions for *business* data understanding, after data exploration. 
Some data columns are features (user demographics, user usage habits), and other data columns are user's mental state measurements (different scores)

~~~
Total 1,500 data rows, 30 data columns:

 #   Column                Missing Values  Type     Description 
---  ------                --------------  -----    ------------
 0   User_ID                       0	   String   Unique User ID
 1   Age                           0     Numeric  User's Age: 15 - 44
 2   Gender                        53    String   User's Gender: Male, Female, Non-binary
 3   Occupation                    45	   String   Working Professional, Student, Unemployed, etc.
 4   Relationship_Status           51	   String   Single, Married, In a Relationship
 5   Primary_Platform              53	   String   YouTube, Instagram, Facebook, TikTok, Twitter/X, Snapchat
 6   Daily_Usage_Hours             56	   Numeric  Daily Social Media Usage in hours (0.5 to 12)
 7   Platforms_Used_Count          0	   Numeric  Number of social platforms used (1 to 8)
 8   Posts_Per_Week                0	   Numeric  Number of social posts published per week (0 to 12)
 9   Late_Night_Usage              50	   String   Late night social media usage (Yes/No)
 10  First_Check_Morning           0	   String   First check in morning: Within 5 min, 5-30 min, After 30 min
 11  Notifications_Per_Day         0 	   Numeric  Notifications per day (5 - 165)
 12  FOMO_Score                    55	   Numeric  "Fear of Missing Out" score (0 to 10)
 13  Social_Comparison_Score       51    Numeric  Social comparison to others score (0 to 10)
 14  Validation_Seeking_Score      58	   Numeric  Validation-seeking score (0 to 10)
 15  Scroll_Without_Purpose        0 	   Numeric  Dumb scrolling score (0 to 10)
 16  Tried_To_Cut_Back             41	   String   User has tried to cut back on social (Yes/No)
 17  Failed_To_Cut_Back            43	   String   User has failed to cut back on social (Yes/No)
 18  Anxiety_Score                 48	   Numeric  Anxiety Score (0 to 10)
 19  Depression_Score              55	   Numeric  Depression Score (0 to 10)
 20  Loneliness_Score              55	   Numeric  Loneliness Score (0 to 10)
 21  Self_Esteem_Score             69	   Numeric  Self-Esteem Score (0 to 10)
 22  Sleep_Quality_Score           68	   Numeric  Sleep Quality Score (0 to 10)
 23  Sleep_Hour                    62	   Numeric  Sleep Hours	per day (3 to 10)
 24  Productivity_Loss_Score       51	   Numeric  Productivity loss score (0 to 10)
 25  Offline_Relationship_Quality  70	   Numeric  Offline relationship quality score 
 26  Physical_Activity_Hrs_Week    51	   Numeric  Hours of physical activity per week (0 - 8.9)
 27  Screen_Free_Time_Hrs          60	   Numeric  Number of Screen-Free Time in hours (0 - 10.3)
 28  Mental_Wellbeing_Score        0     Numeric  Our "Target": Mental Wellbeing Score (0 to 10)
 29  Addiction_Level               0 	   String   Social Media Addiction Level: Low, Severe, High, Moderate
~~~

`Mental Wellbeing Score` shows a close to normal distribution, and values are close to evenly distributed among majority `Gender` groups, namely Male and Female.

![](images/wellbeing_gender_relat_plot.png)

#### Data Preparation: Data Cleaning and Transformation

Steps to construct final dataset prior to modeling:

Missing or Bad Values
- No data columns have more than 30% missing values, therefore no need to drop any entire column.
- Columns have at most 4.67% missing values (no more than 5%), and nothing looks systematic, so we keep every data row. These missing values will be filled/replaced **inside each cross-validation fold** during our Modeling step. We will drop rows with missing values for 3 boolean categorical features columns only (see Feature Engineering below); dropping all data rows with missing values will drop more than 800 rows (> 50%), therefore not recommended.
- There are no other values detected from exploration that need to be dropped e.g., "others", "unknown" or "custom".
- There are no data rows with missing target values `Mental_Wellbeing_Score`.
- There are no "bad" categorical values that need cleanup

Drop Data Columns
- Drop Columns with useless data
  - `User_ID` (Unique IDs do not help predict outcome)
  - `Addiction_Level` (likely derived from Daily_Usage_Hours, so redundant)
- Drop the followig data columns; they are **not** deemed as "features", because they are **not** social media behavior or habits.  They are variations of mental state measurement scores (likely the other "outcomes" for a different project):
  - `Anxiety_Score`, `Depression_Score`, `Loneliness_Score`, `Self_Esteem_Score`, `Sleep_Quality_Score`, `Productivity_Loss_Score`

Duplicate Rows
- There are no duplicate rows for cleanup.

Feature Engineering
- Classification Target Variable: For this project, we want to classify `Mental_Wellbeing_Score` into three groups:
  - High - Top third of scores
  - Low - Bottom third of scores
  - Medium - The rest of scores
- Convert boolean categorical features to numeric (0/1), during **Modeling** step. Will drop rows with missing values for these columns, not others.
  - `Late_Night_Usage`, `Tried_To_Cut_Back`, `Failed_To_Cut_Back`

Encoding
- Apply OneHotEncoder to remaining categorical columns for regression models
- Although `Addiction_Level` column has 4 ordinal values: 'low', 'Moderate', 'High', 'Severe', there is no need to encode them into ranking numbers, because this data column is considered derived from Daily_Usage_Hours, so will not be used in modeling.

Outliers
- Apply Interquartile range (IQR = 𝑄3 − 𝑄1 ) to detect outliers for elimination
- Apply to numeric columns: `Daily_Usage_Hours, Platforms_Used_Count, Posts_Per_Week, Notifications_Per_Day`

Scaling
- For this exercise, data scaling will be performed during the **Modeling** step of CRSIP-DM framework

Cross-validation (will be performed in later **Modeling** step)
- Train / Test Split: create a holdout "test set" for cross-validation to assess models' performance

The Target: Three Mental Wellbeing Groups
- We want to classify Mental Wellbeing Scores into three groups, using quantiles: High, Medium, Low
- The 3 Mental Wellbeing classes are roughly balanced

![](images/wellbeing_class_plot.png)

---
### Modeling

**Approach**
- Use 5 regression model groups: logistic regression, decision trees, KNN, random forests, and SVM with Gaussian kernels.
- Use Pipeline to structure data processing and modeling steps
- Use a held-out test dataset for cross-validation
- Use Hyperparameter Tuning and Grid Search with Cross-validation to determine best model
- Use CV F1 (macro) on training dataset to compare model performances
- Use results as feedback to see if further tuning is necessary

Cleaned Data Grouping for Modeling

| Group | Data Column(s) | Description |
|---|---|---|
| Numeric Features | Numeric data columns | User demographics, social media behavior/habit numeric data considered input features
| Categorical Features | String data columns | User demographics and habit string data considered input features
| Passthrough Features | Numeric 1/0 columns | Engineered "Boolean" features (yes/no already converted to 1/0, bypass encoding)
| Target | `wellbeing_class` | The target variable - category/class |

**Evaluation Metrics**

- We will use **F1-macro** as our Evaluation Metric, because the target is multi-class, and the classes are balanced.

---
### Evaluation

- We pick **Logistic Regression** with hyper-parameter `C = 10` and default decision threshold as our final model.

![](images/tuned_f1_plot.png)

~~~
================================================================================
Hyperparameter Tuning Report - 'Best' Logistic Regression Model Scores
================================================================================
Train set accuracy score: 69.36%
Test set accuracy score:  69.42%
--------------------------------------------------------------------------------
Classification Metrics for the 'best' tuned Logistic Regression model {'C': 10}
--------------------------------------------------------------------------------
               Low   Medium     High  accuracy  macro avg  weighted avg
precision   0.7423   0.8077   0.4925    0.6942     0.6808        0.6948
recall      0.8000   0.7500   0.4853    0.6942     0.6784        0.6942
f1-score    0.7701   0.7778   0.4889    0.6942     0.6789        0.6937
support    90.0000  84.0000  68.0000    0.6942   242.0000      242.0000
================================================================================
~~~

Reasons:
- It has the highest *cross-validated* F1 score of 0.645 among different tuned models
- Accuracy: Overall, our final Logistic Regression Model *accurately* predicts mental wellbeing classes 69% of the time
- Recall: The model *correctly* predicts 'Low' mental wellbeing 80% of the time, and 'Medium' 75% of the time. This is good for our business purpose of predicting negative mental wellbeing impact.
- F1-Score: The model strongly separates 'Low' and 'Medium' mental wellbeing users (F1-Score ~ 0.77), although struggling with the 'High' class (F1-Score 0.489)
- Although our simple baseline Logistic Regression Model produces performance metrics that are super close to our final Logistic Regression Model, we prefer the latter, because our final Model has hyper-parameter c = 10 which means less regularization or less possible overfitting
- Although SVM model shows slightly better classification metrics (Test Set Accuracy, Precision and Recall), we prefer the Logistic Regression Model for better F1-macro and better training and running performance, especially when our dataset may grow in size in future.
- Our attempt to make additional model tuning adjustment on decision threshold did not help improvement our final model, therefore we will keep the default decision threshold (0.5)

Here is the Confusion Matrix of our Final Model. It predicts 'Low' mental wellbeing class pretty well.

![](images/c_matrix_best_lr.png)

---
### Findings

Top 10 Predictive Features Hurting Mental Wellbeing and their Weights (Coefficients from final model). Negative values mean *hurting* mental wellbeing. Showing top 5 negative and top 5 positive features:

![](images/features_final_10_plot.png)

**Factors Hurting Mental Wellbeing** 
- We observed that user habits outrank user demographics in terms of impacting mental wellbeing.
- Failed to Cut Back – Failed attempts to cut back on social media is related to lower mental wellbeing
- Late Night Use – More late-night social media use is related to lower mental wellbeing
- First Check Morning – Users checking social media **within 5 mins** is related to lower mental wellbeing, but **after 30 mins** is related to *improved* mental wellbeing. i.e., later checks are better for wellbeing
- Scroll Without Purpose - More scrolling of social media without any purpose is related to lower mental wellbeing
- Daily Usage Hours – Higher daily social media usage hours are mildly related to lower mental wellbeing
- Primary Platform - Using Facebook as primary social platform somehow is related to *better* mental wellbeing!
- User Demographics: Gender and Relationships Status do not affect mental wellbeing distribution much

---
### Recommendations

**Recommendations to Business**
- Healthy marketing hours: Publish social media advertisements (ad) between late morning and before night fall are better for users’ wellbeing. i.e. Reduce late night ad delivery
- Platform choice: Focus advertising on Facebook, as Facebook users tend to have better mental wellbeing (and therefore maybe better buyers)
- Target Audience: Avoid targeting social media users showing signs of compulsive use (e.g., repeated failed attempts to cut back usage).

**Recommendations to Public institutions**
- Policies and social media guidelines should explicitly call out behavior such as late-night use and the urge to check social media first thing in the morning, not just demographics such as gender, age and relationship status. 
- Advocate "quiet" hours and social media usage limit tools
- Establish programs that help users who tried but failed to cut back on social media usage
---
### Next Steps

**Expand Data Collection**

- Collect more samples than 1,500, so that the the data is more representative, expecially our train/test split reduces the number of samples used for training the model.

- Collect monthly data to detect trends overtime, and possibly for a same set of users to test if there is any cause and effect in place e.g., reduce late-night use improves mental wellbeing

- Collect data on additional social media platforms e.g, TikTok can help paint a more representative picture

- Use the above to re-run and monitor our model for fine-tuning

**Expand Usability**

- Package our model code into an application and make it available to use via API endpoints (e.g., using FastAPI)
- Add an User Interface to provide a way to manually enter data (e.g., using streamlit)
---
### Deployment

-	This jupyter notebook can be run in Python 3.15 or above environment
-	The \data subdirectory has the source data
-	The \images subdirectory contains images and plots
