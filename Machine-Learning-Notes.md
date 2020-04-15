__Notes are based on my work with Kaggle courses and competitions. __

# Course1: Intro to machine learning

### Basic Data exploration:

>> import pandas as pd

Read data and store it in DataFrame. 
>> data_frame = pd.read_csv(data_file_path)

Print a summary of data
>> data_frame.describe()

### Selecting Data for Modeling:
See a list of all columns in the dataset. This helps to select variables/columns
>> data_frame.columns

Drop missing values
>> data_frame = data_frame.dropna(axis=0)
axis:
0 , to drop rows with missing values
1 , to drop columns with missing values




Selecting the prediction target (Convention is to call it y). We will choose the column we want to predict
>> y = data_frame.<target_column>

Choose "Features". 
>> data_features = ['colA', 'colB', 'colC', 'colX', 'colY', 'colZ']

By convention, this data is called X
>> X = data_frame[data_features]

Review data selected for modeling
>> X.describe()
>> X.head()

### Building Model:
>> from sklearn.tree import DecisionTreeRegressor

Define Model
>> data_model = DecisionTreeRegressor(random_state=1)

Fit Model
>> data_model.fit(X, y)

Making prediction
>> data_model.predict(X)

### Model Validation:

Calculate mean absolute error
>> from sklearn.metrics import mean_absolute_error
-
>> mean_absolute_error(y, data_model.predict(X))

So far the example is based on "in-sample" scores. That not good practice. 
The next step is to split data into train and validation data for both features and targets.
Split is based on random number generator.
>> from sklearn.model_selection import train_test_split
-
>> train_X, val_X, train_y, val_y = train_test_split(X, y, random_state = <#num>)

Define and fit model based on training data.
>> data_model = DecisionTreeRegressor(random_state = <#num>)
-
>> data_model.fit(train_X, train_y)

Get predicted prices on validation data.
>> val_predictions = data_model.predict(val_X)
-
>> mean_abolute_error(val_y, val_predictions)

### Underfitting and Overfitting:
Basically it is a trial and error method to find the best possible MAE for a chosen model.
Loop this line of code for different values of tree Depth. 
>> model = DecisionTreeRegressor(max_leaf_nodes = max_leaf_nodes, random_state = <#num>)

### Random Forests:
>> from sklearn.ensemble import RandomForestRegressor
-
>> forest_model = RandomForestRegressor(random_state = 1)

# Course2: Intermediate machine learning

### Dealing with missing values.

Three Approaches
1. A Simple Option: Drop Columns with Missing Values
Example:

##### Get names of columns with missing values
>> cols_with_missing = [col for col in X_train.columns
                     if X_train[col].isnull().any()]

##### Drop columns in training and validation data
>> reduced_X_train = X_train.drop(cols_with_missing, axis=1)
-
>> reduced_X_valid = X_valid.drop(cols_with_missing, axis=1)

>> print(score_dataset(reduced_X_train, reduced_X_valid, y_train, y_valid))

2) A Better Option: Imputation
Imputation fills in the missing values with some number

>> from sklearn.impute import SimpleImputer

##### Imputation
>> my_imputer = SimpleImputer()
-
>> imputed_X_train = pd.DataFrame(my_imputer.fit_transform(X_train))
>> imputed_X_valid = pd.DataFrame(my_imputer.transform(X_valid))

##### Imputation removed column names; put them back
>> imputed_X_train.columns = X_train.columns
-
>> imputed_X_valid.columns = X_valid.columns

>> print("MAE from Approach 2 (Imputation):")
-
>> print(score_dataset(imputed_X_train, imputed_X_valid, y_train, y_valid))

3) An Extension To Imputation
In this approach, we impute the missing values, as before. And, additionally, for each column with missing entries in the original dataset, we add a new column that shows the location of the imputed entries.

##### Make copy to avoid changing original data (when imputing)
>> X_train_plus = X_train.copy()
-
>> X_valid_plus = X_valid.copy()

##### Make new columns indicating what will be imputed
>> for col in cols_with_missing:
       X_train_plus[col + '_was_missing'] = X_train_plus[col].isnull()
       X_valid_plus[col + '_was_missing'] = X_valid_plus[col].isnull()

##### Imputation
>> my_imputer = SimpleImputer()
-
>> imputed_X_train_plus = pd.DataFrame(my_imputer.fit_transform(X_train_plus))
-
>> imputed_X_valid_plus = pd.DataFrame(my_imputer.transform(X_valid_plus))

##### Imputation removed column names; put them back
>> imputed_X_train_plus.columns = X_train_plus.columns
-
>> imputed_X_valid_plus.columns = X_valid_plus.columns

>> print("MAE from Approach 3 (An Extension to Imputation):")
>> print(score_dataset(imputed_X_train_plus, imputed_X_valid_plus, y_train, y_valid))

### Categorical variables
A categorical variable takes only a limited number of values.

Consider a survey that asks how often you eat breakfast and provides four options: "Never", "Rarely", "Most 
days", or "Every day". In this case, the data is categorical, because responses fall into a fixed set of categories.

Three Approaches
1. Drop Categorical Variables
>>drop_X_train = X_train.select_dtypes(exclude=['object'])

>>drop_X_valid = X_valid.select_dtypes(exclude=['object'])

>>print("MAE from Approach 1 (Drop categorical variables):")

>> print(score_dataset(drop_X_train, drop_X_valid, y_train, y_valid))

2. Label Encoding
Label encoding assigns each unique value to a different integer.

>> from sklearn.preprocessing import LabelEncoder

##### Make copy to avoid changing original data 
>> label_X_train = X_train.copy()

>> label_X_valid = X_valid.copy()

##### Apply label encoder to each column with categorical data
>> label_encoder = LabelEncoder()
>> for col in object_cols:
      label_X_train[col] = label_encoder.fit_transform(X_train[col])
      label_X_valid[col] = label_encoder.transform(X_valid[col])

>> print("MAE from Approach 2 (Label Encoding):") 

>> print(score_dataset(label_X_train, label_X_valid, y_train, y_valid))

3) One-Hot Encoding
One-hot encoding creates new columns indicating the presence (or absence) of each possible value in the original data

from sklearn.preprocessing import OneHotEncoder

##### Apply one-hot encoder to each column with categorical data
>> OH_encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)

>> OH_cols_train = pd.DataFrame(OH_encoder.fit_transform(X_train[object_cols]))

>> OH_cols_valid = pd.DataFrame(OH_encoder.transform(X_valid[object_cols]))

##### One-hot encoding removed index; put it back
>> OH_cols_train.index = X_train.index

>> OH_cols_valid.index = X_valid.index

##### Remove categorical columns (will replace with one-hot encoding)
>> num_X_train = X_train.drop(object_cols, axis=1)

>> num_X_valid = X_valid.drop(object_cols, axis=1)

##### Add one-hot encoded columns to numerical features
>> OH_X_train = pd.concat([num_X_train, OH_cols_train], axis=1)

>> OH_X_valid = pd.concat([num_X_valid, OH_cols_valid], axis=1)

>> print("MAE from Approach 3 (One-Hot Encoding):") 

>> print(score_dataset(OH_X_train, OH_X_valid, y_train, y_valid))

### Pipelines
Pipelines are a simple way to keep your data preprocessing and modeling code organized. Specifically, a pipeline bundles preprocessing and modeling steps so you can use the whole bundle as if it were a single step.

3 steps to construct a full pipeline

Step 1: Define Preprocessing Steps
Similar to how a pipeline bundles together preprocessing and modeling steps, we use the ColumnTransformer class to bundle together different preprocessing steps. The code below:

 - imputes missing values in numerical data, and
 - imputes missing values and applies a one-hot encoding to categorical data.

>> from sklearn.compose import ColumnTransformer

>> from sklearn.pipeline import Pipeline

>> from sklearn.impute import SimpleImputer

>> from sklearn.preprocessing import OneHotEncoder

##### Preprocessing for numerical data
>> numerical_transformer = SimpleImputer(strategy='constant')

##### Preprocessing for categorical data
>> categorical_transformer = Pipeline(steps=[
      ('imputer', SimpleImputer(strategy='most_frequent')),
      ('onehot', OneHotEncoder(handle_unknown='ignore'))
   ])

Step 2: Define the Model
>> from sklearn.ensemble import RandomForestRegressor

>> model = RandomForestRegressor(n_estimators=100, random_state=0)

Step 3: Create and Evaluate the Pipeline
Finally, we use the Pipeline class to define a pipeline that bundles the preprocessing and modeling steps. There are a few important things to notice:

from sklearn.metrics import mean_absolute_error

##### Bundle preprocessing and modeling code in a pipeline
>> my_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                              ('model', model)
                             ])

##### Preprocessing of training data, fit model 
>> my_pipeline.fit(X_train, y_train)

##### Preprocessing of validation data, get predictions
>> preds = my_pipeline.predict(X_valid)

##### Evaluate the model
>> score = mean_absolute_error(y_valid, press)
>> print('MAE:', score)




##### Bundle preprocessing for numerical and categorical data
>> preprocessor = ColumnTransformer(
      transformers=[
          ('num', numerical_transformer, numerical_cols),
          ('cat', categorical_transformer, categorical_cols)
   ])

### Cross-validation
In cross-validation, we run our modeling process on different subsets of the data to get multiple measures of model quality.

>> from sklearn.ensemble import RandomForestRegressor

>> from sklearn.pipeline import Pipeline

>> from sklearn.impute import SimpleImputer
>> from sklearn.model_selection import cross_val_score

>> my_pipeline = Pipeline(steps=[('preprocessor', SimpleImputer()),
                              ('model', RandomForestRegressor(n_estimators=50,
                                                              random_state=0))
                             ])

##### Multiply by -1 since sklearn calculates *negative* MAE
>> scores = -1 * cross_val_score(my_pipeline, X, y,
                                 cv=5,
                                 scoring='neg_mean_absolute_error')

>> print("MAE scores:\n", scores)


### Gradient Boosting
Gradient boosting is a method that goes through cycles to iteratively add models into an ensemble.

It begins by initializing the ensemble with a single model, whose predictions can be pretty naive. (Even if its predictions are wildly inaccurate, subsequent additions to the ensemble will address those errors.)

>> from xgboost import XGBRegressor

>> from sklearn.metrics import mean_absolute_error

>> my_model = XGBRegressor()

>> my_model.fit(X_train, y_train)

>> predictions = my_model.predict(X_valid)

>> print("Mean Absolute Error: " + str(mean_absolute_error(predictions, y_valid)))

**Parameter Tuning:**

**n_estimators**: specifies how many times to go through the modeling cycle
>> my_model = XGBRegressor(n_estimators=500)

**early_stopping_rounds**: offers a way to automatically find the ideal value for n_estimators. Early stopping causes the model to stop iterating when the validation score stops improving, even if we aren't at the hard stop for n_estimators

>> my_model = XGBRegressor(n_estimators=500)

>> my_model.fit(X_train, y_train, 
                early_stopping_rounds=5, 
                eval_set=[(X_valid, y_valid)],
                verbose=False)

**learning_rate:**
Instead of getting predictions by simply adding up the predictions from each component model, we can multiply the predictions from each model by a small number (known as the learning rate) before adding them in.

>> my_model = XGBRegressor(n_estimators=1000, learning_rate=0.05)

>> my_model.fit(X_train, y_train, 
                early_stopping_rounds=5, 
                eval_set=[(X_valid, y_valid)], 
                verbose=False)

**n_jobs:**
On larger datasets where the runtime is a consideration, you can use parallelism to build your models faster. It's common to set the parameter n_jobs equal to the number of cores on your machine. On smaller datasets, this won't help.

>> my_model = XGBRegressor(n_estimators=1000, learning_rate=0.05, n_jobs=4)

>> my_model.fit(X_train, y_train, 
                early_stopping_rounds=5, 
                eval_set=[(X_valid, y_valid)], 
                verbose=False)


### Data Leakage
Data leakage (or leakage) happens when your training data contains information about the target, but similar data will not be available when the model is used for prediction

The solution in such case is to drop leaky predictions from the dataset.

