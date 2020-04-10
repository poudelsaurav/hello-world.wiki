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









