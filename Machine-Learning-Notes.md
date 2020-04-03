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
>> melbourne_model.fit(X, y)

Making prediction
>> data_model.predict(X)





