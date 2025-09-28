import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import dagshub
dagshub.init(repo_owner='Amit3729', repo_name='MLOPs-practise-with-ML_flow', mlflow=True)
mlflow.set_tracking_uri('https://dagshub.com/Amit3729/MLOPs-practise-with-ML_flow.mlflow')
# mlflow.set_tracking_uri('MLOPs-practise-with-ML_flow/mlruns')

#set the URI for mlflow(best practice for local purpose)
# mlflow.set_tracking_uri('http://127.0.0.1:5000')

#Load the wine datasets
wine = load_wine()
X = wine.data
y = wine.target

#Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.2, random_state= 42)

#Define the params for RF model
max_depth = 4
n_estimators = 9

#set experiment name(by defaut its in default)
mlflow.set_experiment('Exp1')

with mlflow.start_run():
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators= n_estimators, random_state= 42)
    rf.fit(X_train,y_train)
    
    y_pred = rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_param('max_depth', max_depth)
    mlflow.log_param('n_estimators', n_estimators)

    #create a Confusion matrix 
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,8))
    sns.heatmap(cm, annot= True, cmap = 'coolwarm', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('predicted')
    plt.title('Confusion matrix')
    
    #save plot
    plt.savefig('Confusion_matrix.png')

    #log artifacts using mlflow
    mlflow.log_artifact('Confusion_matrix.png')
    mlflow.log_artifact(__file__)

    #Use of tags
    mlflow.set_tags({
        'Author': 'Amit',
        'Project': 'Wine Classification'
    })

    # log the model
    # mlflow.sklearn.log_model(sk_model =rf,
    #                          artifact_path='Wine_classifier',
    #                          input_example=X_test[:1])

    mlflow.sklearn.save_model(rf, "wine_classifier")
    mlflow.log_artifacts("wine_classifier", artifact_path="Wine_classifier")


    print(accuracy)


