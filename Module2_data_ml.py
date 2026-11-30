import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error, silhouette_score

# Fixed seed makes the generated dataset reproducible.
np.random.seed(42)

# Generate 400 records, 7 input features, an imbalanced risk label and repair-time target.
n = 400
weather = np.random.choice(["Clear","Rain","Storm"], n, p=[.6,.25,.15])
crew = np.random.choice(["Available","Busy"], n)
customers = np.random.randint(10,1200,n)
distance = np.random.uniform(1,35,n)
duration = np.random.randint(5,300,n)
voltage = np.random.choice([11,33,132],n)
fault = np.random.choice(["Transformer","Cable","Pole","Line"],n)

# Calculate a risk score using fault size, distance, duration and conditions.
score = customers/400 + distance/25 + duration/150
score += np.where(weather=="Storm",1.2,np.where(weather=="Rain",.4,0))
score += np.where(crew=="Busy",.8,0) + np.where(voltage==132,.5,0)
low, high = np.quantile(score,[.65,.90])
risk = np.where(score<=low,"Low",np.where(score<=high,"Medium","High"))

# Generate the estimated repair time for each synthetic fault.
repair = 25 + duration*.35 + distance*2 + customers*.025
repair += np.where(weather=="Storm",35,np.where(weather=="Rain",12,0))
repair += np.where(crew=="Busy",20,0) + np.random.normal(0,12,n)

df = pd.DataFrame({"Fault_Type":fault,"Affected_Customers":customers,
    "Voltage_Level":voltage,"Fault_Duration":duration,"Weather":weather,
    "Road_Distance":distance,"Crew":crew,"Risk_Level":risk,
    "Repair_Time":np.maximum(repair,10)})

# Add missing values and outliers for cleaning practice.
for col in ["Fault_Type","Affected_Customers","Weather","Road_Distance"]:
    df.loc[np.random.choice(df.index,8,replace=False),col] = np.nan
df.loc[0,"Road_Distance"], df.loc[1,"Affected_Customers"], df.loc[2,"Repair_Time"] = 150,5000,900
# Create the CSV folder automatically when it is missing.
os.makedirs("CSV", exist_ok=True)

# Save the generated dataset in the project's CSV folder.
df.to_csv("CSV/iesco_fault_dataset.csv", index=False)
print("CSV saved:",len(df),"records\n",df["Risk_Level"].value_counts())

df = pd.read_csv("CSV/iesco_fault_dataset.csv")
print("\nFirst five dataset records:\n", df.head().to_string(index=False))
print("Shape:",df.shape,"\nData types:\n",df.dtypes,"\nMissing values:\n",df.isna().sum())
print("Mean road distance (NumPy):",round(np.nanmean(df["Road_Distance"].to_numpy()),2))

# Cap numeric outliers with IQR limits; the models will fill missing values later.
num_cols = ["Affected_Customers","Voltage_Level","Fault_Duration","Road_Distance"]
for col in num_cols:
    q1,q3 = df[col].quantile([.25,.75]); iqr = q3-q1
    df[col] = df[col].clip(q1-1.5*iqr,q3+1.5*iqr)

# Separate model inputs from the risk-class and repair-time targets.
X, y, y_time = df.drop(columns=["Risk_Level","Repair_Time"]), df["Risk_Level"], df["Repair_Time"]
cat_cols = ["Fault_Type","Weather","Crew"]

# Four required EDA graphs.
df["Risk_Level"].value_counts().plot(kind="bar",title="Risk Class Distribution"); plt.xlabel("Risk"); plt.ylabel("Records"); plt.show()
df["Repair_Time"].hist(bins=20,edgecolor="black"); plt.title("Repair Time Histogram"); plt.xlabel("Minutes"); plt.show()
corr = df.select_dtypes(include=np.number).corr()
plt.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1); plt.colorbar()
plt.xticks(range(len(corr)),corr.columns,rotation=45,ha="right"); plt.yticks(range(len(corr)),corr.columns)
plt.title("Correlation Heatmap"); plt.tight_layout(); plt.show()
plt.boxplot(df["Road_Distance"].dropna()); plt.title("Road Distance Boxplot"); plt.ylabel("km"); plt.show()

# Keep test data separate; tune k and distance using validation data only.
# Keep the test set separate so it is not used while tuning the model.
X_train_all,X_test,y_train_all,y_test,t_train_all,t_test = train_test_split(
    X,y,y_time,test_size=.20,random_state=42,stratify=y)
X_train,X_val,y_train,y_val = train_test_split(
    X_train_all,y_train_all,test_size=.25,random_state=42,stratify=y_train_all)

# Missing-value filling, category encoding and scaling are fitted on training data only.
prep = ColumnTransformer([
    ("num",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num_cols),
    ("cat",Pipeline([("fill",SimpleImputer(strategy="most_frequent")),
                     ("encode",OneHotEncoder(handle_unknown="ignore"))]),cat_cols)])
x_train = prep.fit_transform(X_train)
x_val, x_test = prep.transform(X_val), None
print("Train:",x_train.shape,"Validation:",x_val.shape,"Test records:",len(X_test))

# Tune all required k values and both distance metrics on validation data.
# Save validation results for each k value and distance metric.
results = []
for metric in ["euclidean","manhattan"]:
    for k in [3,5,7,9]:
        model = KNeighborsClassifier(n_neighbors=k,metric=metric).fit(x_train,y_train)
        results.append([k,metric,accuracy_score(y_val,model.predict(x_val))])
tuning = pd.DataFrame(results,columns=["k","Distance","Validation Accuracy"])
print("\nKNN tuning results:\n", tuning.to_string(index=False))
best = tuning.loc[tuning["Validation Accuracy"].idxmax()]
best_k,best_metric = int(best["k"]),best["Distance"]
print("Selected:",best_k,best_metric)

for metric, rows in tuning.groupby("Distance"):
    plt.plot(rows["k"],rows["Validation Accuracy"],marker="o",label=metric)
plt.xlabel("k"); plt.ylabel("Validation Accuracy"); plt.title("KNN: k vs Accuracy")
plt.xticks([3,5,7,9]); plt.legend(); plt.grid(); plt.show()

# Refit preprocessing on all training records; test set remains unseen until evaluation.
x_train_all = prep.fit_transform(X_train_all)
x_test = prep.transform(X_test)

# Train the selected KNN classifier and evaluate it on unseen test records.
knn_c = KNeighborsClassifier(n_neighbors=best_k,metric=best_metric).fit(x_train_all,y_train_all)
pred_class = knn_c.predict(x_test)
print("KNN Classifier accuracy:",round(accuracy_score(y_test,pred_class),4))
print(classification_report(y_test,pred_class,zero_division=0))

# Train KNN regression to predict the numerical repair-time target.
knn_r = KNeighborsRegressor(n_neighbors=best_k,metric=best_metric).fit(x_train_all,t_train_all)
pred_time = knn_r.predict(x_test)
print("KNN Regressor MAE:",round(mean_absolute_error(t_test,pred_time),2))
print("KNN Regressor MSE:",round(mean_squared_error(t_test,pred_time),2))

# Cluster locations using two features; choose k by silhouette score.
cluster_cols = ["Road_Distance","Affected_Customers"]
fill_cluster, scale_cluster = SimpleImputer(strategy="median"), StandardScaler()
cluster_train = scale_cluster.fit_transform(fill_cluster.fit_transform(X_train_all[cluster_cols]))

# Compare cluster counts and select the best one using silhouette score.
counts = [2,3,4,5]
scores = [silhouette_score(cluster_train,
          KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(cluster_train)) for k in counts]
print("\nSilhouette scores for different cluster counts:\n", pd.DataFrame({"Clusters":counts,"Silhouette":scores}).to_string(index=False))
best_clusters = counts[int(np.argmax(scores))]
kmeans = KMeans(n_clusters=best_clusters,random_state=42,n_init=10).fit(cluster_train)
labels = kmeans.labels_
print("Selected clusters:",best_clusters)

plt.scatter(cluster_train[:,0],cluster_train[:,1],c=labels,cmap="viridis")
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],
            marker="X",s=180,edgecolor="black",label="Centroids")
plt.xlabel("Scaled Road Distance"); plt.ylabel("Scaled Affected Customers")
plt.title("K-Means Operational Sectors"); plt.legend(); plt.show()

sector_summary = X_train_all[cluster_cols].copy()
sector_summary["Cluster"] = labels
cluster_means = sector_summary.groupby("Cluster").mean().round(2)
print("\nAverage feature values for each cluster:\n", cluster_means.to_string())
for cluster, row in cluster_means.iterrows():
    print(f"Cluster {cluster}: average road distance {row['Road_Distance']} km "
          f"and affected customers {row['Affected_Customers']}; this describes its service sector.")

# Apply the already-fitted clustering steps to assign a service sector.
def add_sector(records):
    """Assign each record to a learned K-Means sector."""
    values = fill_cluster.transform(records[cluster_cols])
    result = records.copy()
    result["Sector"] = kmeans.predict(scale_cluster.transform(values)).astype(str)
    return result

# Add sector as an extra input feature and evaluate the classifier.
train_sector, test_sector = add_sector(X_train_all), add_sector(X_test)
cat_sector = cat_cols + ["Sector"]
prep_sector = ColumnTransformer([
    ("num",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num_cols),
    ("cat",Pipeline([("fill",SimpleImputer(strategy="most_frequent")),
                     ("encode",OneHotEncoder(handle_unknown="ignore"))]),cat_sector)])
a = prep_sector.fit_transform(train_sector)
b = prep_sector.transform(test_sector)
sector_model = KNeighborsClassifier(n_neighbors=best_k,metric=best_metric).fit(a,y_train_all)
print("KNN accuracy with Sector feature:",round(accuracy_score(y_test,sector_model.predict(b)),4))

# Ask for one new record and reject invalid text, categories or numeric ranges.
try:
    new = pd.DataFrame([{
        "Fault_Type":input("Fault type (Transformer/Cable/Pole/Line): ").strip(),
        "Affected_Customers":float(input("Affected customers (1-1200): ")),
        "Voltage_Level":float(input("Voltage (11/33/132): ")),
        "Fault_Duration":float(input("Fault duration (5-300): ")),
        "Weather":input("Weather (Clear/Rain/Storm): ").strip(),
        "Road_Distance":float(input("Road distance (1-35): ")),
        "Crew":input("Crew (Available/Busy): ").strip()}])
    valid = (new.loc[0,"Fault_Type"] in ["Transformer","Cable","Pole","Line"] and
             new.loc[0,"Weather"] in ["Clear","Rain","Storm"] and
             new.loc[0,"Crew"] in ["Available","Busy"] and
             1 <= new.loc[0,"Affected_Customers"] <= 1200 and
             new.loc[0,"Voltage_Level"] in [11,33,132] and
             5 <= new.loc[0,"Fault_Duration"] <= 300 and
             1 <= new.loc[0,"Road_Distance"] <= 35)
    if not valid: raise ValueError("One or more values are outside the allowed range.")
    print("New record sector:",add_sector(new)["Sector"].iloc[0])
    print("Predicted risk:",sector_model.predict(prep_sector.transform(add_sector(new)))[0])
except (ValueError,TypeError) as error:
    print("Invalid input:",error)
