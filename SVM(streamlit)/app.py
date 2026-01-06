import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import requests

from datetime import datetime
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score

#logger
def log(msg):
    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")

#session state initialization
if 'cleaned_saved' not in st.session_state:
    st.session_state['cleaned_saved']=False

#folder setup
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
RAW_DIR=os.path.join(BASE_DIR,'data','raw')
CLEAN_DIR=os.path.join(BASE_DIR,'data','cleaned')

os.makedirs(RAW_DIR,exist_ok=True)
os.makedirs(CLEAN_DIR,exist_ok=True)
log("Directories set up completed.")
log(f"RAW_DIR: {RAW_DIR}")
log(f"CLEAN_DIR: {CLEAN_DIR}")

#Page configuration
st.set_page_config(page_title="END-to-END SVM",layout="wide")
st.title("End-to-End SVM Application")

#Sidebar:Model Settings
st.sidebar.header("SVM Settings")
kernel_option=st.sidebar.selectbox("Select Kernel",options=['linear','poly','rbf','sigmoid'])
C=st.sidebar.slider("Regularization Parameter (C)",0.01,10.0,1.0)
gamma=st.sidebar.selectbox("Select Gamma",options=['scale','auto'])
log(f"SVM Settings - Kernel: {kernel_option}, C: {C}, Gamma: {gamma}")

#Step 1: Data Ingestion
st.header("Step 1: Data Ingestion")
log("Started data ingestion step.")

option=st.radio("Choose Data Source",options=['Upload CSV','Download Dataset'])
df=None
raw_path=None

if option=="Download Dataset":
    if st.button("Download iris Dataset"):
        log("Downloading iris dataset")
        url="https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response=requests.get(url)
        raw_path=os.path.join(RAW_DIR,'iris.csv')
        with open(raw_path,'wb') as f:
            f.write(response.content)
        
        df=pd.read_csv(raw_path)
        st.success("Dataset downloaded successfully.")
        log(f"Iris Dataset saved to {raw_path}")
if option=="Upload CSV":
    uploaded_file=st.file_uploader("Upload your CSV file",type=['csv'])
    if uploaded_file:
        raw_path=os.path.join(RAW_DIR,uploaded_file.name)
        with open(raw_path,'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        df=pd.read_csv(raw_path)
        st.success("File uploaded successfully.")
        log(f"Uploaded file saved to {raw_path}")

#Step 2: EDA
if df is not None:
    st.header("Step 2: Exploratory Data Analysis")
    log("Started EDA step.")
    
    st.dataframe(df.head())
    st.write("Shape",df.shape)
    st.write("Missing Values",df.isnull().sum())
    
    fig,ax=plt.subplots()
    sns.heatmap(df.corr(numeric_only=True),annot=True,cmap='coolwarm',ax=ax)
    st.pyplot(fig)
    log("EDA completed")

#Step 3: Data Cleaning
if df is not None:
    st.header("Step 3: Data Cleaning")
    
    strategy=st.selectbox(
        "Missing value strategy",
        ['Mean','Median','Drop Rows']
    )
    df_clean=df.copy()
    if strategy=="Drop Rows":
        df_clean=df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy=="Mean":
                df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col].fillna(df_clean[col].median())
    st.session_state.df_clean=df_clean
    st.success("Data cleaning completed")
else:
    st.info("Please upload or download a dataset to proceed")

#Step 4: Save Cleaned Data
st.header("Step 4: Save Cleaned Data")
if st.button("Save Cleaned Data"):
    if st.session_state.df_clean is  None:
        st.error("No cleaned data found. Please complete data cleaning first")
    else:
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_filename=f"cleaned_data_{timestamp}.csv"
        clean_path=os.path.join(CLEAN_DIR,clean_filename)
        st.session_state.df_clean.to_csv(clean_path,index=False)
        st.success("Cleaned data saved successfully")
        st.info(f"Cleaned data saved at {clean_path}")
        log(f"Cleaned data saved at {clean_path}")

#Step 5: Load Cleaned Dataset
st.header("Step 5: Load Cleaned Dataset")
cleaned_file=os.listdir(CLEAN_DIR)
if not cleaned_file:
    st.warning("No cleaned datasets found. Please save a cleaned dataset first")
    log("No cleaned datasets available")
else:
    selected=st.selectbox("Select Cleaned Dataset",cleaned_file)
    df_model=pd.read_csv(os.path.join(CLEAN_DIR,selected))

    st.success(f"Loaded cleaned dataset: {selected}")
    log(f"Loaded cleaned dataset: {selected}")
    st.dataframe(df_model.head())

#Step 6: Train SVM
st.header("Step 6: Train SVM")
log("Step 6 started : SVM Training")
target=st.selectbox("Select Target Column",options=df_model.columns)
y=df_model[target]
if y.dtype=='object' or y.dtype=='category':
    le=LabelEncoder()
    y=le.fit_transform(y)
    log('Target Column Encoded')

#Select numerical features only
X=df_model.drop(columns=[target])
X=X.select_dtypes(include=np.number)
if X.empty:
    st.error("No numerical features available for training")
    st.stop()

#Scale features
scaler=StandardScaler()
X=scaler.fit_transform(X)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.25,random_state=42)
#SVC
model=SVC(kernel=kernel_option,C=C,gamma=gamma)
model.fit(X_train,y_train)
#Evaluate
y_pred=model.predict(X_test)
acc=accuracy_score(y_test,y_pred)
st.success(f"Accuracy: {acc:.2f}")
log(f"SVM Model Trained Successfully | Accuracy: {acc:.2f}")
cm=confusion_matrix(y_test,y_pred)
fig,ax=plt.subplots()
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=ax)
st.pyplot(fig)