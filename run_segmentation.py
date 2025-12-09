import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

DATA_PATH = os.path.join('data', 'sample_customers.csv')

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df_numeric = df[['age','annual_spend','frequency','recency']]
    scaler = StandardScaler()
    X = scaler.fit_transform(df_numeric)
    return X, df

def segment(X, df, n_clusters=3):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(X)
    df['segment'] = labels
    return df, kmeans

def save_results(df):
    os.makedirs('output', exist_ok=True)
    df.to_csv(os.path.join('output','segmented_customers.csv'), index=False)
    print('[INFO] Segmented data saved to output/segmented_customers.csv')

if __name__ == '__main__':
    df = load_data()
    X, df_raw = preprocess(df)
    df_seg, model = segment(X, df_raw, n_clusters=3)
    save_results(df_seg)
