import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def train_model():
    df = pd.read_csv("student_productivity_distraction_dataset_20000.csv")

    df = df.drop(columns=['student_id'])
    df = pd.get_dummies(df, drop_first=True)

    features = [
        'study_hours_per_day',
        'sleep_hours',
        'phone_usage_hours',
        'social_media_hours',
        'youtube_hours',
        'gaming_hours',
        'exercise_minutes',
        'attendance_percentage',
        'stress_level'
    ]

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # inertia = []

    # K_range = range(1, 11)

    # for k in K_range:
    #     kmeans = KMeans(n_clusters=k, random_state=42)
    #     kmeans.fit(X_scaled)
    #     inertia.append(kmeans.inertia_)

    # plt.figure()
    # plt.plot(K_range, inertia, marker='o')
    # plt.xlabel('Number of Clusters (K)')
    # plt.ylabel('Inertia')
    # plt.title('Elbow Method')
    # plt.show()

    optimal_k = 3
    model = KMeans(n_clusters=optimal_k, random_state=42)
    # df['cluster'] = kmeans.fit_predict(X_scaled)
    # df.to_csv("clustered_student_data.csv", index=False)
    model.fit(X_scaled)

    return model, scaler

def predict_cluster(model, scaler, values):
    scaled = scaler.transform([values])
    cluster = model.predict(scaled)
    return cluster[0]

