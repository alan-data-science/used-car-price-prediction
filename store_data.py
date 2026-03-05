from pymongo import MongoClient
import pandas as pd

# Connect to MongoDB Atlas
client = MongoClient("mongodb+srv://mohammedadil8745:Adil%406536@cluster0.x3vfpte.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0")
db = client["used_car_db"]
collection = db["car_listings"]

# Load dataset
df = pd.read_csv("used_cars.csv")
data = df.to_dict(orient="records")

# Insert data into MongoDB Atlas
collection.insert_many(data)