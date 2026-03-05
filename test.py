from pymongo import MongoClient

try:
    client = MongoClient("mongodb://mohammedadil8745:Adil%406536@your-cluster.mongodb.net:27017/used_car_db")
    print("✅ Connected to MongoDB!")
except Exception as e:
    print("❌ Connection failed:", e)
