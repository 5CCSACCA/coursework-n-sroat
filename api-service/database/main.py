from pymongo import MongoClient
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongodb:27017")
client = MongoClient(MONGO_URI)
myclient = pymongo.MongoClient("mongodb://localhost:27017/")

mydb = myclient["database"]
requests_col = mydb["requests"]
output_col = mydb["outputs"]



