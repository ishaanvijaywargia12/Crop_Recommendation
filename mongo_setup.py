"""Insert one sample forum post. Set MONGO_URI in your environment (never commit credentials)."""
import os

from pymongo import MongoClient

client = MongoClient(os.environ["MONGO_URI"])
forum_posts_collection = client["crop_recommendation"]["forum_posts"]

post = {
    "title": "Best crop for this season?",
    "content": "I would like to know the best crop to grow in this season based on the weather and soil.",
    "comments": [],
    "created_at": "2024-11-17T10:00:00",
}
forum_posts_collection.insert_one(post)
print(forum_posts_collection.find_one({"title": post["title"]}))
