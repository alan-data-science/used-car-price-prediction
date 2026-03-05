# Get Top Selling Car Brands
top_brands = collection.aggregate([
    {"$group": {"_id": "$Brand", "count": {"$sum": 1}}},
    {"$sort": {"count": -1}},
    {"$limit": 10}
])

# Average price per brand
avg_price = collection.aggregate([
    {"$group": {"_id": "$Brand", "avg_price": {"$avg": "$Price"}}},
    {"$sort": {"avg_price": -1}}
])