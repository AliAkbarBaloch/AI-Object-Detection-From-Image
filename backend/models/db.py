import os
from datetime import datetime, timezone
from pymongo import MongoClient
from bson.objectid import ObjectId

MONGO_URI = os.getenv('MONGO_URI', 'mongodb+srv://aiengineeringlab:aiengineeringlab61@cluster0.xhuygpv.mongodb.net/')
DB_NAME = os.getenv('DB_NAME', 'object_counter')
COLLECTION_NAME = os.getenv('COLLECTION_NAME', 'results')

if not os.environ.get("CI") == "true":
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    results_collection = db[COLLECTION_NAME]
    users_collection = db.get_collection('users')
else:
    client = None
    db = None
    results_collection = None
    users_collection = None

# results_collection.delete_many({}) ##Deleting Records from Collection

def _maybe_set(d: dict, key: str, value):
    """Only set key in dict if value is not None."""
    if value is not None:
        d[key] = value


def save_result(
    image_path: str,
    item_type: str,
    model_count: int,
    user_correction=None,
    user_id: str | None = None,
    *,
    # Existing optional fields
    segmentation_image_path: str | None = None,
    matched_segment_image_paths: list[str] | None = None,
    matched_segments: list[dict] | None = None,
    matched_segments_merged_path: str | None = None,
    count_confidence: float | None = None,
    # NEW optional fields to support FEW/ZERO-shot & richer history
    model_name: str | None = None,
    few_shot_profile: str | None = None,
    labels: list | None = None,
    segments: int | None = None,
    segment_sources: list | None = None,
    # Future-proof: ignore anything extra without raising
    **extra,
):
    """
    Inserts a result document. Supports both legacy and new fields.
    Returns inserted ObjectId (or 'ci-dummy-id' in CI).
    """
    if results_collection is None:
        return "ci-dummy-id"

    result = {
        'timestamp': datetime.now(timezone.utc),
        'image_path': image_path,
        'item_type': item_type,
        'model_count': model_count,
        'user_id': user_id,
        'user_correction': user_correction,
        'segmentation_image_path': segmentation_image_path,
        'matched_segment_image_paths': matched_segment_image_paths or [],
        'matched_segments': matched_segments or [],
        'matched_segments_merged_path': matched_segments_merged_path,
    }
    # set optional values if present
    _maybe_set(result, 'count_confidence', count_confidence)
    _maybe_set(result, 'model_name', model_name)                 # 'few-shot' | 'zero-shot'
    _maybe_set(result, 'few_shot_profile', few_shot_profile)     # profile name if used
    _maybe_set(result, 'labels', labels)
    _maybe_set(result, 'segments', segments)
    _maybe_set(result, 'segment_sources', segment_sources)

    inserted_id = results_collection.insert_one(result).inserted_id
    try:
        results_collection.update_one({'_id': inserted_id}, {'$set': {'result_id': str(inserted_id)}})
    except Exception:
        pass
    return inserted_id


def update_correction(result_id, correct_count):
    if results_collection is None:
        return None
    return results_collection.update_one(
        {'_id': ObjectId(result_id)},
        {'$set': {'user_correction': correct_count}}
    )


def get_result(result_id):
    if results_collection is None:
        return None
    return results_collection.find_one({'_id': ObjectId(result_id)})


# ---------------------
# User management utils
# ---------------------

def get_user_by_email(email: str):
    if users_collection is None:
        return None
    return users_collection.find_one({'email': email})


def create_user(email: str, password: str):
    """
    Creates a user document with email and password stored in plaintext (per requirement).
    Returns inserted ObjectId.
    """
    if users_collection is None:
        return "ci-user-id"
    existing = users_collection.find_one({'email': email})
    if existing:
        return None
    doc = {
        'email': email,
        'password': password,  # plaintext as requested
        'created_at': datetime.now(timezone.utc),
    }
    return users_collection.insert_one(doc).inserted_id


def verify_user(email: str, password: str):
    if users_collection is None:
        return None
    user = users_collection.find_one({'email': email, 'password': password})
    return user


def get_password_for_email(email: str):
    if users_collection is None:
        return None
    user = users_collection.find_one({'email': email})
    if not user:
        return None
    return user.get('password')


def get_results_for_user(user_id: str, limit: int = 50):
    user_id = (user_id or "").strip().strip('"').strip("'")
    if results_collection is None:
        return []
    cursor = results_collection.find({'user_id': user_id}).sort('timestamp', -1).limit(limit)
    results = []
    for doc in cursor:
        doc['_id'] = str(doc['_id'])
        if 'timestamp' in doc and doc['timestamp']:
            # Ensure ISO8601 string for frontend
            try:
                doc['timestamp'] = doc['timestamp'].isoformat()
            except Exception:
                pass
        results.append(doc)
    return results
