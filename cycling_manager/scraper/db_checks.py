"""
Database check utilities for the scraper pipeline.

Functions to run between scraping and MongoDB insertion:
- dedup_against_db: remove duplicates within a DataFrame and against existing DB records
- check_image_sync: verify that referenced images exist in the image collections
"""

import os

import pandas as pd
import pymongo


MONGO_URI = os.getenv('MONGO_URI', 'mongodb://mongo_admin:mongo_admin@localhost:27017')
DB_NAME = "cycling_db"

# Batch size for $in queries to avoid exceeding BSON document size limits
_BATCH_SIZE = 5000


def _get_db():
    """Return a pymongo Database handle for cycling_db."""
    client = pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return client[DB_NAME]


def dedup_against_db(df, collection_name=None):
    """Remove duplicate records within *df* and against existing MongoDB documents.

    Parameters
    ----------
    df : pd.DataFrame
        Scraped tabular data. Must contain columns ``db_ref``, ``name``, and
        ``race_ref``.
    collection_name : str | None
        Target MongoDB collection. Falls back to env var
        ``MONGO_TABULAR_PRODUCTION``, then ``'tabular_production_fixed'``.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        ``(deduped_df, report)`` where *report* contains counts of duplicates
        removed at each stage.
    """
    total_input = len(df)

    # --- 1. Within-DataFrame dedup (keeps first occurrence) ----------------
    df_deduped = df.drop_duplicates(subset=["name", "race_ref"], keep="first")
    duplicates_in_df = total_input - len(df_deduped)

    # --- 2. Dedup against MongoDB ------------------------------------------
    if collection_name is None:
        collection_name = os.getenv("MONGO_TABULAR_PRODUCTION", "tabular_production_fixed")

    already_in_db = 0
    try:
        db = _get_db()
        collection = db[collection_name]

        candidate_refs = df_deduped["db_ref"].tolist()
        existing_refs = set()

        # Query in batches to stay within BSON limits
        for i in range(0, len(candidate_refs), _BATCH_SIZE):
            batch = candidate_refs[i : i + _BATCH_SIZE]
            cursor = collection.find({"db_ref": {"$in": batch}}, {"db_ref": 1, "_id": 0})
            existing_refs.update(doc["db_ref"] for doc in cursor)

        mask = ~df_deduped["db_ref"].isin(existing_refs)
        already_in_db = int((~mask).sum())
        df_deduped = df_deduped[mask]

    except pymongo.errors.ConnectionFailure as exc:
        print(f"[dedup_against_db] WARNING: MongoDB connection failed — skipping DB dedup. {exc}")
    except Exception as exc:
        print(f"[dedup_against_db] WARNING: unexpected error — skipping DB dedup. {exc}")

    new_records = len(df_deduped)

    report = {
        "total_input": total_input,
        "duplicates_in_df": duplicates_in_df,
        "already_in_db": already_in_db,
        "new_records": new_records,
    }

    print(
        f"[dedup_against_db] input={total_input}  "
        f"df_dupes_removed={duplicates_in_df}  "
        f"already_in_db={already_in_db}  "
        f"new_records={new_records}"
    )

    return df_deduped.reset_index(drop=True), report


def check_image_sync(df):
    """Check whether img_urls in *df* exist in the MongoDB image collections.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain an ``img_url`` column.

    Returns
    -------
    dict
        Coverage report with missing-url lists and percentage metrics.
    """
    unique_urls = df["img_url"].dropna().unique().tolist()
    total = len(unique_urls)

    # Defaults when we cannot reach the database
    missing_profiles = list(unique_urls)
    missing_finish = list(unique_urls)

    try:
        db = _get_db()

        # --- profiles ---
        found_profiles = set()
        for i in range(0, total, _BATCH_SIZE):
            batch = unique_urls[i : i + _BATCH_SIZE]
            cursor = db["raw_profiles_images"].find(
                {"img_url": {"$in": batch}}, {"img_url": 1, "_id": 0}
            )
            found_profiles.update(doc["img_url"] for doc in cursor)
        missing_profiles = [u for u in unique_urls if u not in found_profiles]

        # --- finish ---
        found_finish = set()
        for i in range(0, total, _BATCH_SIZE):
            batch = unique_urls[i : i + _BATCH_SIZE]
            cursor = db["raw_finish_images"].find(
                {"img_url": {"$in": batch}}, {"img_url": 1, "_id": 0}
            )
            found_finish.update(doc["img_url"] for doc in cursor)
        missing_finish = [u for u in unique_urls if u not in found_finish]

    except pymongo.errors.ConnectionFailure as exc:
        print(f"[check_image_sync] WARNING: MongoDB connection failed. {exc}")
    except Exception as exc:
        print(f"[check_image_sync] WARNING: unexpected error. {exc}")

    missing_both = [u for u in unique_urls if u in set(missing_profiles) & set(missing_finish)]

    coverage_profiles_pct = ((total - len(missing_profiles)) / total * 100) if total else 0.0
    coverage_finish_pct = ((total - len(missing_finish)) / total * 100) if total else 0.0

    report = {
        "total_img_urls": total,
        "missing_profiles": missing_profiles,
        "missing_finish": missing_finish,
        "missing_both": missing_both,
        "coverage_profiles_pct": round(coverage_profiles_pct, 1),
        "coverage_finish_pct": round(coverage_finish_pct, 1),
    }

    print(
        f"[check_image_sync] unique_urls={total}  "
        f"profiles_coverage={report['coverage_profiles_pct']}%  "
        f"finish_coverage={report['coverage_finish_pct']}%  "
        f"missing_both={len(missing_both)}"
    )

    return report
