"""
Scraper CLI + orchestration for ProcyclingStats.

Imports all HTML parsing from pcs_selectors.py. This file handles:
- HTTP requests (via utils.py cloudscraper session)
- CLI argument parsing
- get_races() pipeline: startlist → rider seasons → unique race refs
- scrape_and_insert() loop: scrape → normalize → validate → dedup → insert
- MongoDB interaction

When PCS changes their HTML, update pcs_selectors.py only.
"""

from datetime import datetime, timedelta
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import itertools
import os

import colored
from colored import stylize
from tqdm import tqdm
import pymongo

from cycling_manager.mongodb import check_birthyear_mongo_db, check_races_mongo_db
from cycling_manager.utils import convert_time
from cycling_manager.params import PRODUCTION_MONGO
from cycling_manager.scraper.utils import make_request, SESSION
from cycling_manager.scraper.pcs_selectors import (
    parse_startlist,
    parse_rider_info,
    parse_rider_season,
    parse_race_results,
    parse_race_metadata,
    parse_ttt_results,
)

BASE_URL = 'https://www.procyclingstats.com/'


# ---------------------------------------------------------------------------
# Core scrape functions (HTTP + parsing)
# ---------------------------------------------------------------------------

def scrape_participants(tour, year):
    """Fetch and parse a tour startlist."""
    url = f'{BASE_URL}race/{tour}/{year}/startlist/startlist'
    print(stylize(f"scrape participants for {tour} - {year}", colored.fg("blue")))

    response = make_request(url)
    if response is None:
        print(f"Failed to get startlist for {tour} - {year}")
        return []

    soup = BeautifulSoup(response, 'html.parser')
    riders = parse_startlist(soup)

    for r in riders:
        r['tour'] = tour
        r['year'] = int(year)

    return riders


def scrape_performance(rider, endpoint, year):
    """Fetch and parse a rider's full season results + physical attributes."""
    print(stylize(f"scrape performance for {rider}", colored.fg("red")))

    url = BASE_URL + endpoint + '/' + str(year)
    response = make_request(url)
    if response is None:
        print(f"Failed to get performance for {rider}")
        return []

    soup = BeautifulSoup(response, 'html.parser')
    return parse_rider_season(soup, rider, year)


def scrape_race(race_ref, general=False):
    """Fetch and parse a single race: results + metadata + optionally rider profiles."""
    url = BASE_URL + race_ref
    response = make_request(url)
    if response is None:
        return None

    soup = BeautifulSoup(response, 'html.parser')

    # Try normal race results first
    subset_df = parse_race_results(soup, race_ref)

    if subset_df is None or len(subset_df) == 0:
        # Try TTT
        subset_df = parse_ttt_results(soup, race_ref)
        if subset_df is None or len(subset_df) == 0:
            print(f"no data for {race_ref}")
            return None

    # Get race metadata
    metadata = parse_race_metadata(soup, race_ref)
    if metadata is None:
        print(f"no metadata for {race_ref}")
        return None

    # Merge results with metadata
    meta_df = pd.DataFrame([metadata])
    new_df = subset_df.merge(meta_df, on='race_ref').sort_values(by='result')
    new_df['name'] = new_df.href.apply(lambda x: x.split('/')[-1])

    try:
        new_df['Date:'] = pd.to_datetime(new_df['Date:'], dayfirst=True)
    except Exception:
        print(f"Date parsing issue for {race_ref}")

    new_df['year'] = new_df['Date:'].apply(lambda x: x.year if pd.notna(x) else year)

    # Optionally scrape rider profiles for weight/height
    if general:
        riders_ls = new_df.name.unique()
        mongo_df = check_birthyear_mongo_db(PRODUCTION_MONGO)
        if mongo_df is not None and len(mongo_df) > 0:
            mongo_df = mongo_df.groupby('name').min().reset_index()
            mongo_df.drop(columns='year', inplace=True, errors='ignore')
            riders_df = pd.DataFrame(riders_ls, columns=['name'])
            merged = riders_df.merge(mongo_df, how='left', on='name')
            to_scrape = merged[merged.height.isna()].name.unique()
        else:
            to_scrape = riders_ls

        if len(to_scrape) > 0:
            general_ls = []
            for rider in tqdm(to_scrape, desc="Scraping rider profiles", leave=False):
                resp = make_request(BASE_URL + 'rider/' + rider)
                if resp:
                    rsoup = BeautifulSoup(resp, 'html.parser')
                    info = parse_rider_info(rsoup)
                    info['name'] = rider
                    general_ls.append(info)
                else:
                    print(f"no profile for {rider}")

            if general_ls:
                general_df = pd.DataFrame(general_ls)
                if mongo_df is not None and len(mongo_df) > 0:
                    merged_profiles = pd.concat([merged, general_df]).drop_duplicates(subset='name', keep='last')
                else:
                    merged_profiles = general_df
                new_df = new_df.merge(merged_profiles[['name', 'weight', 'height']], on='name', how='left', suffixes=('_old', ''))
                # Prefer newly scraped weight/height
                for col in ['weight', 'height']:
                    if f'{col}_old' in new_df.columns:
                        new_df[col] = new_df[col].fillna(new_df[f'{col}_old'])
                        new_df.drop(columns=f'{col}_old', inplace=True)

    return new_df


# ---------------------------------------------------------------------------
# clean_df
# ---------------------------------------------------------------------------

def clean_df(ls):
    """Clean raw performance data: drop empty, map DNF→0, add points."""
    stage_s = list(np.arange(2, 32, 2)) + list(np.arange(32, 48, 4)) + [50]
    stage_s_i = list(np.arange(1, 21, 1))
    stage_s_dict = dict(zip(stage_s_i, stage_s[::-1]))

    df = pd.DataFrame(ls)
    if len(df) == 0:
        return df

    df = df[df['result'] != '']
    df = df[df['date'] != '']

    try:
        df['date'] = pd.to_datetime(df['date'] + '.' + df['year'].astype(str), dayfirst=True)
    except (TypeError, ValueError):
        pass

    df['result'] = df['result'].replace(
        {'DNF': 0, 'DNS': 0, 'OTL': 0, 'DSQ': 0, 'DF': 0, 'NR': 0}
    ).astype('int')
    df['points'] = df['result'].map(stage_s_dict).fillna(0).astype('int')

    print(stylize(f"clean df shape {df.shape}", colored.fg("yellow")))
    return df


# ---------------------------------------------------------------------------
# run_scraper (single race → 23-column DataFrame)
# ---------------------------------------------------------------------------

def run_scraper(race_ref):
    """Scrape a single race and return a 23-column DataFrame ready for DB insert."""
    all_races_df = scrape_race(race_ref, general=True)

    if all_races_df is None or len(all_races_df) == 0:
        return []

    all_races_df['img_url'] = all_races_df['race_ref'].apply(lambda x: "_".join(x.split('/')[1:]) + '.jpg')
    all_races_df['db_ref'] = all_races_df.name + all_races_df.race_ref

    all_races_df.rename(columns={
        'Distance: ': 'distance', 'Parcours type: ': 'parcours_type',
        'ProfileScore: ': 'profile_score', 'Vertical meters:': 'vert_meters',
        'Startlist quality score:': 'startlist_quality', 'Won how: ': 'won_how',
        'Date:': 'date', 'Avg. speed winner:': 'avg_speed_winner',
        'age': 'birth_year',
    }, inplace=True)

    all_races_df = clean_df(all_races_df)
    if len(all_races_df) == 0:
        return []

    for col in ['points', 'profile_score', 'startlist_quality']:
        if col in all_races_df.columns:
            all_races_df[col] = all_races_df[col].astype('float')

    OUTPUT_COLS = ['name', 'year', 'date', 'race_ref', 'race_name', 'result', 'weight',
                   'height', 'birth_year', 'points', 'href', 'arrival', 'team', 'time_spent',
                   'time_to_first', 'distance', 'parcours_type', 'profile_score',
                   'vert_meters', 'startlist_quality', 'won_how', 'img_url', 'db_ref']

    # Ensure all columns exist (fill missing with NaN)
    for col in OUTPUT_COLS:
        if col not in all_races_df.columns:
            all_races_df[col] = np.nan

    all_races_df = all_races_df[OUTPUT_COLS]
    return all_races_df


# ---------------------------------------------------------------------------
# get_races (full tour pipeline)
# ---------------------------------------------------------------------------

def get_races(tours, years, collection_name=None):
    """Full pipeline: startlist → rider seasons → unique new race refs.

    1. scrape_participants(tour, year) for each tour/year
    2. scrape_performance(rider, href, year) for each rider
    3. clean_df() + deduplicate
    4. check_races_mongo_db() → filter out races already in DB
    """
    if collection_name is None:
        collection_name = os.getenv('MONGO_TABULAR_PRODUCTION', 'tabular_production_fixed')

    participants_ls = []
    for y, t in list(itertools.product(years, tours)):
        participants_ls.append(scrape_participants(t, y))

    participants_df = pd.DataFrame(list(itertools.chain(*participants_ls)))
    if len(participants_df) == 0:
        print("No participants found")
        return []

    print(stylize(f"Found {len(participants_df)} riders across {len(tours)} tours", colored.fg("blue")))

    performance_ls = []
    for _, row in tqdm(participants_df.iterrows(), total=len(participants_df), desc="Scraping rider seasons"):
        performance = scrape_performance(row['rider'], row['href'], row['year'])
        performance_ls.append(performance)

    performance_clean = clean_df(list(itertools.chain(*performance_ls)))
    if len(performance_clean) == 0:
        print("No performance data found")
        return []

    performance_clean.drop_duplicates(inplace=True)
    performance_clean['img_url'] = performance_clean['race_ref'].apply(lambda x: "_".join(x.split('/')[1:]) + '.jpg')
    performance_clean['db_ref'] = performance_clean.name + performance_clean.race_ref

    races_to_scrape = check_races_mongo_db(performance_clean, 'race_ref', collection_name)
    print(stylize(f"Unique races to scrape: {len(set(races_to_scrape))}", colored.fg("yellow")))

    return races_to_scrape


# ---------------------------------------------------------------------------
# scrape_and_insert (shared execution loop)
# ---------------------------------------------------------------------------

def scrape_and_insert(races_to_scrape, collection_name, dry_run=False):
    """Scrape races, normalize, validate, dedup, and insert only if clean.

    Races with validation warnings are held to scrape_review.csv.
    """
    from cycling_manager.scraper.validation import normalize_scraped_data, validate_and_report
    from cycling_manager.scraper.db_checks import dedup_against_db, check_image_sync

    if dry_run:
        print(stylize("DRY RUN MODE — will NOT insert into MongoDB", colored.fg("yellow")))

    all_scraped = []
    all_inserted = []
    held_for_review = []
    import time

    for r in tqdm(races_to_scrape, desc="Scraping races"):
        merged = run_scraper(r)

        if isinstance(merged, pd.DataFrame) and len(merged) > 0:
            merged = normalize_scraped_data(merged)
            all_scraped.append(merged)

            report = validate_and_report(merged, verbose=False)

            if dry_run:
                status = "WARN" if report['warnings'] else "OK"
                print(stylize(f"[dry-run] {status} {r} — {merged.shape[0]} records", colored.fg("yellow" if report['warnings'] else "green")))
                continue

            if report['warnings']:
                warning_cols = [w['column'] for w in report['warnings']]
                print(stylize(f"HELD {r} — warnings on {warning_cols}", colored.fg("red")))
                merged['_held_reason'] = str(warning_cols)
                held_for_review.append(merged)
            else:
                merged, _ = dedup_against_db(merged, collection_name=collection_name)
                if len(merged) > 0:
                    client = pymongo.MongoClient("mongodb://mongo_admin:mongo_admin@localhost:27017")
                    db = client.cycling_db
                    collection = db[collection_name]
                    collection.insert_many(merged.to_dict('records'))
                    all_inserted.append(merged)
                    print(stylize(f"inserted {merged.shape[0]} records for {r}", colored.fg("green")))
                    time.sleep(3)
        else:
            print(f'no data for {r}')

    # Session summary
    print(f"\n{'='*60}")
    print(f"SCRAPE SESSION SUMMARY")
    print(f"{'='*60}")
    print(f"  Races scraped:  {len(all_scraped)}")
    print(f"  Races inserted: {len(all_inserted)}")
    print(f"  Races held:     {len(held_for_review)}")

    if all_scraped:
        all_df = pd.concat(all_scraped, ignore_index=True)
        print(f"  Total records:  {len(all_df)}")
        validate_and_report(all_df, verbose=True)
        sync_report = check_image_sync(all_df)
        if sync_report['missing_both']:
            print(f"\nTo scrape missing images, run:")
            print(f"  python -m cycling_manager.scraper.scraper_img")

    if held_for_review:
        review_df = pd.concat(held_for_review, ignore_index=True)
        review_path = 'scrape_review.csv'
        review_df.to_csv(review_path, index=False)
        print(stylize(f"\n{len(review_df)} records held → {review_path}", colored.fg("red")))
    else:
        print("\n  All races passed validation.")

    return all_scraped


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Scrape race data from ProcyclingStats',
        epilog="""
Examples:
  python -m cycling_manager.scraper.scraper_new --tour vuelta-a-espana --year 2025 --dry-run
  python -m cycling_manager.scraper.scraper_new --tour vuelta-a-espana --year 2025
  python -m cycling_manager.scraper.scraper_new --race race/paris-roubaix/2026/result
  python -m cycling_manager.scraper.scraper_new --from-csv races.csv
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--tour', type=str, help='Tour name (e.g. vuelta-a-espana)')
    mode.add_argument('--race', type=str, help='Single race ref')
    mode.add_argument('--from-csv', type=str, help='CSV with race_ref column')

    parser.add_argument('--year', type=int, default=2025)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--collection', type=str, default=None)

    args = parser.parse_args()
    collection_name = args.collection or os.getenv('MONGO_TABULAR_PRODUCTION', 'tabular_production_fixed')

    try:
        if args.tour:
            print(f"\n{'='*60}")
            print(f"SCRAPING TOUR: {args.tour} {args.year}")
            print(f"Collection: {collection_name}")
            print(f"{'='*60}\n")
            races = get_races([args.tour], [args.year], collection_name=collection_name)
            if races:
                scrape_and_insert(races, collection_name, dry_run=args.dry_run)
            else:
                print("No new races to scrape.")

        elif args.race:
            print(f"\nScraping single race: {args.race}")
            scrape_and_insert([args.race], collection_name, dry_run=args.dry_run)

        elif args.from_csv:
            print(f"\nLoading from: {args.from_csv}")
            csv_df = pd.read_csv(args.from_csv)
            if 'race_ref' in csv_df.columns:
                race_list = csv_df['race_ref'].unique().tolist()
            else:
                perf = clean_df(csv_df)
                race_list = check_races_mongo_db(perf, 'race_ref', collection_name)
            scrape_and_insert(race_list, collection_name, dry_run=args.dry_run)

    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        if 'SESSION' in dir():
            SESSION.close()
