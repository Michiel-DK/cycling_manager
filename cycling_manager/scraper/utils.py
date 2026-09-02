import time
import cloudscraper

# Create a cloudscraper session that handles Cloudflare JS challenges.
# ProcyclingStats added Cloudflare protection ~late 2025; plain requests get 403.

def get_session():
    scraper = cloudscraper.create_scraper(
        browser={'browser': 'chrome', 'platform': 'windows', 'mobile': False}
    )
    return scraper

# Global session object
SESSION = get_session()

def make_request(url, delay=0.5, timeout=30):
    """Make an HTTP request with Cloudflare bypass, delay, and error handling."""
    time.sleep(delay)
    try:
        response = SESSION.get(url, timeout=timeout)
        response.raise_for_status()
        return response.content
    except Exception as e:
        print(f"Request error for {url}: {e}")
        return None