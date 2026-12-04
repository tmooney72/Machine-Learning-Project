"""Feature engineering for the structured columns, text descriptions, and level-1 meta-features."""

import html
import math
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVR

HTML_TAGS = [
    "br", "b", "i", "p", "div", "span", "strong", "em",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "a", "hr",
]
HTML_TAG_RE = re.compile(r"</?(?:" + "|".join(HTML_TAGS) + r")\b[^>]*>", re.IGNORECASE)

# Seattle landmark locations (lat, lon)
SEATTLE_LANDMARKS = {
    "pike_place": (47.6097, -122.3422),
    "space_needle": (47.6205, -122.3493),
    "slu_amazon": (47.6256, -122.3344),
    "uw": (47.6553, -122.3035),
    "stadiums": (47.5952, -122.3316),
    "seatac": (47.4502, -122.3088),
    "ballard": (47.6687, -122.3842),
    "capitol_hill": (47.6253, -122.3222),
    "alki_beach": (47.5812, -122.4114),
    "green_lake": (47.6805, -122.3284),
    "queen_anne": (47.6323, -122.3569),
    "lake_union": (47.6380, -122.3335),
}

WORD_NUMS = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0,
    "fourteen": 14.0, "fifteen": 15.0, "sixteen": 16.0,
    "single": 1.0, "double": 2.0, "half": 0.5,
}

NUMBER_WORDS = [
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
]

# matches a number ("3", "2.5"), range ("6-8"), or word ("three")
NUM_TOKEN = r"(?:\d+(?:\.\d+)?(?:\s*[-–to]+\s*\d+(?:\.\d+)?)?|" + "|".join(NUMBER_WORDS) + ")"

# patterns to pull counts/sizes out of listing text
BEDROOM_WORDS = ["bed room", "bed rooms", "bedroom", "bedrooms", "bdrm", "bdrms", "bdr", "bdrs", "br", "brs", "bd", "bds"]
BATH_WORDS = ["bath room", "bath rooms", "bathroom", "bathrooms", "bath", "baths", "ba"]
BED_ADJECTIVES = ["comfortable", "comfy", "cozy", "plush", "new", "large", "separate", "spacious"]
BED_SIZES = ["king", "queen", "full", "double", "twin", "single", "bunk", "sofa", "murphy", "day"]
GUEST_PREFIXES = ["sleeps", "accommodates", "hosts", "fits", "for up to", "up to"]
GUEST_NOUNS = ["guest", "guests", "people", "person", "persons", "adult", "adults", "traveler", "travelers"]

def _or(words):
    return "|".join(w.replace(" ", r"\s+") for w in words)

def _phrases_regex(phrases):
    # match any word or phrase in the list as a whole word (case-insensitive)
    parts = [re.escape(p).replace(r"\ ", r"\s+") for p in phrases]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)

RE_BEDROOM = re.compile(rf"\b({NUM_TOKEN})\s*-?\s*(?:{_or(BEDROOM_WORDS)})\b", re.IGNORECASE)
RE_BED_BATH_PAIR = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:bed|bd|br|b)\s*[/,&+]\s*(\d+(?:\.\d+)?)\s*(?:bath|ba|b)\b", re.IGNORECASE)
RE_BED_NO_ROOM_PAIR = re.compile(r"\b(\d+)\s*-?\s*beds?\s*(?:,|/|and|&|\+)\s*(\d+(?:\.\d+)?)\s*-?\s*baths?\b", re.IGNORECASE)
RE_BATH = re.compile(rf"\b({NUM_TOKEN})\s*-?\s*(?:full\s+)?(?:{_or(BATH_WORDS)})\b", re.IGNORECASE)
RE_BATH_PLUS_HALF = re.compile(r"\b(\d+|one|two|three|four|five|six)\s*(?:full\s+)?baths?\s*(?:\+|and|&)\s*(?:a\s+|1\s+)?half\b", re.IGNORECASE)
RE_ONE_HALF_BATH = re.compile(r"\b(one|two|three|four|five|1|2|3|4|5)\s+and\s+a\s+half\s+baths?\b", re.IGNORECASE)
RE_GUESTS = re.compile(
    rf"\b(?:{_or(GUEST_PREFIXES)})\s+(\d+)\+?\b|\b(\d+)\+?\s*(?:{_or(GUEST_NOUNS)})\b",
    re.IGNORECASE,
)
RE_BEDS_COUNT = re.compile(
    rf"\b({NUM_TOKEN})\s*(?:{_or(BED_ADJECTIVES)})?\s*(?:{_or(BED_SIZES)})?\s*beds?\b",
    re.IGNORECASE,
)
RE_SQFT = re.compile(
    r"\b(\d{1,2},?\d{3}|\d{3,5})\s*(?:\+?\s*)?(?:sq\.?\s*ft\.?|sqft|sf|square\s*feet|square\s*foot)\b",
    re.IGNORECASE,
)
RE_UNITS = re.compile(r"\b(\d+|two|three|four|five|six)\s+(?:separate\s+)?(?:hotel\s+)?(?:kitchen)?(?:units?|suites?)\b", re.IGNORECASE)
RE_STORIES = re.compile(r"\b(\d+|two|three|four)\s*-?\s*(?:story|stories|level|levels|floors?)\b", re.IGNORECASE)
RE_DOLLAR_NIGHT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(?:/|\s*per\s*)?\s*(?:night|nt|day)?", re.IGNORECASE)
RE_UNIT_NUM_TITLE = re.compile(
    r"(?:#\s*\d+|\(\s*[A-Za-z]{0,3}\s*\d+[A-Za-z]?\s*\)|\b(?:unit|apt|suite|rm|room)\s*#?\s*\d+|\b\d{3,4}(?:-\d+|\.\d+)?\b)",
    re.IGNORECASE,
)
RE_CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
RE_WALK_SCORE = re.compile(r"walk(?:ability|ing)?\s*score\s*(?:of\s*|:|,|\s)*(\d{2,3})", re.IGNORECASE)

# keyword lists checked against each listing's text
KW_WORDS = {
    # room type keywords
    "kw_private_room": ["private room", "private bedroom", "private suite in", "own room", "own bedroom"],
    "kw_shared_room": ["shared room", "shared bedroom", "dorm", "bunk in", "hostel"],
    "kw_shared_space": [
        "shared bath", "shared bathroom", "shared kitchen", "shared living", "shared common",
        "shared space", "shared home", "shared house", "shared apt", "shared apartment",
        "shared entrance", "shared access", "roommate", "roommates", "housemate", "housemates",
        "homestay", "share the kitchen", "share the bath", "share the bathroom", "share the living",
    ],
    "kw_studio": ["studio"],
    "kw_entire": [
        "entire", "whole house", "whole home", "whole apt", "whole apartment",
        "whole condo", "whole place", "whole unit", "whole townhome", "whole townhouse",
    ],
    "kw_room_in": ["room in", "bedroom in", "single room", "master room", "cozy room"],
    "kw_shared_bath": [
        "shared bath", "shared bathroom", "bath is shared", "bathroom is shared",
        "share a bath", "share a bathroom", "share the bath", "share the bathroom",
        "share bath", "share bathroom", "share bathrooms",
    ],
    "kw_private_bath": ["private bath", "private bathroom", "own bath", "own bathroom", "en-suite", "en suite", "ensuite"],
    "kw_private_entrance": [
        "private entrance", "private entry", "private access",
        "separate entrance", "separate entry",
    ],
    # property type keywords
    "kw_house": ["house", "home", "craftsman", "bungalow", "colonial", "farmhouse", "ranch", "residence"],
    "kw_townhouse": ["townhouse", "town house", "townhome", "town home"],
    "kw_condo": ["condo", "condominium", "loft", "penthouse"],
    "kw_apartment": ["apartment", "apt", "flat"],
    "kw_cottage_adu": [
        "cottage", "tiny house", "tinyhouse", "tiny home", "tinyhome", "tiny guesthouse",
        "guest house", "guesthouse", "guest suite", "guestsuite",
        "mother-in-law", "mother in law", "in-law", "in law",
        "mil unit", "adu", "dadu", "backyard cottage", "backyard studio", "backyard home",
        "carriage house", "cabin", "treehouse",
    ],
    "kw_basement": ["basement", "lower level", "garden level", "ground floor", "daylight basement"],
    "kw_hotel": ["hotel", "aparthotel", "boutique hotel", "motel", "inn", "resort"],
    "kw_suite": ["suite", "suites"],
    "kw_boat": ["yacht", "houseboat", "floating home", "boat", "sailboat", "vessel"],
    "kw_duplex": ["duplex", "triplex"],
    # quality / vibe keywords
    "kw_luxury": [
        "luxury", "luxurious", "upscale", "high-end", "high end", "designer", "exclusive",
        "executive", "penthouse", "villa", "mansion", "estate", "glamour", "glamorous",
        "premier", "refined", "gourmet", "chef kitchen", "chefs kitchen", "chef's kitchen",
        "spa-like", "spa like",
    ],
    "kw_modern_new": [
        "modern", "newly remodeled", "newly renovated", "newly built", "newly updated",
        "brand new", "renovated", "remodeled", "contemporary", "stylish",
    ],
    "kw_cozy_budget": [
        "cozy", "tiny", "budget", "affordable", "cheap", "simple", "basic", "modest",
        "economical", "no frills",
    ],
    "kw_longterm_text": [
        "monthly", "long-term", "long term", "longterm", "30 day", "30 days", "30+ day", "30+ days",
        "intern", "interns", "student", "students", "professional", "professionals",
        "corporate housing", "furnished finder",
    ],
    "kw_family_group": [
        "family", "families", "group", "groups", "reunion", "large group",
        "pack n play", "pack 'n' play", "pack & play",
        "crib", "high chair", "kid friendly", "kids friendly",
    ],
    "kw_couple_solo": [
        "solo traveler", "single traveler", "single person", "for a couple",
        "couple", "couples", "business traveler", "female only", "women only",
    ],
    # bed types
    "kw_bed_king": ["king", "king bed", "king size bed", "kingsuite", "california king", "cal king"],
    "kw_bed_queen": ["queen", "queen bed", "queen size bed", "queenbed"],
    "kw_bed_full": [
        "full bed", "full size bed", "full mattress", "full size mattress",
        "double bed", "double size bed", "double mattress", "double size mattress",
    ],
    "kw_bed_twin_bunk": ["twin", "bunk", "bunkbed", "trundle"],
    "kw_bed_sofa": [
        "sofa bed", "sofabed", "sleeper sofa", "pull-out", "pull out", "pullout",
        "futon", "day bed", "daybed", "murphy bed", "air mattress",
    ],
    # amenities
    "kw_ac": ["a/c", "a.c.", "ac", "air conditioning", "air conditioned", "central air", "mini-split", "mini split", "minisplit"],
    "kw_hottub": ["hot tub", "hottub", "jacuzzi", "spa tub", "jetted tub"],
    "kw_sauna": ["sauna"],
    # swimming pool (ignore "pool table" and "pool hall")
    "kw_pool": re.compile(r"\b(?:swimming\s+)?pool\b(?!\s+table|\s+hall)", re.IGNORECASE),
    "kw_gym": ["gym", "fitness center", "workout room", "peloton"],
    "kw_view": ["view", "views", "skyline", "panoramic", "sunset", "mountain view", "city view", "space needle view"],
    "kw_waterfront": [
        "waterfront", "lakefront", "beachfront", "bay view", "water view", "puget sound",
        "lake union", "lake washington", "alki beach", "elliott bay", "portage bay",
    ],
    "kw_rooftop": ["rooftop", "roof top", "roof deck"],
    "kw_outdoor": [
        "deck", "patio", "balcony", "yard", "fenced", "backyard", "garden",
        "fire pit", "firepit", "bbq", "grill", "outdoor seating", "outdoor dining", "outdoor space",
    ],
    "kw_parking": ["parking", "garage", "driveway", "carport", "ev charger", "tesla"],
    "kw_free_parking": [
        "free parking", "free street parking", "free driveway parking",
        "free on-site parking", "free on site parking", "free private parking",
        "dedicated parking", "private garage",
    ],
    "kw_garage": ["garage"],
    "kw_ev_charger": ["ev charger", "electric car", "level 2 charger", "tesla charger"],
    "kw_full_kitchen": [
        "full kitchen", "fully equipped kitchen", "chef kitchen", "chefs kitchen", "chef's kitchen",
        "gourmet kitchen", "stocked kitchen", "modern kitchen",
    ],
    "kw_kitchenette": ["kitchenette", "mini-fridge", "mini fridge", "minifridge", "no kitchen", "hot plate"],
    "kw_laundry": ["washer", "dryer", "laundry", "w/d", "in-unit laundry", "in unit laundry"],
    "kw_fireplace": ["fireplace"],
    "kw_elevator": ["elevator"],
    "kw_concierge": [
        "concierge", "doorman", "24/7 front desk", "24/7 security", "24/7 reception", "front desk",
    ],
    "kw_breakfast": ["breakfast"],
    "kw_pets_ok": [
        "pet-friendly", "pet friendly", "petfriendly",
        "pet ok", "pets ok", "pet okay", "pets okay", "pet welcome", "pets welcome", "pet allowed", "pets allowed",
        "dog ok", "dogs ok", "dog welcome", "dogs welcome", "dog friendly", "dogs friendly",
    ],
    "kw_no_pets": ["no pets"],
    "kw_games": ["game room", "gameroom", "billiards", "pool table", "ping pong", "arcade", "foosball", "home theater", "movie room"],
    "kw_workspace": [
        "workspace", "work desk", "dedicated desk", "fiber wifi", "fiber internet",
        "high-speed wifi", "high speed wifi", "high-speed internet", "high speed internet",
    ],
    "kw_events": [
        "world cup", "fifa", "lumen field", "t-mobile park", "t mobile park", "climate pledge",
        "stadium", "stadiums", "cruise ship", "cruise terminal", "convention center",
        "pike place", "space needle",
    ],
    "kw_transit": ["light rail", "link station", "bus stop", "walk score", "walkable", "transit"],
    "kw_not_hosting": ["not hosting", "currently not", "temporarily closed"],
    "kw_no_cleaning_fee": ["no cleaning fee", "no hidden"],
}

KW_PATTERNS = {
    name: (val if isinstance(val, re.Pattern) else _phrases_regex(val))
    for name, val in KW_WORDS.items()
}

TITLE_KW_SUBSET = [
    "kw_private_room",
    "kw_shared_room",
    "kw_shared_space",
    "kw_studio",
    "kw_entire",
    "kw_room_in",
    "kw_house",
    "kw_townhouse",
    "kw_condo",
    "kw_apartment",
    "kw_cottage_adu",
    "kw_hotel",
    "kw_suite",
    "kw_boat",
    "kw_luxury",
    "kw_cozy_budget",
    "kw_ac",
    "kw_hottub",
    "kw_view",
    "kw_waterfront",
    "kw_rooftop",
    "kw_parking",
    "kw_breakfast",
    "kw_bed_king",
    "kw_longterm_text",
]

def clean_html(text):
    # strip HTML tags without breaking things like "<10 min"
    s = html.unescape(text)
    s = HTML_TAG_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def split_title_description(raw_line):
    if " . " in raw_line:
        raw_title, raw_desc = raw_line.split(" . ", 1)
    elif raw_line.endswith(" ."):
        raw_title, raw_desc = raw_line[:-2], ""
    else:
        raw_title, raw_desc = raw_line, ""
    return clean_html(raw_title), clean_html(raw_desc)

def _parse_num_token(tok):
    s = tok.strip().lower()
    if s in WORD_NUMS:
        return WORD_NUMS[s]
    parts = re.split(r"\s*[-–]\s*|\s+to\s+", s)
    vals = []
    for p in parts:
        p = p.strip()
        if p in WORD_NUMS:
            vals.append(WORD_NUMS[p])
        else:
            try:
                vals.append(float(p))
            except ValueError:
                pass
    if not vals:
        return np.nan
    return float(np.mean(vals))

def _extract_bedrooms(text):
    vals = []
    for m in RE_BEDROOM.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0 <= v <= 16:
            vals.append(v)
    for m in RE_BED_BATH_PAIR.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0 <= v <= 16:
            vals.append(v)
    for m in RE_BED_NO_ROOM_PAIR.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0 <= v <= 16:
            vals.append(v)
    return float(max(vals)) if vals else np.nan

def _extract_baths(text):
    vals = []
    for m in RE_BATH_PLUS_HALF.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0 <= v <= 12:
            vals.append(v + 0.5)
    for m in RE_ONE_HALF_BATH.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0 <= v <= 12:
            vals.append(v + 0.5)
    for m in RE_BED_BATH_PAIR.finditer(text):
        v = _parse_num_token(m.group(2))
        if not np.isnan(v) and 0.5 <= v <= 12:
            vals.append(v)
    for m in RE_BED_NO_ROOM_PAIR.finditer(text):
        v = _parse_num_token(m.group(2))
        if not np.isnan(v) and 0.5 <= v <= 12:
            vals.append(v)
    for m in RE_BATH.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 0.5 <= v <= 12:
            vals.append(v)
    return float(max(vals)) if vals else np.nan

def _extract_guests(text):
    vals = []
    for m in RE_GUESTS.finditer(text):
        tok = m.group(1) or m.group(2)
        if tok:
            v = _parse_num_token(tok)
            if not np.isnan(v) and 1 <= v <= 30:
                vals.append(v)
    return float(max(vals)) if vals else np.nan

def _extract_beds(text):
    vals = []
    for m in RE_BEDS_COUNT.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 1 <= v <= 20:
            vals.append(v)
    return float(max(vals)) if vals else np.nan

def _extract_sqft(text):
    vals = []
    for m in RE_SQFT.finditer(text):
        raw = m.group(1).replace(",", "")
        try:
            v = float(raw)
            if 80 <= v <= 15000:
                vals.append(v)
        except ValueError:
            pass
    return float(max(vals)) if vals else np.nan

def _extract_units(text):
    vals = []
    for m in RE_UNITS.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 2 <= v <= 20:
            vals.append(v)
    return float(max(vals)) if vals else 1.0

def _extract_stories(text):
    vals = []
    for m in RE_STORIES.finditer(text):
        v = _parse_num_token(m.group(1))
        if not np.isnan(v) and 1 <= v <= 6:
            vals.append(v)
    return float(max(vals)) if vals else np.nan

def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = math.radians(lat2)
    lon2_r = math.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * math.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def build_structured_features(X_df):
    out = X_df.copy()

    # clip bogus huge maximum_nights values
    max_n = out["maximum_nights"].to_numpy(dtype=np.float64)
    out["max_nights_is_huge"] = (max_n > 1125).astype(np.float64)
    out["maximum_nights"] = np.clip(max_n, 0.0, 1125.0)
    out["log_maximum_nights"] = np.log1p(np.clip(max_n, 0.0, 3650.0))

    # short-term vs 28/30+ night rentals
    min_n = out["minimum_nights"].to_numpy(dtype=np.float64)
    out["min_nights_is_nan"] = np.isnan(min_n).astype(np.float64)
    out["log_minimum_nights"] = np.log1p(np.clip(min_n, 0.0, 365.0))
    out["min_nights_eq1"] = (min_n == 1).astype(np.float64)
    out["min_nights_eq2"] = (min_n == 2).astype(np.float64)
    out["min_nights_ge7"] = (min_n >= 7).astype(np.float64)
    out["min_nights_ge28"] = (min_n >= 28).astype(np.float64)
    out["min_nights_ge30"] = (min_n >= 30).astype(np.float64)
    out["min_nights_ge60"] = (min_n >= 60).astype(np.float64)
    out["min_nights_ge90"] = (min_n >= 90).astype(np.float64)
    out["min_to_max_nights_ratio"] = np.clip(min_n, 0.0, 365.0) / (
        np.clip(max_n, 1.0, 1125.0) + 1e-5
    )

    # distances to landmarks
    lat = out["latitude"].to_numpy(dtype=np.float64)
    lon = out["longitude"].to_numpy(dtype=np.float64)
    dist_cols = []
    for name, (l_lat, l_lon) in SEATTLE_LANDMARKS.items():
        d = _haversine_km(lat, lon, l_lat, l_lon)
        out[f"dist_{name}_km"] = d
        dist_cols.append(d)
    out["dist_min_landmark_km"] = np.min(np.vstack(dist_cols), axis=0)
    # rotated lat/lon and angle from downtown
    dlat_dt = lat - 47.6097
    dlon_dt = (lon - (-122.3422)) * math.cos(math.radians(47.6097))
    out["geo_rot45_a"] = dlat_dt + dlon_dt
    out["geo_rot45_b"] = dlat_dt - dlon_dt
    out["geo_angle_dt"] = np.arctan2(dlat_dt, dlon_dt)

    # availability ratios
    a30 = out["availability_30"].to_numpy(dtype=np.float64)
    a60 = out["availability_60"].to_numpy(dtype=np.float64)
    a90 = out["availability_90"].to_numpy(dtype=np.float64)
    a365 = out["availability_365"].to_numpy(dtype=np.float64)
    out["avail_rate_30"] = a30 / 30.0
    out["avail_rate_60"] = a60 / 60.0
    out["avail_rate_90"] = a90 / 90.0
    out["avail_rate_365"] = a365 / 365.0
    out["avail_diff_60_30"] = a60 - a30
    out["avail_diff_90_60"] = a90 - a60
    out["avail_diff_365_90"] = a365 - a90
    out["avail_pressure_30_90"] = (a30 / 30.0) - (a90 / 90.0)
    out["avail_pressure_90_365"] = (a90 / 90.0) - (a365 / 365.0)
    out["avail_30_is_zero"] = (a30 == 0).astype(np.float64)
    out["avail_365_is_zero"] = (a365 == 0).astype(np.float64)
    out["avail_365_is_full"] = (a365 >= 350).astype(np.float64)

    # review stats and scores
    nrev = out["number_of_reviews"].to_numpy(dtype=np.float64)
    nrev_ltm = out["number_of_reviews_ltm"].to_numpy(dtype=np.float64)
    nrev_l30 = out["number_of_reviews_l30d"].to_numpy(dtype=np.float64)
    rpm = out["reviews_per_month"].to_numpy(dtype=np.float64)
    d_first = out["days_since_first_review"].to_numpy(dtype=np.float64)
    d_last = out["days_since_last_review"].to_numpy(dtype=np.float64)

    out["has_no_reviews"] = (nrev == 0).astype(np.float64)
    out["review_scores_missing"] = out["review_scores_rating"].isna().astype(np.float64)
    out["log_number_of_reviews"] = np.log1p(np.clip(nrev, 0.0, None))
    out["log_number_of_reviews_ltm"] = np.log1p(np.clip(nrev_ltm, 0.0, None))
    out["log_number_of_reviews_l30d"] = np.log1p(np.clip(nrev_l30, 0.0, None))
    out["log_reviews_per_month"] = np.log1p(np.clip(rpm, 0.0, None))
    out["ltm_review_share"] = nrev_ltm / (nrev + 1.0)
    out["l30d_review_share"] = nrev_l30 / (nrev_ltm + 1.0)
    out["log_days_first_review"] = np.log1p(np.clip(d_first, 0.0, None))
    out["log_days_last_review"] = np.log1p(np.clip(d_last, 0.0, None))
    out["review_span_days"] = d_first - d_last
    out["review_inactive_180d"] = (d_last > 180).astype(np.float64)
    out["review_inactive_365d"] = (d_last > 365).astype(np.float64)
    out["reviews_per_active_year"] = nrev / ((np.clip(d_first, 0.0, None) / 365.25) + 0.25)

    score_cols = [
        "review_scores_rating",
        "review_scores_accuracy",
        "review_scores_cleanliness",
        "review_scores_checkin",
        "review_scores_communication",
        "review_scores_location",
        "review_scores_value",
    ]
    scores_df = out[score_cols]
    out["review_score_mean"] = scores_df.mean(axis=1)
    out["review_score_std"] = scores_df.std(axis=1, ddof=0)
    out["review_score_min"] = scores_df.min(axis=1)
    # rating vs value ratios
    out["score_clean_minus_value"] = out["review_scores_cleanliness"] - out["review_scores_value"]
    out["score_rating_minus_value"] = out["review_scores_rating"] - out["review_scores_value"]
    out["score_loc_minus_value"] = out["review_scores_location"] - out["review_scores_value"]
    out["score_clean_minus_loc"] = out["review_scores_cleanliness"] - out["review_scores_location"]

    # host listing counts
    hlc = out["host_listings_count"].to_numpy(dtype=np.float64)
    chlc = out["calculated_host_listings_count"].to_numpy(dtype=np.float64)
    out["log_host_listings_count"] = np.log1p(np.clip(hlc, 0.0, None))
    out["log_calc_host_listings_count"] = np.log1p(np.clip(chlc, 0.0, None))
    out["host_local_ratio"] = chlc / (hlc + 1e-5)
    out["log_host_nonlocal_listings"] = np.log1p(np.clip(hlc - chlc, 0.0, None))
    out["host_is_single"] = (hlc == 1).astype(np.float64)
    out["host_is_multi"] = (chlc >= 2).astype(np.float64)
    out["host_is_pro_10"] = (chlc >= 10).astype(np.float64)
    out["host_is_chain_100"] = (hlc >= 100).astype(np.float64)

    # turn one-hot neighbourhood columns back into one id
    nbhd_cols = [c for c in X_df.columns if c.startswith("neighbourhood_group_cleansed=")]
    nbhd_mat = X_df[nbhd_cols].to_numpy(dtype=np.float64)
    nbhd_id = np.where(nbhd_mat.sum(axis=1) > 0, np.argmax(nbhd_mat, axis=1), len(nbhd_cols))
    out["neighbourhood_id"] = nbhd_id.astype(np.float64)

    # count missing values
    out["raw_x_nan_count"] = X_df.isna().sum(axis=1).astype(np.float64)

    return out

def extract_text_features(raw_texts):
    titles = []
    descs = []
    rows = []

    for raw in raw_texts:
        title, desc = split_title_description(raw)
        titles.append(title)
        descs.append(desc)
        full = f"{title} {desc}".strip()

        f = {}

        # basic text lengths and counts
        f["txt_br_count"] = float(len(re.findall(r"<br\s*/?>", raw, flags=re.I)))
        f["txt_title_len"] = float(len(title))
        f["txt_desc_len"] = float(len(desc))
        f["txt_full_len"] = float(len(full))
        f["txt_log_desc_len"] = math.log1p(len(desc))
        f["txt_desc_empty"] = 1.0 if len(desc) < 5 else 0.0
        title_words = title.split()
        desc_words = desc.split()
        f["txt_title_words"] = float(len(title_words))
        f["txt_desc_words"] = float(len(desc_words))
        f["txt_title_upper_ratio"] = (
            sum(1 for c in title if c.isupper()) / max(len(title), 1)
        )
        f["txt_title_exclam"] = float(title.count("!"))
        f["txt_title_pipe"] = float(title.count("|") + title.count("•") + title.count("/"))
        f["txt_non_ascii_cnt"] = float(sum(1 for c in full if ord(c) > 127))
        f["txt_has_cjk"] = 1.0 if RE_CJK.search(full) else 0.0
        f["txt_has_unit_num_title"] = 1.0 if RE_UNIT_NUM_TITLE.search(title) else 0.0
        f["txt_title_digit_cnt"] = float(sum(1 for c in title if c.isdigit()))

        # walk score
        ws_m = RE_WALK_SCORE.search(full)
        f["txt_walk_score"] = float(ws_m.group(1)) if ws_m and 10 <= float(ws_m.group(1)) <= 100 else np.nan

        # dollar amounts mentioned
        dm = RE_DOLLAR_NIGHT.findall(full)
        if dm:
            vals = []
            for tok in dm:
                try:
                    v = float(tok.replace(",", ""))
                    if 15 <= v <= 5000:
                        vals.append(v)
                except ValueError:
                    pass
            f["txt_has_dollar"] = 1.0
            f["txt_dollar_min"] = float(min(vals)) if vals else np.nan
        else:
            f["txt_has_dollar"] = 0.0
            f["txt_dollar_min"] = np.nan

        # bedrooms, baths, guests, beds, sqft
        br_t = _extract_bedrooms(title)
        br_d = _extract_bedrooms(desc)
        ba_t = _extract_baths(title)
        ba_d = _extract_baths(desc)
        g_t = _extract_guests(title)
        g_d = _extract_guests(desc)
        beds_t = _extract_beds(title)
        beds_d = _extract_beds(desc)
        sqft = _extract_sqft(full)
        units_t = _extract_units(title)
        units_f = _extract_units(full)
        stories = _extract_stories(full)

        # keyword flags
        for kw_name, pat in KW_PATTERNS.items():
            f[kw_name] = 1.0 if pat.search(full) else 0.0
        # title-only keyword flags
        for kw_name in TITLE_KW_SUBSET:
            f[f"t_{kw_name}"] = 1.0 if KW_PATTERNS[kw_name].search(title) else 0.0

        # pick best size numbers (prefer title, fall back to description)
        is_studio_flag = f["kw_studio"] == 1.0 or f["t_kw_studio"] == 1.0
        is_priv_room_flag = (
            f["kw_private_room"] == 1.0
            or f["t_kw_private_room"] == 1.0
            or f["kw_shared_room"] == 1.0
            or f["t_kw_room_in"] == 1.0
        )

        if not np.isnan(br_t):
            br_best = br_t
        elif not np.isnan(br_d):
            br_best = br_d
        elif is_studio_flag:
            br_best = 0.0
        elif is_priv_room_flag:
            br_best = 0.5  # separate private room from entire 1BR
        else:
            br_best = np.nan

        # if it is just a private room in a bigger house, treat it as 1 bedroom
        if is_priv_room_flag and f["kw_shared_space"] == 1.0 and (not np.isnan(br_best) and br_best >= 2.0):
            br_best_effective = 0.5
        else:
            br_best_effective = br_best

        ba_best = ba_t if not np.isnan(ba_t) else ba_d
        g_best = g_t if not np.isnan(g_t) else g_d
        beds_best = beds_t if not np.isnan(beds_t) else beds_d

        # count bed types
        bed_types_cnt = (
            f["kw_bed_king"]
            + f["kw_bed_queen"]
            + f["kw_bed_full"]
            + f["kw_bed_twin_bunk"]
            + f["kw_bed_sofa"]
        )
        f["txt_bed_types_cnt"] = bed_types_cnt
        f["txt_bedrooms_title"] = br_t
        f["txt_bedrooms_desc"] = br_d
        f["txt_bedrooms_best"] = br_best
        f["txt_bedrooms_eff"] = br_best_effective
        f["txt_bedrooms_found"] = 0.0 if np.isnan(br_best) else 1.0
        f["txt_log_bedrooms_eff"] = np.log1p(br_best_effective) if not np.isnan(br_best_effective) else np.nan

        f["txt_baths_title"] = ba_t
        f["txt_baths_best"] = ba_best
        f["txt_baths_found"] = 0.0 if np.isnan(ba_best) else 1.0

        f["txt_guests_best"] = g_best
        f["txt_guests_found"] = 0.0 if np.isnan(g_best) else 1.0
        f["txt_log_guests"] = np.log1p(g_best) if not np.isnan(g_best) else np.nan

        f["txt_beds_best"] = beds_best
        f["txt_sqft"] = sqft
        f["txt_log_sqft"] = np.log1p(sqft) if not np.isnan(sqft) else np.nan
        f["txt_sqft_found"] = 0.0 if np.isnan(sqft) else 1.0

        f["txt_units_title"] = units_t
        f["txt_units_full"] = units_f
        f["txt_multi_unit_listing"] = 1.0 if units_t >= 2.0 or units_f >= 2.0 else 0.0
        f["txt_stories"] = stories

        # rough room type: 0=room, 1=studio, 2=hotel, 3=apt/condo, 4=house, 5=other
        if f["kw_shared_room"] == 1.0 or (is_priv_room_flag and f["kw_entire"] == 0.0):
            rt_cat = 0.0
        elif f["kw_shared_space"] == 1.0 and f["kw_entire"] == 0.0:
            rt_cat = 0.0
        elif is_studio_flag and (np.isnan(br_best_effective) or br_best_effective <= 0.5):
            rt_cat = 1.0
        elif f["kw_hotel"] == 1.0:
            rt_cat = 2.0
        elif f["kw_house"] == 1.0 or f["kw_townhouse"] == 1.0 or f["kw_boat"] == 1.0:
            rt_cat = 4.0
        elif f["kw_condo"] == 1.0 or f["kw_apartment"] == 1.0 or f["kw_cottage_adu"] == 1.0:
            rt_cat = 3.0
        else:
            rt_cat = 5.0
        f["txt_room_type_cat"] = rt_cat

        # amenity totals
        f["txt_luxury_amen_cnt"] = (
            f["kw_luxury"]
            + f["kw_hottub"]
            + f["kw_sauna"]
            + f["kw_pool"]
            + f["kw_view"]
            + f["kw_waterfront"]
            + f["kw_rooftop"]
            + f["kw_games"]
            + f["kw_fireplace"]
            + f["kw_concierge"]
            + f["kw_ac"]
        )
        f["txt_basic_amen_cnt"] = (
            f["kw_parking"]
            + f["kw_full_kitchen"]
            + f["kw_laundry"]
            + f["kw_outdoor"]
            + f["kw_workspace"]
            + f["kw_ac"]
        )
        f["txt_budget_cue_cnt"] = (
            f["kw_private_room"]
            + f["kw_shared_room"]
            + f["kw_shared_space"]
            + f["kw_shared_bath"]
            + f["kw_cozy_budget"]
            + f["kw_longterm_text"]
            + f["kw_kitchenette"]
            + f["txt_has_cjk"]
        )

        # size ratios
        if not np.isnan(br_best_effective) and not np.isnan(ba_best) and br_best_effective > 0:
            f["txt_baths_per_br"] = ba_best / br_best_effective
        else:
            f["txt_baths_per_br"] = np.nan
        if not np.isnan(br_best_effective) and not np.isnan(g_best) and br_best_effective > 0:
            f["txt_guests_per_br"] = g_best / br_best_effective
        else:
            f["txt_guests_per_br"] = np.nan

        rows.append(f)

    return pd.DataFrame(rows), titles, descs

def build_tabular_features(X_df, raw_texts):
    struct_df = build_structured_features(X_df).reset_index(drop=True)
    text_df, titles, descs = extract_text_features(raw_texts)
    df = pd.concat([struct_df, text_df.reset_index(drop=True)], axis=1)

    # a few interaction features
    df["ix_longterm_room"] = df["min_nights_ge28"] * (df["txt_room_type_cat"] == 0.0).astype(np.float64)
    df["ix_shortterm_house"] = (df["minimum_nights"] <= 3).astype(np.float64) * (df["txt_room_type_cat"] == 4.0).astype(np.float64)
    df["ix_shortterm_hotel"] = (df["minimum_nights"] <= 3).astype(np.float64) * df["kw_hotel"]
    df["ix_br_x_shortterm"] = df["txt_bedrooms_eff"].fillna(1.0) * (1.0 - df["min_nights_ge28"])
    df["ix_br_div_dist_dt"] = df["txt_bedrooms_eff"].fillna(1.0) / (df["dist_pike_place_km"] + 1.0)
    df["ix_lux_x_shortterm"] = df["txt_luxury_amen_cnt"] * (1.0 - df["min_nights_ge28"])
    df["ix_chain_x_hotel"] = df["host_is_chain_100"] * df["kw_hotel"]
    df["ix_pro_x_longterm"] = df["host_is_pro_10"] * df["min_nights_ge28"]

    # rough host id from host listing counts
    hlc_int = df["host_listings_count"].fillna(-1).astype(int)
    chlc_int = df["calculated_host_listings_count"].fillna(-1).astype(int)
    df["host_sig_code"] = (hlc_int * 10000 + chlc_int).astype(np.float64)

    return df, titles, descs

def _cosine_knn_predict(query_mat, ref_mat, ref_y, global_mean, exclude_self=False):
    # cosine similarity kNN price averages
    sims = (query_mat @ ref_mat.T).toarray().astype(np.float64)
    if exclude_self:
        np.fill_diagonal(sims, -1.0)

    n_q = sims.shape[0]
    k_max = min(15, sims.shape[1])
    top_idx = np.argpartition(-sims, kth=k_max - 1, axis=1)[:, :k_max]
    row_idx = np.arange(n_q)[:, None]
    top_sims = sims[row_idx, top_idx]
    order = np.argsort(-top_sims, axis=1)
    top_idx = top_idx[row_idx, order]
    top_sims = np.clip(top_sims[row_idx, order], 0.0, 1.0)
    top_y = ref_y[top_idx]

    max_sim = top_sims[:, 0]
    mean_sim5 = np.mean(top_sims[:, :5], axis=1)

    # top-1 neighbor weighted by similarity
    w1 = max_sim ** 2
    pred_top1 = w1 * top_y[:, 0] + (1.0 - w1) * global_mean

    # weighted k=5
    w_sharp = np.power(top_sims[:, :10], 6.0)
    w_sharp_sum = w_sharp.sum(axis=1)
    prior_w_sharp = 0.015
    pred_sharp = (
        (w_sharp * top_y[:, :10]).sum(axis=1) + prior_w_sharp * global_mean
    ) / (w_sharp_sum + prior_w_sharp)

    # weighted k=10
    w_mod = np.power(top_sims[:, :10], 2.0)
    w_mod_sum = w_mod.sum(axis=1)
    prior_w_mod = 0.25
    pred_k10 = (
        (w_mod * top_y[:, :10]).sum(axis=1) + prior_w_mod * global_mean
    ) / (w_mod_sum + prior_w_mod)

    std_k5 = np.std(top_y[:, :5], axis=1)
    median_k5 = np.median(top_y[:, :5], axis=1)

    return {
        "max_sim": max_sim,
        "mean_sim5": mean_sim5,
        "pred_top1": pred_top1,
        "pred_sharp": pred_sharp,
        "pred_k10": pred_k10,
        "median_k5": median_k5,
        "std_k5": std_k5,
    }

def _spatial_knn_predict(query_coords_rad, ref_coords_rad, ref_y, global_mean, exclude_self=False):
    # nearby listings price averages
    k_query = min(51 if exclude_self else 50, len(ref_coords_rad))
    nn = NearestNeighbors(n_neighbors=k_query, metric="haversine", algorithm="ball_tree")
    nn.fit(ref_coords_rad)
    dists_rad, idxs = nn.kneighbors(query_coords_rad)
    if exclude_self:
        dists_rad = dists_rad[:, 1:]
        idxs = idxs[:, 1:]

    dists_km = dists_rad * 6371.0
    nbr_y = ref_y[idxs]

    out = {}
    out["geo_min_dist_km"] = dists_km[:, 0]
    out["geo_density_500m"] = (dists_km <= 0.5).sum(axis=1).astype(np.float64)
    out["geo_density_150m"] = (dists_km <= 0.15).sum(axis=1).astype(np.float64)

    for k, prior_w in [(5, 0.5), (15, 1.0), (50, 2.0)]:
        kk = min(k, dists_km.shape[1])
        w = 1.0 / (dists_km[:, :kk] + 0.05)
        out[f"geo_knn_pred_k{k}"] = (
            (w * nbr_y[:, :kk]).sum(axis=1) + prior_w * global_mean
        ) / (w.sum(axis=1) + prior_w)

    # very close listings (< 150m)
    close_mask = dists_km <= 0.15
    close_cnt = close_mask.sum(axis=1)
    close_w = np.where(close_mask, 1.0 / (dists_km + 0.01), 0.0)
    close_sum = close_w.sum(axis=1)
    out["geo_close150m_pred"] = (
        (close_w * nbr_y).sum(axis=1) + 5.0 * global_mean
    ) / (close_sum + 5.0)
    out["geo_close150m_cnt"] = close_cnt.astype(np.float64)
    out["geo_knn_median_k15"] = np.median(nbr_y[:, : min(15, nbr_y.shape[1])], axis=1)

    return out

def _same_host_knn_predict(
    query_df,
    query_tfidf,
    ref_df,
    ref_tfidf,
    ref_y,
    global_mean,
    exclude_self=False,
):
    # match other listings from the same host signature
    n_q = len(query_df)
    q_sig = query_df["host_sig_code"].to_numpy()
    q_chlc = query_df["calculated_host_listings_count"].to_numpy()
    q_lat = query_df["latitude"].to_numpy()
    q_lon = query_df["longitude"].to_numpy()
    q_rt = query_df["txt_room_type_cat"].to_numpy()

    r_sig = ref_df["host_sig_code"].to_numpy()
    r_lat = ref_df["latitude"].to_numpy()
    r_lon = ref_df["longitude"].to_numpy()
    r_rt = ref_df["txt_room_type_cat"].to_numpy()

    # map host_sig to row indices
    sig_to_rows = {}
    for sig_val in np.unique(r_sig):
        sig_to_rows[sig_val] = np.where(r_sig == sig_val)[0]

    pred_text_w = np.full(n_q, np.nan, dtype=np.float64)
    pred_geo_w = np.full(n_q, np.nan, dtype=np.float64)
    pred_median = np.full(n_q, np.nan, dtype=np.float64)
    pred_rt_median = np.full(n_q, np.nan, dtype=np.float64)
    max_sim_arr = np.full(n_q, np.nan, dtype=np.float64)
    min_dist_arr = np.full(n_q, np.nan, dtype=np.float64)
    match_cnt = np.zeros(n_q, dtype=np.float64)

    for i in range(n_q):
        if q_chlc[i] < 2:
            continue
        cand = sig_to_rows.get(q_sig[i])
        if cand is None:
            continue
        if exclude_self:
            cand = cand[cand != i]
        if len(cand) == 0:
            continue

        match_cnt[i] = float(len(cand))
        # text similarity to same-host listings
        sims = (query_tfidf[i] @ ref_tfidf[cand].T).toarray().ravel()
        sims = np.clip(sims, 0.0, 1.0)
        max_sim_arr[i] = float(np.max(sims))

        # distance to same-host listings
        d_km = _haversine_km(r_lat[cand], r_lon[cand], float(q_lat[i]), float(q_lon[i]))
        min_dist_arr[i] = float(np.min(d_km))

        # median same-host price
        pred_median[i] = float(np.median(ref_y[cand]))

        # same host + same room type
        same_rt_mask = r_rt[cand] == q_rt[i]
        if np.any(same_rt_mask):
            pred_rt_median[i] = float(np.median(ref_y[cand[same_rt_mask]]))

        # text-weighted same-host average
        w_t = np.power(sims + 0.05, 3.0)
        pred_text_w[i] = float(
            (np.sum(w_t * ref_y[cand]) + 0.05 * global_mean) / (np.sum(w_t) + 0.05)
        )
        # distance-weighted same-host average
        w_g = 1.0 / (d_km + 0.1)
        pred_geo_w[i] = float(
            (np.sum(w_g * ref_y[cand]) + 0.2 * global_mean) / (np.sum(w_g) + 0.2)
        )

    return {
        "same_host_pred_textw": pred_text_w,
        "same_host_pred_geow": pred_geo_w,
        "same_host_pred_median": pred_median,
        "same_host_rt_pred_median": pred_rt_median,
        "same_host_max_sim": max_sim_arr,
        "same_host_min_dist_km": min_dist_arr,
        "same_host_match_cnt": match_cnt,
    }

def _smoothed_target_encode(query_keys, ref_keys, ref_y, global_mean, m):
    df_ref = pd.DataFrame({"k": ref_keys, "y": ref_y})
    agg = df_ref.groupby("k")["y"].agg(["count", "sum"])
    cnt_map = agg["count"].to_dict()
    sum_map = agg["sum"].to_dict()

    enc = np.empty(len(query_keys), dtype=np.float64)
    cnts = np.empty(len(query_keys), dtype=np.float64)
    for i, k in enumerate(query_keys):
        c = float(cnt_map.get(k, 0.0))
        s = float(sum_map.get(k, 0.0))
        cnts[i] = c
        enc[i] = (s + m * global_mean) / (c + m)
    return enc, cnts

class OOFMetaFeatureBuilder:
    # builds level-1 out-of-fold features (TF-IDF ridge, SVD + SVR/Huber, kNN, target encoding)

    def __init__(self, svd_components=48, random_state=471, include_svr=True):
        self.svd_components = svd_components
        self.random_state = random_state
        self.include_svr = include_svr
        self.feature_names_ = []

    def _make_vectorizers(self):
        vec_t_word = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
        )
        vec_t_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=25000,
            sublinear_tf=True,
        )
        vec_d_word = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=35000,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w+\b",
        )
        vec_d_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=5,
            max_features=30000,
            sublinear_tf=True,
        )
        return vec_t_word, vec_t_char, vec_d_word, vec_d_char

    def _numeric_cols(self, df):
        return [
            c
            for c in df.columns
            if c != "host_sig_code" and not df[c].isna().all()
        ]

    def _fit_one_block(self, tr_df, tr_titles, tr_descs, tr_y):
        global_mean = float(np.mean(tr_y))
        vec_tw, vec_tc, vec_dw, vec_dc = self._make_vectorizers()

        X_tw = vec_tw.fit_transform(tr_titles)
        X_tc = vec_tc.fit_transform(tr_titles)
        X_dw = vec_dw.fit_transform(tr_descs)
        X_dc = vec_dc.fit_transform(tr_descs)

        X_title = sparse.hstack([X_tw, X_tc], format="csr")
        X_desc = sparse.hstack([X_dw, X_dc], format="csr")
        X_text = sparse.hstack([X_tw * 1.4, X_tc * 1.1, X_dw, X_dc * 0.8], format="csr")

        # scaled features for ridge
        num_cols = self._numeric_cols(tr_df)
        tab_std_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]
        )
        X_tab_std = np.clip(
            tab_std_pipe.fit_transform(tr_df[num_cols].to_numpy(dtype=np.float64)),
            -8.0,
            8.0,
        )
        # quantile-scaled features for SVR and Huber
        n_q = min(500, max(50, len(tr_df) // 4))
        tab_qt_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "qt",
                    QuantileTransformer(
                        n_quantiles=n_q,
                        output_distribution="normal",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        X_tab_qt = np.clip(
            tab_qt_pipe.fit_transform(tr_df[num_cols].to_numpy(dtype=np.float64)),
            -5.0,
            5.0,
        )

        X_all = sparse.hstack([X_text, sparse.csr_matrix(X_tab_std * 0.25)], format="csr")
        X_all_qt = sparse.hstack([X_text, sparse.csr_matrix(X_tab_qt * 0.20)], format="csr")

        # ridge models on text + structured features
        ridge_all_a5 = Ridge(alpha=5.0, random_state=self.random_state).fit(X_all, tr_y)
        ridge_all_a15 = Ridge(alpha=15.0, random_state=self.random_state).fit(X_all, tr_y)
        ridge_qt_a10 = Ridge(alpha=10.0, random_state=self.random_state).fit(X_all_qt, tr_y)
        ridge_text_a2 = Ridge(alpha=2.5, random_state=self.random_state).fit(X_text, tr_y)
        ridge_text_a12 = Ridge(alpha=12.0, random_state=self.random_state).fit(X_text, tr_y)
        ridge_title_a3 = Ridge(alpha=3.0, random_state=self.random_state).fit(X_title, tr_y)
        ridge_desc_a5 = Ridge(alpha=5.0, random_state=self.random_state).fit(X_desc, tr_y)

        # SVD on text
        X_svd_in = sparse.hstack([X_tw * 1.4, X_dw], format="csr")
        svd = TruncatedSVD(n_components=self.svd_components, random_state=self.random_state)
        X_svd = svd.fit_transform(X_svd_in)
        svd_scaler = StandardScaler()
        X_svd_sc = svd_scaler.fit_transform(X_svd)

        X_dense_qt = np.hstack([X_tab_qt, X_svd_sc])
        huber_dense = HuberRegressor(alpha=50.0, max_iter=500).fit(X_dense_qt, tr_y)

        # RBF SVR on scaled features + SVD
        svr_model = None
        if self.include_svr:
            svr_model = SVR(C=2.0, epsilon=0.04, gamma="scale").fit(X_dense_qt, tr_y)

        # TF-IDF matrices for text kNN
        vec_knn_full = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=25000,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        full_texts = [f"{t} {t} {d}" for t, d in zip(tr_titles, tr_descs)]
        X_knn_full = vec_knn_full.fit_transform(full_texts).astype(np.float32)

        vec_knn_title = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=12000,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        X_knn_title = vec_knn_title.fit_transform(tr_titles).astype(np.float32)

        # lat/lon in radians for geo kNN
        coords_rad = np.radians(tr_df[["latitude", "longitude"]].to_numpy(dtype=np.float64))

        # target encoding
        ref_host_sig = tr_df["host_sig_code"].to_numpy()
        ref_nbhd = tr_df["neighbourhood_id"].to_numpy()
        ref_lt = tr_df["min_nights_ge28"].to_numpy()
        ref_rt = tr_df["txt_room_type_cat"].to_numpy()

        ref_host_nbhd = ref_host_sig * 100 + ref_nbhd
        ref_host_rt = ref_host_sig * 10 + ref_rt
        ref_nbhd_lt = ref_nbhd * 10 + ref_lt
        ref_nbhd_rt = ref_nbhd * 10 + ref_rt

        return {
            "global_mean": global_mean,
            "num_cols": num_cols,
            "vec_tw": vec_tw,
            "vec_tc": vec_tc,
            "vec_dw": vec_dw,
            "vec_dc": vec_dc,
            "tab_std_pipe": tab_std_pipe,
            "tab_qt_pipe": tab_qt_pipe,
            "ridge_all_a5": ridge_all_a5,
            "ridge_all_a15": ridge_all_a15,
            "ridge_qt_a10": ridge_qt_a10,
            "ridge_text_a2": ridge_text_a2,
            "ridge_text_a12": ridge_text_a12,
            "ridge_title_a3": ridge_title_a3,
            "ridge_desc_a5": ridge_desc_a5,
            "huber_dense": huber_dense,
            "svd": svd,
            "svd_scaler": svd_scaler,
            "svr_model": svr_model,
            "vec_knn_full": vec_knn_full,
            "X_knn_full": X_knn_full,
            "vec_knn_title": vec_knn_title,
            "X_knn_title": X_knn_title,
            "coords_rad": coords_rad,
            "ref_y": tr_y.astype(np.float64),
            "ref_df_small": tr_df[
                [
                    "host_sig_code",
                    "calculated_host_listings_count",
                    "latitude",
                    "longitude",
                    "txt_room_type_cat",
                ]
            ].reset_index(drop=True),
            "ref_host_sig": ref_host_sig,
            "ref_host_nbhd": ref_host_nbhd,
            "ref_host_rt": ref_host_rt,
            "ref_nbhd_lt": ref_nbhd_lt,
            "ref_nbhd_rt": ref_nbhd_rt,
        }

    def _transform_with_block(self, block, q_df, q_titles, q_descs, include_svd=True):
        X_tw = block["vec_tw"].transform(q_titles)
        X_tc = block["vec_tc"].transform(q_titles)
        X_dw = block["vec_dw"].transform(q_descs)
        X_dc = block["vec_dc"].transform(q_descs)

        X_title = sparse.hstack([X_tw, X_tc], format="csr")
        X_desc = sparse.hstack([X_dw, X_dc], format="csr")
        X_text = sparse.hstack([X_tw * 1.4, X_tc * 1.1, X_dw, X_dc * 0.8], format="csr")

        raw_num = q_df[block["num_cols"]].to_numpy(dtype=np.float64)
        X_tab_std = np.clip(block["tab_std_pipe"].transform(raw_num), -8.0, 8.0)
        X_tab_qt = np.clip(block["tab_qt_pipe"].transform(raw_num), -5.0, 5.0)

        X_all = sparse.hstack([X_text, sparse.csr_matrix(X_tab_std * 0.25)], format="csr")
        X_all_qt = sparse.hstack([X_text, sparse.csr_matrix(X_tab_qt * 0.20)], format="csr")

        feats = {}
        feats["meta_ridge_all_a5"] = block["ridge_all_a5"].predict(X_all)
        feats["meta_ridge_all_a15"] = block["ridge_all_a15"].predict(X_all)
        feats["meta_ridge_qt_a10"] = block["ridge_qt_a10"].predict(X_all_qt)
        feats["meta_ridge_text_a2"] = block["ridge_text_a2"].predict(X_text)
        feats["meta_ridge_text_a12"] = block["ridge_text_a12"].predict(X_text)
        feats["meta_ridge_title_a3"] = block["ridge_title_a3"].predict(X_title)
        feats["meta_ridge_desc_a5"] = block["ridge_desc_a5"].predict(X_desc)
        feats["meta_ridge_title_minus_desc"] = (
            feats["meta_ridge_title_a3"] - feats["meta_ridge_desc_a5"]
        )

        X_svd = block["svd"].transform(sparse.hstack([X_tw * 1.4, X_dw], format="csr"))
        X_svd_sc = block["svd_scaler"].transform(X_svd)
        X_dense_qt = np.hstack([X_tab_qt, X_svd_sc])
        feats["meta_huber_dense"] = block["huber_dense"].predict(X_dense_qt)

        if block["svr_model"] is not None:
            feats["meta_svr_svd_tab"] = block["svr_model"].predict(X_dense_qt)

        # text kNN
        full_texts = [f"{t} {t} {d}" for t, d in zip(q_titles, q_descs)]
        Q_knn_full = block["vec_knn_full"].transform(full_texts).astype(np.float32)
        t_knn = _cosine_knn_predict(
            Q_knn_full, block["X_knn_full"], block["ref_y"], block["global_mean"]
        )
        for k, v in t_knn.items():
            feats[f"meta_txt_knn_{k}"] = v

        Q_knn_title = block["vec_knn_title"].transform(q_titles).astype(np.float32)
        ti_knn = _cosine_knn_predict(
            Q_knn_title, block["X_knn_title"], block["ref_y"], block["global_mean"]
        )
        feats["meta_title_knn_max_sim"] = ti_knn["max_sim"]
        feats["meta_title_knn_pred_sharp"] = ti_knn["pred_sharp"]
        feats["meta_title_knn_pred_k10"] = ti_knn["pred_k10"]

        # geo kNN
        q_coords_rad = np.radians(q_df[["latitude", "longitude"]].to_numpy(dtype=np.float64))
        g_knn = _spatial_knn_predict(
            q_coords_rad, block["coords_rad"], block["ref_y"], block["global_mean"]
        )
        for k, v in g_knn.items():
            feats[f"meta_{k}"] = v

        # same-host lookup
        sh_knn = _same_host_knn_predict(
            q_df,
            Q_knn_full,
            block["ref_df_small"],
            block["X_knn_full"],
            block["ref_y"],
            block["global_mean"],
        )
        for k, v in sh_knn.items():
            feats[f"meta_{k}"] = v

        # target encodings
        q_host_sig = q_df["host_sig_code"].to_numpy()
        q_nbhd = q_df["neighbourhood_id"].to_numpy()
        q_lt = q_df["min_nights_ge28"].to_numpy()
        q_rt = q_df["txt_room_type_cat"].to_numpy()

        te_hs_m3, hs_cnt = _smoothed_target_encode(
            q_host_sig, block["ref_host_sig"], block["ref_y"], block["global_mean"], m=3.0
        )
        te_hs_m15, _ = _smoothed_target_encode(
            q_host_sig, block["ref_host_sig"], block["ref_y"], block["global_mean"], m=15.0
        )
        te_hsn, _ = _smoothed_target_encode(
            q_host_sig * 100 + q_nbhd,
            block["ref_host_nbhd"],
            block["ref_y"],
            block["global_mean"],
            m=3.0,
        )
        te_hsrt, _ = _smoothed_target_encode(
            q_host_sig * 10 + q_rt,
            block["ref_host_rt"],
            block["ref_y"],
            block["global_mean"],
            m=2.0,
        )
        te_nlt, _ = _smoothed_target_encode(
            q_nbhd * 10 + q_lt,
            block["ref_nbhd_lt"],
            block["ref_y"],
            block["global_mean"],
            m=10.0,
        )
        te_nrt, _ = _smoothed_target_encode(
            q_nbhd * 10 + q_rt,
            block["ref_nbhd_rt"],
            block["ref_y"],
            block["global_mean"],
            m=10.0,
        )

        feats["meta_te_host_sig_m3"] = te_hs_m3
        feats["meta_te_host_sig_m15"] = te_hs_m15
        feats["meta_host_sig_train_cnt"] = hs_cnt
        feats["meta_te_host_sig_nbhd_m3"] = te_hsn
        feats["meta_te_host_sig_rt_m2"] = te_hsrt
        feats["meta_te_nbhd_lt_m10"] = te_nlt
        feats["meta_te_nbhd_rt_m10"] = te_nrt

        if include_svd:
            for j in range(X_svd.shape[1]):
                feats[f"svd_{j:02d}"] = X_svd[:, j]

        return pd.DataFrame(feats, index=q_df.index)

    def fit_transform_oof(self, df, titles, descs, y_log, splits):
        df = df.reset_index(drop=True)
        y_log = np.asarray(y_log, dtype=np.float64)

        # fit full-train block and compute SVD on train text so train and dev/test share the same SVD columns
        self.full_block_ = self._fit_one_block(df, titles, descs, y_log)

        X_tw_full = self.full_block_["vec_tw"].transform(titles)
        X_dw_full = self.full_block_["vec_dw"].transform(descs)
        X_svd_full = self.full_block_["svd"].transform(
            sparse.hstack([X_tw_full * 1.4, X_dw_full], format="csr")
        )

        oof_parts = []
        for tr_idx, va_idx in splits:
            tr_df = df.iloc[tr_idx].reset_index(drop=True)
            va_df = df.iloc[va_idx]
            tr_t = [titles[i] for i in tr_idx]
            tr_d = [descs[i] for i in tr_idx]
            va_t = [titles[i] for i in va_idx]
            va_d = [descs[i] for i in va_idx]

            fold_block = self._fit_one_block(tr_df, tr_t, tr_d, y_log[tr_idx])
            va_meta = self._transform_with_block(
                fold_block, va_df, va_t, va_d, include_svd=False
            )
            oof_parts.append(va_meta)

        oof_df = pd.concat(oof_parts, axis=0).sort_index()
        # add SVD columns
        svd_df = pd.DataFrame(
            X_svd_full,
            columns=[f"svd_{j:02d}" for j in range(X_svd_full.shape[1])],
            index=oof_df.index,
        )
        oof_df = pd.concat([oof_df, svd_df], axis=1)
        self.feature_names_ = list(oof_df.columns)
        return oof_df

    def transform(self, df, titles, descs):
        df = df.reset_index(drop=True)
        out = self._transform_with_block(
            self.full_block_, df, titles, descs, include_svd=True
        )
        return out[self.feature_names_]
