"""Feature engineering for the structured columns, text descriptions, and level-1 meta-features."""

import html
import math
from functools import partial

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

htmlTags = [
    "br", "b", "i", "p", "div", "span", "strong", "em",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "a", "hr",
]

seattleLandmarks = {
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

wordNums = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "eleven": 11.0, "twelve": 12.0, "thirteen": 13.0,
    "fourteen": 14.0, "fifteen": 15.0, "sixteen": 16.0,
    "single": 1.0, "double": 2.0, "half": 0.5,
}

numberWords = [
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
]
oneToSix = numberWords[:6]

bedroomWords = ["bed room", "bed rooms", "bedroom", "bedrooms", "bdrm", "bdrms", "bdr", "bdrs", "br", "brs", "bd", "bds"]
bathWords = ["bath room", "bath rooms", "bathroom", "bathrooms", "bath", "baths", "ba"]
bedAdjectives = ["comfortable", "comfy", "cozy", "plush", "new", "large", "separate", "spacious"]
bedSizes = ["king", "queen", "full", "double", "twin", "single", "bunk", "sofa", "murphy", "day"]
guestPrefixes = ["sleeps", "accommodates", "hosts", "fits", "for up to", "up to"]
guestNouns = ["guest", "guests", "people", "person", "persons", "adult", "adults", "traveler", "travelers"]
storyWords = ["story", "stories", "level", "levels", "floors", "floor"]
rentalUnitWords = ["units", "unit", "suites", "suite"]
bedPairWords = ["bed", "bd", "br", "b"]
bathPairWords = ["bath", "ba", "b"]
pairJoiners = [",", "/", "and", "&", "+"]
sqftUnits = [
    "sqft", "sq ft", "sq.ft", "sq. ft", "sf",
    "squarefeet", "square feet", "squarefoot", "square foot",
]
cjkRanges = [
    ("一", "鿿"),  # Chinese characters
    ("぀", "ヿ"),  # Japanese hiragana + katakana
    ("가", "힯"),  # Korean Hangul syllables
]

# str.lower() does not turn these into a plain i / s, so map them by hand.
extraLowercase = {"İ": "i", "ı": "i", "ſ": "s"}

def lower(text):
    # lowercase one character at a time so each position still matches `text`
    if text.isascii():
        return text.lower()
    out = []
    for ch in text:
        low = extraLowercase.get(ch, ch.lower())
        out.append(low if len(low) == 1 else ch)
    return "".join(out)

def isWordChar(ch):
    return ch.isalnum() or ch == "_"

def atWordBoundary(s, i):
    before = i > 0 and isWordChar(s[i - 1])
    after = i < len(s) and isWordChar(s[i])
    return before != after

def skipSpaces(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    return i

def skipDigits(s, i):
    while i < len(s) and s[i].isdecimal():
        i += 1
    return i

def skipGap(s, i):
    # spaces, maybe a hyphen, spaces: "3 bed", "3-bed", "3 - bed", "3bed"
    i = skipSpaces(s, i)
    if s.startswith("-", i):
        i += 1
    return skipSpaces(s, i)

def skipWordAndSpaces(s, i, word):
    end = i + len(word)
    if s.startswith(word, i) and end < len(s) and s[end].isspace():
        return skipSpaces(s, end)
    return i

def decimalEnd(s, i):
    end = skipDigits(s, i)
    if end == i:
        return None
    if s.startswith(".", end) and end + 1 < len(s) and s[end + 1].isdecimal():
        end = skipDigits(s, end + 1)
    return end

def phraseEnd(s, i, phrase):
    # A space in `phrase` matches one or more whitespace characters.
    for ch in phrase:
        if ch == " ":
            j = skipSpaces(s, i)
            if j == i:
                return None
            i = j
        elif i < len(s) and s[i] == ch:
            i += 1
        else:
            return None
    return i

def phraseEnds(s, i, phrases, wholeWord=True):
    for phrase in phrases:
        end = phraseEnd(s, i, phrase)
        if end is not None and (not wholeWord or atWordBoundary(s, end)):
            yield end

def firstPhraseEnd(s, i, phrases, wholeWord=True):
    return next(phraseEnds(s, i, phrases, wholeWord), None)

def hasPhrase(low, phrase):
    firstWord = phrase.split(" ")[0]
    i = low.find(firstWord)
    while i != -1:
        end = phraseEnd(low, i, phrase)
        if end is not None and atWordBoundary(low, i) and atWordBoundary(low, end):
            return True
        i = low.find(firstWord, i + 1)
    return False

def countEnds(s, i, words, digits=True, decimals=False, ranges=False):
    # Give back possible ends of a count, best first. More than one word can match
    # ("six" and "sixteen"), so the caller tries each end in turn.
    if not atWordBoundary(s, i):
        return
    if digits and s[i].isdecimal():
        end = decimalEnd(s, i) if decimals else skipDigits(s, i)
        if ranges:
            # "6-8" / "6 to 8": any mix of these characters links the two numbers
            # ("6 oo 8" also gets through, but then turns into NaN, meaning no value)
            start = j = skipSpaces(s, end)
            while j < len(s) and s[j] in "-–to":
                j += 1
            rangeEnd = decimalEnd(s, skipSpaces(s, j)) if j > start else None
            if rangeEnd is not None:
                yield rangeEnd
        yield end
    for word in words:
        if s.startswith(word, i):
            yield i + len(word)

def countThenWord(s, i, countWords, unitWords, skipFull=False, **countOpts):
    # "3 bedrooms", "2-bdrm", "3-4 bedroom", "2 full baths", "two story"
    for countEnd in countEnds(s, i, countWords, **countOpts):
        j = skipGap(s, countEnd)
        if skipFull:
            j = skipWordAndSpaces(s, j, "full")
        end = firstPhraseEnd(s, j, unitWords)
        if end is not None:
            return end, [(i, countEnd)]
    return None

bedroomAt = partial(countThenWord, countWords=numberWords, unitWords=bedroomWords, decimals=True, ranges=True)
bathAt = partial(countThenWord, countWords=numberWords, unitWords=bathWords, skipFull=True, decimals=True, ranges=True)
storiesAt = partial(countThenWord, countWords=["two", "three", "four"], unitWords=storyWords)

def bedBathPairAt(s, i):
    # short bed/bath pairs: "2bd/1ba", "3 br, 2 bath", "2b/1b"
    if not atWordBoundary(s, i):
        return None
    bedEnd = decimalEnd(s, i)
    if bedEnd is None:
        return None
    for j in phraseEnds(s, skipSpaces(s, bedEnd), bedPairWords, wholeWord=False):
        j = skipSpaces(s, j)
        if j < len(s) and s[j] in "/,&+":
            bathStart = skipSpaces(s, j + 1)
            bathEnd = decimalEnd(s, bathStart)
            if bathEnd is not None:
                end = firstPhraseEnd(s, skipSpaces(s, bathEnd), bathPairWords)
                if end is not None:
                    return end, [(i, bedEnd), (bathStart, bathEnd)]
    return None

def bedNoRoomPairAt(s, i):
    # "3 beds and 2 baths", "2-bed/1-bath"
    for bedEnd in countEnds(s, i, []):
        for j in phraseEnds(s, skipGap(s, bedEnd), ["beds", "bed"], wholeWord=False):
            j = firstPhraseEnd(s, skipSpaces(s, j), pairJoiners, wholeWord=False)
            if j is None:
                continue
            bathStart = skipSpaces(s, j)
            bathEnd = decimalEnd(s, bathStart)
            if bathEnd is not None:
                end = firstPhraseEnd(s, skipGap(s, bathEnd), ["baths", "bath"])
                if end is not None:
                    return end, [(i, bedEnd), (bathStart, bathEnd)]
    return None

def bathPlusHalfAt(s, i):
    # "2 baths + half", "1 full bath and a half" (the caller adds 0.5)
    for countEnd in countEnds(s, i, oneToSix):
        j = skipWordAndSpaces(s, skipSpaces(s, countEnd), "full")
        for j in phraseEnds(s, j, ["baths", "bath"], wholeWord=False):
            j = firstPhraseEnd(s, skipSpaces(s, j), ["+", "and", "&"], wholeWord=False)
            if j is None:
                continue
            j = skipSpaces(s, j)
            afterA = skipWordAndSpaces(s, j, "a")  # "and a half"
            j = afterA if afterA != j else skipWordAndSpaces(s, j, "1")  # "+ 1 half"
            end = firstPhraseEnd(s, j, ["half"])
            if end is not None:
                return end, [(i, countEnd)]
    return None

def oneAndAHalfBathAt(s, i):
    # "two and a half baths" (the caller adds 0.5)
    words = oneToSix[:5] + ["1", "2", "3", "4", "5"]
    for countEnd in countEnds(s, i, words, digits=False):
        j = phraseEnd(s, countEnd, " and a half ")
        if j is not None:
            end = firstPhraseEnd(s, j, ["baths", "bath"])
            if end is not None:
                return end, [(i, countEnd)]
    return None

def guestsAt(s, i):
    # "sleeps 4", "up to 6+", "4 guests", "8+ people"
    if not atWordBoundary(s, i):
        return None
    for prefix in guestPrefixes:
        start = phraseEnd(s, i, prefix + " ")
        if start is None:
            continue
        numEnd = skipDigits(s, start)
        if numEnd > start:
            end = numEnd + 1 if s.startswith("+", numEnd) and atWordBoundary(s, numEnd + 1) else numEnd
            if atWordBoundary(s, end):
                return end, [(start, numEnd)]
    numEnd = skipDigits(s, i)
    if numEnd > i:
        j = numEnd + 1 if s.startswith("+", numEnd) else numEnd
        end = firstPhraseEnd(s, skipSpaces(s, j), guestNouns)
        if end is not None:
            return end, [(i, numEnd)]
    return None

def bedsCountAt(s, i):
    # "3 beds", "2 queen beds", "one comfy king bed"
    for countEnd in countEnds(s, i, numberWords, decimals=True, ranges=True):
        j = skipSpaces(s, countEnd)
        j = firstPhraseEnd(s, j, bedAdjectives, wholeWord=False) or j
        j = skipSpaces(s, j)
        j = firstPhraseEnd(s, j, bedSizes, wholeWord=False) or j
        end = firstPhraseEnd(s, skipSpaces(s, j), ["beds", "bed"])
        if end is not None:
            return end, [(i, countEnd)]
    return None

def sqftAt(s, i):
    # "850 sqft", "12000 sf", "1,200+ square feet" (3 to 5 digits, or 1-2 digits, a comma, 3 digits)
    if not atWordBoundary(s, i):
        return None
    numEnd = skipDigits(s, i)
    afterComma = numEnd + 1
    if 1 <= numEnd - i <= 2 and s.startswith(",", numEnd) and skipDigits(s, afterComma) - afterComma == 3:
        numEnd = afterComma + 3
    elif not 3 <= numEnd - i <= 5:
        return None
    j = skipSpaces(s, numEnd)
    if s.startswith("+", j):
        j += 1
    end = firstPhraseEnd(s, skipSpaces(s, j), sqftUnits)
    return None if end is None else (end, [(i, numEnd)])

def unitsAt(s, i):
    # "3 units", "two separate suites", "4 hotel units"
    for countEnd in countEnds(s, i, oneToSix[1:]):
        j = skipSpaces(s, countEnd)
        if j == countEnd:
            continue  # needs a space after the count
        j = skipWordAndSpaces(s, j, "separate")
        j = skipWordAndSpaces(s, j, "hotel")
        if s.startswith("kitchen", j):
            j += len("kitchen")  # the old version also matched "kitchenunits"
        end = firstPhraseEnd(s, j, rentalUnitWords)
        if end is not None:
            return end, [(i, countEnd)]
    return None

def captures(text, matchAt, group=0):
    # go left to right; matchAt(low, i) gives None or (end of match, [(start, end) of each count])
    low = lower(text)
    i = 0
    while i < len(low):
        match = matchAt(low, i)
        if match is None:
            i += 1
        else:
            i, spans = match
            start, end = spans[group]
            yield text[start:end]

def splitRange(s):
    # split a range into its two numbers: "6-8", "6 – 8", "6 to 8" -> ["6", "8"].
    # A dash always splits; "to" splits only when it has spaces on both sides.
    parts = []
    partStart = i = 0
    while i < len(s):
        j = skipSpaces(s, i)
        if j < len(s) and s[j] in "-–":
            end = skipSpaces(s, j + 1)
        elif j > i and s.startswith("to", j) and skipSpaces(s, j + 2) > j + 2:
            end = skipSpaces(s, j + 2)
        else:
            i += 1
            continue
        parts.append(s[partStart:i])
        partStart = i = end
    parts.append(s[partStart:])
    return parts

def parseNumToken(tok):
    # "3" -> 3.0, "three" -> 3.0, "6-8" / "6 to 8" -> 7.0 (the middle), else NaN
    s = tok.strip().lower()
    if s in wordNums:
        return wordNums[s]
    vals = []
    for p in splitRange(s):
        p = p.strip()
        if p in wordNums:
            vals.append(wordNums[p])
        else:
            try:
                vals.append(float(p))
            except ValueError:
                pass
    return float(np.mean(vals)) if vals else np.nan

def counts(text, matchAts, low, high, group=0):
    # every count found in `text` that turns into a number from low to high
    vals = []
    for matchAt in matchAts:
        for token in captures(text, matchAt, group):
            v = parseNumToken(token)
            if low <= v <= high:  # NaN (no value) is never in range
                vals.append(v)
    return vals

def extractBedrooms(text):
    # the pair matchers find (bedrooms, baths); the first item is the bedrooms
    return max(counts(text, [bedroomAt, bedBathPairAt, bedNoRoomPairAt], 0, 16), default=np.nan)

def extractBaths(text):
    # "2 baths + half" and "two and a half baths" add the extra half bath
    withHalf = [v + 0.5 for v in counts(text, [bathPlusHalfAt, oneAndAHalfBathAt], 0, 12)]
    pairs = counts(text, [bedBathPairAt, bedNoRoomPairAt], 0.5, 12, group=1)
    return max(withHalf + pairs + counts(text, [bathAt], 0.5, 12), default=np.nan)

def walkScore(text):
    # "walk score 92", "walkability score of 85", "walking score: 70"; NaN if missing or not 10-100
    low = lower(text)
    i = low.find("walk")
    while i != -1:
        j = i + len("walk")
        for suffix in ("ability", "ing"):
            if low.startswith(suffix, j):
                j += len(suffix)
                break
        j = skipSpaces(low, j)
        if low.startswith("score", j):
            j += len("score")
            while True:  # skip "of", ":", "," and spaces
                if low.startswith("of", j):
                    j = skipSpaces(low, j + 2)
                elif j < len(low) and (low[j] in ":," or low[j].isspace()):
                    j += 1
                else:
                    break
            if skipDigits(low, j) - j >= 2:
                score = float(text[j:skipDigits(low, j)][:3])  # 2 or 3 digits
                return score if 10 <= score <= 100 else np.nan
        i = low.find("walk", i + 1)
    return np.nan

def dollarMin(text):
    # gives (1.0 if any "$<number>" shows up, the smallest amount from $15 to $5000 or NaN)
    found, vals = 0.0, []
    for piece in text.split("$")[1:]:
        piece = piece.lstrip()
        if not piece[:1].isdecimal():
            continue
        end = 0
        while end < len(piece) and (piece[end].isdecimal() or piece[end] == ","):
            end += 1
        if piece[end:end + 1] == "." and piece[end + 1:end + 2].isdecimal():
            end = skipDigits(piece, end + 1)
        found = 1.0
        v = float(piece[:end].replace(",", ""))  # "1,200.50" -> 1200.5
        if 15 <= v <= 5000:
            vals.append(v)
    return found, min(vals, default=np.nan)

def parenCodeEnd(s, i):
    # "(B2)", "( 12 )", "(apt 3a)": up to 3 letters, digits, then maybe one letter
    j = skipSpaces(s, i + 1)
    k = j
    while k < len(s) and "a" <= s[k] <= "z":
        k += 1
    if k - j > 3:
        return None
    j = skipSpaces(s, k)
    k = skipDigits(s, j)
    if k == j:
        return None
    if k < len(s) and "a" <= s[k] <= "z":
        k += 1
    k = skipSpaces(s, k)
    return k + 1 if s.startswith(")", k) else None

def hasUnitNumber(title):
    s = lower(title)
    for i, ch in enumerate(s):
        if ch == "#" and skipDigits(s, skipSpaces(s, i + 1)) > skipSpaces(s, i + 1):
            return True  # "#4", "# 12"
        if ch == "(" and parenCodeEnd(s, i) is not None:
            return True  # "(B2)", "( 12 )"
        if atWordBoundary(s, i):
            for j in phraseEnds(s, i, ["unit", "apt", "suite", "rm", "room"], wholeWord=False):
                j = skipSpaces(s, j)
                if s.startswith("#", j):
                    j = skipSpaces(s, j + 1)
                if j < len(s) and s[j].isdecimal():
                    return True  # "Unit 3", "Apt #12", "room12"
            end = skipDigits(s, i)
            if 3 <= end - i <= 4 and atWordBoundary(s, end):
                return True  # a 3-4 digit number on its own: "1204", "305-B"
    return False

def mentionsPool(low):
    # "pool" or "swimming pool", but not "pool table" or "pool hall"
    i = low.find("pool")
    while i != -1:
        end = i + len("pool")
        after = skipSpaces(low, end)
        isTableOrHall = after > end and low.startswith(("table", "hall"), after)
        if atWordBoundary(low, i) and atWordBoundary(low, end) and not isTableOrHall:
            return True
        i = low.find("pool", i + 1)
    return False

kwWords = {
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
    "kw_ac": ["a/c", "a.c.", "ac", "air conditioning", "air conditioned", "central air", "mini-split", "mini split", "minisplit"],
    "kw_hottub": ["hot tub", "hottub", "jacuzzi", "spa tub", "jetted tub"],
    "kw_sauna": ["sauna"],
    "kw_pool": mentionsPool,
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

titleKwSubset = [
    "kw_private_room", "kw_shared_room", "kw_shared_space", "kw_studio", "kw_entire",
    "kw_room_in", "kw_house", "kw_townhouse", "kw_condo", "kw_apartment",
    "kw_cottage_adu", "kw_hotel", "kw_suite", "kw_boat", "kw_luxury",
    "kw_cozy_budget", "kw_ac", "kw_hottub", "kw_view", "kw_waterfront",
    "kw_rooftop", "kw_parking", "kw_breakfast", "kw_bed_king", "kw_longterm_text",
]

def mentions(low, words):
    if callable(words):
        return words(low)
    return any(hasPhrase(low, phrase) for phrase in words)

def stripHtmlTags(s):
    low = lower(s)
    pieces = []
    keepFrom = 0
    i = s.find("<")
    while i != -1:
        nameStart = i + 2 if s.startswith("/", i + 1) else i + 1
        nameEnd = nameStart
        while nameEnd < len(s) and isWordChar(s[nameEnd]):
            nameEnd += 1
        close = s.find(">", nameEnd)
        if low[nameStart:nameEnd] in htmlTags and close != -1:
            pieces.append(s[keepFrom:i])
            pieces.append(" ")
            keepFrom = close + 1
            i = s.find("<", keepFrom)
        else:
            i = s.find("<", i + 1)
    pieces.append(s[keepFrom:])
    return "".join(pieces)

def countBrTags(raw):
    # "<br>", "<br/>", "<BR />"
    low = lower(raw)
    count = 0
    i = low.find("<br")
    while i != -1:
        j = skipSpaces(low, i + 3)
        if low.startswith("/", j):
            j += 1
        if low.startswith(">", j):
            count += 1
        i = low.find("<br", i + 1)
    return count

def haversineKm(lat1, lon1, lat2, lon2):
    # lat1/lon1 are lists of points, lat2/lon2 is one point
    lat1R, lon1R = np.radians(lat1), np.radians(lon1)
    lat2R, lon2R = math.radians(lat2), math.radians(lon2)
    a = np.sin((lat2R - lat1R) / 2.0) ** 2 + np.cos(lat1R) * math.cos(lat2R) * np.sin((lon2R - lon1R) / 2.0) ** 2
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

def log1pPos(x):
    return np.log1p(np.clip(x, 0.0, None))

def buildStructuredFeatures(xDf):
    out = xDf.copy()

    def col(name):
        return out[name].to_numpy(dtype=np.float64)

    maxN, minN = col("maximum_nights"), col("minimum_nights")
    out["max_nights_is_huge"] = (maxN > 1125).astype(np.float64)
    out["maximum_nights"] = np.clip(maxN, 0.0, 1125.0)
    out["log_maximum_nights"] = np.log1p(np.clip(maxN, 0.0, 3650.0))
    out["min_nights_is_nan"] = np.isnan(minN).astype(np.float64)
    out["log_minimum_nights"] = np.log1p(np.clip(minN, 0.0, 365.0))
    out["min_nights_eq1"] = (minN == 1).astype(np.float64)
    out["min_nights_eq2"] = (minN == 2).astype(np.float64)
    for days in (7, 28, 30, 60, 90):
        out[f"min_nights_ge{days}"] = (minN >= days).astype(np.float64)
    out["min_to_max_nights_ratio"] = np.clip(minN, 0.0, 365.0) / (np.clip(maxN, 1.0, 1125.0) + 1e-5)

    lat, lon = col("latitude"), col("longitude")
    for name, (lLat, lLon) in seattleLandmarks.items():
        out[f"dist_{name}_km"] = haversineKm(lat, lon, lLat, lLon)
    out["dist_min_landmark_km"] = np.min(np.vstack([col(f"dist_{name}_km") for name in seattleLandmarks]), axis=0)
    # distance from Pike Place, scaled so each direction counts about the same
    dlatDt = lat - 47.6097
    dlonDt = (lon - (-122.3422)) * math.cos(math.radians(47.6097))
    out["geo_rot45_a"] = dlatDt + dlonDt
    out["geo_rot45_b"] = dlatDt - dlonDt
    out["geo_angle_dt"] = np.arctan2(dlatDt, dlonDt)

    avail = {days: col(f"availability_{days}") for days in (30, 60, 90, 365)}
    for days, a in avail.items():
        out[f"avail_rate_{days}"] = a / days
    for lo, hi in [(30, 60), (60, 90), (90, 365)]:
        out[f"avail_diff_{hi}_{lo}"] = avail[hi] - avail[lo]
    for lo, hi in [(30, 90), (90, 365)]:
        out[f"avail_pressure_{lo}_{hi}"] = avail[lo] / lo - avail[hi] / hi
    out["avail_30_is_zero"] = (avail[30] == 0).astype(np.float64)
    out["avail_365_is_zero"] = (avail[365] == 0).astype(np.float64)
    out["avail_365_is_full"] = (avail[365] >= 350).astype(np.float64)

    nrev, nrevLtm, nrevL30 = col("number_of_reviews"), col("number_of_reviews_ltm"), col("number_of_reviews_l30d")
    dFirst, dLast = col("days_since_first_review"), col("days_since_last_review")
    out["has_no_reviews"] = (nrev == 0).astype(np.float64)
    out["review_scores_missing"] = out["review_scores_rating"].isna().astype(np.float64)
    out["log_number_of_reviews"] = log1pPos(nrev)
    out["log_number_of_reviews_ltm"] = log1pPos(nrevLtm)
    out["log_number_of_reviews_l30d"] = log1pPos(nrevL30)
    out["log_reviews_per_month"] = log1pPos(col("reviews_per_month"))
    out["ltm_review_share"] = nrevLtm / (nrev + 1.0)
    out["l30d_review_share"] = nrevL30 / (nrevLtm + 1.0)
    out["log_days_first_review"] = log1pPos(dFirst)
    out["log_days_last_review"] = log1pPos(dLast)
    out["review_span_days"] = dFirst - dLast
    out["review_inactive_180d"] = (dLast > 180).astype(np.float64)
    out["review_inactive_365d"] = (dLast > 365).astype(np.float64)
    out["reviews_per_active_year"] = nrev / ((np.clip(dFirst, 0.0, None) / 365.25) + 0.25)

    scores = {
        "rating": "review_scores_rating", "accuracy": "review_scores_accuracy",
        "clean": "review_scores_cleanliness", "checkin": "review_scores_checkin",
        "communication": "review_scores_communication", "loc": "review_scores_location",
        "value": "review_scores_value",
    }
    scoresDf = out[list(scores.values())]
    out["review_score_mean"] = scoresDf.mean(axis=1)
    out["review_score_std"] = scoresDf.std(axis=1, ddof=0)
    out["review_score_min"] = scoresDf.min(axis=1)
    for a, b in [("clean", "value"), ("rating", "value"), ("loc", "value"), ("clean", "loc")]:
        out[f"score_{a}_minus_{b}"] = out[scores[a]] - out[scores[b]]

    hlc, chlc = col("host_listings_count"), col("calculated_host_listings_count")
    out["log_host_listings_count"] = log1pPos(hlc)
    out["log_calc_host_listings_count"] = log1pPos(chlc)
    out["host_local_ratio"] = chlc / (hlc + 1e-5)
    out["log_host_nonlocal_listings"] = log1pPos(hlc - chlc)
    out["host_is_single"] = (hlc == 1).astype(np.float64)
    out["host_is_multi"] = (chlc >= 2).astype(np.float64)
    out["host_is_pro_10"] = (chlc >= 10).astype(np.float64)
    out["host_is_chain_100"] = (hlc >= 100).astype(np.float64)

    # turn the yes/no neighbourhood columns back into one neighbourhood number
    nbhdCols = [c for c in xDf.columns if c.startswith("neighbourhood_group_cleansed=")]
    nbhdMat = xDf[nbhdCols].to_numpy(dtype=np.float64)
    nbhdId = np.where(nbhdMat.sum(axis=1) > 0, np.argmax(nbhdMat, axis=1), len(nbhdCols))
    out["neighbourhood_id"] = nbhdId.astype(np.float64)
    out["raw_x_nan_count"] = xDf.isna().sum(axis=1).astype(np.float64)
    return out

def extractTextFeatures(rawTexts):
    titles, descs, rows = [], [], []
    for raw in rawTexts:
        # each line is "<title> . <description>"; a " ." at the end means no description
        line = raw[:-2] if " . " not in raw and raw.endswith(" .") else raw
        rawTitle, _, rawDesc = line.partition(" . ")
        title, desc = (" ".join(stripHtmlTags(html.unescape(part)).split()) for part in (rawTitle, rawDesc))
        titles.append(title)
        descs.append(desc)
        full = f"{title} {desc}".strip()

        f = {
            "txt_br_count": float(countBrTags(raw)),
            "txt_title_len": float(len(title)),
            "txt_desc_len": float(len(desc)),
            "txt_full_len": float(len(full)),
            "txt_log_desc_len": math.log1p(len(desc)),
            "txt_desc_empty": float(len(desc) < 5),
            "txt_title_words": float(len(title.split())),
            "txt_desc_words": float(len(desc.split())),
            "txt_title_upper_ratio": sum(1 for c in title if c.isupper()) / max(len(title), 1),
            "txt_title_exclam": float(title.count("!")),
            "txt_title_pipe": float(title.count("|") + title.count("•") + title.count("/")),
            "txt_non_ascii_cnt": float(sum(1 for c in full if ord(c) > 127)),
            "txt_has_cjk": float(any(lo <= ch <= hi for ch in full for lo, hi in cjkRanges)),
            "txt_has_unit_num_title": float(hasUnitNumber(title)),
            "txt_title_digit_cnt": float(sum(1 for c in title if c.isdigit())),
            "txt_walk_score": walkScore(full),
        }
        f["txt_has_dollar"], f["txt_dollar_min"] = dollarMin(full)

        fullLow, titleLow = lower(full), lower(title)
        for kwName, words in kwWords.items():
            f[kwName] = float(mentions(fullLow, words))
        for kwName in titleKwSubset:
            f[f"t_{kwName}"] = float(mentions(titleLow, kwWords[kwName]))

        # size numbers: use the title first, then the description if needed
        brT, brD = extractBedrooms(title), extractBedrooms(desc)
        baT, baD = extractBaths(title), extractBaths(desc)
        gT, gD = (max(counts(t, [guestsAt], 1, 30), default=np.nan) for t in (title, desc))
        bedsT, bedsD = (max(counts(t, [bedsCountAt], 1, 20), default=np.nan) for t in (title, desc))
        sqftVals = (float(n.replace(",", "")) for n in captures(full, sqftAt))  # "1,200" -> 1200.0
        sqft = max((v for v in sqftVals if 80 <= v <= 15000), default=np.nan)
        unitsT, unitsF = (max(counts(t, [unitsAt], 2, 20), default=1.0) for t in (title, full))
        stories = max(counts(full, [storiesAt], 1, 6), default=np.nan)

        isStudio = bool(f["kw_studio"] or f["t_kw_studio"])
        isPrivRoom = bool(f["kw_private_room"] or f["t_kw_private_room"] or f["kw_shared_room"] or f["t_kw_room_in"])
        brBest = brT if not np.isnan(brT) else brD
        if np.isnan(brBest) and (isStudio or isPrivRoom):
            brBest = 0.0 if isStudio else 0.5  # keeps a private room apart from a whole 1-bedroom place
        # a private room inside a bigger shared home counts as half a bedroom
        brEff = 0.5 if isPrivRoom and f["kw_shared_space"] == 1.0 and brBest >= 2.0 else brBest
        baBest = baT if not np.isnan(baT) else baD
        gBest = gT if not np.isnan(gT) else gD

        f.update({
            "txt_bed_types_cnt": sum(f[k] for k in ["kw_bed_king", "kw_bed_queen", "kw_bed_full", "kw_bed_twin_bunk", "kw_bed_sofa"]),
            "txt_bedrooms_title": brT,
            "txt_bedrooms_desc": brD,
            "txt_bedrooms_best": brBest,
            "txt_bedrooms_eff": brEff,
            "txt_bedrooms_found": float(not np.isnan(brBest)),
            "txt_log_bedrooms_eff": np.log1p(brEff),
            "txt_baths_title": baT,
            "txt_baths_best": baBest,
            "txt_baths_found": float(not np.isnan(baBest)),
            "txt_guests_best": gBest,
            "txt_guests_found": float(not np.isnan(gBest)),
            "txt_log_guests": np.log1p(gBest),
            "txt_beds_best": bedsT if not np.isnan(bedsT) else bedsD,
            "txt_sqft": sqft,
            "txt_log_sqft": np.log1p(sqft),
            "txt_sqft_found": float(not np.isnan(sqft)),
            "txt_units_title": unitsT,
            "txt_units_full": unitsF,
            "txt_multi_unit_listing": float(unitsT >= 2.0 or unitsF >= 2.0),
            "txt_stories": stories,
        })

        # rough room type: 0=room, 1=studio, 2=hotel, 3=apartment/condo, 4=house, 5=other
        if f["kw_shared_room"] or ((isPrivRoom or f["kw_shared_space"]) and not f["kw_entire"]):
            f["txt_room_type_cat"] = 0.0
        elif isStudio and (np.isnan(brEff) or brEff <= 0.5):
            f["txt_room_type_cat"] = 1.0
        elif f["kw_hotel"]:
            f["txt_room_type_cat"] = 2.0
        elif f["kw_house"] or f["kw_townhouse"] or f["kw_boat"]:
            f["txt_room_type_cat"] = 4.0
        elif f["kw_condo"] or f["kw_apartment"] or f["kw_cottage_adu"]:
            f["txt_room_type_cat"] = 3.0
        else:
            f["txt_room_type_cat"] = 5.0

        f["txt_luxury_amen_cnt"] = sum(f[k] for k in [
            "kw_luxury", "kw_hottub", "kw_sauna", "kw_pool", "kw_view", "kw_waterfront",
            "kw_rooftop", "kw_games", "kw_fireplace", "kw_concierge", "kw_ac",
        ])
        f["txt_basic_amen_cnt"] = sum(f[k] for k in [
            "kw_parking", "kw_full_kitchen", "kw_laundry", "kw_outdoor", "kw_workspace", "kw_ac",
        ])
        f["txt_budget_cue_cnt"] = sum(f[k] for k in [
            "kw_private_room", "kw_shared_room", "kw_shared_space", "kw_shared_bath",
            "kw_cozy_budget", "kw_longterm_text", "kw_kitchenette", "txt_has_cjk",
        ])
        # NaN (no value) unless the bedroom count is known and above 0
        f["txt_baths_per_br"] = baBest / brEff if brEff > 0 else np.nan
        f["txt_guests_per_br"] = gBest / brEff if brEff > 0 else np.nan
        rows.append(f)

    return pd.DataFrame(rows), titles, descs

def buildTabularFeatures(xDf, rawTexts):
    structDf = buildStructuredFeatures(xDf).reset_index(drop=True)
    textDf, titles, descs = extractTextFeatures(rawTexts)
    df = pd.concat([structDf, textDf.reset_index(drop=True)], axis=1)

    shortStay = (df["minimum_nights"] <= 3).astype(np.float64)
    df["ix_longterm_room"] = df["min_nights_ge28"] * (df["txt_room_type_cat"] == 0.0).astype(np.float64)
    df["ix_shortterm_house"] = shortStay * (df["txt_room_type_cat"] == 4.0).astype(np.float64)
    df["ix_shortterm_hotel"] = shortStay * df["kw_hotel"]
    df["ix_br_x_shortterm"] = df["txt_bedrooms_eff"].fillna(1.0) * (1.0 - df["min_nights_ge28"])
    df["ix_br_div_dist_dt"] = df["txt_bedrooms_eff"].fillna(1.0) / (df["dist_pike_place_km"] + 1.0)
    df["ix_lux_x_shortterm"] = df["txt_luxury_amen_cnt"] * (1.0 - df["min_nights_ge28"])
    df["ix_chain_x_hotel"] = df["host_is_chain_100"] * df["kw_hotel"]
    df["ix_pro_x_longterm"] = df["host_is_pro_10"] * df["min_nights_ge28"]

    # rough host id built from the host's listing counts
    hlcInt = df["host_listings_count"].fillna(-1).astype(int)
    chlcInt = df["calculated_host_listings_count"].fillna(-1).astype(int)
    df["host_sig_code"] = (hlcInt * 10000 + chlcInt).astype(np.float64)
    return df, titles, descs

def cosineKnnPredict(queryMat, refMat, refY, globalMean):
    sims = (queryMat @ refMat.T).toarray().astype(np.float64)
    kMax = min(15, sims.shape[1])
    topIdx = np.argpartition(-sims, kth=kMax - 1, axis=1)[:, :kMax]
    rowIdx = np.arange(sims.shape[0])[:, None]
    topSims = sims[rowIdx, topIdx]
    order = np.argsort(-topSims, axis=1)
    topIdx = topIdx[rowIdx, order]
    topSims = np.clip(topSims[rowIdx, order], 0.0, 1.0)
    topY = refY[topIdx]

    def shrunkMean(power, priorW):
        # average price of the 10 closest matches (closer ones count more), pulled toward the overall average
        w = np.power(topSims[:, :10], power)
        return ((w * topY[:, :10]).sum(axis=1) + priorW * globalMean) / (w.sum(axis=1) + priorW)

    w1 = topSims[:, 0] ** 2
    return {
        "max_sim": topSims[:, 0],
        "mean_sim5": np.mean(topSims[:, :5], axis=1),
        "pred_top1": w1 * topY[:, 0] + (1.0 - w1) * globalMean,
        "pred_sharp": shrunkMean(6.0, 0.015),
        "pred_k10": shrunkMean(2.0, 0.25),
        "median_k5": np.median(topY[:, :5], axis=1),
        "std_k5": np.std(topY[:, :5], axis=1),
    }

def spatialKnnPredict(queryCoordsRad, refCoordsRad, refY, globalMean):
    nn = NearestNeighbors(n_neighbors=min(50, len(refCoordsRad)), metric="haversine", algorithm="ball_tree")
    distsRad, idxs = nn.fit(refCoordsRad).kneighbors(queryCoordsRad)
    distsKm = distsRad * 6371.0
    nbrY = refY[idxs]

    out = {
        "geo_min_dist_km": distsKm[:, 0],
        "geo_density_500m": (distsKm <= 0.5).sum(axis=1).astype(np.float64),
        "geo_density_150m": (distsKm <= 0.15).sum(axis=1).astype(np.float64),
    }
    for k, priorW in [(5, 0.5), (15, 1.0), (50, 2.0)]:
        kk = min(k, distsKm.shape[1])
        w = 1.0 / (distsKm[:, :kk] + 0.05)
        out[f"geo_knn_pred_k{k}"] = ((w * nbrY[:, :kk]).sum(axis=1) + priorW * globalMean) / (w.sum(axis=1) + priorW)

    closeMask = distsKm <= 0.15
    closeW = np.where(closeMask, 1.0 / (distsKm + 0.01), 0.0)
    out["geo_close150m_pred"] = ((closeW * nbrY).sum(axis=1) + 5.0 * globalMean) / (closeW.sum(axis=1) + 5.0)
    out["geo_close150m_cnt"] = closeMask.sum(axis=1).astype(np.float64)
    out["geo_knn_median_k15"] = np.median(nbrY[:, : min(15, nbrY.shape[1])], axis=1)
    return out

def sameHostKnnPredict(queryDf, queryTfidf, refDf, refTfidf, refY, globalMean):
    # compare each listing from a host with many listings to that host's training listings
    qSig = queryDf["host_sig_code"].to_numpy()
    qChlc = queryDf["calculated_host_listings_count"].to_numpy()
    qLat, qLon = queryDf["latitude"].to_numpy(), queryDf["longitude"].to_numpy()
    qRt = queryDf["txt_room_type_cat"].to_numpy()
    rSig = refDf["host_sig_code"].to_numpy()
    rLat, rLon = refDf["latitude"].to_numpy(), refDf["longitude"].to_numpy()
    rRt = refDf["txt_room_type_cat"].to_numpy()
    sigToRows = {sig: np.where(rSig == sig)[0] for sig in np.unique(rSig)}

    names = ["textw", "geow", "median", "rt_median", "max_sim", "min_dist_km"]
    out = {name: np.full(len(queryDf), np.nan) for name in names}
    out["match_cnt"] = np.zeros(len(queryDf))
    for i in range(len(queryDf)):
        cand = sigToRows.get(qSig[i])
        if qChlc[i] < 2 or cand is None:
            continue
        candY = refY[cand]
        sims = np.clip((queryTfidf[i] @ refTfidf[cand].T).toarray().ravel(), 0.0, 1.0)
        dKm = haversineKm(rLat[cand], rLon[cand], float(qLat[i]), float(qLon[i]))
        out["match_cnt"][i] = float(len(cand))
        out["max_sim"][i] = float(np.max(sims))
        out["min_dist_km"][i] = float(np.min(dKm))
        out["median"][i] = float(np.median(candY))
        sameRt = rRt[cand] == qRt[i]
        if np.any(sameRt):
            out["rt_median"][i] = float(np.median(candY[sameRt]))
        wT = np.power(sims + 0.05, 3.0)
        out["textw"][i] = float((np.sum(wT * candY) + 0.05 * globalMean) / (np.sum(wT) + 0.05))
        wG = 1.0 / (dKm + 0.1)
        out["geow"][i] = float((np.sum(wG * candY) + 0.2 * globalMean) / (np.sum(wG) + 0.2))

    return {
        "same_host_pred_textw": out["textw"],
        "same_host_pred_geow": out["geow"],
        "same_host_pred_median": out["median"],
        "same_host_rt_pred_median": out["rt_median"],
        "same_host_max_sim": out["max_sim"],
        "same_host_min_dist_km": out["min_dist_km"],
        "same_host_match_cnt": out["match_cnt"],
    }

def smoothedTargetEncode(queryKeys, refKeys, refY, globalMean, m):
    # per group: (sum + m * overall average) / (count + m), plus how many training rows the group has
    agg = pd.DataFrame({"k": refKeys, "y": refY}).groupby("k")["y"].agg(["count", "sum"])
    stats = agg.reindex(queryKeys).fillna(0.0)
    cnts = stats["count"].to_numpy(dtype=np.float64)
    return (stats["sum"].to_numpy(dtype=np.float64) + m * globalMean) / (cnts + m), cnts

wordTfidf = dict(sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
charTfidf = dict(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
knnTfidf = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")

# (name, input table, alpha penalty) for each first-layer ridge model
ridgeSpecs = [
    ("ridge_all_a5", "all", 5.0),
    ("ridge_all_a15", "all", 15.0),
    ("ridge_qt_a10", "all_qt", 10.0),
    ("ridge_text_a2", "text", 2.5),
    ("ridge_text_a12", "text", 12.0),
    ("ridge_title_a3", "title", 3.0),
    ("ridge_desc_a5", "desc", 5.0),
]

def designMatrices(xTw, xTc, xDw, xDc, xTabStd, xTabQt):
    # build the ridge inputs (by name) and the SVD input from the four TF-IDF word-score tables and the number table
    xText = sparse.hstack([xTw * 1.4, xTc * 1.1, xDw, xDc * 0.8], format="csr")
    mats = {
        "title": sparse.hstack([xTw, xTc], format="csr"),
        "desc": sparse.hstack([xDw, xDc], format="csr"),
        "text": xText,
        "all": sparse.hstack([xText, sparse.csr_matrix(xTabStd * 0.25)], format="csr"),
        "all_qt": sparse.hstack([xText, sparse.csr_matrix(xTabQt * 0.20)], format="csr"),
    }
    return mats, sparse.hstack([xTw * 1.4, xDw], format="csr")

def snakeToCamel(name):
    # "cb_d6_params" -> "cbD6Params", "meta_builder_" -> "metaBuilder_"
    core = name.strip("_")
    if "_" not in core:
        return name
    lead = name[: len(name) - len(name.lstrip("_"))]
    trail = name[len(name.rstrip("_")):]
    first, *rest = [p for p in core.split("_") if p]
    return lead + first.lower() + "".join(p[0].upper() + p[1:].lower() for p in rest) + trail

class CamelCaseStateMixin:
    # models saved before the camelCase rename use snake_case names, so rename them on load
    def __setstate__(self, state):
        self.__dict__.update({snakeToCamel(k): v for k, v in state.items()})

class OOFMetaFeatureBuilder(CamelCaseStateMixin):
    # builds first-layer helper predictions (text ridge, SVD + SVR/Huber, nearest neighbours, group averages)

    def __init__(self, svdComponents=48, randomState=471, includeSvr=True):
        self.svdComponents = svdComponents
        self.randomState = randomState
        self.includeSvr = includeSvr
        self.featureNames_ = []

    def fitOneBlock(self, trDf, trTitles, trDescs, trY):
        # the saved model looks up these key names, so do not change them
        numCols = [c for c in trDf.columns if c != "host_sig_code" and not trDf[c].isna().all()]
        nQ = min(500, max(50, len(trDf) // 4))
        block = {
            "global_mean": float(np.mean(trY)),
            "num_cols": numCols,
            "vec_tw": TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=20000, **wordTfidf),
            "vec_tc": TfidfVectorizer(min_df=3, max_features=25000, **charTfidf),
            "vec_dw": TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=35000, **wordTfidf),
            "vec_dc": TfidfVectorizer(min_df=5, max_features=30000, **charTfidf),
            "tab_std_pipe": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
            "tab_qt_pipe": Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("qt", QuantileTransformer(n_quantiles=nQ, output_distribution="normal", random_state=self.randomState)),
            ]),
            "vec_knn_full": TfidfVectorizer(max_features=25000, **knnTfidf),
            "vec_knn_title": TfidfVectorizer(max_features=12000, **knnTfidf),
        }
        # use fit_transform, not fit then transform: the two give slightly different TF-IDF numbers
        xTw, xTc, xDw, xDc = (
            block[key].fit_transform(texts)
            for key, texts in [("vec_tw", trTitles), ("vec_tc", trTitles), ("vec_dw", trDescs), ("vec_dc", trDescs)]
        )
        rawNum = trDf[numCols].to_numpy(dtype=np.float64)
        xTabStd = np.clip(block["tab_std_pipe"].fit_transform(rawNum), -8.0, 8.0)
        xTabQt = np.clip(block["tab_qt_pipe"].fit_transform(rawNum), -5.0, 5.0)
        mats, svdIn = designMatrices(xTw, xTc, xDw, xDc, xTabStd, xTabQt)
        for key, matName, alpha in ridgeSpecs:
            block[key] = Ridge(alpha=alpha, random_state=self.randomState).fit(mats[matName], trY)

        block["svd"] = TruncatedSVD(n_components=self.svdComponents, random_state=self.randomState)
        block["svd_scaler"] = StandardScaler()
        xSvdSc = block["svd_scaler"].fit_transform(block["svd"].fit_transform(svdIn))
        xDenseQt = np.hstack([xTabQt, xSvdSc])
        block["huber_dense"] = HuberRegressor(alpha=50.0, max_iter=500).fit(xDenseQt, trY)
        block["svr_model"] = SVR(C=2.0, epsilon=0.04, gamma="scale").fit(xDenseQt, trY) if self.includeSvr else None

        fullTexts = [f"{t} {t} {d}" for t, d in zip(trTitles, trDescs)]
        block["X_knn_full"] = block["vec_knn_full"].fit_transform(fullTexts).astype(np.float32)
        block["X_knn_title"] = block["vec_knn_title"].fit_transform(trTitles).astype(np.float32)
        block["coords_rad"] = np.radians(trDf[["latitude", "longitude"]].to_numpy(dtype=np.float64))
        block["ref_y"] = trY.astype(np.float64)
        block["ref_df_small"] = trDf[
            ["host_sig_code", "calculated_host_listings_count", "latitude", "longitude", "txt_room_type_cat"]
        ].reset_index(drop=True)

        sig, nbhd = trDf["host_sig_code"].to_numpy(), trDf["neighbourhood_id"].to_numpy()
        lt, rt = trDf["min_nights_ge28"].to_numpy(), trDf["txt_room_type_cat"].to_numpy()
        block["ref_host_sig"] = sig
        block["ref_host_nbhd"] = sig * 100 + nbhd
        block["ref_host_rt"] = sig * 10 + rt
        block["ref_nbhd_lt"] = nbhd * 10 + lt
        block["ref_nbhd_rt"] = nbhd * 10 + rt
        return block

    def transformWithBlock(self, block, qDf, qTitles, qDescs, includeSvd=True):
        xTw, xTc, xDw, xDc = (
            block[key].transform(texts)
            for key, texts in [("vec_tw", qTitles), ("vec_tc", qTitles), ("vec_dw", qDescs), ("vec_dc", qDescs)]
        )
        rawNum = qDf[block["num_cols"]].to_numpy(dtype=np.float64)
        xTabStd = np.clip(block["tab_std_pipe"].transform(rawNum), -8.0, 8.0)
        xTabQt = np.clip(block["tab_qt_pipe"].transform(rawNum), -5.0, 5.0)
        mats, svdIn = designMatrices(xTw, xTc, xDw, xDc, xTabStd, xTabQt)

        feats = {f"meta_{key}": block[key].predict(mats[matName]) for key, matName, _ in ridgeSpecs}
        feats["meta_ridge_title_minus_desc"] = feats["meta_ridge_title_a3"] - feats["meta_ridge_desc_a5"]

        xSvd = block["svd"].transform(svdIn)
        xDenseQt = np.hstack([xTabQt, block["svd_scaler"].transform(xSvd)])
        feats["meta_huber_dense"] = block["huber_dense"].predict(xDenseQt)
        if block["svr_model"] is not None:
            feats["meta_svr_svd_tab"] = block["svr_model"].predict(xDenseQt)

        refY, globalMean = block["ref_y"], block["global_mean"]
        fullTexts = [f"{t} {t} {d}" for t, d in zip(qTitles, qDescs)]
        qKnnFull = block["vec_knn_full"].transform(fullTexts).astype(np.float32)
        for k, v in cosineKnnPredict(qKnnFull, block["X_knn_full"], refY, globalMean).items():
            feats[f"meta_txt_knn_{k}"] = v
        qKnnTitle = block["vec_knn_title"].transform(qTitles).astype(np.float32)
        titleKnn = cosineKnnPredict(qKnnTitle, block["X_knn_title"], refY, globalMean)
        for k in ["max_sim", "pred_sharp", "pred_k10"]:
            feats[f"meta_title_knn_{k}"] = titleKnn[k]

        qCoordsRad = np.radians(qDf[["latitude", "longitude"]].to_numpy(dtype=np.float64))
        for k, v in spatialKnnPredict(qCoordsRad, block["coords_rad"], refY, globalMean).items():
            feats[f"meta_{k}"] = v
        sameHost = sameHostKnnPredict(qDf, qKnnFull, block["ref_df_small"], block["X_knn_full"], refY, globalMean)
        for k, v in sameHost.items():
            feats[f"meta_{k}"] = v

        # smoothed average price per host / neighbourhood / stay length / room type group
        sig, nbhd = qDf["host_sig_code"].to_numpy(), qDf["neighbourhood_id"].to_numpy()
        lt, rt = qDf["min_nights_ge28"].to_numpy(), qDf["txt_room_type_cat"].to_numpy()
        feats["meta_te_host_sig_m3"], hostCnt = smoothedTargetEncode(sig, block["ref_host_sig"], refY, globalMean, 3.0)
        feats["meta_te_host_sig_m15"], _ = smoothedTargetEncode(sig, block["ref_host_sig"], refY, globalMean, 15.0)
        feats["meta_host_sig_train_cnt"] = hostCnt
        for name, queryKeys, refKey, m in [
            ("meta_te_host_sig_nbhd_m3", sig * 100 + nbhd, "ref_host_nbhd", 3.0),
            ("meta_te_host_sig_rt_m2", sig * 10 + rt, "ref_host_rt", 2.0),
            ("meta_te_nbhd_lt_m10", nbhd * 10 + lt, "ref_nbhd_lt", 10.0),
            ("meta_te_nbhd_rt_m10", nbhd * 10 + rt, "ref_nbhd_rt", 10.0),
        ]:
            feats[name], _ = smoothedTargetEncode(queryKeys, block[refKey], refY, globalMean, m)

        if includeSvd:
            for j in range(xSvd.shape[1]):
                feats[f"svd_{j:02d}"] = xSvd[:, j]
        return pd.DataFrame(feats, index=qDf.index)

    def fitTransformOof(self, df, titles, descs, yLog, splits):
        df = df.reset_index(drop=True)
        yLog = np.asarray(yLog, dtype=np.float64)

        # fit the full-train setup and its SVD on train text so train and dev/test get the same SVD columns
        self.fullBlock_ = self.fitOneBlock(df, titles, descs, yLog)
        xSvdFull = self.fullBlock_["svd"].transform(sparse.hstack(
            [self.fullBlock_["vec_tw"].transform(titles) * 1.4, self.fullBlock_["vec_dw"].transform(descs)],
            format="csr",
        ))

        oofParts = []
        for trIdx, vaIdx in splits:
            foldBlock = self.fitOneBlock(
                df.iloc[trIdx].reset_index(drop=True),
                [titles[i] for i in trIdx], [descs[i] for i in trIdx], yLog[trIdx],
            )
            oofParts.append(self.transformWithBlock(
                foldBlock, df.iloc[vaIdx],
                [titles[i] for i in vaIdx], [descs[i] for i in vaIdx], includeSvd=False,
            ))

        oofDf = pd.concat(oofParts, axis=0).sort_index()
        svdCols = [f"svd_{j:02d}" for j in range(xSvdFull.shape[1])]
        oofDf = pd.concat([oofDf, pd.DataFrame(xSvdFull, columns=svdCols, index=oofDf.index)], axis=1)
        self.featureNames_ = list(oofDf.columns)
        return oofDf

    def transform(self, df, titles, descs):
        df = df.reset_index(drop=True)
        return self.transformWithBlock(self.fullBlock_, df, titles, descs, includeSvd=True)[self.featureNames_]
