"""
Generate a labeled, realistic-looking transaction dataset.

Real bank descriptions are noisy: payment-processor prefixes ("SQ *", "TST*"),
store numbers, city/state suffixes, abbreviations, truncation and typos.
We simulate those so that the classifier has to learn from messy text.

Outputs
-------
data/transactions.csv      labeled training data (several simulated users)
data/sample_statement.csv  an unlabeled statement for the demo app; it uses
                           merchants that never appear in the training data
"""
import os
import numpy as np
import pandas as pd

RNG=np.random.default_rng(6140)

#Merchants per category
MERCHANTS={
    "Groceries": ["SAFEWAY", "TRADER JOE'S", "WHOLE FOODS MARKET", "KROGER", "SPROUTS FARMERS MARKET", "99 RANCH MARKET", "LUCKY SUPERMARKET", "H MART", "ALDI", "PUBLIX",
                  "NIJIYA MARKET", "FOOD 4 LESS", "SAVE MART", "GROCERY OUTLET", "MITSUWA MARKETPLACE", "NOB HILL FOODS", "ZANOTTOS FAMILY MARKET", "INSTACART", "COSTCO WHSE",
                  "AMAZON FRESH"],
    "Dining": ["STARBUCKS", "CHIPOTLE", "MCDONALD'S", "PANDA EXPRESS", "IN-N-OUT BURGER", "BLUE BOTTLE COFFEE", "DOMINO'S PIZZA", "PHO HOA RESTAURANT", "TAQUERIA LA BAMBA",
               "SWEETGREEN", "DOORDASH", "UBER EATS", "PHILZ COFFEE", "SUSHI HOUSE", "CHEESECAKE FACTORY", "BOBA GUYS", "TACO BELL", "OLIVE GARDEN", "KOI PALACE",
               "RAMEN NAKAMURA", "GOLDEN DRAGON BBQ", "PIZZA MY HEART"],
    "Transportation": ["SHELL OIL", "CHEVRON", "UBER TRIP", "LYFT RIDE", "CLIPPER CARD", "VTA TRANSIT", "BART", "ARCO", "76 GAS STATION", "VALERO", "PARKMOBILE",
                       "CITY OF SAN JOSE PARKING", "FASTRAK TOLL", "JIFFY LUBE", "COSTCO GAS", "TESLA SUPERCHARGER", "CALTRAIN", "MOBIL"],
    "Shopping": ["AMAZON MKTPLACE PMTS", "TARGET", "WALMART", "BEST BUY", "IKEA", "HOME DEPOT", "MACY'S", "UNIQLO", "NORDSTROM RACK", "ETSY", "TJ MAXX", "APPLE STORE", "NIKE",
                 "SEPHORA", "ROSS STORES", "MARSHALLS", "DAISO", "ULTA BEAUTY", "LOWE'S"],
    "Entertainment": ["AMC THEATRES", "TICKETMASTER", "STEAM GAMES", "PLAYSTATION NETWORK", "BOWLERO", "DAVE & BUSTERS", "CINEMARK", "EVENTBRITE", "TOPGOLF", "MUSEUM OF ART",
                      "SIX FLAGS", "NINTENDO ESHOP", "ROUND1", "STUBHUB", "AMZN DIGITAL", "ESCAPE ROOM SJ"],
    "Utilities": ["PG&E", "COMCAST XFINITY", "AT&T WIRELESS", "VERIZON WIRELESS", "T-MOBILE", "SAN JOSE WATER", "RECOLOGY", "SJCE CLEAN ENERGY", "SPECTRUM", "SONIC INTERNET",
                  "REPUBLIC SERVICES", "CITY WATER DEPT"],
    "Health": ["CVS PHARMACY", "WALGREENS", "KAISER PERMANENTE", "24 HOUR FITNESS", "PLANET FITNESS", "STANFORD HEALTH CARE", "SUTTER HEALTH", "BAY DENTAL", "LENSCRAFTERS",
               "QUEST DIAGNOSTICS", "RITE AID", "ONE MEDICAL", "ORANGETHEORY", "YMCA", "URGENT CARE CLINIC"],
    "Subscriptions": ["NETFLIX.COM", "SPOTIFY USA", "HULU", "DISNEY PLUS", "APPLE.COM/BILL", "GOOGLE STORAGE", "AMAZON PRIME", "YOUTUBE PREMIUM", "ADOBE CREATIVE CLD",
                      "NYTIMES DIGITAL", "DROPBOX", "AUDIBLE", "MICROSOFT 365", "PATREON", "DUOLINGO PLUS", "HBO MAX"],
    "Travel": ["UNITED AIRLINES", "DELTA AIR LINES", "SOUTHWEST AIRLINES", "ALASKA AIRLINES", "MARRIOTT HOTEL", "HILTON HOTELS", "AIRBNB", "EXPEDIA", "BOOKING.COM",
               "HERTZ CAR RENTAL", "ENTERPRISE RENT-A-CAR", "HYATT", "AMTRAK", "JETBLUE", "HOLIDAY INN"],
    "Housing": ["AVALON BAY RENT", "ESSEX PROPERTY MGMT", "EQUITY RESIDENTIAL", "RENT PAYMENT ZELLE", "APARTMENT RENT AUTOPAY", "IRVINE COMPANY APTS", "STATE FARM RENTERS INS",
                "LEMONADE INSURANCE", "PUBLIC STORAGE", "HOA DUES", "MORTGAGE PMT"],
    "Income": ["ACME CORP PAYROLL", "GUSTO PAYROLL", "ADP PAYROLL", "UNIVERSITY PAYROLL", "VENMO CASHOUT", "ZELLE FROM", "IRS TREAS TAX REF", "INTEREST PAYMENT", "STRIPE TRANSFER",
               "UPWORK ESCROW"],
}
CATEGORIES=list(MERCHANTS.keys())

#(median amount, log-normal sigma, expected transactions per month)
PROFILE={
    "Groceries":      (55, 0.6, 7),
    "Dining":         (17, 0.6, 12),
    "Transportation": (30, 0.7, 6),
    "Shopping":       (45, 0.9, 5),
    "Entertainment":  (35, 0.7, 2),
    "Utilities":      (85, 0.4, 3),
    "Health":         (40, 0.8, 2),
    "Subscriptions":  (12, 0.4, 4),
    "Travel":         (280, 0.7, 0.6),
    "Housing":        (2300, 0.1, 1),
    "Income":         (2600, 0.2, 2),
}

#Merchants that are not "rent" or "salary" have their own typical amount
MERCHANT_MEDIAN={"STATE FARM RENTERS INS": 18, "LEMONADE INSURANCE": 14, "PUBLIC STORAGE": 125, "HOA DUES": 380, "VENMO CASHOUT": 75, "ZELLE FROM": 120, "IRS TREAS TAX REF": 850,
                   "INTEREST PAYMENT": 6, "STRIPE TRANSFER": 420, "UPWORK ESCROW": 650}
PRIMARY={"Housing": [m for m in MERCHANTS["Housing"] if m not in MERCHANT_MEDIAN], "Income": [m for m in MERCHANTS["Income"] if m not in MERCHANT_MEDIAN]}

#Merchants whose true category depends on the purchase (ambiguous text)
AMBIGUOUS={"TARGET": ("Groceries", "Shopping"), "WALMART": ("Groceries", "Shopping")}

BILLS={"Utilities", "Subscriptions"}      #charged once per month
ONLINE={"Subscriptions", "Income", "Housing"}
PREFIXES=["SQ *", "TST* ", "POS ", "DEBIT CARD PURCHASE ", "PAYPAL *", "CHECKCARD 1203 ", "PURCHASE AUTHORIZED ON 03/14 ", "SP * "]
CITIES=["SAN JOSE CA", "SANTA CLARA CA", "SUNNYVALE CA", "MOUNTAIN VIEW CA", "OAKLAND CA", "SAN FRANCISCO CA", "CUPERTINO CA", "PALO ALTO CA", "BOSTON MA", "SEATTLE WA",
        "NEW YORK NY", "AUSTIN TX"]
ABBREV={"MARKET": "MKT", "RESTAURANT": "REST", "PHARMACY": "PHARM", "AIRLINES": "AIR", "COFFEE": "COFFE", "STATION": "STN", "PAYMENT": "PMT", "SUPERMARKET": "SPRMKT",
        "INSURANCE": "INS", "HOTEL": "HTL", "FITNESS": "FTNS", "THEATRES": "THTR"}


def noisy_description(merchant: str, category: str)->str:
    """Turn a clean merchant name into a messy bank-statement string."""
    text=merchant
    if RNG.random()<0.25:                       #abbreviations
        for full, short in ABBREV.items():
            text=text.replace(full, short)

    if category=="Income":
        text=RNG.choice([f"DIRECT DEP {text} PPD ID: {RNG.integers(10**6, 10**7)}, {text} DIR DEP", f"ACH CREDIT {text}", text])
    elif category in ONLINE:
        if RNG.random()<0.5:
            text+=f" {RNG.integers(800, 900)}-{RNG.integers(100, 999)}-{RNG.integers(1000, 9999)} CA"
    else:
        if RNG.random()<0.35:
            text=RNG.choice(PREFIXES)+text
        if RNG.random()<0.5:
            text+=f" #{RNG.integers(100, 99999)}"
        if RNG.random()<0.5:
            text+=" "+RNG.choice(CITIES)

    if RNG.random()<0.10:                       #truncation (fixed-width fields)
        text=text[: RNG.integers(18, 28)]
    if RNG.random()<0.05 and len(text)>6:     #typo: drop one character
        i=RNG.integers(1, len(text)-1)
        text=text[:i]+text[i+1:]

    r=RNG.random()                              #inconsistent casing
    if r<0.12:
        text=text.title()
    elif r<0.17:
        text=text.lower()
    return text


def simulate_user(merchants, start, months, scale, spikes=None, label_noise=0.02):
    """Simulate one person's statement. `scale` multiplies monthly frequency."""
    spikes=spikes or {}
    rows=[]
    #each user has a few favourite merchants per category
    favourites={c: RNG.choice(m, size=min(len(m), RNG.integers(3, 7)), replace=False)
                  for c, m in merchants.items()}
    bills={c: list(RNG.choice(merchants[c], size=int(PROFILE[c][2]), replace=False))
             for c in BILLS}
    primary={c: RNG.choice([m for m in merchants[c] if m in PRIMARY[c]]) for c in PRIMARY}
    fixed_amount={}                             #rent, subscriptions, utilities repeat

    for k in range(months):
        month_start=(pd.Timestamp(start)+pd.DateOffset(months=k))
        days=month_start.days_in_month
        for cat, (median, sigma, freq) in PROFILE.items():
            mult=scale.get(cat, 1.0)*spikes.get((k, cat), 1.0)
            if cat in PRIMARY:
                #one landlord/employer per person, plus occasional side items
                picks=[primary[cat]]*int(freq)
                side=[m for m in merchants[cat] if m in MERCHANT_MEDIAN]
                picks+=list(RNG.choice(side, size=RNG.poisson(0.6))) if side else []
            elif cat in BILLS:
                #the same bills every month (occasionally skipped or cancelled)
                picks=[m for m in bills[cat] if RNG.random()<0.95]
            else:
                picks=[RNG.choice(favourites[cat]) if RNG.random()<0.8
                         else RNG.choice(merchants[cat])
                         for _ in range(RNG.poisson(freq*mult))]
            for merchant in picks:
                median=MERCHANT_MEDIAN.get(merchant, PROFILE[cat][0])
                if cat in ("Housing", "Subscriptions", "Utilities"):
                    key=(cat, merchant)
                    if key not in fixed_amount:
                        fixed_amount[key]=round(float(median*RNG.lognormal(0, sigma)), 2)
                    amount=fixed_amount[key]*(1+RNG.normal(0, 0.01 if cat!="Utilities" else 0.12))
                else:
                    amount=median*RNG.lognormal(0, sigma)
                amount=round(float(max(amount, 1.0)), 2)

                label = cat
                if merchant in AMBIGUOUS:          #small basket->groceries
                    label=AMBIGUOUS[merchant][0] if amount<45 and RNG.random()<0.7\
                        else AMBIGUOUS[merchant][1]
                if RNG.random()<label_noise:     #human labeling mistakes
                    label=RNG.choice(CATEGORIES)

                day=1 if merchant==primary.get(cat) and cat=="Housing" else int(RNG.integers(1, days+1))
                rows.append({
                    "date": (month_start+pd.Timedelta(days=day-1)).date(),
                    "description": noisy_description(merchant, cat),
                    "amount": amount if cat=="Income" else -amount,
                    "category": label,
                    "merchant": merchant,
                })
    return rows


def main():
    os.makedirs("data", exist_ok=True)

    #Hold out ~25% of merchants per category: they only appear in the demo
    #statement, so the demo shows how the model handles unseen merchants.
    train_merchants, demo_only={}, {}
    for cat, m in MERCHANTS.items():
        candidates=[x for x in m if x not in AMBIGUOUS]   #ambiguous stay in training
        RNG.shuffle(candidates)
        k=max(1, len(m)//4)
        demo_only[cat]=candidates[:k]
        train_merchants[cat]=[x for x in m if x not in demo_only[cat]]

    personas=[
        {"Dining": 1.5, "Shopping": 0.8},                        #eats out a lot
        {"Groceries": 1.4, "Dining": 0.5, "Health": 1.5},        #cooks, gym
        {"Transportation": 1.8, "Entertainment": 1.5},           #commuter
        {"Shopping": 1.7, "Subscriptions": 1.5},                 #online shopper
        {"Travel": 2.0, "Dining": 1.2},                          #traveller
        {},                                                      #average
    ]
    rows=[]
    for i, scale in enumerate(personas):
        rows+=simulate_user(train_merchants, "2024-01-01", 24, scale)
    train=pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    train.to_csv("data/transactions.csv", index=False)

    #Demo user: mostly known merchants plus unseen ones, with two spending spikes
    demo_pool={c: train_merchants[c]+demo_only[c]*3 for c in MERCHANTS}
    demo_rows=simulate_user(demo_pool, "2025-01-01", 12, {"Dining": 1.3}, spikes={(6, "Travel"): 5.0, (10, "Shopping"): 3.5, (10, "Dining"): 1.8},
                              label_noise=0.0)
    demo=pd.DataFrame(demo_rows).sort_values("date").reset_index(drop=True)
    demo[["date", "description", "amount"]].to_csv("data/sample_statement.csv", index=False)
    demo.to_csv("data/sample_statement_with_labels.csv", index=False)

    print(f"Training rows: {len(train)}  merchants: {train['merchant'].nunique()}")
    print(train["category"].value_counts().to_string())
    print(f"\nDemo statement rows: {len(demo)}")


if __name__=="__main__":
    main()
