"""Declarative spec of a quick-commerce catalog.

Brands are fictional on purpose: the simulator must never be mistaken for real
retailer data. Each product type carries the attributes a shopper actually
types into a quick-commerce search bar: brand, variant and pack size.

`aliases_seen` are Hinglish / colloquial names that the production lexicon
knows. `aliases_unseen` are spelling variants that only the *simulated users*
type; the system never sees them in any dictionary, so it has to handle them
through spell correction, character n-gram embeddings or learned query
understanding. That split keeps the evaluation from being trivially solved by
a lookup table.
"""
from __future__ import annotations

# category -> list of (type_key, display, variants, sizes(value, unit), base_price_per_unit, veg, aliases_seen, aliases_unseen)
# base price is for the first size listed.
CATALOG_SPEC: dict[str, list[tuple]] = {
    "dairy": [
        ("milk", "Milk", ["Toned", "Full Cream", "Double Toned", "Cow", "Lactose Free"], [(500, "ml"), (1, "l"), (6, "l")], 30, True, ["doodh"], ["dudh", "dood"]),
        ("curd", "Curd", ["Plain", "Probiotic", "Low Fat"], [(200, "g"), (400, "g"), (1, "kg")], 25, True, ["dahi"], ["dahee", "dhai"]),
        ("paneer", "Paneer", ["Fresh", "Malai", "Low Fat"], [(200, "g"), (500, "g")], 90, True, [], ["panir", "panner"]),
        ("butter", "Butter", ["Salted", "Unsalted", "Garlic"], [(100, "g"), (500, "g")], 58, True, ["makhan"], ["makkhan"]),
        ("ghee", "Ghee", ["Cow", "Buffalo", "A2"], [(500, "ml"), (1, "l")], 330, True, [], ["ghi"]),
        ("cheese", "Cheese", ["Slices", "Cubes", "Mozzarella", "Spread"], [(200, "g"), (400, "g")], 120, True, [], ["chese"]),
    ],
    "bakery": [
        ("bread", "Bread", ["White", "Brown", "Multigrain", "Whole Wheat", "Sandwich"], [(400, "g"), (800, "g")], 45, True, ["double roti"], ["bred"]),
        ("pav", "Pav", ["Ladi", "Butter"], [(250, "g")], 30, True, [], ["paav"]),
        ("cake", "Cake", ["Chocolate", "Vanilla", "Fruit"], [(250, "g")], 120, True, [], ["kek"]),
        ("rusk", "Rusk", ["Elaichi", "Suji", "Milk"], [(200, "g"), (600, "g")], 40, True, ["toast"], ["rask"]),
    ],
    "fruits_vegetables": [
        ("onion", "Onion", ["Red", "White"], [(500, "g"), (1, "kg"), (2, "kg")], 22, True, ["pyaz", "kanda"], ["pyaaz", "piyaz"]),
        ("tomato", "Tomato", ["Hybrid", "Desi", "Cherry"], [(500, "g"), (1, "kg")], 25, True, ["tamatar"], ["tamater", "tamatr"]),
        ("potato", "Potato", ["Regular", "Baby"], [(1, "kg"), (2, "kg")], 30, True, ["aloo"], ["alu", "aaloo"]),
        ("banana", "Banana", ["Robusta", "Elaichi", "Raw"], [(6, "pc"), (12, "pc")], 40, True, ["kela"], ["kele"]),
        ("apple", "Apple", ["Shimla", "Kinnaur", "Green", "Fuji"], [(4, "pc"), (1, "kg")], 120, True, ["seb"], ["saeb", "sebh"]),
        ("lemon", "Lemon", ["Regular"], [(250, "g"), (500, "g")], 30, True, ["nimbu"], ["nimboo", "neebu"]),
        ("coriander", "Coriander", ["Fresh"], [(100, "g")], 15, True, ["dhania"], ["dhaniya", "dhanya"]),
        ("ginger", "Ginger", ["Fresh"], [(100, "g"), (250, "g")], 20, True, ["adrak"], ["adrakh"]),
        ("garlic", "Garlic", ["Regular", "Peeled"], [(100, "g"), (250, "g")], 35, True, ["lahsun"], ["lehsun", "lasun"]),
        ("green_chilli", "Green Chilli", ["Regular"], [(100, "g")], 12, True, ["hari mirch", "mirchi"], ["mirch", "hari mirchi"]),
        ("mango", "Mango", ["Alphonso", "Kesar", "Dasheri"], [(1, "kg"), (6, "pc")], 180, True, ["aam"], ["aamm"]),
    ],
    "staples": [
        ("atta", "Atta", ["Whole Wheat", "Multigrain", "Chakki Fresh"], [(1, "kg"), (5, "kg"), (10, "kg")], 55, True, ["gehu atta", "wheat flour"], ["aata", "gehun atta"]),
        ("rice", "Rice", ["Basmati", "Sona Masoori", "Brown", "Kolam"], [(1, "kg"), (5, "kg")], 90, True, ["chawal"], ["chaawal", "chaval"]),
        ("toor_dal", "Toor Dal", ["Unpolished", "Regular"], [(500, "g"), (1, "kg")], 85, True, ["arhar dal"], ["tur dal", "tuvar dal"]),
        ("moong_dal", "Moong Dal", ["Yellow", "Green", "Chilka"], [(500, "g"), (1, "kg")], 75, True, [], ["mung dal", "moong daal"]),
        ("sugar", "Sugar", ["Refined", "Brown", "Sulphurless"], [(1, "kg"), (5, "kg")], 48, True, ["cheeni", "shakkar"], ["chini", "shakar"]),
        ("salt", "Salt", ["Iodised", "Rock", "Black"], [(1, "kg")], 25, True, ["namak"], ["namakk", "nmak"]),
        ("cooking_oil", "Cooking Oil", ["Sunflower", "Mustard", "Groundnut", "Rice Bran"], [(1, "l"), (5, "l")], 150, True, ["tel"], ["oill", "sarson tel"]),
        ("turmeric", "Turmeric Powder", ["Regular", "Lakadong"], [(100, "g"), (200, "g")], 35, True, ["haldi"], ["haldee", "hldi"]),
        ("cumin", "Cumin Seeds", ["Regular"], [(100, "g")], 60, True, ["jeera"], ["jira", "zeera"]),
        ("besan", "Besan", ["Regular", "Fine"], [(500, "g"), (1, "kg")], 60, True, ["gram flour"], ["baisan"]),
    ],
    "snacks": [
        ("chips", "Potato Chips", ["Salted", "Masala", "Cream & Onion", "Tomato"], [(50, "g"), (100, "g")], 20, True, ["wafers"], ["chipps", "chip"]),
        ("namkeen", "Namkeen", ["Aloo Bhujia", "Moong Dal", "Mixture", "Khatta Meetha"], [(200, "g"), (400, "g")], 50, True, ["bhujia"], ["namkin", "nmkeen"]),
        ("biscuits", "Biscuits", ["Glucose", "Cream", "Digestive", "Marie", "Butter Cookies"], [(100, "g"), (250, "g")], 25, True, ["cookies"], ["biscut", "biskit"]),
        ("popcorn", "Popcorn", ["Butter", "Caramel", "Salted"], [(60, "g")], 30, True, [], ["popcon"]),
        ("dry_fruits", "Almonds", ["California", "Mamra"], [(250, "g"), (500, "g")], 250, True, ["badam"], ["badaam"]),
    ],
    "beverages": [
        ("tea", "Tea", ["Leaf", "Dust", "Green", "Masala"], [(250, "g"), (500, "g")], 120, True, ["chai", "chai patti"], ["chay", "chai pati"]),
        ("coffee", "Coffee", ["Instant", "Filter", "Cold Brew"], [(50, "g"), (100, "g"), (200, "g")], 150, True, [], ["cofee", "kaafi"]),
        ("soft_drink", "Soft Drink", ["Cola", "Lemon", "Orange", "Diet Cola"], [(750, "ml"), (2, "l")], 40, True, ["cold drink"], ["colddrink", "cold drinks"]),
        ("juice", "Juice", ["Mango", "Mixed Fruit", "Orange", "Guava"], [(200, "ml"), (1, "l")], 25, True, [], ["jus", "juse"]),
        ("water", "Packaged Water", ["Mineral", "Alkaline"], [(1, "l"), (20, "l")], 20, True, ["paani", "bisleri"], ["pani"]),
        ("energy_drink", "Energy Drink", ["Original", "Sugar Free"], [(250, "ml")], 110, True, [], ["enrgy drink"]),
    ],
    "instant_food": [
        ("noodles", "Instant Noodles", ["Masala", "Chicken", "Atta", "Hakka"], [(70, "g"), (280, "g")], 14, True, ["maggi"], ["nudles", "noodels"]),
        ("pasta", "Pasta", ["Penne", "Fusilli", "Macaroni"], [(500, "g")], 90, True, [], ["psta"]),
        ("oats", "Oats", ["Rolled", "Masala", "Steel Cut"], [(500, "g"), (1, "kg")], 110, True, [], ["otes", "oat"]),
        ("cornflakes", "Corn Flakes", ["Original", "Honey", "Chocolate"], [(250, "g"), (500, "g")], 120, True, ["cereal"], ["cornflaks"]),
        ("ketchup", "Tomato Ketchup", ["Classic", "No Onion No Garlic", "Hot & Sweet"], [(500, "g"), (1, "kg")], 110, True, ["sauce"], ["kechup", "ketchap"]),
    ],
    "meat_eggs": [
        ("eggs", "Eggs", ["White", "Brown", "Free Range"], [(6, "pc"), (12, "pc"), (30, "pc")], 50, False, ["anda", "ande"], ["anday", "egg"]),
        ("chicken", "Chicken", ["Curry Cut", "Boneless Breast", "Drumsticks"], [(500, "g"), (1, "kg")], 180, False, ["murga"], ["chiken", "chikken"]),
        ("fish", "Fish", ["Rohu", "Basa Fillet", "Pomfret"], [(500, "g")], 220, False, ["machli"], ["machhli", "fsh"]),
        ("mutton", "Mutton", ["Curry Cut", "Keema"], [(500, "g")], 450, False, ["gosht"], ["muton"]),
    ],
    "personal_care": [
        ("soap", "Bathing Soap", ["Sandal", "Neem", "Aloe Vera", "Lime"], [(100, "g"), (4, "pc")], 40, True, ["sabun"], ["saabun", "sop"]),
        ("shampoo", "Shampoo", ["Anti Dandruff", "Smooth", "Herbal"], [(180, "ml"), (340, "ml")], 180, True, [], ["shampu", "shampo"]),
        ("toothpaste", "Toothpaste", ["Herbal", "Whitening", "Sensitive", "Gel"], [(100, "g"), (200, "g")], 90, True, ["manjan"], ["tooth paste", "toothpast"]),
        ("hair_oil", "Hair Oil", ["Coconut", "Amla", "Almond"], [(200, "ml"), (500, "ml")], 110, True, ["nariyal tel"], ["hairoil"]),
        ("sanitary_pads", "Sanitary Pads", ["Regular", "XL", "Overnight"], [(8, "pc"), (30, "pc")], 90, True, ["pads"], ["sanitry pads"]),
    ],
    "household": [
        ("detergent", "Detergent Powder", ["Front Load", "Top Load", "Matic"], [(1, "kg"), (4, "kg")], 120, True, ["surf"], ["detergant", "detergnt"]),
        ("dishwash", "Dishwash Liquid", ["Lemon", "Gel"], [(500, "ml"), (1, "l")], 110, True, ["bartan sabun"], ["dish wash", "dishwasher liquid"]),
        ("floor_cleaner", "Floor Cleaner", ["Lavender", "Pine", "Citrus"], [(1, "l")], 190, True, ["phenyl"], ["floor clener", "phenol"]),
        ("garbage_bags", "Garbage Bags", ["Small", "Medium", "Large"], [(30, "pc")], 99, True, ["dustbin bags"], ["garbge bags"]),
        ("tissues", "Tissue Paper", ["Facial", "Kitchen Roll", "Toilet Roll"], [(4, "pc"), (12, "pc")], 99, True, [], ["tisue", "tissu"]),
    ],
    "baby_care": [
        ("diapers", "Diapers", ["Newborn", "Small", "Medium", "Large", "XL"], [(20, "pc"), (60, "pc")], 350, True, ["pampers"], ["diaper", "dipers"]),
        ("baby_wipes", "Baby Wipes", ["Aloe", "Unscented"], [(72, "pc")], 150, True, [], ["babywipes", "wipes"]),
    ],
    "sweets_chocolates": [
        ("chocolate", "Chocolate", ["Milk", "Dark", "Fruit & Nut", "White"], [(40, "g"), (150, "g")], 50, True, [], ["choclate", "chocolat"]),
        ("ice_cream", "Ice Cream", ["Vanilla", "Chocolate", "Butterscotch", "Kulfi"], [(100, "ml"), (700, "ml")], 40, True, [], ["icecream", "ice crem"]),
        ("indian_sweets", "Sweets", ["Gulab Jamun", "Rasgulla", "Kaju Katli", "Soan Papdi"], [(500, "g"), (1, "kg")], 200, True, ["mithai"], ["mithaai", "sweet"]),
    ],
}

# Weight of one piece, for types whose packs mix pieces with weight ("4 pc" and "1 kg" apples). The pricing
# code refuses to compare pieces with grams without it (quickrank/data/pricing.py). Typical Indian retail
# weights: an apple ~180 g, a mango ~250 g, a bathing-soap bar 100 g.
PIECE_SIZE: dict[str, tuple[float, str]] = {
    "apple": (180, "g"),
    "mango": (250, "g"),
    "soap": (100, "g"),
}

CATEGORY_DISPLAY = {
    "dairy": "Dairy",
    "bakery": "Bakery",
    "fruits_vegetables": "Fruits & Vegetables",
    "staples": "Atta, Rice & Dal",
    "snacks": "Snacks & Munchies",
    "beverages": "Cold Drinks & Beverages",
    "instant_food": "Instant & Breakfast",
    "meat_eggs": "Meat, Fish & Eggs",
    "personal_care": "Personal Care",
    "household": "Cleaning Essentials",
    "baby_care": "Baby Care",
    "sweets_chocolates": "Sweets & Chocolates",
}

# Broad intents users type that name a category, not a product.
CATEGORY_QUERIES = {
    "dairy": ["dairy", "dairy products"],
    "bakery": ["bakery", "bakery items"],
    "fruits_vegetables": ["vegetables", "sabzi", "fruits"],
    "staples": ["groceries", "staples", "kirana"],
    "snacks": ["snacks", "munchies"],
    "beverages": ["drinks", "beverages"],
    "instant_food": ["breakfast", "instant food"],
    "meat_eggs": ["non veg", "meat"],
    "personal_care": ["personal care", "toiletries"],
    "household": ["cleaning", "household"],
    "baby_care": ["baby care", "baby products"],
    "sweets_chocolates": ["sweets", "desserts"],
}

# Syllables used to mint fictional brand names deterministically.
BRAND_SYLLABLES = ["Gau", "Shri", "Nava", "Desi", "Urja", "Sona", "Kesa", "Amri", "Vrin", "Tara", "Pura", "Hari",
                   "Mitti", "Neel", "Roop", "Sakhi", "Vasu", "Jivi", "Lal", "Nimi", "Ruchi", "Saaf", "Tej", "Zest"]
BRAND_SUFFIXES = ["gram", "dhara", "farms", "foods", "kart", "ganga", "valley", "naturals", "mart", "bhog", "leaf", "pure"]
