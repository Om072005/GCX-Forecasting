"""Mumbai locality reference: pincode, coordinates and ERA5 grid zone.

Coverage spans the whole city -- South Mumbai, the island city, both suburban rail corridors
and the harbour belt -- so a model trained on it sees the real spread of the metro rather than
a single point. Dharavi (400017) is included because it is the location the stakeholder asked
about.

Coordinates are locality centroids, accurate to roughly 1-2 km. That is far finer than needed:
2 km is 0.018 degrees of latitude, which moves solar elevation by under 0.02 degrees.

``era5_zone`` groups localities onto shared weather fetches. ERA5 resolves to about 25-31 km,
so all of Mumbai falls into a handful of cells -- fetching all 35 separately would issue 35
API calls to receive near-identical series. The zones are what actually differ.
"""

from __future__ import annotations

# (area, pincode, latitude, longitude, era5_zone)
MUMBAI_LOCALITIES: list[tuple[str, str, float, float, str]] = [
    # --- South Mumbai -------------------------------------------------------------------
    ("Colaba",          "400005", 18.9067, 72.8147, "south"),
    ("Fort",            "400001", 18.9338, 72.8356, "south"),
    ("Marine Lines",    "400020", 18.9432, 72.8236, "south"),
    ("Girgaon",         "400004", 18.9548, 72.8156, "south"),
    ("Tardeo",          "400007", 18.9690, 72.8090, "south"),
    ("Byculla",         "400027", 18.9750, 72.8328, "south"),
    ("Mazgaon",         "400010", 18.9670, 72.8430, "south"),

    # --- Island city / central ----------------------------------------------------------
    ("Sewri",           "400015", 18.9940, 72.8560, "central"),
    ("Parel",           "400012", 19.0032, 72.8397, "central"),
    ("Worli",           "400018", 19.0176, 72.8162, "central"),
    ("Dadar",           "400014", 19.0176, 72.8440, "central"),
    ("Wadala",          "400031", 19.0180, 72.8620, "central"),
    ("Matunga",         "400019", 19.0270, 72.8560, "central"),
    ("Dharavi",         "400017", 19.0380, 72.8538, "central"),
    ("Mahim",           "400016", 19.0430, 72.8400, "central"),
    ("Sion",            "400022", 19.0400, 72.8620, "central"),

    # --- Western suburbs ----------------------------------------------------------------
    ("Bandra West",     "400050", 19.0596, 72.8295, "west_near"),
    ("Khar West",       "400052", 19.0710, 72.8340, "west_near"),
    ("Santacruz West",  "400054", 19.0810, 72.8410, "west_near"),
    ("Vile Parle",      "400057", 19.0990, 72.8470, "west_near"),
    ("Andheri West",    "400058", 19.1197, 72.8464, "west_near"),
    ("Andheri East",    "400069", 19.1140, 72.8700, "west_near"),
    ("Jogeshwari",      "400060", 19.1360, 72.8480, "west_far"),
    ("Goregaon",        "400062", 19.1640, 72.8490, "west_far"),
    ("Malad",           "400064", 19.1860, 72.8480, "west_far"),
    ("Kandivali",       "400067", 19.2040, 72.8520, "west_far"),
    ("Borivali",        "400066", 19.2300, 72.8570, "west_far"),
    ("Dahisar",         "400068", 19.2500, 72.8600, "west_far"),

    # --- Eastern suburbs ----------------------------------------------------------------
    ("Kurla",           "400070", 19.0700, 72.8790, "east"),
    ("Chembur",         "400071", 19.0620, 72.8990, "east"),
    ("Ghatkopar",       "400077", 19.0860, 72.9080, "east"),
    ("Powai",           "400076", 19.1180, 72.9050, "east"),
    ("Vikhroli",        "400083", 19.1100, 72.9270, "east"),
    ("Bhandup",         "400078", 19.1450, 72.9370, "east"),
    ("Mulund",          "400080", 19.1720, 72.9560, "east"),

    # --- Harbour belt -------------------------------------------------------------------
    ("Trombay",         "400088", 19.0000, 72.9200, "harbour"),
    ("Mankhurd",        "400043", 19.0480, 72.9300, "harbour"),
]

# One representative coordinate per ERA5 cell -- these are what actually get fetched.
ERA5_ZONES: dict[str, tuple[float, float]] = {
    "south":     (18.9400, 72.8250),
    "central":   (19.0200, 72.8450),
    "west_near": (19.0900, 72.8450),
    "west_far":  (19.2000, 72.8520),
    "east":      (19.1000, 72.9100),
    "harbour":   (19.0200, 72.9250),
}

# The two other cities already present in the shipped dataset.
OTHER_CITIES: dict[str, tuple[str, float, float]] = {
    "Pune":   ("411001", 18.5204, 73.8567),
    "Nagpur": ("440001", 21.1458, 79.0882),
}

# Mumbai is BEST/Adani/Tata territory, not MSEDCL. The shipped dataset labels every user
# MSEDCL, which is wrong for Mumbai and makes the one-hot a useless constant.
MUMBAI_DISCOM_BY_ZONE: dict[str, str] = {
    "south":     "BEST",
    "central":   "BEST",
    "west_near": "Adani Electricity",
    "west_far":  "Adani Electricity",
    "east":      "Adani Electricity",
    "harbour":   "Tata Power",
}


def locality_table() -> list[dict]:
    """Flat records, ready to merge onto a user profile frame."""
    return [
        {
            "area": area, "pincode": pincode, "latitude": lat, "longitude": lon,
            "era5_zone": zone, "city": "Mumbai",
            "discom": MUMBAI_DISCOM_BY_ZONE[zone],
        }
        for area, pincode, lat, lon, zone in MUMBAI_LOCALITIES
    ]
