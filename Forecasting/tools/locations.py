"""Locality reference for every city in the training set: pincode, coordinates, ERA5 zone.

Replaces the Mumbai-only table. The shipped dataset gave Pune and Nagpur a *single* coordinate
each, so every user in those cities shared one weather series and the model could not learn that
Kothrud and Baramati have different climates. Here each city is resolved into localities and
each locality is mapped onto an ERA5 fetch zone.

``era5_zone`` groups localities onto shared weather fetches. ERA5 resolves to roughly 25-31 km
(finer where ERA5-Land is available), so fetching every locality separately would issue dozens of
calls to receive near-identical series. The zones are what actually differ. Pune district spans
the Western Ghats crest (Lonavala, >3000 mm/yr) to the Baramati rain shadow (<600 mm/yr), which
is a genuine solar-yield gradient and is why Pune carries ten zones rather than one.

Coordinates are locality centroids, accurate to roughly 1-2 km. That is far finer than needed:
2 km is 0.018 degrees of latitude, which moves solar elevation by under 0.02 degrees.
"""

from __future__ import annotations

# (area, pincode, latitude, longitude, era5_zone)
Locality = tuple[str, str, float, float, str]

# =======================================================================================
# Mumbai
# =======================================================================================
MUMBAI_LOCALITIES: list[Locality] = [
    # --- South Mumbai -------------------------------------------------------------------
    ("Colaba",          "400005", 18.9067, 72.8147, "mum_south"),
    ("Fort",            "400001", 18.9338, 72.8356, "mum_south"),
    ("Marine Lines",    "400020", 18.9432, 72.8236, "mum_south"),
    ("Girgaon",         "400004", 18.9548, 72.8156, "mum_south"),
    ("Tardeo",          "400007", 18.9690, 72.8090, "mum_south"),
    ("Byculla",         "400027", 18.9750, 72.8328, "mum_south"),
    ("Mazgaon",         "400010", 18.9670, 72.8430, "mum_south"),

    # --- Island city / central ----------------------------------------------------------
    ("Sewri",           "400015", 18.9940, 72.8560, "mum_central"),
    ("Parel",           "400012", 19.0032, 72.8397, "mum_central"),
    ("Worli",           "400018", 19.0176, 72.8162, "mum_central"),
    ("Dadar",           "400014", 19.0176, 72.8440, "mum_central"),
    ("Wadala",          "400031", 19.0180, 72.8620, "mum_central"),
    ("Matunga",         "400019", 19.0270, 72.8560, "mum_central"),
    ("Dharavi",         "400017", 19.0380, 72.8538, "mum_central"),
    ("Mahim",           "400016", 19.0430, 72.8400, "mum_central"),
    ("Sion",            "400022", 19.0400, 72.8620, "mum_central"),

    # --- Western suburbs ----------------------------------------------------------------
    ("Bandra West",     "400050", 19.0596, 72.8295, "mum_west_near"),
    ("Khar West",       "400052", 19.0710, 72.8340, "mum_west_near"),
    ("Santacruz West",  "400054", 19.0810, 72.8410, "mum_west_near"),
    ("Vile Parle",      "400057", 19.0990, 72.8470, "mum_west_near"),
    ("Andheri West",    "400058", 19.1197, 72.8464, "mum_west_near"),
    ("Andheri East",    "400069", 19.1140, 72.8700, "mum_west_near"),
    ("Jogeshwari",      "400060", 19.1360, 72.8480, "mum_west_far"),
    ("Goregaon",        "400062", 19.1640, 72.8490, "mum_west_far"),
    ("Malad",           "400064", 19.1860, 72.8480, "mum_west_far"),
    ("Kandivali",       "400067", 19.2040, 72.8520, "mum_west_far"),
    ("Borivali",        "400066", 19.2300, 72.8570, "mum_west_far"),
    ("Dahisar",         "400068", 19.2500, 72.8600, "mum_west_far"),

    # --- Eastern suburbs ----------------------------------------------------------------
    ("Kurla",           "400070", 19.0700, 72.8790, "mum_east"),
    ("Chembur",         "400071", 19.0620, 72.8990, "mum_east"),
    ("Ghatkopar",       "400077", 19.0860, 72.9080, "mum_east"),
    ("Powai",           "400076", 19.1180, 72.9050, "mum_east"),
    ("Vikhroli",        "400083", 19.1100, 72.9270, "mum_east"),
    ("Bhandup",         "400078", 19.1450, 72.9370, "mum_east"),
    ("Mulund",          "400080", 19.1720, 72.9560, "mum_east"),

    # --- Harbour belt -------------------------------------------------------------------
    ("Trombay",         "400088", 19.0000, 72.9200, "mum_harbour"),
    ("Mankhurd",        "400043", 19.0480, 72.9300, "mum_harbour"),
]

# =======================================================================================
# Pune district -- PCMC, city and the wider district out to the rain shadow
# =======================================================================================
PUNE_LOCALITIES: list[Locality] = [
    # --- PCMC: Pimpri-Chinchwad core ----------------------------------------------------
    ("Pimpri",            "411018", 18.6298, 73.8131, "pcmc"),
    ("Chinchwad",         "411019", 18.6420, 73.7997, "pcmc"),
    ("Pimple Saudagar",   "411027", 18.5980, 73.7980, "pcmc"),
    ("Pimple Gurav",      "411061", 18.5920, 73.8180, "pcmc"),
    ("Sangvi",            "411027", 18.5830, 73.8180, "pcmc"),
    ("Akurdi",            "411035", 18.6492, 73.7654, "pcmc"),
    ("Nigdi",             "411044", 18.6510, 73.7690, "pcmc"),
    ("Ravet",             "412101", 18.6480, 73.7420, "pcmc"),
    ("Bhosari",           "411039", 18.6298, 73.8470, "pcmc"),
    ("Dighi",             "411015", 18.6180, 73.8720, "pcmc"),

    # --- PCMC: Hinjewadi / Wakad IT belt -------------------------------------------------
    ("Wakad",             "411057", 18.5980, 73.7620, "pun_hinjewadi"),
    ("Hinjewadi",         "411057", 18.5910, 73.7380, "pun_hinjewadi"),
    ("Punawale",          "411033", 18.6260, 73.7350, "pun_hinjewadi"),
    ("Tathawade",         "411033", 18.6180, 73.7480, "pun_hinjewadi"),

    # --- PCMC north / Chakan industrial belt ---------------------------------------------
    ("Chikhali",          "411062", 18.6720, 73.8180, "pcmc_north"),
    ("Moshi",             "412105", 18.6800, 73.8500, "pcmc_north"),
    ("Talawade",          "412114", 18.6900, 73.7650, "pcmc_north"),
    ("Alandi",            "412105", 18.6770, 73.8990, "pcmc_north"),
    ("Chakan",            "410501", 18.7600, 73.8640, "pcmc_north"),

    # --- Central Pune ---------------------------------------------------------------------
    ("Shivajinagar",      "411005", 18.5308, 73.8475, "pun_core"),
    ("Model Colony",      "411016", 18.5286, 73.8385, "pun_core"),
    ("Deccan Gymkhana",   "411004", 18.5150, 73.8410, "pun_core"),
    ("Erandwane",         "411004", 18.5070, 73.8290, "pun_core"),
    ("Sadashiv Peth",     "411030", 18.5100, 73.8500, "pun_core"),
    ("Swargate",          "411042", 18.5010, 73.8580, "pun_core"),
    ("Camp",              "411001", 18.5150, 73.8790, "pun_core"),
    ("Yerwada",           "411006", 18.5510, 73.8830, "pun_core"),

    # --- West Pune ------------------------------------------------------------------------
    ("Kothrud",           "411038", 18.5074, 73.8077, "pun_west"),
    ("Karve Nagar",       "411052", 18.4900, 73.8180, "pun_west"),
    ("Warje",             "411058", 18.4820, 73.8010, "pun_west"),
    ("Bavdhan",           "411021", 18.5140, 73.7740, "pun_west"),
    ("Pashan",            "411008", 18.5380, 73.7900, "pun_west"),
    ("Baner",             "411045", 18.5590, 73.7770, "pun_west"),
    ("Aundh",             "411007", 18.5590, 73.8070, "pun_west"),
    ("Balewadi",          "411045", 18.5750, 73.7690, "pun_west"),

    # --- East Pune ------------------------------------------------------------------------
    ("Koregaon Park",     "411001", 18.5360, 73.8930, "pun_east"),
    ("Kalyani Nagar",     "411006", 18.5480, 73.9020, "pun_east"),
    ("Viman Nagar",       "411014", 18.5670, 73.9140, "pun_east"),
    ("Kharadi",           "411014", 18.5510, 73.9410, "pun_east"),
    ("Mundhwa",           "411036", 18.5330, 73.9210, "pun_east"),
    ("Hadapsar",          "411028", 18.5090, 73.9260, "pun_east"),
    ("Magarpatta",        "411013", 18.5150, 73.9280, "pun_east"),
    ("Wagholi",           "412207", 18.5800, 73.9800, "pun_east"),

    # --- South Pune -----------------------------------------------------------------------
    ("Wanowrie",          "411040", 18.4900, 73.8990, "pun_south"),
    ("Kondhwa",           "411048", 18.4670, 73.8890, "pun_south"),
    ("Undri",             "411060", 18.4520, 73.9060, "pun_south"),
    ("Bibwewadi",         "411037", 18.4750, 73.8620, "pun_south"),
    ("Dhankawadi",        "411043", 18.4630, 73.8530, "pun_south"),
    ("Katraj",            "411046", 18.4480, 73.8580, "pun_south"),
    ("Sinhagad Road",     "411041", 18.4700, 73.8280, "pun_south"),

    # --- Maval / Ghat belt (high rainfall, lowest yield in the district) -------------------
    ("Talegaon Dabhade",  "410507", 18.7350, 73.6750, "pun_ghat"),
    ("Vadgaon Maval",     "412106", 18.7480, 73.6300, "pun_ghat"),
    ("Lonavala",          "410401", 18.7546, 73.4062, "pun_ghat"),

    # --- North district ---------------------------------------------------------------------
    ("Rajgurunagar",      "410505", 18.8580, 73.8880, "pun_north"),
    ("Manchar",           "410503", 19.0030, 73.9430, "pun_north"),
    ("Junnar",            "410502", 19.2090, 73.8770, "pun_north"),

    # --- East / south-east district ----------------------------------------------------------
    ("Shirur",            "412210", 18.8280, 74.3760, "pun_east_rural"),
    ("Saswad",            "412301", 18.3470, 74.0300, "pun_south_rural"),
    ("Bhor",              "412206", 18.1490, 73.8430, "pun_south_rural"),

    # --- Rain shadow (highest yield in the district) -----------------------------------------
    ("Baramati",          "413102", 18.1510, 74.5770, "pun_baramati"),
    ("Daund",             "413801", 18.4640, 74.5810, "pun_baramati"),
    ("Indapur",           "413106", 18.1200, 75.0250, "pun_baramati"),
]

# =======================================================================================
# Nashik district
# =======================================================================================
NASHIK_LOCALITIES: list[Locality] = [
    # --- Nashik city --------------------------------------------------------------------
    ("Panchavati",        "422003", 20.0170, 73.7900, "nsk_city"),
    ("Gangapur Road",     "422013", 20.0060, 73.7530, "nsk_city"),
    ("College Road",      "422005", 20.0010, 73.7700, "nsk_city"),
    ("Indira Nagar",      "422009", 19.9720, 73.7660, "nsk_city"),
    ("Nashik Road",       "422101", 19.9540, 73.8380, "nsk_city"),
    ("Satpur",            "422007", 20.0080, 73.7180, "nsk_city"),
    ("Ambad",             "422010", 19.9880, 73.7040, "nsk_city"),
    ("CIDCO",             "422008", 19.9800, 73.7480, "nsk_city"),
    ("Deolali",           "422401", 19.9450, 73.8330, "nsk_city"),
    ("Adgaon",            "422003", 20.0430, 73.8330, "nsk_city"),
    ("Pathardi Phata",    "422010", 19.9640, 73.7290, "nsk_city"),
    ("Makhmalabad",       "422003", 20.0300, 73.7700, "nsk_city"),

    # --- Ghat belt (Igatpuri / Trimbak -- heaviest rainfall in the district) --------------
    ("Igatpuri",          "422403", 19.6950, 73.5620, "nsk_ghat"),
    ("Ghoti",             "422402", 19.7160, 73.6300, "nsk_ghat"),
    ("Trimbakeshwar",     "422212", 19.9330, 73.5290, "nsk_ghat"),
    ("Peth",              "422208", 20.1500, 73.5100, "nsk_ghat"),
    ("Surgana",           "422211", 20.5600, 73.6400, "nsk_ghat"),

    # --- South ------------------------------------------------------------------------------
    ("Sinnar",            "422103", 19.8460, 74.0000, "nsk_south"),

    # --- East (Niphad / Yeola grape and onion belt) --------------------------------------------
    ("Niphad",            "422303", 20.0800, 74.1100, "nsk_east"),
    ("Lasalgaon",         "422306", 20.1420, 74.2380, "nsk_east"),
    ("Chandwad",          "423101", 20.3300, 74.2440, "nsk_east"),
    ("Yeola",             "423401", 20.0420, 74.4890, "nsk_east"),
    ("Manmad",            "423104", 20.2530, 74.4380, "nsk_east"),
    ("Nandgaon",          "423106", 20.3070, 74.6580, "nsk_east"),

    # --- North ------------------------------------------------------------------------------
    ("Dindori",           "422202", 20.2010, 73.8360, "nsk_north"),
    ("Kalwan",            "423501", 20.4900, 74.0100, "nsk_north"),
    ("Satana",            "423301", 20.5960, 74.2010, "nsk_north"),

    # --- Malegaon ---------------------------------------------------------------------------
    ("Malegaon",          "423203", 20.5540, 74.5250, "nsk_malegaon"),
]

# =======================================================================================
# Nagpur -- kept from the shipped data, but resolved past the single coordinate it had
# =======================================================================================
NAGPUR_LOCALITIES: list[Locality] = [
    ("Sitabuldi",         "440012", 21.1458, 79.0882, "ngp_city"),
    ("Dharampeth",        "440010", 21.1350, 79.0620, "ngp_city"),
    ("Civil Lines",       "440001", 21.1560, 79.0700, "ngp_city"),
    ("Sadar",             "440001", 21.1620, 79.0810, "ngp_city"),
    ("Wardhaman Nagar",   "440008", 21.1500, 79.1200, "ngp_city"),
    ("Manish Nagar",      "440015", 21.0870, 79.0560, "ngp_city"),
    ("Hingna",            "440016", 21.0930, 78.9480, "ngp_west"),
    ("Butibori",          "441122", 20.9330, 78.9860, "ngp_west"),
    ("Katol",             "441302", 21.2760, 78.5860, "ngp_west"),
    ("Kamptee",           "441001", 21.2180, 79.1970, "ngp_east"),
    ("Umred",             "441203", 20.8500, 79.3230, "ngp_east"),
    ("Ramtek",            "441106", 21.3950, 79.3270, "ngp_east"),
]

# =======================================================================================
# ERA5 fetch zones -- one representative coordinate per cell. These are what get fetched.
# =======================================================================================
ERA5_ZONES: dict[str, tuple[float, float]] = {
    # Mumbai
    "mum_south":       (18.9400, 72.8250),
    "mum_central":     (19.0200, 72.8450),
    "mum_west_near":   (19.0900, 72.8450),
    "mum_west_far":    (19.2000, 72.8520),
    "mum_east":        (19.1000, 72.9100),
    "mum_harbour":     (19.0200, 72.9250),
    # Pune district
    "pun_core":        (18.5204, 73.8567),
    "pun_west":        (18.5200, 73.7900),
    "pun_east":        (18.5400, 73.9250),
    "pun_south":       (18.4600, 73.8700),
    "pcmc":            (18.6250, 73.8050),
    "pcmc_north":      (18.6950, 73.8400),
    "pun_hinjewadi":   (18.6050, 73.7450),
    "pun_ghat":        (18.7450, 73.5600),
    "pun_north":       (19.0200, 73.9000),
    "pun_east_rural":  (18.8280, 74.3760),
    "pun_south_rural": (18.2500, 73.9400),
    "pun_baramati":    (18.2000, 74.7000),
    # Nashik district
    "nsk_city":        (19.9975, 73.7898),
    "nsk_ghat":        (19.8000, 73.5600),
    "nsk_south":       (19.8460, 74.0000),
    "nsk_east":        (20.1500, 74.3000),
    "nsk_north":       (20.4300, 74.0200),
    "nsk_malegaon":    (20.5540, 74.5250),
    # Nagpur
    "ngp_city":        (21.1458, 79.0882),
    "ngp_west":        (21.0900, 78.9000),
    "ngp_east":        (21.2000, 79.2500),
}

CITY_LOCALITIES: dict[str, list[Locality]] = {
    "Mumbai": MUMBAI_LOCALITIES,
    "Pune":   PUNE_LOCALITIES,
    "Nashik": NASHIK_LOCALITIES,
    "Nagpur": NAGPUR_LOCALITIES,
}

# Mumbai is BEST/Adani/Tata territory, not MSEDCL. The shipped dataset labelled every user
# MSEDCL, which is wrong for Mumbai and makes the one-hot a useless constant. Pune, Nashik and
# Nagpur are MSEDCL throughout.
MUMBAI_DISCOM_BY_ZONE: dict[str, str] = {
    "mum_south":     "BEST",
    "mum_central":   "BEST",
    "mum_west_near": "Adani Electricity",
    "mum_west_far":  "Adani Electricity",
    "mum_east":      "Adani Electricity",
    "mum_harbour":   "Tata Power",
}


def discom_for(city: str, zone: str) -> str:
    """DISCOM serving a locality. Only Mumbai is split between licensees."""
    return MUMBAI_DISCOM_BY_ZONE[zone] if city == "Mumbai" else "MSEDCL"


def locality_table(city: str | None = None) -> list[dict]:
    """Flat records, ready to merge onto a user profile frame.

    ``city`` restricts the table to one city; omit it for every locality in every city.
    """
    cities = [city] if city else list(CITY_LOCALITIES)
    return [
        {
            "area": area, "pincode": pincode, "latitude": lat, "longitude": lon,
            "era5_zone": zone, "city": name, "discom": discom_for(name, zone),
        }
        for name in cities
        for area, pincode, lat, lon, zone in CITY_LOCALITIES[name]
    ]


def zones_for(city: str) -> list[str]:
    """The distinct ERA5 zones a city's localities fall into."""
    seen = {zone for *_, zone in CITY_LOCALITIES[city]}
    return [z for z in ERA5_ZONES if z in seen]


def _validate() -> None:
    """Every locality's zone must exist, and every zone must be used by some locality."""
    used = {zone for localities in CITY_LOCALITIES.values() for *_, zone in localities}
    unknown = used - set(ERA5_ZONES)
    if unknown:
        raise ValueError(f"localities reference undefined ERA5 zones: {sorted(unknown)}")
    orphan = set(ERA5_ZONES) - used
    if orphan:
        raise ValueError(f"ERA5 zones defined but unused: {sorted(orphan)}")


_validate()
