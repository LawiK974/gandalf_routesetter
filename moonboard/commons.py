import os
import numpy as np
import csv
import json
SCRIPT_PATH = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = {
  "2019": os.path.join(SCRIPT_PATH, "../dataset/2019.json"),
  "2016": os.path.join(SCRIPT_PATH, "../dataset/2016.json"),
  "2017": os.path.join(SCRIPT_PATH, "../dataset/2017.json"),
}

FILTERED_DATASET_PATH = {
  "2019": os.path.join(SCRIPT_PATH, "../dataset/filtered_2019.json"),
  "2016": os.path.join(SCRIPT_PATH, "../dataset/filtered_2016.json"),
  "2017": os.path.join(SCRIPT_PATH, "../dataset/filtered_2017.json"),
}
HOLDS_EVAL_PATH = {
  "2019": os.path.join(SCRIPT_PATH, "../dataset/2019.csv"),
  "2016": os.path.join(SCRIPT_PATH, "../dataset/2016.csv"),
  "2017": os.path.join(SCRIPT_PATH, "../dataset/2017.csv"),
  "tb2": os.path.join(SCRIPT_PATH, "../dataset/tb2.csv"),
}
ENVERGURE = 170  # Default span for the beta search
INSERT_DISTANCE = 20  # cm entre les prises
SIZE = (18, 11)  # moonboard classique

# Grid geometry per board version: rows x cols, and hold spacing in cm.
# dx = horizontal spacing (between columns), dy = vertical spacing (between rows).
# tb2 = Tension Board 2 12x12: 12 ft panel = 365.76 cm, 33 cols x 35 rows, cell-centered grid.
# foot_rows: bottom rows reserved as footholds (drawn in the foot-only color).
# start_rows: (lo, hi) row-index slice the setter uses as the starting-hands zone.
BOARDS = {
    "2016": {"rows": 18, "cols": 11, "dx": 20.0, "dy": 20.0, "foot_rows": 0, "start_rows": (0, 6)},
    "2017": {"rows": 18, "cols": 11, "dx": 20.0, "dy": 20.0, "foot_rows": 0, "start_rows": (0, 6)},
    "2019": {"rows": 18, "cols": 11, "dx": 20.0, "dy": 20.0, "foot_rows": 0, "start_rows": (0, 6)},
    "tb2": {"rows": 35, "cols": 33, "dx": 365.76 / 33, "dy": 365.76 / 35, "foot_rows": 6, "start_rows": (6, 17)},
}


def board_config(version: str = "2019") -> dict:
    """ Returns the grid geometry (rows, cols, dx, dy) of a board version."""
    return BOARDS.get(version, BOARDS["2019"])


def col_letters(col: int) -> str:
    """ 0-based column index to column letters: 0-25 -> A-Z, 26+ -> AA, AB, ..."""
    if col < 26:
        return chr(65 + col)
    return "A" + chr(65 + col - 26)


def col_index(letters: str) -> int:
    """ Column letters to 0-based column index (inverse of col_letters)."""
    if len(letters) == 1:
        return ord(letters) - 65
    return 26 + ord(letters[1]) - 65

GRADE_MAP = {
    "6A+": 0,
    "6B": 1,
    "6B+": 2,
    "6C": 3,
    "6C+": 4,
    "7A": 5,
    "7A+": 6,
    "7B": 7,
    "7B+": 8,
    "7C": 9,
    "7C+": 10,
    "8A": 11,
    "8A+": 12,
    "8B": 13,
    "8B+": 14
}


def sort_boulder_holds(boulder):
    """ Sorts the boulder holds by row, then column."""
    def key(hold):
        row, col = hold_name_to_pos(hold)
        return row * 100 + col
    return sorted(set(boulder), key=key)


def get_distance_pos(a: tuple, b: tuple, version: str = "2019") -> float:
    """ Distance in cm between two hold positions given as (row, col)."""
    cfg = board_config(version)
    d_row, d_col = a[0] - b[0], a[1] - b[1]
    return float(np.sqrt((d_row * cfg["dy"]) ** 2 + (d_col * cfg["dx"]) ** 2))


def get_distance(a: str, b: str, version: str = "2019") -> float:
    """ Calculates the distance between two holds in cm."""
    a_row, a_col = hold_name_to_pos(a)
    b_row, b_col = hold_name_to_pos(b)
    return get_distance_pos((a_row, a_col), (b_row, b_col), version)


def get_hold_difficulty(hand: str, hold_data: dict) -> float:
    """ Returns the difficulty of a hold based on its name and hand."""
    orientation_point = {
        "N": 0,
        "S": 4,
        "NE": 1 if hand == "L" else 0,
        "NW": 1 if hand == "R" else 0,
        "E": 10 if hand == "L" else 5,
        "W": 10 if hand == "R" else 5,
        "SE": 5 if hand == "L" else 3,
        "SW": 5 if hand == "R" else 3,
    }
    texture_points = {"woodc": 1, "white": 2, "black": 3, "woodb": 4, "red": 5, "wooda": 6, "yellow": 7, }
    type_points = {"jug": 0, "pinch": 1, "microjug": 2, "micropinch": 3, "crimp": 4, "sloper": 5, "pocket": 6}
    can_match_points = 0 if hold_data["can_match"] else 1
    max_points = 1 + max(orientation_point.values()) + max(texture_points.values()) + max(type_points.values()) 
    # max_points = 1 + max(type_points.values()) * (max(orientation_point.values()) + max(texture_points.values()))  
    hold_difficulty = can_match_points + type_points[hold_data["type"]] + orientation_point[hold_data["orientation"]] + texture_points[hold_data["texture"]]
    # hold_difficulty = can_match_points + type_points[hold_data["type"]] * (orientation_point[hold_data["orientation"]] + texture_points[hold_data["texture"]])
    return hold_difficulty / max_points * 14 + 1  # Normalize to a scale of 1 to 15, as per the grading system


def load_holds_data(version="2019"):
    """ Loads holds data from the dataset. Foot holds are excluded: never usable by hand."""
    with open(HOLDS_EVAL_PATH[version], 'r') as file:
        reader = csv.DictReader(file)
        dataset = {row["hold"]: row for row in reader if row["type"] != "foot"}
    new_dataset = dataset.copy()  # Create a copy of the dataset to avoid modifying the original
    for hold in dataset:
        # Convert can_match to boolean for easier evaluation
        new_dataset[hold]["can_match"] = dataset[hold]["can_match"].lower() == "true"
        new_dataset["L" + hold] = {**dataset[hold], "difficulty": get_hold_difficulty("L", dataset[hold])}
        new_dataset["R" + hold] = {**dataset[hold], "difficulty": get_hold_difficulty("R", dataset[hold])}
    return new_dataset


def load_holds_raw(version="2019"):
    """Raw CSV rows keyed by hold name, no L/R mirror variants."""
    data = {}
    path = HOLDS_EVAL_PATH[version]
    if not os.path.exists(path):
        return data
    with open(path, 'r') as file:
        for row in csv.DictReader(file):
            if row.get('hold'):
                data[row['hold']] = {
                    'type': row['type'],
                    'texture': row['texture'],
                    'orientation': row['orientation'],
                    'can_match': row['can_match'].lower() == "true",
                }
    return data


CSV_HEADER = ["X", "Y", "hold", "type", "texture", "orientation", "can_match"]


def save_hold_data(version, hold, type_, texture, orientation, can_match):
    """Write one hold row to the version CSV (dev tool). Creates the file if missing."""
    path = HOLDS_EVAL_PATH[version]
    row, col = hold_name_to_pos(hold)
    existing = []
    if os.path.exists(path):
        with open(path, 'r', newline='') as f:
            existing = [r for r in csv.reader(f) if r]
    if existing and existing[0][0].strip().upper() == "X":
        header, data_rows = existing[0], existing[1:]
    else:
        header, data_rows = CSV_HEADER, existing
    new_row = [str(col), str(row), hold, type_, texture, orientation,
               "True" if can_match in (True, "True", "true", "TRUE") else "False"]
    for i, r in enumerate(data_rows):
        if len(r) >= 3 and r[2] == hold:
            data_rows[i] = new_row
            break
    else:
        data_rows.append(new_row)
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data_rows)


def get_hold_name(hold: tuple[int, int]) -> str:
    """ Returns the name of a hold given its (row, col) coordinates."""
    return col_letters(hold[1]) + str(hold[0] + 1)


def hold_name_to_pos(hold_name: str) -> tuple[int, int]:
    """ Converts a hold name (e.g. "A1", "AA5") to its (row, col) position."""
    split = next((i for i, ch in enumerate(hold_name) if ch.isdigit()), len(hold_name))
    return (int(hold_name[split:]) - 1, col_index(hold_name[:split]))


def in_start_zone(hold_name: str, version: str = "2019") -> bool:
    """ True if the hold lies in the board's starting-hands zone (row numbers in names are 1-indexed). """
    row = hold_name_to_pos(hold_name)[0]  # 0-based row index
    lo, hi = board_config(version)["start_rows"]
    return lo <= row < hi


def load_boulders_from_dataset(dataset_path=DATASET_PATH, version="2019"):
    """Load boulders from a JSON file."""
    boulder_list = []
    with open(dataset_path[version], 'r') as file:
        dataset = json.load(file)
    for boulder in dataset["data"]:
        starting_holds = [hold["description"] for hold in boulder["moves"] if hold["isStart"]]
        ending_holds = [hold["description"] for hold in boulder["moves"] if hold["isEnd"]]
        boulder_list.append({
            # removing feets for grader
            "holds": sort_boulder_holds([hold["description"].upper() for hold in boulder["moves"]]),
            "start": starting_holds,
            "end": ending_holds,
            "name": boulder["name"],
            "setter": boulder["setby"],
            "grade": boulder["grade"],
            "userGrade": boulder["userGrade"],
            "rating": boulder["userRating"],
            "repeats": boulder["repeats"],
            "isBenchmark": boulder["isBenchmark"],
            "method": boulder["method"],
            "version": version
        })
    return boulder_list
