#!/usr/bin/python
#-*- coding: utf-8 -*-

import random
import numpy as np
import scipy.stats as stats
try:
    import commons
except:
    from . import commons

INSERT_DISTANCE = 20  # cm entre les prises
ENVERGURE = 170
DOIGTS_CM = 11  # average finger length; reach budget = span - 2*DOIGTS_CM (fingers closed on holds)
MID_FOOT_REACH = 40  # cm: a mid-route foothold must sit this close below a hand hold

_boards = {}


def board_for(version: str = "2019"):
    """ Returns the grid as a list of rows: board[row] is the list of holds (row, col)."""
    if version not in _boards:
        cfg = commons.board_config(version)
        _boards[version] = [[(x, y) for y in range(cfg["cols"])] for x in range(cfg["rows"])]
    return _boards[version]


def get_weight_gaussian(distance: float, mu: float = (ENVERGURE - 2 * DOIGTS_CM) / 2, sigma: float = (ENVERGURE - 2 * DOIGTS_CM) / 4) -> float:
    """ Returns a weight according to a gaussian distribution."""
    # par défaut mu est la moitié de l'envergure
    # et sigma est un quart de l'envergure (68% des prises seront entre mu-sigma et mu+sigma)
    return float(stats.norm.pdf(distance, loc=mu, scale=sigma)) 


def get_boulder(span: int = ENVERGURE, hold_types: list = None, version = "2019", dispersion: float = 0.25) -> list[str]:
    """ Converts a list of holds to a string representation. Optionally filter by hold_types."""
    holds_data = commons.load_holds_data(version)
    boulder = get_next_hold(span=span, hold_types=hold_types, holds_data=holds_data, start=True, dispersion=dispersion, version=version)
    return [commons.get_hold_name(hold) for hold in boulder]


def get_feet(boulder: list[str], version: str = "2019") -> list[str]:
    """ Pick footholds for a generated boulder (boulder = hands-only hold names, climbing order).
    Moonboard: feet are the kickboard, nothing to choose -> [].
    TB2: random 1-2 start feet under the start hand, plus random mid feet below hand holds.
    Returns a flat list of foot-only hold names (no start/mid split).
    """
    cfg = commons.board_config(version)
    if cfg.get("foot_rows", 0) == 0:
        return []  # moonboard: kickboard feet, no wall footholds to pick
    holds_data = commons.load_holds_raw(version)
    foot_holds = [name for name, d in holds_data.items() if d["type"] == "foot"]
    if not foot_holds:
        return []
    feet: list[str] = []
    # start feet: random 1 or 2, in the foot zone, column within +/-3 of the start hand
    start_hand = commons.hold_name_to_pos(boulder[0])
    foot_zone = [
        name for name in foot_holds
        if commons.hold_name_to_pos(name)[0] < cfg["foot_rows"]
        and abs(commons.hold_name_to_pos(name)[1] - start_hand[1]) <= 3
    ]
    n_start = random.choice([1, 2]) if foot_zone else 0
    feet.extend(random.sample(foot_zone, min(n_start, len(foot_zone))))
    # mid feet: for each hand hold (after the start), random foot below within reach
    for hand in boulder[1:]:
        hrow, hcol = commons.hold_name_to_pos(hand)
        candidates = [
            name for name in foot_holds
            if name not in feet
            and commons.hold_name_to_pos(name)[0] < hrow
            and commons.get_distance_pos(commons.hold_name_to_pos(name), (hrow, hcol), version) <= MID_FOOT_REACH
        ]
        if candidates:
            feet.append(random.choice(candidates))
    return feet


def get_next_hold(previous: tuple[int, int] | None = None, span: int=ENVERGURE, hold_types: list = None, holds_data: list = None, start: bool = False, dispersion: float = 0.25, version: str = "2019") -> list[tuple[int, int]]:
    """ Returns the next hold to grab based on the previous hold, optionally filtering by hold_types."""
    cfg = commons.board_config(version)
    grid = board_for(version)
    rows = grid[cfg["start_rows"][0]:cfg["start_rows"][1]] if start else grid[previous[0] + 1:]
    # empty holds_data (board with no hold data yet) -> generate on the full grid
    if holds_data:
        candidates = [[hold for hold in row if commons.get_hold_name(hold) in holds_data] for row in rows]
    else:
        candidates = rows
    if previous is None:
        # prise de départ au hasard dans la zone de départ (start_rows)
        if hold_types and holds_data:
            candidates = [[hold for hold in row if holds_data.get(commons.get_hold_name(hold), {})["type"] in hold_types] for row in candidates]
        candidates = [row for row in candidates if row]  # drop rows without a matching hold
        if not candidates:
            raise ValueError("No holds found matching the specified types.")
        hold = random.choice(random.choice(candidates))
        if holds_data:
            start = not holds_data[commons.get_hold_name(hold)]["can_match"]
    elif previous[0] == cfg["rows"] - 1:
        # fin du mur
        return []
    else:
        possible_holds = []
        weight_list = []
        mu = (span - 2 * DOIGTS_CM) / 2
        sigma = mu * dispersion 
        for row in candidates:
            for new in row:
                distance = commons.get_distance_pos(previous, new, version)
                # restriction a uniquement les prises au dessus de la precedente
                # et a une distance inferieure à l'envergure
                if distance < (span - 2 * DOIGTS_CM):
                    hold_name = commons.get_hold_name(new)
                    if hold_types and holds_data:
                        undercling = 'S' in holds_data[hold_name]["orientation"]
                        if holds_data[hold_name]["type"] not in hold_types or (undercling and 'undercling' not in hold_types):
                            continue
                    possible_holds.append(new)
                    weight_list.append(get_weight_gaussian(distance, mu, sigma))  # poids selon la distance
        if not possible_holds:
            return []
        hold = random.choices(possible_holds, weight_list, k=1)[0]
        start = False
        previous = previous if start and hold[1:] < previous[1:] else hold #
    # on ajoute la prise courante à la liste des prises
    return [hold] + get_next_hold(hold, span, hold_types, holds_data, start=start, dispersion=dispersion, version=version)


def main():
    """ Main function to generate a boulder problem."""
    boulder = get_boulder()
    boulder = commons.sort_boulder_holds(boulder)
    print(f"Generated Boulder: {boulder}")

if __name__ == "__main__":
    main()
