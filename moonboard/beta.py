import json
import sys
import csv
try:
    import commons
except:
    from . import commons


""" Gandalf Beta finder
Hand rules :
1. 3 starts possible :
    - Main gauche sur la prise de gauche, main droite sur la prise de droite
    - Main droite sur la prise de gauche, main gauche sur la prise de droite
    - Les deux mains sur la prise la plus basse (si elle est suffisamment grande (can_match=True))
2. Les prises suivantes ne doivent pas déjà avoir été utilisées par la même main dans le beta
3. une prise trop loin (distance > envergure) ne peut pas être utilisée pour le prochain mouvement
4. les croisés sont possibles à une distance de envergure / 2 et seulement si l'orientation de la prise le permet (pas de croisé sur une prise inversée)

- si dans une des branche de cette arbre l'aglo ne peut rien faire la beta est mauvaise et on coupe la branche (on peut avoir une liste des betas foireuse comme ça)
- si on a une prise de fin dans la main on match et la branche est terminée


TODO :
Feet rules :
1 - si tu va en main droite alors 2 possibilités tu cherche un pied droit à  droite de ta prise de main gauche actuelle en dessous des main actuelles ou un pied gauche à gauche de ta prise de main gauche actuelle, toujours le plus haut possible
2 - pareil en symetrie pour la gauche
"""

# https://gitlab.com/shape-team/shape-project/-/blob/master/flaskapp/gandalf.py?ref_type=heads

####################
# Functions to evaluate the type of move
######################
def is_crossing(mouv, previous_mouv):
    if not previous_mouv:
        return False
    hand = mouv[0]  # Get the hand used for the current move
    previous_hand = previous_mouv[0]
    hold = mouv[1:]  # Get the hold name without the hand prefix
    previous_hold = previous_mouv[1:]  # Get the previous hold name without the hand prefix
    return hand < previous_hand and hold[0] > previous_hold[0] or hand > previous_hand and hold[0] < previous_hold[0]

def is_match(mouv, previous_mouv):
    if not previous_mouv:
        return False
    hand = mouv[0]  # Get the hand used for the current move
    previous_hand = previous_mouv[0]
    hold = mouv[1:]  # Get the hold name without the hand prefix
    previous_hold = previous_mouv[1:]  # Get the previous hold name without the hand prefix
    return hand != previous_hand and hold == previous_hold

def is_bump(mouv, previous_mouv):
    if not previous_mouv:
        return False
    hand = mouv[0]  # Get the hand used for the current move
    previous_hand = previous_mouv[0]
    return hand == previous_hand

def filter_not_already_used_holds(boulder: list, beta: list) -> list:
    """ Filters the boulder holds to only include those that are not already used for both hands in the beta."""
    used_holds_left = [mouv[1:] for mouv in beta if mouv[0] == "L"]
    used_holds_right = [mouv[1:] for mouv in beta if mouv[0] == "R"]
    return [hold for hold in boulder if not (hold in used_holds_left and hold in used_holds_right)]  # Return only the holds not used in the beta


###################
# Function to find possible beta for the next hold
###################
def find_beta_next_hold(boulder: list, beta_list: list, holds_data: dict, span: int=180) -> list[list[str]]:
    """ Finds the next possible holds for each beta in the list."""
    print(f"Iteration: {len(beta_list)} betas to process")
    next_beta_list = []
    finished = True  # Flag to check if we have finished processing all betas
    for beta in beta_list:
        last_mouv = beta[-1]  # Get the last hold in the current beta
        last_hold = last_mouv[1:]  # Get the hold name without the hand prefix
        idx, previous_other_hand = find_previous_other_hand_mouv(beta)  # Find the previous move with the other hand
        if len(beta) >= len(boulder) * 2 or idx < len(beta) - 3:
            # Skip betas that are too long (more than twice the number of holds in the boulder)
            # skip beta with more than 2 bumps in a row (this is a heuristic to avoid too many bumps in the beta)
            continue
        elif last_hold == boulder[-1]:
            next_beta_list.append(beta)
            continue  # If the last hold is the last hold of the boulder, add the beta as is and skip to the next beta
        # Get the next possible holds based on the last hold
        next_holds = filter_not_already_used_holds(boulder, beta)  # Filter out holds already used with both hands in the beta
        new_betas = []

        for next_hold in next_holds:
            can_match = holds_data[next_hold]['can_match']  # Check if the next hold can be matched
            orientation = holds_data[next_hold]['orientation']  # Get the orientation of the next hold
            # type_ = holds_data[next_hold]['type']  # Get the type of the next hold
            for mouv, other_mouv in [(last_mouv, previous_other_hand), (previous_other_hand, last_mouv)]:
                other_hand = other_mouv[0]
                hold = mouv[1:]
                other_hold = other_mouv[1:]
                next_mouv = other_hand + next_hold  # Create the next move with the other hand and the next hold
                next_hold_pos = commons.hold_name_to_pos(next_hold)
                hold_pos = commons.hold_name_to_pos(hold)
                if (
                    next_mouv in beta
                    or commons.get_distance(hold, next_hold) > span - 22
                    or int(next_hold[1:]) <= min(int(other_hold[1:]), int(hold[1:]))  # If the next hold is lower than the last holds, skip it
                ):
                    
                    continue  # If the next hold is too far, skip it
                elif (
                    not is_crossing(next_mouv, mouv)
                    or (is_crossing(next_mouv, mouv) and commons.get_distance(hold, next_hold) < (span - 22) / 2 and abs(hold_pos[1] - next_hold_pos[1]) < 3 and "S" not in orientation)  # If the next hold is close enough to the last hold and is a crossing move and the orientation is not "south" (undercling)
                ) and (  # Check if the next move is not already in the beta
                    (can_match and is_match(next_mouv, mouv)) or not is_match(next_mouv, mouv)  # If the next hold can be matched and is not already used by the same hand
                ) and ( # If the next hold can be matched and is not already used by the other hand
                    not is_bump(next_mouv, last_mouv)
                    or (is_bump(next_mouv, last_mouv) and int(next_hold[1:]) >= int(other_hold[1:])) # If the next hold is a bump move and upper than the last hold 
                ):
                    new_betas.append(beta + [next_mouv])
                
            # if no new betas were found, we can skip this beta as it's not valid (cannot reach the next hold)
        if new_betas:
            # If we have new betas, add them to the next_beta_list
            next_beta_list.extend(new_betas)
            finished = False  # If we found new betas, we are not finished yet

    if finished:
        return next_beta_list # If all betas are finished, return the list as is
    return find_beta_next_hold(boulder, next_beta_list, holds_data, span)


def beta_listing(boulder: list, holds_data: dict, span: int = 170, start_holds = None) -> list[list[dict]]:
    """ Returns a list of possible beta for the boulder problem."""
    start_holds = start_holds or boulder[:2]  # Get the first two holds for the start
    sorted_start_holds = sorted(start_holds, key=lambda x: int(x[1:]))  # Sort holds by their vertical position (1,2,3, etc.)
    beta_list = []
    if len(sorted_start_holds) == 2:
    # if int(sorted_start_holds[1][1:]) <= 6:
        # start rule n°1
        beta_list.extend([
            ['L' + sorted_start_holds[0], 'R' + sorted_start_holds[1]],  # Main gauche sur la prise de gauche, main droite sur la prise de droite
            ['R' + sorted_start_holds[0], 'L' + sorted_start_holds[1]],  # Main droite sur la prise de gauche, main gauche sur la prise de droite
        ])
    elif len(sorted_start_holds) == 1:
    # if holds_data[sorted_start_holds[0]]['can_match']:
        beta_list.append(['L' + sorted_start_holds[0], 'R' + sorted_start_holds[0]]),  # les deux mains sur la première prise
        # beta_list.append(['R' + sorted_start_holds[0], 'L' + sorted_start_holds[0]]),  # les deux mains sur la première prise dans l'autre sens
    else:
        raise ValueError("Invalid start holds. Expected 1 or 2 holds, got: " + str(sorted_start_holds))
    return find_beta_next_hold(boulder, beta_list, holds_data, span=span)



def filter_only_finishing_beta(beta_list: list, boulder: list):
    """ Filters the beta list to only include those that finish on the last hold of the boulder."""
    last_hold = boulder[-1]
    for beta in beta_list:
        if beta[-1][1:] == last_hold:
            yield beta


# def possible_betas(boulder, holds_data, span=180, start = None) -> list[list[str]]:
#     """ Returns a list of possible beta for the boulder problem."""
#     beta_list = beta_listing(boulder, holds_data, span=span, start_holds=start)  # Get the list of possible betas for the boulder
#     # filtered_finished_betas = list(filter_only_finishing_beta(beta_list, boulder))
#     filtered_betas = evaluate_betas_difficulty(beta_list, holds_data)  # Evaluate the difficulty of each beta
#     return filtered_betas

def best_betas(boulder, betas: list[dict], holds_data, max_betas: int | None = None, start_holds = None) -> list[dict]:
    """ Returns the best beta based on the difficulty score."""
    if not betas:
        return []
    max_nb_holds = max([len(set([mouv[1:] for mouv in beta])) for beta in betas])  # Get the maximum number of holds used in the betas
    betas = list(filter(lambda x: len(set([mouv[1:] for mouv in x])) == max_nb_holds, betas))  # Filter betas to only include those that use the maximum number of holds
    filtered_betas = [idx for idx in range(len(betas))]
    for idx, hold in enumerate(boulder):
        if len(filtered_betas) <= 1:
            break
        if hold in (start_holds or boulder[:1]):
            continue  # Skip the first hold as we already have the starting betas
        betas_till_hold = [{"idx": beta_idx, "beta": [h for h in beta if h[1:] in boulder[:idx + 1]]} for beta_idx, beta in enumerate(betas) if beta_idx in filtered_betas]  # Filter betas to only include those that have holds up to the current hold
        # betas_till_hold = [{**evaluate_beta_difficulty(beta["beta"], holds_data), **beta} for beta in betas_till_hold] # Evaluate the difficulty of each beta till the current hold
        min_distance = 200
        for beta in betas_till_hold:
            mouv = beta["beta"][- 1]
            if mouv[1:] != hold:
                beta["distance"]  = 0
                continue
            _, previous_other_hand = find_previous_other_hand_mouv(beta["beta"])  # Find the previous move with the other hand
            distance = round(commons.get_distance(previous_other_hand[1:], mouv[1:]))
            beta["distance"] = distance  # Add the distance to the beta
            if distance < min_distance:
                min_distance = distance
        betas_till_hold = list(filter(lambda x: x['distance'] in [min_distance, 0], betas_till_hold))  # Filter betas with the minimum maximum distance
        # min_distance = min([beta['max_distance'] for beta in betas_till_hold if beta['max_distance'] > 0]) # Get the minimum maximum distance in the betas
        # betas_till_hold = list(filter(lambda x: x['max_distance'] in [0, min_distance], betas_till_hold))  # then filter betas with the minimum maximum distance
        
        # min_mean_distance = min([beta['mean_distance'] for beta in betas_till_hold if beta['mean_distance'] > 0])  # then Get the minimum number of crosses in the beta
        # betas_till_hold = list(filter(lambda x: x['mean_distance'] in [0, min_mean_distance], betas_till_hold)) # Filter betas with the minimum maximum difficulty
        
        # min_max_difficulty = min([beta['max'] for beta in betas_till_hold])  # Get the minimum maximum difficulty in the betas
        # betas_till_hold = list(filter(lambda x: x['max'] == min_max_difficulty, betas_till_hold)) # Filter betas with the minimum maximum difficulty
        
        # filtering best betas idx till the current hold for each hold till the last hold
        filtered_betas = [beta['idx'] for beta in betas_till_hold]
    
    # extract the betas from the filtered_betas indices
    result = [beta for idx, beta in enumerate(betas) if idx in filtered_betas]
    min_mouvs = min([len(beta) for beta in result])  # Get the minimum number of moves in the betas
    result = list(filter(lambda x: len(x) == min_mouvs, result))  # Filter betas with the minimum number of moves
    # ensure the result is limited to max_betas if specified
    return result[:min(len(result), max_betas or len(result))]


    
    
    min_crosses = min([beta['crosses'] for beta in betas])  # then Get the minimum number of crosses in the beta
    betas = list(filter(lambda x: x['crosses'] == min_crosses, betas))
    
    # min_bumps =  min([beta['bumps'] for beta in betas])  # then Get the minimum number of bumps in the beta
    # betas = list(filter(lambda x: x['bumps'] == min_bumps, betas))  # then filter betas with the minimum number of bumps

    
    # min_number_max_difficulty =  min([beta['mouv_at_max'] for beta in betas])  # Get the minimum number of moves at maximum difficulty
    # betas = list(filter(lambda x: x['mouv_at_max'] == min_number_max_difficulty, betas)) # Filter betas with the minimum maximum difficulty
    
    # min_mean = min([beta['mean'] for beta in betas])  # then Get the minimum number of crosses in the beta
    # betas = list(filter(lambda x: x['mean'] == min_mean, betas)) # Filter betas with the minimum maximum difficulty
    
    
    
    # min_sum = min([beta['sum'] for beta in betas])  # then Get the minimum number of crosses in the beta
    # betas = list(filter(lambda x: x['sum'] == min_sum, betas)) # Filter betas with the minimum maximum difficulty
    # min_matches = min([beta['matches'] for beta in betas])  # then Get the minimum number of matches in the betas
    # betas = list(filter(lambda x: x['matches'] == min_matches, betas))  # then filter betas with the minimum number of matches
    # print(f"Found {len(betas)} betas with most difficult hand {min_max_difficulty}, matches {min_matches}, max distant mouv {min_distance}, and moves at max difficulty {min_number_max_difficulty}")
    return betas[:min(len(betas), max_betas or len(betas))]  # Return the top max_betas betas

###################
# Evaluate beta difficulty
###################

def find_previous_other_hand_mouv(beta: list) -> str | None:
    """ Finds the previous move with the other hand in the beta."""
    mouv = beta[-1]  # Get the last move in the beta
    for idx, previous_mouv in reversed(list(enumerate(beta[:-1]))):  # Exclude the last move as it is the current move
        if previous_mouv[0] != mouv[0]:  # Check if the hand is different
            return idx, previous_mouv  # Return the previous move with the other hand
    return None, None  # If no previous move with the other hand is found, return None

def evaluate_beta_difficulty(beta: list, holds_data: dict) -> dict:
    """ Evaluates the difficulty of a beta based on the holds used."""
    score = {
        "sum": 0,
        "max": 0,
        "mouv_at_max": 0,
        "mean": 0.0,
        "mouvs": len(beta) - 2,  # Number of moves in the beta (excluding start position)
        "matches": 0,
        "crosses": 0,
        "bumps": 0,
        "max_distance": 0,
        "mouvs_at_max_distance": 0,
        "sum_distance": 0,
    }
    for index, mouv in enumerate(beta):
        hold_data = holds_data[mouv]  # Get the hold data without the hand prefix
        difficulty = int(hold_data['difficulty'])
        previous_mouv = beta[index - 1] if index > 0 else None
        _, previous_other_hand = find_previous_other_hand_mouv(beta[:index+1])  # Find the previous move with the other hand
        distance = round(commons.get_distance(previous_other_hand[1:], mouv[1:])) if previous_other_hand else 0  # Get the distance between the previous hold and the current hold
        if is_match(mouv, previous_mouv):
            score["matches"] += 1
        if is_crossing(mouv, previous_mouv):
            score["crosses"] += 1
        if is_bump(mouv, previous_mouv):
            score["bumps"] += 1
        score["sum"] += difficulty
        score['sum_distance'] += distance  # Add the distance to the sum
        if difficulty > score["max"]:
            score["max"] = difficulty
            score["mouv_at_max"] = 1
        elif difficulty == score["max"]:
            score["mouv_at_max"] += 1
        if distance > score["max_distance"]:
            score["max_distance"] = distance
            score["mouvs_at_max_distance"] = 1
        elif distance == score["max_distance"]:
            score["mouvs_at_max_distance"] += 1
    score['holds'] = len(set([mouv[1:] for mouv in beta]))  # Add the holds used in the beta
    score["mean"] = round(float(score["sum"]) / score["mouvs"]) if score["mouvs"] > 0 else 0
    score["mean_distance"] = round(float(score["sum_distance"]) / score["mouvs"]) if score["mouvs"] > 0 else 0
    return score

def evaluate_betas_difficulty(betas: list, holds_data: dict) -> list[dict]:
    """ Evaluates the difficulty of each beta in the list."""
    return [{**evaluate_beta_difficulty(beta, holds_data), "beta": beta} for beta in betas] # Evaluate each beta in the list and return the results

#################
# Main function to find possible betas for a given boulder
###################
def main(span: int, boulder: str | None = None, version: str = "2019", boulder_dict: dict | None = None) -> list[dict]:
    if boulder:
      boulder = json.loads(boulder.replace("'", "\"")) # expected format: ["A1", "B2", "C3"]
      start = boulder[:2] if commons.in_start_zone(boulder[1], version) else boulder[:1]
    else:
        boulder = boulder_dict.get("holds") if boulder_dict else None
        start = boulder_dict.get("start") if boulder_dict else None
    print(boulder_dict)
    boulder = commons.sort_boulder_holds(boulder)
    holds_data = commons.load_holds_data(version)
    betas = beta_listing(boulder, holds_data, span=span, start_holds = start)
    best_betas_list = best_betas(boulder, betas, holds_data, max_betas=3, start_holds = start)  # Get the best betas based on the difficulty score
    print(f"{len(betas)} betas found, {len(best_betas_list)} best betas found")
    return evaluate_betas_difficulty(best_betas_list, holds_data)

    

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python beta.py <span> <boulder>")
        sys.exit(1)
    print(main(*sys.argv[1:]))
