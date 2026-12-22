import moonboard.beta as beta
from flask import Flask
from flask import render_template, url_for, request
import moonboard.setter as setter
import moonboard.similar_boulder as sb
import moonboard.commons as commons
import moonboard.grader as grader
import moonboard.supergrader as supergrader
from unique_names_generator import get_random_name
from unique_names_generator.data import ADJECTIVES, ANIMALS, COLORS, COUNTRIES, LANGUAGES, NAMES, STAR_WARS
import os
import traceback
import json
import flask_limiter
import flask_limiter.util as flutil

app = Flask(__name__)

# Dev-only hold editor: set TB2_DEV_FILL=1 to expose the fill-holds tool.
DEV_FILL = os.environ.get("TB2_DEV_FILL", "").lower() in ("1", "true", "yes")

limiter = flask_limiter.Limiter(
    key_func=flutil.get_remote_address,
    app=app,
    default_limits=["10 per minute"],
)

# Board display metadata: title and grid-overlay offsets (left, right, top, bottom as fractions of the image size).
# Moonboard walls have a border around the grid. tb2.png keeps the "12x12 TB2 SPRAY LAYOUT" caption at the top,
# so its grid starts below the caption (top offset) and is centered on the hold/screw area of the image.
BOARD_TITLES = {"tb2": "Tension Board 2 12x12"}
BOARD_OFFSETS = {"tb2": (0.0039, 0.0019, 0.0497, 0.0025)}
MOONBOARD_OFFSETS = (0.11, 0.05, 0.06, 0.03)  # (left, right, top, bottom)


@app.route("/<version>")
@app.route("/")
@limiter.exempt
def hello_world(version="2019"):
    cfg = commons.board_config(version)
    offsets = BOARD_OFFSETS.get(version, MOONBOARD_OFFSETS)
    return render_template(
        "index.html",
        title=BOARD_TITLES.get(version, f"Moonboard {version} 40°"),
        image_url=url_for('static', filename=f"{version}.png"),
        version=version,
        cols=cfg["cols"],
        rows=cfg["rows"],
        offset_left=offsets[0],
        offset_right=offsets[1],
        offset_top=offsets[2],
        offset_bottom=offsets[3],
        has_dataset=version in commons.DATASET_PATH,
        foot_rows=cfg.get("foot_rows", 0),
        start_row_lo=cfg["start_rows"][0],
        start_row_hi=cfg["start_rows"][1],
        dev_fill=DEV_FILL,
    )


@app.route("/holds-data/<version>")
@limiter.exempt
def holds_data(version):
    """Filled-cell data for the grid overlay (hold name -> attributes)."""
    return commons.load_holds_raw(version)


@app.route("/save-hold", methods=["POST"])
@limiter.limit("60 per minute")
def save_hold():
    """Dev-only: write one hold row to the version CSV."""
    if not DEV_FILL:
        return {"error": "Hold editing is disabled."}, 403
    data = request.get_json(silent=True) or {}
    version = data.get("version", "2019")
    hold = data.get("hold")
    if not hold:
        return {"error": "Missing hold."}, 400
    try:
        commons.save_hold_data(
            version, hold,
            data.get("type", ""), data.get("texture", ""),
            data.get("orientation", ""), data.get("can_match", False),
        )
        return {"error": None}
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}, 500


def _get_similar_boulders(boulder, version):
    if version not in commons.DATASET_PATH:
        # board without a dataset yet (e.g. tb2): nothing to compare against
        return [], 0.0
    filtered_dataset = None
    if os.path.exists(commons.FILTERED_DATASET_PATH[version]):
        # Check if the generated boulder is in the filtered dataset
        with open(commons.FILTERED_DATASET_PATH[version], 'r') as f:
            filtered_dataset = json.load(f)
    return sb.similar_boulders(boulder, filtered_dataset or sb.load_boulders_from_dataset(commons.DATASET_PATH[version]))


@app.route("/generate")
@limiter.limit("10 per minute")
def generate_boulder():
    span = int(request.args.get('span', 170))
    hold_types = request.args.get('hold_types')
    version=request.args.get('version', '2019')
    dispersion = float(request.args.get('dispersion', 0.25))  # Default dispersion value
    print(span, dispersion)
    if hold_types:
        hold_types = hold_types.split(',')
    else:
        hold_types = None
    try:
        boulder = setter.get_boulder(span=span, hold_types=hold_types, version=version, dispersion=dispersion)
        feet = setter.get_feet(boulder, version)
        similar_boulders, score = _get_similar_boulders(boulder, version)
        return {
            "boulder": ','.join(boulder),  # Convert holds to comma-separated string
            "feet": feet,  # flat list of footholds (empty on moonboard = kickboard)
            "score": f"{score*100:.2f}%",
            "similar": similar_boulders,
            "error": None
        }
    except Exception as e:
        traceback.print_exc()
        return {
            "boulder": '',
            "feet": [],
            "score": '',
            "similar": [],
            "error": "An internal error has occurred."
        }, 500


@app.route("/similar-boulders/<version>", methods=["POST"])
@app.route("/similar-boulders/", methods=["POST"])
@limiter.limit("10 per minute")
def similar_boulders_endpoint(version="2019"):
    data = request.get_json()
    boulder = data.get("boulder") if data else None
    if not boulder:
        return {"error": "Missing boulder parameter."}, 400
    try:
        similar_boulders, score = _get_similar_boulders(boulder, version)
        return {
            "score": f"{score*100:.2f}%",
            "similar": similar_boulders,
            "error": None
        }
    except Exception as e:
        traceback.print_exc()
        return {
            "score": '',
            "similar": [],
            "error": "An internal error has occurred."
        }, 500


@app.route("/generate-name")
def generate_name():
    data_left = ADJECTIVES + COLORS + LANGUAGES
    data_right = ADJECTIVES + COLORS + ANIMALS + STAR_WARS
    name = get_random_name(combo=[data_left, data_right])
    print(f"Generated name: {name}")
    return {"name": name}


@app.route("/get-beta/<version>")
@app.route("/get-beta/")
@limiter.limit("10 per minute")
def get_beta(version="2019"):
    if version not in commons.DATASET_PATH:
        return {"betas": [], "error": "Beta is not available for this board yet."}, 200
    span = int(request.args.get('span', 170))
    boulder = json.loads(request.args.get('boulder'))
    if not boulder:
        return {"error": "Missing boulder parameter."}, 400
    start = boulder[:2] if commons.in_start_zone(boulder[1], version) else boulder[:1]
    boulder_dict = {
        "holds": boulder,
        "start": start,
        "end": [boulder[-1]],
        "version": version 
    }
    try:
        # beta.main attend une string de type '["A1", "B2", ...]'
        best_betas = beta.main(span, boulder_dict = boulder_dict, version=version)
        return {"betas": best_betas, "error": None}
    except Exception as e:
        # raise e  # Re-raise the exception to be caught by the Flask error handler
        traceback.print_exc()
        return {"betas": [], "error": "An internal error has occurred."}, 500
    


@app.route("/predict-grade/<version>", methods=["POST"])
@app.route("/predict-grade/", methods=["POST"])
@limiter.limit("10 per minute")
def predict_grade(version="2019"):
    data = request.get_json()
    boulder = data.get("boulder")
    if not boulder:
        return {"error": "Missing boulder parameter."}, 400
    # Load model path (assume latest or best model)
    model_dir = os.path.join(os.path.dirname(__file__), '../')
    model_map = {
        "2019": "2019-boulder_classifier-lr_0.001-epochs_76-hs_512-mae_0.244-acc_84.04.pth",
        "2016": "2016-boulder_classifier-lr_0.001-epochs_42-hs_512-mae_0.243-acc_84.89.pth",
        "2017": "2017-boulder_classifier-lr_0.001-epochs_53-hs_512-mae_0.125-acc_92.27.pth",
    }
    if version not in model_map:
        return {"error": "No trained model found for this board."}, 200
    complex_model = "ALLMOON-boulder_classifier-lr_0.001-epochs_51-hs_512-mae_0.291-acc_82.07.pth"
    simple_model = os.path.join(model_dir, model_map[version])
    complex_model = os.path.join(model_dir, complex_model)
    # Build a fake boulder dict for prediction
    if not os.path.exists(simple_model):
        return {"error": "No trained model found."}, 500
    start = boulder[:2] if commons.in_start_zone(boulder[1], version) else boulder[:1]
    boulder_dict = {
        "holds": boulder,
        "start": start,
        "end": [boulder[-1]],
        "version": version  # Default version, can be changed if needed
    }
    try:
        simple_pred = grader.main("predict", boulder_object=boulder_dict, model_path=simple_model, version=version)
        complex_pred_grade = supergrader.main("predict", boulder_object=boulder_dict, model_path=complex_model)
        return {
            "simple_pred": simple_pred,
            "complex_pred": complex_pred_grade,
            "error": None
        }
    except Exception as e:
        traceback.print_exc()
        return {"grade": '', "probability": '', "error": str(e)}, 500
