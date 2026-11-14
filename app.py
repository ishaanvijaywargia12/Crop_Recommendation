"""Flask app: existing pages + MongoDB forum, plus POST /api/recommend with SHAP explanations."""
from __future__ import annotations

import os
from datetime import datetime

from bson import ObjectId
from bson.errors import InvalidId
from flask import Flask, jsonify, redirect, render_template, request, url_for
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from crop_reco import RAW_FEATURES
from crop_reco.serving import Recommender
from crop_reco.validation import validate

FORM_FIELDS = {"Nitrogen": "N", "Phosphorus": "P", "Potassium": "K", "Temperature": "temperature",
               "Humidity": "humidity", "Ph": "ph", "Rainfall": "rainfall"}


class Forum:
    """Thin MongoDB wrapper. Connects lazily and degrades to 'forum unavailable' instead of crashing."""

    def __init__(self, uri=None, db_name="crop_recommendation"):
        self.uri = uri or os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
        self.db_name = db_name
        self._coll = None

    @property
    def coll(self):
        if self._coll is None:
            client = MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            self._coll = client[self.db_name]["forum_posts"]
        return self._coll

    def posts(self):
        try:
            return list(self.coll.find().sort("created_at", -1))
        except PyMongoError:
            return []

    def add_post(self, title, content):
        self.coll.insert_one({"title": title, "content": content, "comments": [],
                              "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S")})

    def add_comment(self, post_id, comment):
        try:
            oid = ObjectId(post_id)
        except InvalidId:
            return False
        self.coll.update_one({"_id": oid}, {"$push": {"comments": {
            "comment": comment, "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S")}}})
        return True


def create_app(recommender=None, forum=None):
    app = Flask(__name__)
    app.config["RECOMMENDER"] = recommender or Recommender.load_latest()
    forum = forum or Forum()

    def rec():
        return app.config["RECOMMENDER"]

    @app.route("/")
    def index():
        return render_template("index.html", posts=forum.posts())

    @app.route("/farming-practices")
    def farming_practices():
        return render_template("farming-practices.html")

    @app.route("/healthz")
    def healthz():
        return jsonify(status="ok", model_version=rec().version)

    @app.route("/predict", methods=["POST"])
    def predict():
        raw = {}
        for form_name, key in FORM_FIELDS.items():
            try:
                raw[key] = float(request.form[form_name])
            except (KeyError, ValueError):
                raw[key] = None
        clean, errors = validate(raw)
        if errors:
            text = "Please check your inputs: " + "; ".join(errors)
        else:
            out = rec().recommend(clean)
            text = f"The best crop for the given input is: {out['crop']} ({out['confidence']:.0%} confidence)"
        return render_template("index.html", prediction_text=text, posts=forum.posts())

    @app.route("/api/recommend", methods=["POST"])
    def api_recommend():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify(error="invalid_request", details=["body must be valid JSON"]), 400
        clean, errors = validate(payload)
        if errors:
            return jsonify(error="validation_failed", details=errors), 422
        return jsonify(rec().recommend(clean))

    @app.route("/post", methods=["POST"])
    def post():
        forum.add_post(request.form["title"], request.form["content"])
        return redirect(url_for("index"))

    @app.route("/add_comment/<post_id>", methods=["POST"])
    def add_comment(post_id):
        forum.add_comment(post_id, request.form["comment"])
        return redirect(url_for("index"))

    @app.errorhandler(404)
    def not_found(_):
        if request.path.startswith("/api/"):
            return jsonify(error="not_found"), 404
        return "Not found", 404

    @app.errorhandler(405)
    def bad_method(_):
        if request.path.startswith("/api/"):
            return jsonify(error="method_not_allowed"), 405
        return "Method not allowed", 405

    return app


if __name__ == "__main__":
    create_app().run(debug=os.environ.get("FLASK_DEBUG") == "1")
