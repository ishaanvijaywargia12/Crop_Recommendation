OK = dict(N=90, P=45, K=40, temperature=23, humidity=82, ph=6.5, rainfall=220)


def test_recommend_returns_crop_top3_and_shap(client):
    r = client.post("/api/recommend", json=OK)
    assert r.status_code == 200
    body = r.get_json()
    assert body["crop"] == "rice"
    assert 0 < body["confidence"] <= 1
    assert len(body["top_3"]) == 3 and body["top_3"][0]["crop"] == body["crop"]
    assert abs(sum(t["probability"] for t in body["top_3"]) - 1) < 0.01
    assert len(body["shap"]) == 3
    assert {"feature", "value", "contribution"} <= set(body["shap"][0])
    mags = [abs(s["contribution"]) for s in body["shap"]]
    assert mags == sorted(mags, reverse=True)


def test_recommend_validation_errors_are_json(client):
    r = client.post("/api/recommend", json={**OK, "ph": 20})
    assert r.status_code == 422 and r.get_json()["error"] == "validation_failed"
    r = client.post("/api/recommend", json={k: v for k, v in OK.items() if k != "N"})
    assert r.status_code == 422 and "missing field: N" in r.get_json()["details"]


def test_recommend_bad_body_and_method(client):
    r = client.post("/api/recommend", data="not json", content_type="application/json")
    assert r.status_code == 400 and r.get_json()["error"] == "invalid_request"
    assert client.get("/api/recommend").status_code == 405
    assert client.get("/api/nope").get_json() == {"error": "not_found"}


def test_existing_pages_and_form_predict(client):
    assert client.get("/").status_code == 200
    assert b"Hello" in client.get("/").data          # forum post rendered
    assert client.get("/farming-practices").status_code == 200
    form = dict(Nitrogen=90, Phosphorus=45, Potassium=40, Temperature=23, Humidity=82, Ph=6.5, Rainfall=220)
    r = client.post("/predict", data=form)
    assert r.status_code == 200 and b"rice" in r.data
    r = client.post("/predict", data={**form, "Ph": "abc"})
    assert b"Please check your inputs" in r.data


def test_forum_routes_and_health(client):
    assert client.post("/post", data={"title": "t", "content": "c"}).status_code == 302
    assert client.post("/add_comment/1", data={"comment": "hi"}).status_code == 302
    assert client.get("/healthz").get_json()["status"] == "ok"
