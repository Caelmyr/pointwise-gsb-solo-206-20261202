"""Exercise the real HTTP API end to end (no in-process store shortcuts)."""
import io
import json
import sys
import urllib.request
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "data" / "cards"
BASE = "http://127.0.0.1:8081"


def request(method, path, payload=None, files=None, form=None):
    if files is not None:
        boundary = "----cf" + uuid.uuid4().hex
        body = io.BytesIO()
        for key, value in (form or {}).items():
            body.write(f"--{boundary}\r\n".encode())
            body.write(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
            body.write(str(value).encode())
            body.write(b"\r\n")
        for key, (filename, data) in files.items():
            body.write(f"--{boundary}\r\n".encode())
            body.write(f'Content-Disposition: form-data; name="{key}"; filename="{filename}"\r\n'.encode())
            body.write(b"Content-Type: application/octet-stream\r\n\r\n")
            body.write(data)
            body.write(b"\r\n")
        body.write(f"--{boundary}--\r\n".encode())
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        data = body.getvalue()
    else:
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


status, ws = request("POST", "/api/workspaces", {"title": "HTTP stereo order", "location": "Rail bench"})
assert status == 201, ws
wid = ws["id"]
print("workspace", wid)

with open(CARDS / "primary.png", "rb") as photo, open(CARDS / "primary-mask.png", "rb") as mask:
    status, capture = request("POST", f"/api/workspaces/{wid}/captures", files={
        "photo": ("primary.png", photo.read()),
        "support": ("primary-mask.png", mask.read()),
    }, form={
        "name": "Primary camera original", "captured_at": "2026-12-02T09:00:00+00:00",
        "instrument": "Upward teaching camera", "orientation": "upright", "light_mode": "daylight",
        "specimen_kind": "calibration", "specimen_part": "whole-frame", "stage": "observation",
        "mm_per_pixel": 0.012,
    })
assert status == 201, capture
pid = capture["id"]
print("primary capture", pid, capture["width"], "x", capture["height"], "valid", capture["valid_fraction"])

status, plan = request("POST", f"/api/workspaces/{wid}/measure", {
    "operation": "stereo-baseline", "captures": [pid], "params": {"plan_baseline_m": 0.55}, "save": True,
})
assert status == 201, plan
rid = plan["id"]
print("saved finding", rid, "| joint:", plan["report"]["joint_delivery_possible"],
      "| near:", plan["report"]["near_board"]["full_shape_committable"],
      "| far:", plan["report"]["far_board"]["height_signable_at_this_baseline"])

# Persistence / refresh: list workspaces, captures and findings fresh.
status, listings = request("GET", f"/api/workspaces/{wid}/results")
assert status == 200 and len(listings["results"]) == 1
status, reopened = request("GET", f"/api/results/{rid}")
assert status == 200 and reopened["report"]["planned_baseline_m"] == 0.55
status, repro = request("POST", f"/api/results/{rid}/reproduce")
assert status == 200 and repro["match"] is True
print("reproduce match:", repro["match"])

# Normal intake import of the independent secondary return frame.
stem = "secondary-near-ok-47px"
manifest = {
    "schema": "cloudframe-intake-v1", "label": "Secondary return",
    "captures": [{
        "metadata": {"name": "Secondary near-ok", "captured_at": "2026-12-02T10:05:00+00:00",
                     "instrument": "Rail secondary", "orientation": "upright", "light_mode": "daylight",
                     "mm_per_pixel": 0.012, "specimen_kind": "calibration", "specimen_part": "whole-frame",
                     "stage": "observation", "notes": "Independent same-grid return."},
        "photo": f"planes/{stem}.png", "support": f"planes/{stem}-mask.png",
    }],
}
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("captures.json", json.dumps(manifest))
    archive.write(CARDS / f"{stem}.png", f"planes/{stem}.png")
    archive.write(CARDS / f"{stem}-mask.png", f"planes/{stem}-mask.png")
bundle = buffer.getvalue()
status, preview = request("POST", f"/api/workspaces/{wid}/intake/preview",
                          files={"bundle": ("set.zip", bundle)})
assert status == 200, preview
checksum = preview["checksum"]
status, committed = request("POST", f"/api/workspaces/{wid}/intake/commit",
                            files={"bundle": ("set.zip", bundle)},
                            form={"checksum": checksum})
assert status == 200, committed
sid = committed["captures"][0]["id"]
print("secondary imported", sid)

status, verification = request("POST", f"/api/workspaces/{wid}/measure", {
    "operation": "stereo-baseline", "captures": [pid, sid], "params": {}, "save": True,
})
assert status == 201, verification
vr = verification["report"]
print("verify:", json.dumps({"baseline": vr["actual_baseline_m"],
                             "near": vr["near_board"]["full_shape_delivered"],
                             "far": vr["far_board"]["height_signed"],
                             "usable": vr["decision"]["usable"]}))
assert vr["near_board"]["full_shape_delivered"] is True
assert vr["far_board"]["height_signed"] is False

# Review trail.
status, review = request("POST", f"/api/results/{rid}/review",
                         {"status": "verified", "reviewer": "HTTP-QA", "revision": 0})
assert status == 201, review
status, page = request("GET", f"/api/results/{rid}")
assert page["review"]["decision"]["status"] == "verified"
print("review recorded:", page["review"]["decision"]["status"])

# Evidence layers and table export remain available after refresh.
status, layers = request("GET", f"/api/results/{verification['id']}/layers")
assert status == 200 and "path" in layers["layers"], layers
print("evidence layers:", layers["layers"])
print("HTTP flow complete.")
