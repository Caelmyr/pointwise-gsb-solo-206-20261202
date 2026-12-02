"""End-to-end driver: load the primary card, save the baseline finding,
then import independent secondary return frames through the normal intake
path and verify every scenario. Run with python -s and PYTHONPATH set."""
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cloudframe.web import create_app  # noqa: E402
from cloudframe.frame import Frame, Scene  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CARDS = ROOT / "data" / "cards"
DATA = ROOT / "data" / "station"


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_mask(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) >= 128


def png_bytes(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, "PNG")
    return stream.getvalue()


def card_frame(stem, name):
    rgb = load_rgb(CARDS / f"{stem}.png")
    valid = load_mask(CARDS / f"{stem}-mask.png")
    meta = Scene.read({
        "name": name, "captured_at": "2026-12-02T09:00:00+00:00",
        "instrument": "Upward teaching camera", "orientation": "upright",
        "light_mode": "daylight", "specimen_kind": "calibration",
        "specimen_part": "whole-frame", "stage": "observation",
        "mm_per_pixel": 0.012, "notes": "320x128 stereo teaching card, zero-based origins.",
    })
    return Frame(rgb, valid, meta, png_bytes(rgb), png_bytes(valid.astype(np.uint8) * 255))


def intake_zip(stem, name, captured_at):
    manifest = {
        "schema": "cloudframe-intake-v1", "label": "Secondary return set",
        "captures": [{
            "metadata": {
                "name": name, "captured_at": captured_at, "instrument": "Secondary rail camera",
                "orientation": "upright", "light_mode": "daylight", "mm_per_pixel": 0.012,
                "specimen_kind": "calibration", "specimen_part": "whole-frame",
                "stage": "observation", "notes": "Independent same-grid return frame with its own mask.",
            },
            "photo": f"planes/{stem}.png", "support": f"planes/{stem}-mask.png",
        }],
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("captures.json", json.dumps(manifest))
        archive.write(CARDS / f"{stem}.png", f"planes/{stem}.png")
        archive.write(CARDS / f"{stem}-mask.png", f"planes/{stem}-mask.png")
    return buffer.getvalue()


def main():
    app = create_app(str(DATA))
    client = app.test_client()
    ws = client.post("/api/workspaces", json={"title": "Gimbal stereo work order 206",
                                              "location": "Calibration rail"}).get_json()
    wid = ws["id"]
    primary = card_frame("primary", "Primary camera original")
    # Use the same WorkspaceStore the HTTP routes bind to for this data root.
    from cloudframe.store import WorkspaceStore
    real_store = WorkspaceStore(str(DATA))
    primary_handle = real_store.add_capture(wid, primary)
    pid = primary_handle.id

    print("== Plan mode: save the baseline finding ==")
    resp = client.post(f"/api/workspaces/{wid}/measure", json={
        "operation": "stereo-baseline", "captures": [pid],
        "params": {"plan_baseline_m": 0.55}, "save": True,
    })
    assert resp.status_code == 201, resp.get_json()
    finding = resp.get_json()
    rid = finding["id"]
    report = finding["report"]
    print(json.dumps({k: report[k] for k in
                      ("mode", "planned_baseline_m", "planned_pointer_column", "joint_delivery_possible",
                       "given_up", "decision")}, ensure_ascii=False, indent=1))
    assert report["near_board"]["full_shape_committable"] is True
    assert report["far_board"]["height_signable_at_this_baseline"] is False
    assert report["joint_delivery_possible"] is False

    print("\n== Reproduce saved finding ==")
    repro = client.post(f"/api/results/{rid}/reproduce").get_json()
    print("match:", repro["match"])
    assert repro["match"] is True

    scenarios = json.loads((CARDS / "scenarios.json").read_text())
    results = {}
    for index, (label, filename) in enumerate(scenarios.items(), start=1):
        stem = filename.replace(".png", "")
        bundle = intake_zip(stem, f"Secondary return {label}", f"2026-12-02T10:{index:02d}:00+00:00")
        preview = client.post(f"/api/workspaces/{wid}/intake/preview",
                              data={"bundle": (io.BytesIO(bundle), "set.zip")},
                              content_type="multipart/form-data")
        assert preview.status_code == 200, preview.get_json()
        checksum = preview.get_json()["checksum"]
        commit = client.post(f"/api/workspaces/{wid}/intake/commit",
                             data={"bundle": (io.BytesIO(bundle), "set.zip"), "checksum": checksum},
                             content_type="multipart/form-data")
        assert commit.status_code == 200, commit.get_json()
        sid = commit.get_json()["captures"][0]["id"]
        params = {}  # fixtures place the pointer at an exact integer column
        verify = client.post(f"/api/workspaces/{wid}/measure", json={
            "operation": "stereo-baseline", "captures": [pid, sid], "params": params, "save": True,
        })
        assert verify.status_code == 201, verify.get_json()
        vr = verify.get_json()["report"]
        results[label] = vr
        print(f"\n== {label} ==")
        print(json.dumps({
            "ruler": vr.get("ruler_reading"),
            "actual_baseline_m": vr.get("actual_baseline_m"),
            "near_delivered": vr["near_board"].get("full_shape_delivered"),
            "far_signed": vr["far_board"].get("height_signed"),
            "far_reason": vr["far_board"].get("reason"),
            "decision": vr["decision"],
        }, ensure_ascii=False, indent=1))

    # Assertions encoding the work-card commitments.
    near_ok = results["near_ok"]
    assert near_ok["near_board"]["full_shape_delivered"] is True
    assert near_ok["far_board"]["height_signed"] is False
    assert abs(near_ok["actual_baseline_m"] - 0.5) < 1e-9
    half = results["halfcell"]
    assert half["ruler_reading"]["raw_pixels"] == 60
    assert abs(half["ruler_reading"]["raw_baseline_m"] - 0.75) < 1e-9
    # Exact half-cell tie resolves to the larger of the 0.5 / 1.0 m cells.
    assert abs(half["actual_baseline_m"] - 1.0) < 1e-9
    # b=1.0 pushes the near segment outside columns 8-170, so it is not delivered.
    assert half["near_board"]["full_shape_delivered"] is False
    far_ok = results["far_ok"]
    assert far_ok["far_board"]["height_signed"] is True
    assert far_ok["near_board"]["full_shape_delivered"] is False
    over = results["over"]
    assert over["near_board"]["full_shape_delivered"] is False
    assert over["near_board"]["projected_span"]["inside_limits"] is False
    no_pointer = results["nopointer"]
    assert no_pointer["decision"]["usable"] is False
    drop = results["dropblue"]
    assert drop["far_board"]["height_signed"] is False
    conflict = results["conflict"]
    assert conflict["far_board"]["height_signed"] is False
    assert conflict["far_board"]["shared_compatible_h_m"] is None
    assert conflict["decision"]["usable"] is False
    assert "no single real height" in conflict["decision"]["reason"]
    print("\nAll scenario assertions passed.")

    print("\n== Review workflow ==")
    review = client.post(f"/api/results/{rid}/review",
                         json={"status": "verified", "reviewer": "QA", "revision": 0})
    print("plan review:", review.status_code, review.get_json().get("eligibility", {}).get("eligible"))
    assert review.status_code == 201
    listing = client.get(f"/api/workspaces/{wid}/results").get_json()["results"]
    print("saved findings:", len(listing))
    findings = client.get(f"/api/workspaces/{wid}/findings").get_json()
    print("findings search keys:", sorted(findings.keys()))


if __name__ == "__main__":
    main()
