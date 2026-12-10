"""The dashboard and the CSV export, built from real station records."""
import csv
import json

from helpers import TMP, unit, unit_dir

from cameraeol.report import build_report


def test_report_and_csv_carry_every_module_and_its_verdict():
    good, _ = unit()
    bad, _ = unit("lens_decenter")
    out = unit_dir(good).parent.parent
    (out / "lot.json").write_text(json.dumps({"lot": "TEST", "units": [good["serial"], bad["serial"]]}), encoding="utf-8")
    page = build_report(out).read_text(encoding="utf-8")
    payload = page.split("window.EOL=", 1)[1].split("</script>", 1)[0]
    assert good["serial"] in payload and bad["serial"] in payload
    rows = list(csv.DictReader((out / "lot.csv").open(encoding="utf-8")))
    assert [r["serial"] for r in rows] == [good["serial"], bad["serial"]]
    assert rows[0]["verdict"] == "PASS" and rows[1]["verdict"] == "FAIL" and "PP_OFFSET" in rows[1]["failures"]
    assert abs(float(rows[0]["fx"]) - good["calibration"]["intrinsics"]["fx"]) < 1e-9
    assert rows[0]["certificate_sha256"] == good["certificate_sha256"]


def test_single_file_page_needs_no_lot_folder():
    good, _ = unit()
    out = unit_dir(good).parent.parent
    (out / "lot.json").write_text(json.dumps({"lot": "TEST", "units": [good["serial"]]}), encoding="utf-8")
    page = build_report(out, out / "seul.html").read_text(encoding="utf-8")
    payload = page.split("window.EOL=", 1)[1].split("</script>", 1)[0]
    data = json.loads(payload.strip().rstrip(";"))
    u = data["units"][0]
    images = [u["hero_img"], u["flat_img"]] + [a["file"] for v in u["views"] for a in v["attempts"]]
    assert all(i.startswith("data:image/jpeg;base64,") for i in images)   # every image is inside the page
