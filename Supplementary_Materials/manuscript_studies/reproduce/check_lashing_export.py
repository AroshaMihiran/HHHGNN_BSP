"""Check the six displayed balances and the transom-end actions against the FEM records."""
import argparse
import csv
import json
from pathlib import Path

from pypdf import PdfReader
import pypdfium2 as pdfium


def signed_mm(value):
    return f"{1000 * value:+.3f}".replace("-", "−")


def verify(figure, data):
    pdf = PdfReader(figure)
    assert len(pdf.pages) == 1 and "Adobe Illustrator" in pdf.metadata.creator
    text = " ".join(pdf.pages[0].extract_text().split())
    assert "\ufffd" not in text
    case = json.loads((data / "worked_case_audit.json").read_text(encoding="utf8"))
    std = case["joint_details"]["J77"]
    ledger = case["joint_details"]["J497"]
    for joint, record in [("77", std), ("497", ledger)]:
        for symbol in ["ux", "uz", "θy"]:
            assert f"{symbol},{joint}" in text
        z = record["translation_m"][2]
        assert record["translation_m"][0] > 0 and z < 0 and record["rotation_rad"][1] > 0
        assert f"uz,{joint} = {signed_mm(z)} mm" in text
    movement = ledger["translation_m"][2] - std["translation_m"][2]
    assert f"Relative vertical movement {signed_mm(movement)} mm" in text
    with (data / "worked_joint_actions.csv").open(encoding="utf8") as f:
        rows = {(r["joint"], r["source"]): r for r in csv.DictReader(f)}
    for joint, sources in [("J77", ["Above", "Below"]), ("J497", ["Left", "Right"])]:
        for component in ("Fx_kN", "Fz_kN", "My_kNm"):
            net = sum(float(rows[joint, s][component]) for s in [*sources, "Applied", "Lashing", "Transom", "Reaction"])
            assert abs(net) < 1e-7, (joint, component, net)
    # The prescribed point force is on the transom end, not on the ledger.
    assert case["point_loads"] == [{"kind":"Working","joint":"J1069","kN":1.0}]
    assert case["pressure_resultant_kN"] == 0
    assert abs(float(rows["J497", "Applied"]["Fz_kN"]) + ledger["nodal_self_weight_kN"]) < 1e-9
    transom = {k:rec for (j,k),rec in rows.items() if j=="J1069" and k!="Residual"}
    assert "L371" in transom and "Applied" in transom
    for component in ("Fx_kN", "Fz_kN", "My_kNm"):
        assert abs(sum(float(r[component]) for r in transom.values())) < 1e-7
        assert abs(float(rows["J497","Transom"][component]) + float(transom["L371"][component])) < 1e-8
    components = [
        ("Fz_kN", 2, "(b) Vertical force balance (N)", "KUz_kN_per_m", movement),
        ("My_kNm", 3, "(c) Moment balance (N·m)", "KRy_kNm_per_rad",
         ledger["rotation_rad"][1] - std["rotation_rad"][1]),
        ("Fx_kN", 3, "(d) Horizontal force balance (N)", "KUx_kN_per_m",
         ledger["translation_m"][0] - std["translation_m"][0]),
    ]
    for col, decimals, title, stiffness, delta in components:
        assert title.replace("N·m", "Nm") in text.replace("N·m", "Nm")
        force = -case["selected_spring"][stiffness] * delta
        assert abs(force - float(rows["J497", "Lashing"][col])) < 1e-9
        assert abs(force + float(rows["J77", "Lashing"][col])) < 1e-9
        boxes = {"Fz_kN": (275,165,558,334), "My_kNm": (0,0,273,165), "Fx_kN": (275,0,558,165)}
        with pdfium.PdfDocument(figure) as artwork:
            panel = " ".join(artwork[0].get_textpage().get_text_bounded(*boxes[col]).split())
        assert title.replace("N·m", "Nm") in panel.replace("N·m", "Nm")
        for joint, sources in [("J77", ["Below", "Above"]), ("J497", ["Left", "Right"])]:
            sources = [*sources, "Lashing", "Transom"]
            if col == "Fz_kN":
                sources.append("Applied")
            else:
                assert float(rows[joint, "Applied"][col]) == 0
            expected = [1000 * float(rows[joint, name][col]) for name in sources]
            terms = [format(v if v else 0, f"+.{decimals}f" if v else f".{decimals}f").replace("-", "−") for v in expected]
            terms[0] += " (b)" if joint=="J77" else " (l)"
            terms[1] += " (a)" if joint=="J77" else " (r)"
            assert " ".join([joint, *terms, "≈ 0"]) in panel, (joint, title, terms)
    print("Verified all six printed balances, the load at J1069 and the force transfer through L371.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    verify(args.figure, args.data)
