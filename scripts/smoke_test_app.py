from __future__ import annotations

import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    csv_bytes = (
        b" First Name ,Age,Price,Mostly Empty\n"
        b" Ana ,21,100,\n"
        b"Ana,21,100,\n"
        b"NA,--,unknown,\n"
        b"Bob,45,999999,\n"
        b",1000,150,x\n"
    )

    app = AppTest.from_file(str(ROOT / "app.py"))
    app.run(timeout=10)
    assert not app.exception, app.exception

    app.file_uploader[0].upload("messy.csv", csv_bytes, "text/csv")
    app.run(timeout=10)
    assert not app.exception, app.exception
    assert any("This dataset has" in item.value for item in app.markdown), "Upload did not render dataset shape"
    assert len(app.dataframe) > 0, "Editable cleaning plan did not render"
    assert len(app.text_area) == 1, "Optional requirements box did not render"

    app.button[0].click()
    app.run(timeout=20)
    assert not app.exception, app.exception
    assert len(app.success) == 1, "Clean success message did not render"
    assert "Cleaning complete." in app.success[0].value
    assert any("change-card" in item.value for item in app.markdown), "Structured report cards did not render"
    print("smoke test passed: upload -> checklist -> clean -> report -> download")


if __name__ == "__main__":
    main()
