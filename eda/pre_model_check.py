"""Chạy toàn bộ quy trình kiểm tra dữ liệu trước model từ notebook.

Thay vì nhồi >1.000 dòng phân tích vào 1 file script khó đọc, toàn bộ logic
kiểm tra (từng bước nhỏ ~20–30 dòng) nằm tại:
    eda/02_pre_model_check.ipynb

Script này chỉ đóng vai trò CLI runner để chạy lại toàn bộ các cell trong notebook
từ dòng lệnh (không cần cài Jupyter server) và tùy chọn lưu luôn kết quả + biểu đồ
vào trong file `.ipynb`.

Cách chạy:
    python eda/pre_model_check.py
    python eda/pre_model_check.py --data dataset/processed/vietnam_real_estates_clean.parquet
    python eda/pre_model_check.py --save-outputs
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NB = ROOT / "eda" / "02_pre_model_check.ipynb"
DEFAULT_DATA = ROOT / "dataset" / "processed" / "vietnam_real_estates_clean.parquet"


def run_notebook(nb_path: Path, data_path: Path, save_outputs: bool) -> None:
    """Thực thi tuần tự tất cả code cell trong notebook trong cùng một namespace."""
    resolved = str(data_path.resolve())
    os.environ["PRE_MODEL_DATA"] = resolved
    os.environ["PRE_MODEL_CSV"] = resolved
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    # Dùng chung namespace giữa các cell giống hệt khi chạy trong Jupyter
    namespace: dict = {}
    captured_images: list[str] = []

    # Ghi đè plt.show() để vừa không bật cửa sổ GUI, vừa thu ảnh PNG gắn vào output cell
    def _capture_show(*_args, **_kwargs) -> None:
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
            captured_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        plt.close("all")

    plt.show = _capture_show  # type: ignore[assignment]

    exec_idx = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        exec_idx += 1
        code = "".join(cell.get("source", []))
        stdout_buf = io.StringIO()
        captured_images.clear()

        print(f"\n--- [Cell {exec_idx}] ---")
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code, f"{nb_path.name}::cell_{exec_idx}", "exec"), namespace)

        text_out = stdout_buf.getvalue()
        if text_out:
            print(text_out, end="")

        # Gắn kết quả thực thi (stdout + hình PNG) trở lại cell của notebook
        outputs: list[dict] = []
        if text_out:
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": text_out.splitlines(keepends=True),
            })
        for b64_png in captured_images:
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": b64_png, "text/plain": ["<Figure>"]},
                "metadata": {},
            })
        cell["execution_count"] = exec_idx
        cell["outputs"] = outputs

    if save_outputs:
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu kết quả & biểu đồ vào: {nb_path}")
    print(f"\nHoàn tất chạy {exec_idx} cell kiểm tra dữ liệu trước model!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy notebook kiểm tra dữ liệu trước model.")
    parser.add_argument(
        "--data",
        "--csv",
        dest="data_path",
        type=Path,
        default=DEFAULT_DATA,
        help="Đường dẫn file Parquet/CSV cần kiểm tra.",
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NB, help="Đường dẫn file notebook.")
    parser.add_argument("--save-outputs", action="store_true", help="Lưu kết quả & biểu đồ vào file .ipynb.")
    args = parser.parse_args()
    run_notebook(args.notebook, args.data_path, args.save_outputs)


if __name__ == "__main__":
    main()
