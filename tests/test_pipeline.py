import duckdb

from factories import raw_frame
from data.preprocess import pipeline


def test_raw_path_is_per_output_name(tmp_path):
    assert pipeline.raw_path_for(tmp_path, "full") != pipeline.raw_path_for(tmp_path, "smoke")
    assert pipeline.raw_path_for(tmp_path, "full").name == "full_raw.parquet"
    assert pipeline.raw_csv_path_for(tmp_path, "full").name == "full_raw.csv"


def test_download_raw_skips_existing_cache_without_force(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_path = pipeline.raw_path_for(raw_dir, "tiny")

    con = duckdb.connect()
    try:
        con.register("raw_df", raw_frame([{}, {"district_name": "Hoàn Kiếm"}]))
        con.execute(f"COPY (SELECT * FROM raw_df) TO '{raw_path.as_posix()}' (FORMAT PARQUET)")
        result = pipeline.download_raw(con, name="tiny", raw_dir=raw_dir, log=lambda *_: None)
    finally:
        con.close()

    assert result["downloaded"] is False
    assert result["raw_rows"] == 2
    csv_path = pipeline.raw_csv_path_for(raw_dir, "tiny")
    assert result["raw_csv_path"] == str(csv_path)
    assert csv_path.exists()
    con = duckdb.connect()
    try:
        n_csv = con.execute(f"SELECT count(*) FROM read_csv('{csv_path.as_posix()}', header=true)").fetchone()[0]
    finally:
        con.close()
    assert n_csv == 2


def test_download_raw_does_not_overwrite_existing_csv_without_force(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_path = pipeline.raw_path_for(raw_dir, "tiny")
    csv_path = pipeline.raw_csv_path_for(raw_dir, "tiny")
    csv_path.write_text("sentinel\n", encoding="utf-8")

    con = duckdb.connect()
    try:
        con.register("raw_df", raw_frame([{}]))
        con.execute(f"COPY (SELECT * FROM raw_df) TO '{raw_path.as_posix()}' (FORMAT PARQUET)")
        result = pipeline.download_raw(con, name="tiny", raw_dir=raw_dir, log=lambda *_: None)
    finally:
        con.close()

    assert result["downloaded"] is False
    assert csv_path.read_text(encoding="utf-8") == "sentinel\n"


def test_default_run_reuses_raw_cache_without_downloading(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    name = "tiny"
    raw_path = pipeline.raw_path_for(raw_dir, name)

    con = duckdb.connect()
    try:
        con.register("raw_df", raw_frame([{}, {"district_name": "Hoàn Kiếm"}]))
        con.execute(f"COPY (SELECT * FROM raw_df) TO '{raw_path.as_posix()}' (FORMAT PARQUET)")

        result = pipeline.run(
            con,
            name=name,
            raw_dir=raw_dir,
            out_dir=tmp_path / "out",
            temp_dir=tmp_path / "tmp",
            log=lambda *_: None,
        )
    finally:
        con.close()

    assert result["raw_origin"] == "cache"
    assert result["raw_rows"] == 2
    assert result["final_rows"] == 2
    assert raw_path.exists()
    assert (tmp_path / "out" / f"{name}.parquet").exists()
