"""Package the guide's small example inputs, output records and curves."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
EXAMPLES = DATA.parents[2] / "examples"
OUT = DATA / "user_guide_exports" / "observing_examples.zip"
FILES = {
    "README.md": HERE / "README.md",
    "examples/realtime_conditions.jsonl": EXAMPLES / "realtime_conditions.jsonl",
    "examples/realtime_dark_reference.json": EXAMPLES / "realtime_dark_reference.json",
    "examples/reference180_events.jsonl": HERE / "reference180_events.jsonl",
    "output/snr5.jsonl": DATA / "stream_example_output.jsonl",
    "output/ref180.jsonl": DATA / "stream_example_reference180.jsonl",
    "output/reference180_output.jsonl": HERE / "reference180_output.jsonl",
    "output/shutter_limit_output.jsonl": HERE / "shutter_limit_output.jsonl",
}
for name in ("reference_180s_replay.csv", "reference_180s_constant.csv", "just_advice.csv",
             "constant_opening_conditions.csv", "design.json", "just_replay_summary.json"):
    FILES["replay/" + name] = DATA / name


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUT, "w", compression=ZIP_DEFLATED) as f:
        for name, path in FILES.items():
            info = ZipInfo(name)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            f.writestr(info, path.read_bytes())
    with ZipFile(OUT) as f:
        assert f.testzip() is None
        assert all(f.read(k) == p.read_bytes() for k, p in FILES.items())
    print(f"Verified {len(FILES)} files in {OUT.name} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
