import os
import pathlib
import csv
import json
from typing import Optional, Dict

# Make Pathway optional
try:
    import pathway as pw  # type: ignore
except Exception:
    pw = None  # type: ignore


def _extract_story_id(path: str) -> str:
    p = pathlib.Path(path)
    return p.stem


def _fallback_ingest(novels_dir: str, metadata_csv: Optional[str], out_dir: str) -> str:
    """Pure-Python ingestion: read all .txt files recursively and write JSONL.
    Each row: {story_id, text, character_name}
    """
    os.makedirs(out_dir, exist_ok=True)
    meta_map: Dict[str, str] = {}
    if metadata_csv and os.path.exists(metadata_csv):
        try:
            with open(metadata_csv, "r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    sid = row.get("story_id", "").strip()
                    cname = row.get("character_name", "").strip()
                    if sid:
                        meta_map[sid] = cname
        except Exception:
            pass

    out_path = os.path.join(out_dir, "ingested.jsonl")
    with open(out_path, "w", encoding="utf-8") as out_f:
        for root, _, files in os.walk(novels_dir):
            for fname in files:
                if not fname.lower().endswith(".txt"):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as nf:
                        text = nf.read()
                except UnicodeDecodeError:
                    with open(fpath, "r", encoding="latin-1", errors="ignore") as nf:
                        text = nf.read()
                sid = _extract_story_id(fpath)
                row = {
                    "story_id": sid,
                    "text": text,
                    "character_name": meta_map.get(sid),
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_dir


def build_and_run_ingestion(novels_dir: str, metadata_csv: Optional[str], out_dir: str) -> str:
    """
    Ingest full-text novels and optional metadata, and write JSON lines:
    {"story_id": str, "text": str, "character_name": Optional[str]}

    If Pathway is available, uses Pathway connectors; otherwise falls back to pure-Python.
    """
    if pw is None:
        return _fallback_ingest(novels_dir, metadata_csv, out_dir)

    # Pathway branch
    class NovelSchema(pw.Schema):
        data: str
        _metadata: pw.Json

    class MetaSchema(pw.Schema):
        story_id: str
        character_name: str

    os.makedirs(out_dir, exist_ok=True)

    novels = pw.io.fs.read(
        path=novels_dir,
        format="plaintext_by_file",
        schema=NovelSchema,
        mode="static",
        with_metadata=True,
        name="novels",
    )

    novels = novels.select(
        text=novels.data,
        story_id=pw.apply(_extract_story_id, novels._metadata.path),
    )

    if metadata_csv and os.path.exists(metadata_csv):
        meta = pw.io.fs.read(
            path=metadata_csv,
            format="csv",
            schema=MetaSchema,
            mode="static",
            name="metadata",
        )
        merged = novels.join(meta, novels.story_id == meta.story_id, how="left").select(
            story_id=novels.story_id,
            text=novels.text,
            character_name=meta.character_name,
        )
    else:
        merged = novels.select(
            story_id=novels.story_id,
            text=novels.text,
            character_name=pw.apply(lambda _sid: None, novels.story_id),
        )

    pw.io.fs.write(merged, filename=os.path.join(out_dir, "ingested.jsonl"), format="json")
    pw.run()
    return out_dir
