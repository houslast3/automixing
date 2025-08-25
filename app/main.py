import json
import os
from pathlib import Path
from typing import List, Dict, Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pydub import AudioSegment

from app.audio_processing.stems import detect_stem_type
from app.audio_processing.eq import process_eq_for_stem
from app.audio_processing import dynamics, stereo, volume, limiter, mastering

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
EXPORT_DIR = DATA_DIR / "export"
STATIC_DIR = BASE_DIR / "static"
STEMS_META_PATH = DATA_DIR / "stems.json"

for d in [DATA_DIR, UPLOAD_DIR, PROCESSED_DIR, EXPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Mix versao 3 - Web Mixer")

# Serve static files (dark UI)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_stems_meta() -> Dict:
    if STEMS_META_PATH.exists():
        try:
            return json.loads(STEMS_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {"stems": []}
    return {"stems": []}


def save_stems_meta(meta: Dict):
    STEMS_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    meta = load_stems_meta()
    existing = {s.get("filename"): s for s in meta.get("stems", [])}
    uploaded = []

    for f in files:
        safe_name = os.path.basename(f.filename)
        dest = UPLOAD_DIR / safe_name
        content = await f.read()
        dest.write_bytes(content)

        stem_type = detect_stem_type(safe_name)
        entry = {
            "filename": safe_name,
            "path": str(dest.relative_to(BASE_DIR)),
            "type": stem_type,
            "gain_db": 0.0,
            "mute": False,
            "solo": False,
        }
        existing[safe_name] = entry
        uploaded.append(entry)

    meta["stems"] = list(existing.values())
    save_stems_meta(meta)
    return {"stems": meta["stems"]}


@app.get("/api/files")
def list_files():
    return load_stems_meta()


@app.post("/api/update-metadata")
async def update_metadata(filename: str = Form(...), stem_type: str = Form(...)):
    meta = load_stems_meta()
    changed = False
    for s in meta.get("stems", []):
        if s.get("filename") == filename:
            s["type"] = stem_type
            changed = True
            break
    if changed:
        save_stems_meta(meta)
    return {"ok": changed}


@app.delete("/api/delete/{filename}")
async def delete_file(filename: str):
    """Delete um arquivo específico e remove do metadata"""
    meta = load_stems_meta()
    
    # Remove from metadata
    stems = meta.get("stems", [])
    original_count = len(stems)
    stems = [s for s in stems if s.get("filename") != filename]
    
    if len(stems) == original_count:
        return JSONResponse({"error": "Arquivo não encontrado no metadata"}, status_code=404)
    
    # Delete files if they exist
    upload_path = UPLOAD_DIR / filename
    processed_path = PROCESSED_DIR / filename
    
    deleted_files = []
    if upload_path.exists():
        upload_path.unlink()
        deleted_files.append(f"uploads/{filename}")
    if processed_path.exists():
        processed_path.unlink()
        deleted_files.append(f"processed/{filename}")
    
    # Update processed list
    processed = meta.get("processed", [])
    processed = [p for p in processed if p != filename]
    
    # Save updated metadata
    meta["stems"] = stems
    meta["processed"] = processed
    save_stems_meta(meta)
    
    return {"deleted": True, "filename": filename, "files_removed": deleted_files}


@app.delete("/api/clear-all")
async def clear_all_files():
    """Remove todos os arquivos e limpa o metadata"""
    import shutil
    
    # Clear metadata
    meta = {"stems": [], "processed": []}
    save_stems_meta(meta)
    
    # Clear upload directory
    if UPLOAD_DIR.exists():
        for file in UPLOAD_DIR.iterdir():
            if file.is_file():
                file.unlink()
    
    # Clear processed directory
    if PROCESSED_DIR.exists():
        for file in PROCESSED_DIR.iterdir():
            if file.is_file():
                file.unlink()
    
    # Clear export directory (optional - remove generated files)
    exported_files = []
    if EXPORT_DIR.exists():
        for file in EXPORT_DIR.iterdir():
            if file.is_file() and file.suffix in ['.wav', '.zip']:
                exported_files.append(str(file.name))
                file.unlink()
    
    # Clear temporary stage directory if it exists
    temp_stage_dir = DATA_DIR / "stage"
    if temp_stage_dir.exists():
        shutil.rmtree(temp_stage_dir)
    
    return {"cleared": True, "exported_files_removed": exported_files}


@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    # Serve either processed or original if exists
    processed = PROCESSED_DIR / filename
    original = UPLOAD_DIR / filename
    path = processed if processed.exists() else original
    if not path.exists():
        return JSONResponse({"error": "Arquivo não encontrado"}, status_code=404)
    return FileResponse(str(path))


@app.post("/api/process/eq")
async def process_eq(zipar: Optional[bool] = Form(False)):
    meta = load_stems_meta()
    processed_files = []
    logs = []
    for s in meta.get("stems", []):
        src = UPLOAD_DIR / s["filename"]
        if not src.exists():
            continue
        out = PROCESSED_DIR / s["filename"]
        logs.append(f"EQ -> {s['filename']} ({s.get('type','other')})")
        process_eq_for_stem(str(src), s.get("type", "other"), str(out))
        ch = AudioSegment.from_file(out).channels
        logs.append(f"EQ OK: {s['filename']} ch={ch}")
        processed_files.append(str(out.name))

    meta["processed"] = processed_files
    save_stems_meta(meta)

    result = {"processed": processed_files, "logs": logs}

    if zipar:
        from zipfile import ZipFile
        zip_path = EXPORT_DIR / "stems_eq.zip"
        with ZipFile(zip_path, "w") as z:
            for fn in processed_files:
                fp = PROCESSED_DIR / fn
                if fp.exists():
                    z.write(fp, arcname=fn)
        result["zip"] = str(zip_path.name)
    return result


@app.post("/api/mix")
async def mix_audio(use_processed: bool = Form(True), gains_json: str = Form("{}")):
    meta = load_stems_meta()
    try:
        gains = json.loads(gains_json)
    except Exception:
        gains = {}

    mixed: Optional[AudioSegment] = None
    logs = []

    for s in meta.get("stems", []):
        fn = s["filename"]
        src = (PROCESSED_DIR if use_processed else UPLOAD_DIR) / fn
        if not src.exists():
            continue
        seg = AudioSegment.from_file(src)
        gain_db = float(gains.get(fn, 0.0))
        logs.append(f"MIX add: {fn} ch={seg.channels} gain={gain_db}dB")
        seg = seg.apply_gain(gain_db)
        mixed = seg if mixed is None else mixed.overlay(seg)

    if mixed is None:
        return JSONResponse({"error": "Nenhum áudio para mixar"}, status_code=400)

    out_path = EXPORT_DIR / "mix.wav"
    mixed.export(out_path, format="wav")
    logs.append(f"MIX result: ch={mixed.channels}")
    return {"mix": str(out_path.name), "logs": logs}


@app.post("/api/process/full")
async def process_full(zipar: Optional[bool] = Form(False)):
    # Pipeline simplificado: EQ -> Compressão -> Stereo/Pan -> Volume -> Limitador -> Master
    meta = load_stems_meta()
    processed_files = []
    logs = []

    temp_stage_dir = DATA_DIR / "stage"
    temp_stage_dir.mkdir(exist_ok=True)

    stage_in_dir = UPLOAD_DIR
    for s in meta.get("stems", []):
        fn = s["filename"]
        stem_type = s.get("type", "other")
        src = stage_in_dir / fn
        if not src.exists():
            continue
        # EQ
        eq_out = temp_stage_dir / f"eq_{fn}"
        logs.append(f"EQ -> {fn} ({stem_type})")
        process_eq_for_stem(str(src), stem_type, str(eq_out))
        ch = AudioSegment.from_file(eq_out).channels
        logs.append(f"EQ OK: {fn} ch={ch}")
        current = eq_out
        # Compressão (simplificada)
        comp_out = temp_stage_dir / f"comp_{fn}"
        logs.append(f"COMP -> {fn}")
        dynamics.simple_compress(str(current), stem_type, str(comp_out))
        ch = AudioSegment.from_file(comp_out).channels
        logs.append(f"COMP OK: {fn} ch={ch}")
        current = comp_out
        # Stereo/Pan (simplificada)
        st_out = temp_stage_dir / f"st_{fn}"
        logs.append(f"STEREO -> {fn}")
        stereo.simple_stereo_pan(str(current), stem_type, str(st_out))
        ch = AudioSegment.from_file(st_out).channels
        logs.append(f"STEREO OK: {fn} ch={ch}")
        current = st_out
        # Volume (headroom/ruído rosa simplificado)
        vol_out = temp_stage_dir / f"vol_{fn}"
        logs.append(f"VOLUME -> {fn}")
        volume.simple_volume_manage(str(current), stem_type, str(vol_out))
        ch = AudioSegment.from_file(vol_out).channels
        logs.append(f"VOLUME OK: {fn} ch={ch}")
        current = vol_out
        # Limitador (simplificado)
        lim_out = temp_stage_dir / f"lim_{fn}"
        logs.append(f"LIMIT -> {fn}")
        limiter.simple_limit(str(current), stem_type, str(lim_out))
        ch = AudioSegment.from_file(lim_out).channels
        logs.append(f"LIMIT OK: {fn} ch={ch}")
        current = lim_out
        # Copia para processed
        final_out = PROCESSED_DIR / fn
        AudioSegment.from_file(current).export(final_out, format="wav")
        processed_files.append(str(final_out.name))
        logs.append(f"FINAL -> {fn} ch={AudioSegment.from_file(final_out).channels}")

    meta["processed"] = processed_files
    save_stems_meta(meta)

    result = {"processed": processed_files, "logs": logs}
    if zipar:
        from zipfile import ZipFile
        zip_path = EXPORT_DIR / "stems_full.zip"
        with ZipFile(zip_path, "w") as z:
            for fn in processed_files:
                fp = PROCESSED_DIR / fn
                if fp.exists():
                    z.write(fp, arcname=fn)
        result["zip"] = str(zip_path.name)
    return result


@app.post("/api/master")
async def master_audio(target_platform: str = Form("generic"), input_mix: Optional[str] = Form(None)):
    # Target choices: "generic", "spotify", "youtube", "apple" (simples)
    src = EXPORT_DIR / (input_mix or "mix.wav")
    if not src.exists():
        return JSONResponse({"error": "Mix não encontrado"}, status_code=404)
    out_path = EXPORT_DIR / "master.wav"
    logs = [f"MASTER -> {src.name} platform={target_platform}"]
    mastering.simple_master(str(src), target_platform, str(out_path))
    ch_in = AudioSegment.from_file(src).channels
    ch_out = AudioSegment.from_file(out_path).channels
    logs.append(f"MASTER OK: in_ch={ch_in} out_ch={ch_out}")
    return {"master": str(out_path.name), "logs": logs}


@app.get("/api/download/{kind}")
def download(kind: str):
    mapping = {
        "stems_eq": EXPORT_DIR / "stems_eq.zip",
        "stems_full": EXPORT_DIR / "stems_full.zip",
        "mix": EXPORT_DIR / "mix.wav",
        "master": EXPORT_DIR / "master.wav",
    }
    path = mapping.get(kind)
    if not path or not path.exists():
        return JSONResponse({"error": "Arquivo não disponível"}, status_code=404)
    return FileResponse(str(path))