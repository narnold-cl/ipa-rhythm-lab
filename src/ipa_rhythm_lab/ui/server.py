"""Loopback-only local web UI server.

The server uses only the Python standard library so the baseline installation
stays limited to numpy/scipy. It binds to a loopback interface by default and
refuses non-loopback hosts. All state is kept in memory; projects are written
to disk only when the user explicitly saves or loads a directory.
"""

import base64
import json
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from ipa_rhythm_lab import __version__, config
from ipa_rhythm_lab.analysis.annotations import AnnotationSet, apply_edits
from ipa_rhythm_lab.audio.io import read_wav, write_wav
from ipa_rhythm_lab.errors import IpaRhythmLabError
from ipa_rhythm_lab.pipeline import generate
from ipa_rhythm_lab.project.storage import (
    build_project_dict,
    export_annotations_csv,
    export_annotations_json,
    load_project,
    phrase_from_document,
    rhythm_from_document,
    schedule_from_document,
    settings_from_document,
    save_project,
)
from ipa_rhythm_lab.synthesis.base import SynthRequest, VoiceSettings
from ipa_rhythm_lab.synthesis.klatt import KlattBaselineBackend, build_blocks

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class ProjectState:
    id: str
    document: dict
    request: SynthRequest
    spec: object
    settings: VoiceSettings
    backend: KlattBaselineBackend
    original_annotations: AnnotationSet
    current_annotations: AnnotationSet
    audio: dict[str, np.ndarray] = field(default_factory=dict)
    audio_files: dict[str, Path] = field(default_factory=dict)
    edits: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    resynth_counter: int = 0
    phones: list[dict] = field(default_factory=list)


class Workbench:
    def __init__(self):
        self.states: dict[str, ProjectState] = {}
        self.temp_dir = Path(tempfile.mkdtemp(prefix="ipa_rhythm_lab_"))
        self.lock = threading.Lock()
        self.backend = KlattBaselineBackend()

    def create_state(self, ipa_text: str, rhythm_text: str, settings: VoiceSettings) -> ProjectState:
        outcome = generate(ipa_text, rhythm_text, settings, backend=self.backend)
        request = outcome["request"]
        result = outcome["result"]
        annotations = outcome["annotations"]
        state_id = uuid.uuid4().hex[:12]
        document = build_project_dict(
            request,
            outcome["spec"],
            settings,
            result.warnings,
            self.backend.capabilities(),
            raw_ipa_text=ipa_text,
            raw_rhythm_text=rhythm_text,
        )
        state = ProjectState(
            id=state_id,
            document=document,
            request=request,
            spec=outcome["spec"],
            settings=settings,
            backend=self.backend,
            original_annotations=annotations,
            current_annotations=annotations,
            warnings=list(result.warnings),
        )
        state.audio["phrase"] = result.samples
        state.phones = self._phone_boundaries(request, settings)
        with self.lock:
            self.states[state_id] = state
        self._write_audio(state, "phrase")
        return state

    def _phone_boundaries(self, request: SynthRequest, settings: VoiceSettings) -> list[dict]:
        sample_rate = settings.sample_rate
        try:
            blocks, _ = build_blocks(request.phrase, request.schedule, settings)
        except IpaRhythmLabError:
            return []
        return [
            {
                "syllable": block.syllable_index,
                "phone": block.phone_index,
                "raw": block.phone.raw,
                "start": block.start_sample / sample_rate,
                "end": block.end_sample / sample_rate,
                "supported": block.features is not None,
            }
            for block in blocks
        ]

    def _write_audio(self, state: ProjectState, name: str) -> None:
        path = self.temp_dir / f"{state.id}_{name}.wav"
        write_wav(path, state.audio[name], state.settings.sample_rate)
        state.audio_files[name] = path

    def resynthesize(self, state: ProjectState, edits: list[dict], normalize: bool) -> None:
        state.edits.extend(edits)
        settings = VoiceSettings.from_dict({**state.settings.to_dict(), "normalize": normalize})
        edited = apply_edits(state.original_annotations, state.edits)
        n_samples = state.audio["phrase"].size
        result = state.backend.resynthesize(edited, settings, n_samples=n_samples)
        state.resynth_counter += 1
        name = f"resynth_{state.resynth_counter}"
        state.audio[name] = result.samples
        state.current_annotations = edited
        state.warnings = list(result.warnings)
        self._write_audio(state, name)

    def regenerate(self, state: ProjectState, ipa_text: str, rhythm_text: str, settings: VoiceSettings) -> None:
        fresh = self.create_state(ipa_text, rhythm_text, settings)
        state.document = fresh.document
        state.request = fresh.request
        state.spec = fresh.spec
        state.settings = settings
        state.original_annotations = fresh.original_annotations
        state.current_annotations = fresh.current_annotations
        state.audio = fresh.audio
        state.warnings = fresh.warnings
        state.edits = []
        state.phones = fresh.phones
        state.resynth_counter = 0
        with self.lock:
            del self.states[fresh.id]
        self._write_audio(state, "phrase")

    def save(self, state: ProjectState, directory: str) -> Path:
        document = dict(state.document)
        document["edits"] = state.edits
        annotations = {"original": state.original_annotations}
        if state.edits:
            annotations["edited"] = state.current_annotations
        return save_project(directory, document, annotations, state.audio, state.settings.sample_rate)

    def load(self, directory: str) -> ProjectState:
        loaded = load_project(directory)
        document = loaded.data
        settings = settings_from_document(document)
        request = SynthRequest(
            phrase=phrase_from_document(document),
            schedule=schedule_from_document(document),
            settings=settings,
        )
        spec = rhythm_from_document(document)
        annotations = loaded.annotations
        current_name = "edited" if "edited" in annotations else next(iter(annotations))
        current = annotations[current_name]
        state_id = uuid.uuid4().hex[:12]
        state = ProjectState(
            id=state_id,
            document=document,
            request=request,
            spec=spec,
            settings=settings,
            backend=self.backend,
            original_annotations=annotations.get("original", current),
            current_annotations=current,
            audio=dict(loaded.audio),
            edits=list(current.edits),
            warnings=list(document.get("warnings", [])),
        )
        state.phones = self._phone_boundaries(request, settings)
        with self.lock:
            self.states[state_id] = state
        for name in state.audio:
            self._write_audio(state, name)
        return state


def _spectrogram_payload(audio: np.ndarray, sample_rate: int) -> dict:
    from ipa_rhythm_lab.analysis.frames import compute_frame_grid
    from ipa_rhythm_lab.analysis.spectral import stft_power

    frame_length = int(round(sample_rate * config.DEFAULT_FRAME_LENGTH_MS / 1000.0))
    hop = int(round(sample_rate * config.DEFAULT_HOP_MS / 1000.0))
    grid = compute_frame_grid(audio.size, frame_length, hop)
    power, frequencies = stft_power(audio, grid, 256, sample_rate)
    if power.shape[0] == 0:
        return {"data": "", "width": 0, "height": 0, "hop_seconds": hop / sample_rate}
    kept = power[:, ::2]
    log_power = np.log10(kept + 1e-12)
    maximum = float(log_power.max()) if log_power.size else 0.0
    floor = maximum - 6.0
    scaled = np.clip((log_power - floor) / max(6.0, 1e-9), 0.0, 1.0)
    image = (scaled * 255).astype(np.uint8).T
    return {
        "data": base64.b64encode(image.tobytes()).decode("ascii"),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "hop_seconds": hop / sample_rate,
        "max_frequency": float(frequencies[::2][-1]),
    }


def _waveform_payload(audio: np.ndarray, buckets: int = 800) -> dict:
    if audio.size == 0:
        return {"peaks": [], "duration": 0.0}
    edges = np.linspace(0, audio.size, buckets + 1).astype(int)
    peaks = []
    for index in range(buckets):
        chunk = audio[edges[index] : edges[index + 1]]
        peaks.append(float(np.max(np.abs(chunk))) if chunk.size else 0.0)
    return {"peaks": peaks, "duration": float(audio.size)}


def project_payload(workbench: Workbench, state: ProjectState) -> dict:
    schedule = state.request.schedule
    sample_rate = state.settings.sample_rate
    annotations = state.current_annotations
    phrase_audio = state.audio.get("phrase", np.zeros(0, dtype=np.float32))
    payload = {
        "id": state.id,
        "warnings": state.warnings,
        "settings": state.settings.to_dict(),
        "backend": state.backend.capabilities(),
        "events": [
            {
                "index": event.index,
                "ipa": event.ipa,
                "label": event.label,
                "rest": event.rest,
                "beat": event.beat,
                "onset": event.onset_sample / sample_rate,
                "duration": event.duration_samples / sample_rate,
                "intensity": event.intensity,
            }
            for event in schedule.events
        ],
        "phones": state.phones,
        "grid": {
            "beats": [value / sample_rate for value in schedule.beat_grid_samples],
            "bars": [value / sample_rate for value in schedule.bar_grid_samples],
        },
        "duration": phrase_audio.size / sample_rate,
        "sample_rate": sample_rate,
        "annotations": annotations.to_dict(),
        "provenance": annotations.provenance,
        "edits": state.edits,
        "audio_urls": {name: f"/api/audio/{state.id}/{name}.wav" for name in state.audio_files},
        "spectrogram": _spectrogram_payload(phrase_audio, sample_rate),
        "waveform": _waveform_payload(phrase_audio),
    }
    return payload


class WorkbenchHandler(BaseHTTPRequestHandler):
    workbench: Workbench

    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_bytes((STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/app.js":
            self._send_bytes((STATIC_DIR / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if self.path == "/style.css":
            self._send_bytes((STATIC_DIR / "style.css").read_bytes(), "text/css; charset=utf-8")
            return
        if self.path == "/api/status":
            backend = self.workbench.backend
            self._send_json(
                {
                    "version": __version__,
                    "backend": backend.capabilities(),
                    "analysis_method": config.ANALYSIS_METHOD,
                    "analysis_version": config.ANALYSIS_METHOD_VERSION,
                }
            )
            return
        parts = self.path.strip("/").split("/")
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "audio" and parts[3].endswith(".wav"):
            state = self.workbench.states.get(parts[2])
            name = parts[3][:-4]
            if state is None or name not in state.audio_files:
                self._send_json({"error": "audio not found"}, status=404)
                return
            self._send_bytes(state.audio_files[name].read_bytes(), "audio/wav")
            return
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "project":
            state = self.workbench.states.get(parts[2])
            if state is None:
                self._send_json({"error": "project not found"}, status=404)
                return
            self._send_json(project_payload(self.workbench, state))
            return
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "project":
            state = self.workbench.states.get(parts[2])
            if state is None:
                self._send_json({"error": "project not found"}, status=404)
                return
            if parts[3] == "export_annotations":
                target = self.workbench.temp_dir / f"{state.id}_annotations.json"
                export_annotations_json(state.current_annotations, target)
                self._send_bytes(target.read_bytes(), "application/json")
                return
            if parts[3] == "export_csv":
                target = self.workbench.temp_dir / f"{state.id}_annotations.csv"
                export_annotations_csv(state.current_annotations, target)
                self._send_bytes(target.read_bytes(), "text/csv")
                return
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        try:
            self._handle_post()
        except IpaRhythmLabError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=400)

    def _handle_post(self) -> None:
        if self.path == "/api/generate":
            body = self._read_json()
            settings = VoiceSettings(
                sample_rate=int(body.get("sample_rate", config.DEFAULT_SAMPLE_RATE)),
                base_f0=float(body.get("base_f0", config.DEFAULT_BASE_F0)),
                coarticulation=body.get("coarticulation", "connected"),
                normalize=bool(body.get("normalize", False)),
                level_scale=float(body.get("level_scale", 1.0)),
            )
            state = self.workbench.create_state(
                body.get("ipa_text", ""), body.get("rhythm_text", ""), settings
            )
            self._send_json(project_payload(self.workbench, state))
            return
        if self.path == "/api/project/load":
            body = self._read_json()
            state = self.workbench.load(body.get("directory", ""))
            self._send_json(project_payload(self.workbench, state))
            return
        parts = self.path.strip("/").split("/")
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "project":
            state = self.workbench.states.get(parts[2])
            action = parts[3]
            if state is None:
                self._send_json({"error": "project not found"}, status=404)
                return
            body = self._read_json()
            if action == "resynthesize":
                self.workbench.resynthesize(
                    state, body.get("edits", []), bool(body.get("normalize", False))
                )
            elif action == "undo":
                if state.edits:
                    state.edits.pop()
                    settings = state.settings
                    edited = apply_edits(state.original_annotations, state.edits)
                    result = state.backend.resynthesize(
                        edited, settings, n_samples=state.audio["phrase"].size
                    )
                    state.resynth_counter += 1
                    name = f"resynth_{state.resynth_counter}"
                    state.audio[name] = result.samples
                    state.current_annotations = edited
                    self.workbench._write_audio(state, name)
            elif action == "regenerate":
                settings = VoiceSettings.from_dict(
                    {
                        **state.settings.to_dict(),
                        "sample_rate": int(body.get("sample_rate", state.settings.sample_rate)),
                        "base_f0": float(body.get("base_f0", state.settings.base_f0)),
                        "coarticulation": body.get("coarticulation", state.settings.coarticulation),
                        "normalize": bool(body.get("normalize", state.settings.normalize)),
                        "level_scale": float(body.get("level_scale", state.settings.level_scale)),
                    }
                )
                self.workbench.regenerate(
                    state, body.get("ipa_text", ""), body.get("rhythm_text", ""), settings
                )
            elif action == "save":
                path = self.workbench.save(state, body.get("directory", ""))
                self._send_json({"saved": str(path)})
                return
            elif action == "export_annotations":
                target = self.workbench.temp_dir / f"{state.id}_annotations.json"
                export_annotations_json(state.current_annotations, target)
                self._send_bytes(target.read_bytes(), "application/json")
                return
            elif action == "export_csv":
                target = self.workbench.temp_dir / f"{state.id}_annotations.csv"
                export_annotations_csv(state.current_annotations, target)
                self._send_bytes(target.read_bytes(), "text/csv")
                return
            else:
                self._send_json({"error": "unknown action"}, status=404)
                return
            self._send_json(project_payload(self.workbench, state))
            return
        self._send_json({"error": "not found"}, status=404)


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Refusing to bind the workbench UI to a non-loopback host")
    handler = type("BoundWorkbenchHandler", (WorkbenchHandler,), {})
    handler.workbench = Workbench()
    server = ThreadingHTTPServer((host, port), handler)
    print(f"IPA Rhythm Lab workbench: http://{host}:{port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
