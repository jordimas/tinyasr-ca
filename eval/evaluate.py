#!/usr/bin/env python3
"""Run Softcatalà's ASR harness with a local TinyASR CPU backend."""
import argparse
from contextlib import contextmanager
import ctypes as C
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


BENCHMARKS = {
    "fleurs": ("fleurs_ca", "fleurs_ca_test_400", "dataset_preparation.py"),
    "openslr69": ("openslr69_ca", "openslr69_ca_eval_400", "openslr69_dataset_preparation.py"),
}


FLEURS_REVISION = "42d0c5401594b12f68adff3b2bcf5550413975a5"


def check_fleurs(manifest):
    """Reject legacy sentence-based WAV names, including shortened manifests."""
    records = manifest["records"]
    paths = {r["audio"] for r in records}
    if (len(paths) != len(records) or
            any(Path(r["audio"]).stem == str(r["id"]) for r in records)):
        raise ValueError("Legacy FLEURS cache. Preserve it for historical scores, then "
                         "prepare a separate dataset with Softcatalà fix #65.")


class TinyASR:
    def __init__(self, library, pack, vad, threads, beam, language="ca"):
        self.lib = C.CDLL(str(library))
        opaque, string, length, number = C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32
        pcm = C.POINTER(C.c_float)
        signatures = {
            "load_file": (opaque, string, string, opaque, length),
            "free": (None, opaque),
            "set_threads": (None, opaque, number),
            "lang_count": (number, opaque),
            "lang": (string, opaque, number),
            "session_new": (opaque, opaque, string, opaque, number, C.c_int, opaque, length),
            "session_push": (string, opaque, pcm, length),
            "session_finish": (string, opaque),
            "session_free": (None, opaque),
            "file_new": (opaque, opaque, string, number, opaque, length),
            "file_push": (None, opaque, pcm, length),
            "file_finish": (None, opaque),
            "file_next": (string, opaque),
            "file_free": (None, opaque),
        }
        self.lib.tinyasr_version.argtypes = []
        self.lib.tinyasr_version.restype = number
        version = self.lib.tinyasr_version()
        if version != 10:
            raise ValueError(f"Expected TinyASR C API version 10, found {version}")
        for name, (returns, *params) in signatures.items():
            function = getattr(self.lib, f"tinyasr_{name}")
            function.argtypes = params
            function.restype = returns
        error = C.create_string_buffer(512)
        self.model = self.lib.tinyasr_load_file(os.fsencode(pack), os.fsencode(vad), error, len(error))
        if not self.model:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        languages = {
            self.lib.tinyasr_lang(self.model, i)
            for i in range(self.lib.tinyasr_lang_count(self.model))
        }
        self.language = language.encode("ascii")
        if self.language not in languages:
            self.close()
            raise ValueError(f"TinyASR model does not declare {language}")
        self.lib.tinyasr_set_threads(self.model, threads)
        self.beam = beam
        self.mode = "full-context"

    def close(self):
        if self.model:
            self.lib.tinyasr_free(self.model)
            self.model = None

    @contextmanager
    def recognition(self, streaming):
        error = C.create_string_buffer(512)
        if streaming:
            state = self.lib.tinyasr_session_new(self.model, self.language, None, self.beam, 0, error, len(error))
            free = self.lib.tinyasr_session_free
        else:
            state = self.lib.tinyasr_file_new(self.model, self.language, self.beam, error, len(error))
            free = self.lib.tinyasr_file_free
        if not state:
            raise RuntimeError(error.value.decode("utf-8", errors="replace"))
        try:
            yield state
        finally:
            free(state)

    def transcribe(self, waveform, sample_rate, lang):
        if sample_rate != 16000 or waveform.ndim != 1:
            raise ValueError("TinyASR expects mono 16 kHz audio")
        audio = waveform.contiguous().numpy()
        pcm = C.POINTER(C.c_float)

        def chunks():
            for start in range(0, len(audio), 1600):
                samples = audio[start : start + 1600]
                yield samples.ctypes.data_as(pcm), len(samples)

        words = []
        streaming = self.mode == "streaming"
        with self.recognition(streaming) as state:
            if streaming:
                def collect(events):
                    for event in json.loads(events):
                        if event["type"] == "commit":
                            words.extend(event["words"])
                        elif event["type"] == "replace":
                            words[:] = event["words"]

                for pointer, count in chunks():
                    collect(self.lib.tinyasr_session_push(state, pointer, count))
                collect(self.lib.tinyasr_session_finish(state))
            else:
                def drain():
                    while data := self.lib.tinyasr_file_next(state):
                        words.extend(json.loads(data))

                for pointer, count in chunks():
                    self.lib.tinyasr_file_push(state, pointer, count)
                    drain()
                self.lib.tinyasr_file_finish(state)
                drain()
        return "".join(("" if word.get("join") else " ") + word["text"] for word in words).strip()


def unpack(path, directory):
    if path.suffix != ".gz":
        return path
    destination = directory / path.stem
    with gzip.open(path, "rb") as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target)
    return destination


def load_harness(path):
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("softcatala_asr", path / "hf-eval.py")
    harness = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = harness
    spec.loader.exec_module(harness)
    return harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True, help="Softcatala/ai-eval-catalan/asr")
    parser.add_argument("--library", type=Path, required=True, help="TinyASR shared library (C API 10)")
    parser.add_argument("--model", type=Path, required=True, help="TinyASR .tzf or .tzf.gz")
    parser.add_argument("--language", choices=("ca", "es"), default="ca",
                        help="Decoder language. References and scoring remain Catalan.")
    parser.add_argument("--vad", type=Path, required=True, help="Silero VAD .onnx or .onnx.gz")
    parser.add_argument("--output", type=Path, required=True, help="Directory for Softcatalà JSON results")
    parser.add_argument("--datasets", type=Path, default=Path(__file__).resolve().parent / "benchmarks")
    parser.add_argument("--prepare", action="store_true", help="Generate missing manifests with upstream scripts")
    parser.add_argument("--benchmark", choices=("all", *BENCHMARKS), default="all")
    parser.add_argument("--mode", choices=("both", "streaming", "full-context"), default="both")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--beam", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.beam) < 1 or max(args.threads, args.beam) >= 2**32:
        parser.error("Threads and beam must be positive 32-bit integers")
    asr = args.harness.resolve()
    for path in (asr / "hf-eval.py", args.library, args.model, args.vad):
        if not path.is_file():
            parser.error(f"Missing {path}")

    harness = load_harness(asr)
    selected = BENCHMARKS if args.benchmark == "all" else (args.benchmark,)
    manifests = {}
    for key in selected:
        benchmark, directory, preparation = BENCHMARKS[key]
        dataset = args.datasets.resolve() / directory
        manifest = dataset / "manifest.json"
        if args.prepare and not manifest.is_file():
            subprocess.run([sys.executable, str(asr / preparation), "--output-dir", str(dataset)],
                           cwd=asr, check=True)
        if not manifest.is_file():
            parser.error(f"Missing {manifest}. Rerun with --prepare.")
        data = harness.load_manifest(manifest)
        if benchmark == "fleurs_ca":
            check_fleurs(data)
        manifests[key] = (benchmark, manifest)
    harness.BENCHMARKS = manifests

    modes = ("streaming", "full-context") if args.mode == "both" else (args.mode,)
    args.output.mkdir(parents=True, exist_ok=True)
    skipped = False
    with tempfile.TemporaryDirectory() as directory:
        backend = TinyASR(args.library.resolve(), unpack(args.model.resolve(), Path(directory)),
                          unpack(args.vad.resolve(), Path(directory)), args.threads, args.beam, args.language)
        try:
            harness.load_model = lambda model_name, device: backend
            for mode in modes:
                backend.mode = mode
                name = f"tinyasr-{args.language}-{mode}"
                harness.ALL_MODELS = [name]
                destination = args.output / f"{name}.json"
                sys.argv = [str(asr / "hf-eval.py"), name, "--device", "cpu", "--output", str(destination)]
                harness.main()
                results = json.loads(destination.read_text(encoding="utf-8"))["benchmarks"]
                skipped |= any(results[benchmark].get("num_errors", 0) for benchmark, _ in manifests.values())
        finally:
            backend.close()
    if skipped:
        raise SystemExit("Softcatalà reported skipped samples. See the per-benchmark error counts.")


if __name__ == "__main__":
    main()
