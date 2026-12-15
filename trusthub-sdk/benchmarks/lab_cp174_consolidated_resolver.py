"""CP174: opt-in experimental resolver for the fixed CP163 candidate.

This is laboratory code, not a change to the SDK's default resolver. The
Unicode shadow view is separately opt-in pending ordinary-corpus qualification.
Trusted local artifacts only; no model downloads. Native library network
isolation must be provided by the caller's operating environment.
"""
from pathlib import Path
from threading import Lock

from lab_cp162_calibration import verify_artifact
from lab_cp160_direct_ort import DirectEngine
from lab_cp172_unicode_robustness import detect, normalized_view, project
from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding


class ConsolidatedResolver:
    name = "lab-direct-ort"

    def __init__(self, directory, *, threads=2, unicode_shadow=False):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be an integer from 1 through 8")
        if type(unicode_shadow) is not bool:
            raise ValueError("unicode_shadow must be boolean")
        try:
            root = Path(directory).resolve(strict=True)
            if not root.is_dir():
                raise ValueError("Not a directory")
            verify_artifact(root)
            self._engine = DirectEngine(root, threads=threads)
        except Exception:
            raise VaultResolverError("Could not load experimental local detector") from None
        self._lock = Lock()
        self._unicode_shadow = unicode_shadow

    def find(self, text):
        try:
            if not isinstance(text, str):
                raise TypeError("Text must be a string")
            with self._lock:
                spans = set(detect(self._engine, text))
                if self._unicode_shadow:
                    norm, mapping = normalized_view(text)
                    if norm != text:
                        for a, b, kind in detect(self._engine, norm):
                            x, y = project(mapping, a, b)
                            spans.add((x, y, kind))
                result = []
                for a, b, kind in sorted(spans):
                    if (type(a) is not int or type(b) is not int
                            or not 0 <= a < b <= len(text)
                            or kind not in ("PERSON", "ORG")):
                        raise ValueError("Invalid finding")
                    result.append(Finding(a, b, kind, self.name))
                return result
        except Exception:
            # Materialize all findings before returning: no partial results.
            raise VaultResolverError("Experimental local detection failed") from None

    def classify_fields(self, paths):
        return {}
