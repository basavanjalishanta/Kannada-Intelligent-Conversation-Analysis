import os
import re


_SEGMENT_NAME = re.compile(r"^speaker_(\d+(?:\.\d+)?)_to_(\d+(?:\.\d+)?)\.wav$", re.IGNORECASE)


def list_segment_audio_files(folder):
    files = [
        name for name in os.listdir(folder)
        if name.lower().endswith(".wav")
    ]

    def sort_key(name):
        match = _SEGMENT_NAME.match(name)
        if match:
            return 0, float(match.group(1)), float(match.group(2)), name.casefold()
        return 1, 0.0, 0.0, name.casefold()

    return sorted(files, key=sort_key)
