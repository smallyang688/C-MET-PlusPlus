"""Export normalized, frame-aligned inputs for the three existing mascot videos.

From Final_Project, run python -m cmet_pp.export_mascot_drives > drives.json
after render_canonical_driving.py. Only the two scalar signals are exported.
"""
import json
from pathlib import Path

import numpy as np

from cmet_pp.mascot_rig_engine import extract_speech_driving_signals


def traces(root):
    manifest = json.loads((root / 'show_scripts.json').read_text())
    result = {}
    for key in ('demo_nailong_happy', 'demo_naiwa_angry', 'demo_naidan_cry'):
        wav = root / 'show_audio' / Path(manifest[key]['wav_path']).name
        mag = np.load(root / 'canonical_driving' / f'{key}_delta_mag.npy')
        speech = extract_speech_driving_signals(str(wav))['prosody']
        drive = extract_speech_driving_signals(str(wav), cmet_exp_delta_mag=mag)['prosody']
        aligned = np.interp(np.linspace(0, 1, len(speech)), np.linspace(0, 1, len(mag)), mag)
        edit = (aligned - aligned.min()) / np.ptp(aligned)
        np.testing.assert_allclose(0.65 * speech + 0.35 * edit, drive, atol=1e-6)
        result[manifest[key]['character']] = {
            'speech': speech.astype(float).round(4).tolist(),
            'edit': edit.round(4).tolist(),
        }
    return result


if __name__ == '__main__':
    print(json.dumps(traces(Path('assets_custom')), separators=(',', ':'), allow_nan=False))
