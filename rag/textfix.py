"""Ligature repair for text extracted from the product PDFs.

The Dexa leaflets are exported with broken font mappings: "fi", "ff", "fl" and
"ffi" ligatures extract as U+FFFD. That silently breaks exact matching — a
search for "caffeine" found nothing because the corpus held "Ca\ufffdeine" —
and it degrades embeddings.

The table was generated once from these PDFs (dictionary lookup, with the drug
names the dictionary lacks filled in by hand) and is committed so extraction
stays deterministic and needs no dictionary at runtime.
"""

from __future__ import annotations

import re

TOKEN = re.compile(r"[^\s\ufffd]*\ufffd[^\s]*")

LIGATURE_FIXES: dict[str, str] = {
    '5-�uorouracil': '5-fluorouracil',
    'Antiin�ammatory': 'Antiinflammatory',
    'Ca�eine': 'Caffeine',
    'Ce�xime': 'Cefixime',
    'Detoxi�cation': 'Detoxification',
    'E�cacy': 'Efficacy',
    'Feno�brate': 'Fenofibrate',
    'Modi�ed-release': 'Modified-release',
    'Moxi�oxacin': 'Moxifloxacin',
    'Puri�ed': 'Purified',
    'Re�ux': 'Reflux',
    'Super�cial': 'Superficial',
    'a�ected': 'affected',
    'bene�t': 'benefit',
    'certi�ed': 'certified',
    'ce�xime': 'cefixime',
    'con�rmed': 'confirmed',
    'de�ciency': 'deficiency',
    'de�ned': 'defined',
    'di�erent': 'different',
    'e�cacious': 'efficacious',
    'e�cacy': 'efficacy',
    'e�ect': 'effect',
    'e�ective': 'effective',
    'e�ectively': 'effectively',
    'e�ectiveness': 'effectiveness',
    'e�ects': 'effects',
    'feno�brate': 'fenofibrate',
    'hemo�ltration': 'hemofiltration',
    'identi�ed': 'identified',
    'immunode�ciency': 'immunodeficiency',
    'insu�ciency': 'insufficiency',
    'insu�cient': 'insufficient',
    'in�ammation': 'inflammation',
    'in�ammatory': 'inflammatory',
    'in�uenza': 'influenza',
    'in�uenzae': 'influenzae',
    'modi�ed-release': 'modified-release',
    'moxi�oxacin': 'moxifloxacin',
    'o�cial': 'official',
    'o�cinale': 'officinale',
    'quali�ed': 'qualified',
    're�ux': 'reflux',
    'speci�c': 'specific',
    'su�cient': 'sufficient',
    '�exibility': 'flexibility',
    '�ll': 'fill',
    '�lm': 'film',
    '�lm-coated': 'film-coated',
    '�ltration': 'filtration',
    '�nal': 'final',
    '�rst': 'first',
    '�rst-line': 'first-line',
    '�sh': 'fish',
    '�xed': 'fixed',
}


def repair_ligatures(text: str) -> str:
    """Replace broken ligature tokens with their real spelling."""

    def _fix(match: re.Match[str]) -> str:
        raw = match.group(0)
        core = raw.strip(".,;:()[]")
        fixed = LIGATURE_FIXES.get(core)
        return raw.replace(core, fixed, 1) if fixed else raw

    return TOKEN.sub(_fix, text)
