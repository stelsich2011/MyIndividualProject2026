import string

import numpy as np


def alphabet(spec):
    cyrillic = ''.join(chr(n) for n in range(ord('А'), ord('я') + 1)) + 'Ёё'
    digits, latin = string.digits, string.ascii_letters
    choices = {
        'digits': digits, 'integer': digits + '-−', 'decimal': digits + '-−,.',
        'cyrillic': cyrillic, 'latin': latin, 'letters': cyrillic + latin,
        'cyrillic_digits': cyrillic + digits, 'latin_digits': latin + digits,
        'letters_or_digits': cyrillic + latin + digits,
    }
    allowed = choices.get(spec.get('type'))
    if allowed is None:
        return None
    if spec.get('allow_hyphen'):
        allowed += '-‑'
    return set(allowed + ' ')


class AlphabetDecoder:
    def __init__(self, decoder, spec):
        self.decoder = decoder
        allowed = alphabet(spec)
        self.allowed = np.array([i == 0 or c in allowed for i, c in enumerate(decoder.character)])
        self.spacing = np.array([i == 0 or c.isspace() for i, c in enumerate(decoder.character)])

    def __getattr__(self, name):
        return getattr(self.decoder, name)

    def __call__(self, predictions, *args, **kwargs):
        scores = np.asarray(predictions)
        if scores.ndim != 3 or scores.shape[-1] != len(self.allowed):
            raise ValueError('Неизвестная форма выхода OCR для ограничения алфавита')
        constrained = scores.astype(np.float32, copy=True)
        constrained[..., ~self.allowed] = -np.inf
        winner = scores.argmax(axis=-1)
        forbidden = ~self.allowed[winner]
        alternatives = constrained.copy()
        alternatives[..., self.spacing] = -np.inf
        support = alternatives.max(axis=-1)
        strong = scores.max(axis=-1)
        unsupported = forbidden & ((support < .25) | (support < .5 * strong))
        constrained = np.where(forbidden[..., None] & self.spacing, -np.inf, constrained)
        lines, words = self.decoder(constrained, *args, **kwargs)
        lines = [('', 0.0) if unsupported[i].any() else line for i, line in enumerate(lines)]
        return lines, words
