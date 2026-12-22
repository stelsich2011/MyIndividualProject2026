import numpy as np

from .answer_formats import allowed_chars


def alphabet(spec):
    """Backward-compatible name. Returns allowed character set for spec or None."""
    return allowed_chars(spec)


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
        # Weak unsupported frames: do not hard-blank the whole line.
        # Keep constrained decode (best allowed chars) but reduce confidence.
        unsupported = forbidden & ((support < .15) | (support < .35 * strong))
        constrained = np.where(unsupported[..., None] & self.spacing, -np.inf, constrained)
        lines, words = self.decoder(constrained, *args, **kwargs)
        adjusted = []
        for i, line in enumerate(lines):
            text, confidence = line
            if unsupported[i].any():
                penalty = 0.85 if np.any(support[i][forbidden[i]] > 0.10) else 0.60
                confidence = min(float(confidence or 0.0) * penalty, 0.49)
            adjusted.append((text, confidence))
        return adjusted, words
