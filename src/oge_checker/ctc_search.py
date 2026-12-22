"""CTC prefix beam decoding without an answer dictionary."""
import numpy as np


def prefix_beam_search(probabilities, characters, beam_width=5, top_k=8):
    beams = {(): (0., -np.inf)}
    for frame in np.log(np.maximum(probabilities, 1e-30)):
        tokens = set(np.argpartition(frame, -min(top_k, len(frame)))[-top_k:])
        tokens.add(0)
        updated = {}
        def add(prefix, blank=-np.inf, nonblank=-np.inf):
            old_blank, old_nonblank = updated.get(prefix, (-np.inf, -np.inf))
            updated[prefix] = (np.logaddexp(old_blank, blank), np.logaddexp(old_nonblank, nonblank))
        for prefix, (blank, nonblank) in beams.items():
            total = np.logaddexp(blank, nonblank)
            add(prefix, blank=total + frame[0])
            for token in tokens:
                if token == 0:
                    continue
                if prefix and token == prefix[-1]:
                    add(prefix, nonblank=nonblank + frame[token])
                    add(prefix + (token,), nonblank=blank + frame[token])
                else:
                    add(prefix + (token,), nonblank=total + frame[token])
        beams = dict(sorted(updated.items(), key=lambda item: np.logaddexp(*item[1]), reverse=True)[:beam_width])
    return [(''.join(characters[i] for i in prefix), float(np.logaddexp(*score)))
            for prefix, score in sorted(beams.items(), key=lambda item: np.logaddexp(*item[1]), reverse=True)]
