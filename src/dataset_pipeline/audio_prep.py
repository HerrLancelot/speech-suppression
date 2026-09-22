import numpy as np

def measure_rms(signal, ref_channel=0):
    """RMS am Referenzkanal (erwartet shape [channels, samples] oder [samples])."""
    if signal.ndim == 1:
        return np.sqrt(np.mean(signal**2) + 1e-12)
    return np.sqrt(np.mean(signal[ref_channel]**2) + 1e-12)

def rescale_background_to_target_snr(speech_target, background_target,
                                      target_snr_db, ref_channel=0):
    """
    speech_target, background_target: bereits gefaltete Signale am Mikrofon-Array
    (shape [channels, samples]), VOR der Summierung.
    Gibt background_target skaliert zurück, sodass am ref_channel
    genau target_snr_db erreicht wird.
    """
    speech_rms = measure_rms(speech_target, ref_channel)
    bg_rms = measure_rms(background_target, ref_channel)

    # gewünschtes bg_rms aus Ziel-SNR ableiten
    target_bg_rms = speech_rms / (10 ** (target_snr_db / 20))

    scale = target_bg_rms / bg_rms
    background_scaled = background_target * scale

    return background_scaled, scale