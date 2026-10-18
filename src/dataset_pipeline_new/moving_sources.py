"""
moving_sources.py

Bewegte Sprecher fuer die pyroomacoustics-Pipeline (abgespeckt).

Idee und Faltungsverfahren angelehnt an NBSS / Online-SpatialNet
(https://github.com/Audio-WestlakeU/NBSS, MIT-Lizenz, Changsheng Quan):
  1. Der Sprecher laeuft auf einer Geraden mit konstanter Geschwindigkeit.
  2. Entlang der Bahn wird alle `hop` Samples eine eigene RIR berechnet
     (hop = step_m / speed * fs, d.h. Positionsabstand ~ step_m, wie in NBSS).
  3. Das Signal wird blockweise mit der jeweiligen RIR gefaltet; die Bloecke
     werden mit komplementaeren Fenstern ueberlappt addiert (kein Klicken).

Unterschiede zu NBSS: nur Geraden (keine 4-Punkte-Rundkurse mit Sinus),
RIRs werden pro Sample on-the-fly mit demselben pyroomacoustics-Raum wie die
statischen Quellen berechnet (max_order=1 -> sehr kurze RIRs, billig).
"""

import numpy as np
import pyroomacoustics as pra
from scipy.signal import fftconvolve


# ---------------------------------------------------------------------------
# Bahn
# ---------------------------------------------------------------------------

def sample_linear_motion(start_pos, duration_s, rng, speed_range=(0.1, 0.5),
                         dist_range=(1.0, 3.0), max_tries=50):
    """Zieht eine Geschwindigkeit (m/s, Vektor [vx, vy, 0]) so, dass die
    gerade Bahn waehrend `duration_s` im Abstandsbereich `dist_range` zum
    Array-Mittelpunkt (Ursprung der lokalen Koordinaten) bleibt.

    Rejection Sampling ueber Richtung und Betrag. Gibt None zurueck, wenn
    nach `max_tries` Versuchen nichts passt (dann bleibt die Quelle statisch).
    """
    start_xy = np.asarray(start_pos[:2], dtype=float)
    t = np.linspace(0.0, duration_s, 64)
    for _ in range(max_tries):
        speed = rng.uniform(*speed_range)
        phi = rng.uniform(0.0, 2 * np.pi)
        v_xy = speed * np.array([np.cos(phi), np.sin(phi)])
        r = np.linalg.norm(start_xy[None] + t[:, None] * v_xy[None], axis=1)
        if r.min() >= dist_range[0] and r.max() <= dist_range[1]:
            return np.array([v_xy[0], v_xy[1], 0.0])
    return None


# ---------------------------------------------------------------------------
# RIRs entlang der Bahn
# ---------------------------------------------------------------------------

def trajectory_rirs(cfg, positions_local):
    """RIRs fuer N Positionen (lokale Koordinaten relativ zur Raummitte).

    cfg: von initialize_room() an den Raum gehaengt (room.moving_cfg).
    Rueckgabe: [N, n_mics, T] (auf gemeinsame Laenge mit Nullen aufgefuellt).
    """
    room = pra.ShoeBox(
        cfg["room_dim"], fs=cfg["fs"], materials=cfg["materials"],
        max_order=cfg["max_order"], air_absorption=cfg["air_absorption"],
    )
    room.add_microphone_array(cfg["mic_locs"])
    center = cfg["room_center"]
    for p in positions_local:
        room.add_source((np.asarray(p) + center).tolist())
    room.compute_rir()

    n_mics, n_src = cfg["mic_locs"].shape[1], len(positions_local)
    t_max = max(len(room.rir[m][s]) for m in range(n_mics) for s in range(n_src))
    rirs = np.zeros((n_src, n_mics, t_max))
    for m in range(n_mics):
        for s in range(n_src):
            h = room.rir[m][s]
            rirs[s, m, :len(h)] = h
    return rirs


# ---------------------------------------------------------------------------
# Zeitvariante Faltung
# ---------------------------------------------------------------------------

def _blend_window(hop, ramp=20):
    """Fenster der Laenge 2*hop. Erste Haelfte: 0 | Rampe(ramp) | 1.
    Zweite Haelfte = 1 - erste Haelfte, damit sich benachbarte Bloecke exakt
    zu 1 addieren (Rampe liegt in der Mitte zwischen zwei Block-Zentren)."""
    assert hop > ramp, f"hop={hop} <= ramp={ramp}"
    up = np.concatenate([
        np.zeros((hop - ramp) // 2),
        np.arange(ramp) / (ramp - 1),
        np.ones(hop - ramp - (hop - ramp) // 2),
    ])
    return np.concatenate([up, 1.0 - up])


def convolve_traj_with_win(wav, traj_rirs, hop, ramp=20):
    """Zeitvariante Faltung (Overlap-Add, gleiche Idee wie NBSS
    `convolve_traj_with_win`, Fenster so gebaut, dass sie exakt zu 1 summieren).

    wav:       [T]
    traj_rirs: [n_blocks, n_mics, L], n_blocks >= ceil(T/hop)+1;
               RIR i gilt um den Zeitpunkt i*hop herum.
    Rueckgabe: [n_mics, T + L - 1]
    """
    assert wav.ndim == 1
    T = wav.shape[0]
    n_blocks, n_mics, L = traj_rirs.shape
    assert n_blocks >= int(np.ceil(T / hop)) + 1, (n_blocks, T, hop)
    win = _blend_window(hop, ramp)

    out = np.zeros((n_mics, T + L - 1))
    for i in range(int(np.ceil(T / hop)) + 1):
        block_start = (i - 1) * hop               # Block i traegt [ (i-1)hop, (i+1)hop )
        lo, hi = max(block_start, 0), min(block_start + 2 * hop, T)
        if hi <= lo:
            continue
        seg = wav[lo:hi] * win[lo - block_start:hi - block_start]
        out[:, lo:hi + L - 1] += fftconvolve(seg[None], traj_rirs[i], axes=-1)
    return out


# ---------------------------------------------------------------------------
# Eine bewegte Quelle rendern
# ---------------------------------------------------------------------------

def render_moving_source(source, cfg, step_m=0.05, hop=None):
    """Faltet source["signal"] mit den RIRs entlang der Bahn
    source["pos"] + t * source["velocity"] (lokale Koordinaten).

    Rueckgabe [n_mics, len(signal) + L - 1], gerechnet ab Quellstart
    (source["delay"] wird vom Aufrufer angewendet, wie bei pyroomacoustics).
    """
    sig = np.asarray(source["signal"], dtype=float)
    v = np.asarray(source["velocity"], dtype=float)
    fs = cfg["fs"]
    if hop is None:
        speed = np.linalg.norm(v)
        assert speed > 1e-6, "Geschwindigkeit ~0: hop explizit angeben oder Quelle statisch lassen"
        hop = max(int(round(step_m / speed * fs)), 64)
    n_blocks = int(np.ceil(len(sig) / hop)) + 1
    times = np.arange(n_blocks) * hop / fs
    positions = np.asarray(source["pos"], dtype=float)[None] + times[:, None] * v[None]
    rirs = trajectory_rirs(cfg, positions)
    return convolve_traj_with_win(sig, rirs, hop)