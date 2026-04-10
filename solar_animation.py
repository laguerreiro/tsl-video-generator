#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Python: C:\Python314\python.exe
# ffmpeg: C:\ffmpeg\bin\ffmpeg.exe
"""
Solar Renewable Energy Animation — v6
=======================================
Narration-synchronised animation for Premiere Pro. Transparent background; 4K 60 fps.

TIMELINE
--------
  0              Flat line + leading dot travel from left (chart in right half)
  T_TEXT_EXIT    On-screen text exits; chart pans smoothly to full width
  T_SOLAR_START  Solar profile begins ("Wind and solar output")
  T_STEP2        Day-to-day variability ("days")
  T_STEP3        Rolling window + seasonal clusters ("and seasons")
  T_STEP4        Scenarios emerge ("we need realistic scenarios")
  T_CATCHUP      All lines continue together
  T_LOGO_START   Lines converge, turn green, dot expands ("Time Series Lab")
  DURATION       Animation ends — green dot fully visible
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.widgets import Slider
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter1d
import os
import subprocess

# ═══════════════════════════════════════════════════════════════════
#  PARAMETERS — adjust freely
# ═══════════════════════════════════════════════════════════════════

SEED          = 42      # random seed for reproducible data generation
FPS           = 60      # frames per second (match Premiere Pro sequence)
DURATION      = 25.0    # total animation length — logo frozen at ~24.8 s ("Time Series Lab")
WIDTH, HEIGHT = 3840, 2160   # output resolution (4K UHD)
DPI           = 150     # dots per inch for figure rendering

PREVIEW_MODE  = True    # True = fast preview window; False = full 4K export
PREVIEW_SCALE = 0.25    # preview window size relative to full resolution (0.25 = quarter)
PREVIEW_BG    = '#0d1117'  # preview background colour (ignored in export, which is transparent)
SLIDER_MODE   = True   # True = interactive frame scrubber instead of playback (debug)
PREVIEW_FPS   = 15      # playback FPS for preview only — lower = smoother real-time feel
                        # export always uses FPS (60). Set to FPS to disable.

# ── Timing (seconds) — absolute start of each narration-synced phase ─
T_TEXT_EXIT   = 2.5    # on-screen title exits; chart pans from right-half to full width
T_SOLAR_START = 3.0    # solar profile begins drawing ("Wind and solar output…")
T_STEP2       = 6.0    # multi-day variability shown — faster drawing of extra days
T_STEP3       = 8.0    # rolling window activates + seasonal clusters appear
T_STEP4       = 18.0   # scenario lines appear staggered ("we need realistic scenarios")
T_CATCHUP     = 21.5   # scenarios finish catching up; all lines continue together
T_LOGO_START  = 22.5   # convergence + logo reveal begins ("Time Series Lab" ≈ t=24 s)

# ── Layout (figure fractions, 0=left edge, 1=right edge) ─────────
AX_LEFT_START  = 0.50   # axes left edge during title — chart occupies right half only
AX_LEFT_FINAL  = 0.06   # axes left edge after pan — chart fills almost full width
AX_RIGHT       = 0.97   # axes right edge (constant)
AX_TOP         = 0.92   # axes top edge (constant); gap above reserved for headroom
AX_BOTTOM      = 0.08   # axes bottom edge (constant); y=0 sits at vertical screen centre
PAN_DURATION   = 1.5    # seconds for the right-half → full-width pan transition

# ── Data generation ───────────────────────────────────────────────
NUM_DAYS_STEP2    = 3    # extra days drawn in the multi-day variability phase
NUM_CLUSTERS      = 4    # number of seasonal clusters (spring/summer/autumn/winter)
DAYS_PER_CLUSTER  = 3    # days per seasonal cluster
NUM_SCENARIOS     = 5    # number of additional scenario lines
PTS_PER_HOUR      = 6    # data points per hour (10-minute resolution)
SEASON_FACTORS    = [1.0, 0.52, 0.30, 0.60]   # relative solar amplitude per cluster
V_MAX             = 1.0  # maximum allowed solar output (p.u.); shapes are rescaled to stay ≤ 1

# ── Visual style ──────────────────────────────────────────────────
LINE_WIDTH          = 3.0    # main solar line stroke width (pt)
DOT_SIZE_PT         = 15     # leading dot diameter (pt)
GLOW_SIZE_PT        = 36     # glow halo diameter around the leading dot (pt)
GLOW_ALPHA_MAX      = 0.28   # maximum opacity of the glow halo
BLINK_FREQ_HZ       = 2.5    # frequency of the leading-dot pulse/blink
X_MARGIN_LEFT       = 2.0    # data-space hours of left margin before x=0 (pre-dawn gap)
ROLLING_WIN_HRS     = 72.0   # visible time window width during rolling phase (hours)
SEASONAL_WIN_HRS    = 144.0  # wider window during seasonal phase to show ~2 seasons at once
SEASONAL_WIN_RAMP_IN  = 60   # frames to expand from ROLLING_WIN_HRS → SEASONAL_WIN_HRS (after zoom→roll)
SEASONAL_WIN_TRANS    = 60   # frames to ease back from SEASONAL_WIN_HRS → ROLLING_WIN_HRS at F4_START
ROLL_ZOOM_TRANS     = 0.5    # seconds to transition from zoom view to rolling window
SCEN_FADE_FRAMES    = 60     # frames for each scenario line to fade in from invisible
SCEN_STAGGER_FRAMES = 12     # frame delay between successive scenario line entries
CATCHUP_LEAD_FRAMES = 12     # scenarios reach target this many frames before F4_CATCHUP (removes end-lag)
COLOR_TRANS_FRAMES  = 40     # frames to transition original line from gold → blue at catchup
MAX_GRADIENT_SEGS   = 200    # max line segments used for the gradient history fade
GRADIENT_FADE_FRAC  = 0.0    # left-fade fraction of the history line (0 = no fade, uniform alpha)
POST_CATCHUP_SPEED  = 2.0    # drawing speed multiplier after scenarios catch up (2 = 2× faster)
CHART_HEAD_ROOM     = 0.15   # fraction of the upper half kept empty above the solar peaks
CONV_FADE_FRAMES    = 20     # frames for the organic convergence paths to fade in
DIV_FADE_FRAMES     = 60     # frames for the horizontal axis line to fade in at solar start
DAY_MARKER_H        = 0.08   # height of day-boundary tick marks (in y data units)
DIVIDER_PULSE       = False  # flash the axis line brightly when solar drawing starts
RIPPLE_RINGS        = True   # show expanding ring ripples when the logo dot expands

# ── Logo / convergence ────────────────────────────────────────────
PSR_GREEN          = '#8BBE46'  # PSR brand green used for the final logo dot
LOGO_BLINK_COUNT   = 0          # number of blinks before the dot expands (0 = skip blink)
CONV_PAUSE_FRAMES  = 18         # steady green dot pause between convergence end and expand start
LOGO_EXPAND_FRAMES = 40         # frames for the dot to grow to full logo size
LOGO_DOT_SIZE_PT   = 300        # final logo dot diameter (pt)
CONVERGE_FRAMES    = 60         # frames for the organic convergence animation
# Per-line organic path parameters (one value per line: orig + 5 scenarios)
# Larger |amp| values let paths cross y=0; negative amps dip below the axis
CONVERGE_ARC_YS    = [ 0.60, -0.70,  0.90,  0.40, -0.80,  0.65]  # peak amplitude (y data units)
CONVERGE_FREQS     = [ 1.00,  1.60,  0.80,  2.10,  1.35,  2.50]  # primary sine frequency
CONVERGE_HARMONICS = [ 0.15,  0.40,  0.50,  0.25,  0.55,  0.30]  # secondary harmonic amplitude
DOT_INTRO_TRANS    = 40  # frames to transition the leading dot from white → gold at solar start
CONT_FRAMES        = 30  # brief rolling before green scenarios emerge
LOGO_CORNER_RADIUS = 0.1  # final logo shape: 0=sharp square, ~0.499=near-circle
RING_ECO_FRAMES    = 0   # no echo rings — freeze on expanded square ("Time Series Lab")
RING_ECO_CYCLE     = 40  # frames per individual echo ring pulse cycle (unused when ECO=0)

# ── Colors ────────────────────────────────────────────────────────
AXIS_COLOR     = 'white'
GOLDEN         = '#FFC844'   # original solar line colour
ORIG_BLUE      = '#64B5F6'   # original line colour after scenarios catch up
SCENARIO_BLUES = ['#B3E5FC', '#81D4FA', '#4FC3F7', '#29B6F6', '#0288D1']  # scenario palette

# ── Output ───────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(_SCRIPT_DIR, 'output')
PNG_DIR     = os.path.join(OUTPUT_DIR, 'frames')
MOV_PATH    = os.path.join(OUTPUT_DIR, 'solar_animation.mov')
FFMPEG_PATH = r'C:\ffmpeg\bin\ffmpeg.exe'

# ═══════════════════════════════════════════════════════════════════
#  DERIVED
# ═══════════════════════════════════════════════════════════════════

TOTAL_FRAMES  = int(FPS * DURATION)
PTS_PER_DAY   = PTS_PER_HOUR * 24

F_TEXT_EXIT   = int(T_TEXT_EXIT   * FPS)
F_PAN_END     = min(int((T_TEXT_EXIT + PAN_DURATION) * FPS), TOTAL_FRAMES)
F_SOLAR       = int(T_SOLAR_START * FPS)
F1_END        = int(T_STEP2       * FPS)
F2_END        = int(T_STEP3       * FPS)
F_ROLL_START  = F2_END
F_ROLL_TRANS  = min(int((T_STEP3 + ROLL_ZOOM_TRANS) * FPS), TOTAL_FRAMES)
F4_START      = int(T_STEP4       * FPS)
F4_CATCHUP    = min(int(T_CATCHUP * FPS), TOTAL_FRAMES)
F_LOGO        = min(int(T_LOGO_START * FPS), TOTAL_FRAMES)
F_CONT_END    = min(F_LOGO + CONT_FRAMES, TOTAL_FRAMES)          # blue scrolled off; green starts
F_CONV_END    = min(F_CONT_END + CONVERGE_FRAMES, TOTAL_FRAMES)  # green convergence done
F_PAUSE_END   = min(F_CONV_END + CONV_PAUSE_FRAMES, TOTAL_FRAMES)  # brief steady-dot pause
F_BLINK_END   = min(F_PAUSE_END + int(LOGO_BLINK_COUNT / BLINK_FREQ_HZ * FPS),
                    TOTAL_FRAMES)
F_EXPAND_END  = min(F_BLINK_END + LOGO_EXPAND_FRAMES, TOTAL_FRAMES)
F_ECO_END     = min(F_EXPAND_END + RING_ECO_FRAMES, TOTAL_FRAMES)

_SEASONAL_PTS = NUM_CLUSTERS * DAYS_PER_CLUSTER * PTS_PER_DAY
_PRE_FRAMES   = max(F4_CATCHUP - F2_END, 1)
_POST_FRAMES  = max(F_LOGO - F4_CATCHUP, 0)
CONTINUATION_DAYS = max(0, int(np.ceil(
    (_SEASONAL_PTS / _PRE_FRAMES) * POST_CATCHUP_SPEED * _POST_FRAMES / PTS_PER_DAY)))

TOTAL_DAYS    = 1 + NUM_DAYS_STEP2 + NUM_CLUSTERS * DAYS_PER_CLUSTER + CONTINUATION_DAYS
TOTAL_POINTS  = TOTAL_DAYS * PTS_PER_DAY
TOTAL_HOURS   = float(TOTAL_DAYS * 24)

YMAX     = V_MAX / (1.0 - CHART_HEAD_ROOM)   # gives 15% headroom above solar data
_scale   = PREVIEW_SCALE if PREVIEW_MODE else 1.0
_dot_pt  = max(DOT_SIZE_PT  * _scale, 5.0)
_glow_pt = max(GLOW_SIZE_PT * _scale, 14.0)
_logo_pt = max(LOGO_DOT_SIZE_PT * _scale, 20.0)

# ═══════════════════════════════════════════════════════════════════
#  DATA GENERATION
# ═══════════════════════════════════════════════════════════════════

def build_scenario(seed_offset: int = 0):
    rng = np.random.RandomState(SEED + seed_offset)
    if seed_offset == 0:
        amp_bias = 1.0;  cloud_bias = 1.0;  peak_shift = 0.0
        s_factors = SEASON_FACTORS[:]
    else:
        amp_bias   = rng.uniform(0.65, 1.20)
        cloud_bias = rng.uniform(0.5,  2.0)
        peak_shift = rng.uniform(-1.5, 1.5)
        s_factors  = [max(0.10, sf * rng.uniform(0.80, 1.20)) for sf in SEASON_FACTORS]

    t  = np.linspace(0.0, TOTAL_HOURS, TOTAL_POINTS)
    v  = np.zeros(TOTAL_POINTS)
    td = np.linspace(0.0, 24.0, PTS_PER_DAY)

    for d in range(TOTAL_DAYS):
        if d == 0:
            sf = 1.0 * amp_bias
        elif d <= NUM_DAYS_STEP2:
            sf = amp_bias * (1.0 + rng.uniform(-0.25, 0.15))
            if rng.random() < 0.25:
                sf *= rng.uniform(0.40, 0.75)
        else:
            ci = ((d - 1 - NUM_DAYS_STEP2) // DAYS_PER_CLUSTER) % NUM_CLUSTERS
            sf = amp_bias * s_factors[ci] * (1.0 + rng.uniform(-0.10, 0.10))
            if rng.random() < 0.15:
                sf *= rng.uniform(0.45, 0.75)
        sf = max(0.08, sf)

        base_sf  = sf / amp_bias
        half_day = 6.5 * (base_sf ** 0.40) + 3.5
        sunrise  = 12.0 - half_day + rng.uniform(-0.4, 0.4)
        sunset   = 12.0 + half_day + rng.uniform(-0.4, 0.4)
        peak_h   = 12.0 + peak_shift + rng.uniform(-0.8, 0.8)
        sigma    = rng.uniform(1.8, 4.0)
        asym     = rng.uniform(0.65, 1.60)

        base = np.zeros(PTS_PER_DAY)
        lm = td <= peak_h;  rm = td > peak_h
        base[lm] = sf * np.exp(-((td[lm] - peak_h)**2) / (2.0 * sigma**2))
        base[rm] = sf * np.exp(-((td[rm] - peak_h)**2) / (2.0 * (sigma * asym)**2))
        base[(td < sunrise) | (td > sunset)] = 0.0
        base = np.maximum(base, 0.0)

        for _ in range(rng.randint(0, 3)):
            pc = rng.uniform(sunrise + 0.5, max(sunset - 0.5, sunrise + 1.0))
            pw = rng.uniform(0.5, 1.8);  pd = rng.uniform(0.15, 0.50)
            base[np.abs(td - pc) < pw * 0.5] *= (1.0 - pd)
            base = gaussian_filter1d(base, sigma=4)
            base[(td < sunrise) | (td > sunset)] = 0.0
            base = np.maximum(base, 0.0)

        noise_std = cloud_bias * (0.03 + 0.02 * seed_offset)
        cloud = gaussian_filter1d(rng.normal(0, noise_std, PTS_PER_DAY), sigma=10)
        base  = np.maximum(base * (1.0 + cloud), 0.0)
        day_peak = base.max()
        if day_peak > V_MAX:
            base *= V_MAX / day_peak
        v[d * PTS_PER_DAY:(d + 1) * PTS_PER_DAY] = base

    return t, v


print("Generating scenario data...")
t_orig, v_orig = build_scenario(0)
scenarios      = [build_scenario(i + 1) for i in range(NUM_SCENARIOS)]
print(f"  {TOTAL_DAYS} days ({CONTINUATION_DAYS} continuation)  "
      f"{TOTAL_POINTS} pts  {NUM_SCENARIOS} scenarios")
print(f"  F_SOL={F_SOLAR}  F1={F1_END}  F2={F2_END}  F4={F4_START}  "
      f"F_CU={F4_CATCHUP}  F_LOGO={F_LOGO}  END={TOTAL_FRAMES}")

# ═══════════════════════════════════════════════════════════════════
#  ANIMATION HELPERS
# ═══════════════════════════════════════════════════════════════════

def orig_pts(frame: int) -> int:
    """Points of original solar data to draw. Freezes at F_LOGO."""
    frame = max(0, min(frame, F_LOGO))
    if frame <= F_SOLAR:
        return 0
    elif frame <= F1_END:
        frac = (frame - F_SOLAR) / max(F1_END - F_SOLAR, 1)
        return int(frac * PTS_PER_DAY)
    elif frame <= F2_END:
        frac = (frame - F1_END) / max(F2_END - F1_END, 1)
        return PTS_PER_DAY + int(frac * NUM_DAYS_STEP2 * PTS_PER_DAY)
    else:
        base = (1 + NUM_DAYS_STEP2) * PTS_PER_DAY
        if frame <= F4_CATCHUP:
            frac = (frame - F2_END) / _PRE_FRAMES
            return base + int(frac * _SEASONAL_PTS)
        else:
            frac = min((frame - F4_CATCHUP) / max(_POST_FRAMES, 1), 1.0)
            return base + _SEASONAL_PTS + int(frac * CONTINUATION_DAYS * PTS_PER_DAY)


def _ss(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def _rolling_xlim(n_orig: int, win_hrs: float = ROLLING_WIN_HRS) -> tuple:
    idx   = min(max(n_orig - 1, 0), TOTAL_POINTS - 1)
    cur   = t_orig[idx]
    right = cur + 0.5
    left  = max(-X_MARGIN_LEFT, right - win_hrs)
    return left, right


_logo_xlim_cache = [None]


def _cache_logo_xlim(n_orig: int) -> None:
    if _logo_xlim_cache[0] is None:
        _logo_xlim_cache[0] = _rolling_xlim(n_orig)


_STEP12_BLEND = 25


def get_xlim(frame: int, n_orig: int) -> tuple:
    if frame >= F_LOGO:
        xl = _logo_xlim_cache[0] or (-X_MARGIN_LEFT, 24.0)
        if _conv_data_cache[0] is None:
            return xl
        _, _, xlim_end, _, _, scroll_spd = _conv_data_cache[0]

        # Virtual x: the window keeps rolling at the pre-logo speed so blues exit naturally
        # xl[1] - 0.5 ≈ t_logo_x  (right edge of window minus the 0.5-hr lookahead)
        t_logo_x_approx = xl[1] - 0.5

        if frame < F_CONT_END:
            # Window continues rolling — blues scroll off the left naturally
            n_frames = frame - F_LOGO
            vx = t_logo_x_approx + n_frames * scroll_spd
            return (vx - ROLLING_WIN_HRS + 0.5, vx + 0.5)
        else:
            # Compute where rolling ended at F_CONT_END
            n_cont = F_CONT_END - F_LOGO
            vx_end = t_logo_x_approx + n_cont * scroll_spd
            xl_cont_end = (vx_end - ROLLING_WIN_HRS + 0.5, vx_end + 0.5)
            # Pan from that position to xlim_end as green convergence plays
            frac = _ss(min((frame - F_CONT_END) / max(CONVERGE_FRAMES, 1), 1.0))
            return (xl_cont_end[0] + frac * (xlim_end[0] - xl_cont_end[0]),
                    xl_cont_end[1] + frac * (xlim_end[1] - xl_cont_end[1]))
    if n_orig == 0:
        return (-X_MARGIN_LEFT, 24.0)

    cur = t_orig[min(max(n_orig - 1, 0), TOTAL_POINTS - 1)]
    step2_right = cur + max(2.0, cur * 0.04)

    if frame <= F1_END - _STEP12_BLEND:
        zoom = (-X_MARGIN_LEFT, 24.0)
    elif frame <= F1_END:
        t = _ss((frame - (F1_END - _STEP12_BLEND)) / _STEP12_BLEND)
        zoom = (-X_MARGIN_LEFT, 24.0 + t * (step2_right - 24.0))
    else:
        zoom = (-X_MARGIN_LEFT, step2_right)

    # Window width: use SEASONAL_WIN_HRS for the ENTIRE seasonal phase, including
    # during the zoom→roll transition.  At that early point the clamping in
    # _rolling_xlim keeps the left edge at -X_MARGIN_LEFT anyway (not enough data
    # to fill 144 hrs), so the transition is visually smooth with no left-edge
    # zigzag.  Ease back to ROLLING_WIN_HRS before scenarios emerge.
    if frame < F_ROLL_START:
        win_hrs = ROLLING_WIN_HRS
    elif frame < F4_START:
        ramp_out_start = max(F4_START - SEASONAL_WIN_TRANS, F_ROLL_START + 1)
        if frame >= ramp_out_start:
            t_out   = _ss((frame - ramp_out_start) / max(SEASONAL_WIN_TRANS, 1))
            win_hrs = SEASONAL_WIN_HRS - t_out * (SEASONAL_WIN_HRS - ROLLING_WIN_HRS)
        else:
            win_hrs = SEASONAL_WIN_HRS   # full seasonal window from the first rolling frame
    else:
        win_hrs = ROLLING_WIN_HRS

    roll = _rolling_xlim(n_orig, win_hrs)
    if frame < F_ROLL_START:   return zoom
    if frame >= F_ROLL_TRANS:  return roll
    t = _ss((frame - F_ROLL_START) / max(F_ROLL_TRANS - F_ROLL_START, 1))
    return (zoom[0] + t * (roll[0] - zoom[0]),
            zoom[1] + t * (roll[1] - zoom[1]))


def get_ax_left(frame: int) -> float:
    if frame <= F_TEXT_EXIT: return AX_LEFT_START
    if frame >= F_PAN_END:   return AX_LEFT_FINAL
    t = _ss((frame - F_TEXT_EXIT) / max(F_PAN_END - F_TEXT_EXIT, 1))
    return AX_LEFT_START + t * (AX_LEFT_FINAL - AX_LEFT_START)


def _screen_x_to_data(fig_frac: float, xlim: tuple, ax_left: float) -> float:
    """Convert figure-space x (0=screen left, 1=screen right) to data-space x.
    Works with clip_on=False artists to draw beyond the axes bounding box."""
    ax_w = AX_RIGHT - ax_left
    return xlim[0] + (fig_frac - ax_left) / ax_w * (xlim[1] - xlim[0])


def get_orig_color(frame: int):
    if frame < F4_CATCHUP:  return GOLDEN
    trans_end = F4_CATCHUP + COLOR_TRANS_FRAMES
    if frame >= trans_end:  return ORIG_BLUE
    frac = (frame - F4_CATCHUP) / COLOR_TRANS_FRAMES
    g = np.array(to_rgba(GOLDEN));  b = np.array(to_rgba(ORIG_BLUE))
    return tuple(g + frac * (b - g))


def blink_alpha(frame: int, phase: int = 0) -> float:
    raw = np.sin(2.0 * np.pi * BLINK_FREQ_HZ * (frame + phase) / FPS)
    return 0.05 + 0.95 * max(raw, 0.0) ** 0.5


def _gradient_lc(lc, x, y, color, xlim, alpha_max, left_buf=8.0):
    if len(x) < 2:
        lc.set_segments([]); return
    # Trim far-left data for performance; left_buf keeps enough for screen-edge artists
    i0 = max(0, np.searchsorted(x, xlim[0] - left_buf))
    xv = x[i0:];  yv = y[i0:]
    if len(xv) < 2:
        lc.set_segments([]); return
    step = max(1, (len(xv) - 1) // MAX_GRADIENT_SEGS)
    if step > 1:
        xv = xv[::step];  yv = yv[::step]
    pts  = np.array([xv, yv]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    rgba = np.tile(np.array(to_rgba(color), dtype=float), (len(segs), 1))
    if GRADIENT_FADE_FRAC <= 0.0:
        rgba[:, 3] = alpha_max   # uniform opacity, no left fade
    else:
        win = max(xlim[1] - xlim[0], 1e-6)
        t   = np.clip((xv[:-1] - xlim[0]) / max(win * GRADIENT_FADE_FRAC, 1e-6), 0.0, 1.0)
        t   = t * t * (3.0 - 2.0 * t)
        rgba[:, 3] = t * alpha_max
    lc.set_segments(segs);  lc.set_color(rgba)


def _make_rounded_square_path(corner_radius=0.25, n_arc=8):
    """Matplotlib Path for a rounded square, normalised to [-0.5, 0.5]^2.
    corner_radius=0 → sharp square; corner_radius≈0.499 → near-circle.
    Corners traced clockwise: TR(90→0), BR(0→-90), BL(-90→-180), TL(180→90)."""
    r = min(max(corner_radius, 0.0), 0.499)
    s = 0.5 - r   # distance from centre to each corner's arc centre
    # (cx, cy): arc centre;  a_start→a_end: decreasing angles = clockwise
    corners = [
        (( s,  s),  90,   0),   # top-right
        (( s, -s),   0, -90),   # bottom-right
        ((-s, -s), -90, -180),  # bottom-left
        ((-s,  s), 180,  90),   # top-left
    ]
    verts, codes = [], []
    first = True
    for (cx, cy), a_start, a_end in corners:
        for j in range(n_arc + 1):
            theta = np.radians(a_start + j * (a_end - a_start) / n_arc)
            verts.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))
            codes.append(Path.MOVETO if first else Path.LINETO)
            first = False
    verts.append(verts[0]);  codes.append(Path.CLOSEPOLY)
    return Path(verts, codes)


_scen_start_cache = [None]


def _scen_start_idx() -> int:
    if _scen_start_cache[0] is None:
        n = orig_pts(F4_START)
        left, _ = _rolling_xlim(n)
        _scen_start_cache[0] = max(0, int(max(0.0, left) / TOTAL_HOURS * TOTAL_POINTS))
    return _scen_start_cache[0]


def scen_range(frame: int, scen_idx: int = 0) -> tuple:
    start_frame = F4_START + scen_idx * SCEN_STAGGER_FRAMES
    if frame < start_frame:
        return 0, 0
    start  = _scen_start_idx()
    target = orig_pts(F4_CATCHUP)
    if frame >= F4_CATCHUP:
        return start, orig_pts(frame)
    # Linear speed; finish CATCHUP_LEAD_FRAMES early so the dot is already at the
    # original line's position for the final frames — removes the end-of-catchup lag.
    finish_frame = max(F4_CATCHUP - CATCHUP_LEAD_FRAMES, start_frame + 1)
    frac = min((frame - start_frame) / max(finish_frame - start_frame, 1), 1.0)
    return start, max(start, start + int(frac * (target - start)))


def scen_alpha(frame: int, scen_idx: int = 0, base: float = 0.88) -> float:
    start_frame = F4_START + scen_idx * SCEN_STAGGER_FRAMES
    if frame < start_frame: return 0.0
    return min((frame - start_frame) / max(SCEN_FADE_FRAMES, 1), 1.0) * base


def _blend_color(c1, c2, frac):
    a = np.array(to_rgba(c1));  b = np.array(to_rgba(c2))
    return tuple(a + np.clip(frac, 0.0, 1.0) * (b - a))


_conv_data_cache = [None]


def _build_conv_data(n_orig: int):
    """Build organic continuation paths for the convergence phase.

    Critical: paths must start at the data coordinate that equals the RIGHT EDGE of
    the window at F_CONT_END (not at t_logo_x which has already scrolled off-screen
    after CONT_FRAMES frames of rolling).  All paths start at y=0 / slope=0 so they
    connect seamlessly with the flat y=0 continuation visible at that moment.
    """
    if _conv_data_cache[0] is not None:
        return _conv_data_cache[0]

    xl       = _logo_xlim_cache[0]
    idx      = min(max(n_orig - 1, 0), TOTAL_POINTS - 1)
    t_logo_x = t_orig[idx] if n_orig > 0 else xl[1]

    W = ROLLING_WIN_HRS

    # Scroll speed during the rolling phase just before F_LOGO
    if _POST_FRAMES > 0 and CONTINUATION_DAYS > 0:
        _scroll_spd = float(CONTINUATION_DAYS * 24) / _POST_FRAMES  # hours/frame
    else:
        _scroll_spd = ROLLING_WIN_HRS / max(CONT_FRAMES, 1)         # fallback

    # Where the rolling window's "virtual x" lands at F_CONT_END
    # xl[1] - 0.5 ≈ t_logo_x  (rolling formula: right = cur + 0.5)
    t_logo_x_approx = xl[1] - 0.5
    n_cont = F_CONT_END - F_LOGO   # = CONT_FRAMES
    vx_cont_end = t_logo_x_approx + n_cont * _scroll_spd
    # right edge of window at F_CONT_END = vx_cont_end + 0.5
    cont_start_x = vx_cont_end + 0.5   # green paths start at the screen-right edge

    path_dur  = W                       # full window width for oscillation room
    x_dot_end = cont_start_x + path_dur

    # Final xlim: green dot lands in the centre of the screen
    xlim_end = (x_dot_end - W / 2.0, x_dot_end + W / 2.0)

    N  = 120
    ts = np.linspace(0.0, 1.0, N)
    bx = np.linspace(cont_start_x, x_dot_end, N)

    def make_path(amp, freq, harm):
        """Organic path starting at y=0 (slope=0) that oscillates and converges to 0.
        All paths start from the visible flat continuation — no join discontinuity."""
        decay  = 1.0 - ts
        arch   = amp  * np.sin(np.pi * ts)**2 * decay
        ripple = harm * np.sin(np.pi * ts * freq * 2.5) * ts * decay
        return arch + ripple

    orig_path = (bx.copy(), make_path(
                 CONVERGE_ARC_YS[0], CONVERGE_FREQS[0], CONVERGE_HARMONICS[0]))

    scen_paths = []
    for i in range(NUM_SCENARIOS):
        k  = i + 1
        by = make_path(
             CONVERGE_ARC_YS[k]    if k < len(CONVERGE_ARC_YS)    else 0.4,
             CONVERGE_FREQS[k]     if k < len(CONVERGE_FREQS)     else 1.0,
             CONVERGE_HARMONICS[k] if k < len(CONVERGE_HARMONICS) else 0.0)
        scen_paths.append((bx.copy(), by))

    _conv_data_cache[0] = (t_logo_x, x_dot_end, xlim_end, orig_path, scen_paths, _scroll_spd)
    return _conv_data_cache[0]


# ═══════════════════════════════════════════════════════════════════
#  FIGURE SETUP
# ═══════════════════════════════════════════════════════════════════

fig_w = WIDTH  * _scale / DPI
fig_h = HEIGHT * _scale / DPI
fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=DPI)

if PREVIEW_MODE:
    fig.patch.set_facecolor(PREVIEW_BG);  ax.set_facecolor(PREVIEW_BG)
else:
    fig.patch.set_facecolor((0,0,0,0));  ax.set_facecolor((0,0,0,0))

for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks([]);  ax.set_yticks([])
fig.subplots_adjust(left=AX_LEFT_START, right=AX_RIGHT, top=AX_TOP, bottom=AX_BOTTOM)
ax.set_xlim(-X_MARGIN_LEFT, 24.0)
ax.set_ylim(-YMAX, YMAX)

# ── Divider line ──────────────────────────────────────────────────
divider_ln, = ax.plot([], [], color=AXIS_COLOR, lw=0.7,
                      solid_capstyle='round', clip_on=False, zorder=5)

# ── Divider pulse ─────────────────────────────────────────────────
pulse_ln = None
if DIVIDER_PULSE:
    pulse_ln, = ax.plot([], [], color=AXIS_COLOR, lw=5.0,
                        solid_capstyle='round', clip_on=False, zorder=6, alpha=0.0)

# ── Day markers ───────────────────────────────────────────────────
day_markers = []
for _d in range(TOTAL_DAYS):
    _xd = float((_d + 1) * 24)
    _mk, = ax.plot([_xd, _xd], [0.0, DAY_MARKER_H],
                   color=AXIS_COLOR, lw=1.0, alpha=0.0, zorder=4)
    day_markers.append((_xd, _mk))

# ── Original line ─────────────────────────────────────────────────
orig_ln, = ax.plot([], [], lw=LINE_WIDTH, color=GOLDEN,
                   solid_capstyle='round', zorder=3, clip_on=False)
orig_lc  = LineCollection([], linewidth=LINE_WIDTH, capstyle='round', zorder=3,
                         clip_on=False)
ax.add_collection(orig_lc)

orig_dot,  = ax.plot([], [], 'o', markersize=_dot_pt,  color=GOLDEN,
                     zorder=10, markeredgewidth=0, clip_on=False)
orig_glow, = ax.plot([], [], 'o', markersize=_glow_pt, color=GOLDEN,
                     zorder=8,  markeredgewidth=0, alpha=0.0, clip_on=False)

# ── Scenarios ────────────────────────────────────────────────────
scen_lcs = [];  scen_dots = [];  scen_glows = []
for _i in range(NUM_SCENARIOS):
    _c  = SCENARIO_BLUES[_i % len(SCENARIO_BLUES)]
    _lc = LineCollection([], linewidth=LINE_WIDTH * 0.85, capstyle='round', zorder=2,
                         clip_on=False)
    ax.add_collection(_lc)
    _dt, = ax.plot([], [], 'o', markersize=_dot_pt  * 0.85,
                   color=_c, zorder=9,  markeredgewidth=0, clip_on=False)
    _gl, = ax.plot([], [], 'o', markersize=_glow_pt * 0.85,
                   color=_c, zorder=7,  markeredgewidth=0, alpha=0.0, clip_on=False)
    scen_lcs.append(_lc);  scen_dots.append(_dt);  scen_glows.append(_gl)

# ── Convergence lines ─────────────────────────────────────────────
_conv_cols = [GOLDEN] + list(SCENARIO_BLUES[:NUM_SCENARIOS])
conv_lns = []
for _i in range(1 + NUM_SCENARIOS):
    _ln, = ax.plot([], [], lw=LINE_WIDTH, color=_conv_cols[_i],
                   solid_capstyle='round', zorder=6, alpha=0.0, clip_on=False)
    conv_lns.append(_ln)

# ── Logo dot + glow ───────────────────────────────────────────────
logo_dot,  = ax.plot([], [], 'o', markersize=_dot_pt, color=PSR_GREEN,
                     zorder=12, markeredgewidth=0, alpha=0.0)
logo_glow, = ax.plot([], [], 'o', markersize=_glow_pt, color=PSR_GREEN,
                     zorder=11, markeredgewidth=0, alpha=0.0)

# ── Ripple rings ──────────────────────────────────────────────────
ripple_rings = []
if RIPPLE_RINGS:
    for _r in range(3):
        _rln, = ax.plot([], [], 'o', markersize=_logo_pt,
                        markeredgecolor=PSR_GREEN, markerfacecolor='none',
                        markeredgewidth=max(2.0 * _scale, 1.0),
                        zorder=10, alpha=0.0)
        ripple_rings.append(_rln)

# ── Debug overlay (PREVIEW_MODE only) ────────────────────────────
_dbg_time  = None
_dbg_phase = None
if PREVIEW_MODE:
    _dbg_time  = fig.text(0.5, 0.98, '', ha='center', va='top',
                          color='white', fontsize=8, alpha=0.55,
                          fontfamily='monospace', zorder=30)
    _dbg_phase = fig.text(0.5, 0.955, '', ha='center', va='top',
                          color='#88aacc', fontsize=7, alpha=0.55,
                          fontfamily='monospace', zorder=30)


def _phase_name(frame: int) -> str:
    if frame < F_SOLAR:      return 'Intro — flat line'
    elif frame < F1_END:     return 'Solar drawing — day 1'
    elif frame < F2_END:     return 'Multi-day variability'
    elif frame < F4_START:   return 'Rolling window + seasons'
    elif frame < F4_CATCHUP: return 'Scenarios emerging'
    elif frame < F_LOGO:     return 'All lines continue'
    elif frame < F_CONT_END:   return 'Logo — straight-line cont (blues exit)'
    elif frame < F_CONV_END:   return 'Logo — green convergence'
    elif frame < F_PAUSE_END:  return 'Logo — dot pause'
    elif frame < F_BLINK_END:  return 'Logo — dot blink'
    elif frame < F_EXPAND_END: return 'Logo — dot expand'
    elif frame < F_ECO_END:    return 'Logo — ring echo'
    else:                      return 'Logo — freeze'


# ═══════════════════════════════════════════════════════════════════
#  UPDATE
# ═══════════════════════════════════════════════════════════════════

def update(frame: int):
    n_orig = orig_pts(frame)

    if PREVIEW_MODE and _dbg_time is not None:
        _dbg_time.set_text(f't = {frame/FPS:.2f}s   frame {frame}/{TOTAL_FRAMES}')
        _dbg_phase.set_text(_phase_name(frame))

    if frame >= F_LOGO:
        _cache_logo_xlim(n_orig)
        _build_conv_data(n_orig)   # populate before get_xlim reads the cache

    xlim = get_xlim(frame, n_orig)
    ax.set_xlim(*xlim)
    ax.set_ylim(-YMAX, YMAX)
    fig.subplots_adjust(left=get_ax_left(frame),
                        right=AX_RIGHT, top=AX_TOP, bottom=AX_BOTTOM)

    # ── Divider — hidden until solar starts, then fades in ────────
    _ax_l_cur  = get_ax_left(frame)
    _xlim_now  = xlim if frame > F_SOLAR else (-X_MARGIN_LEFT, 24.0)
    _x0_div    = _screen_x_to_data(0.0, _xlim_now, _ax_l_cur)
    _x1_div    = _screen_x_to_data(1.0, _xlim_now, _ax_l_cur)
    divider_ln.set_data([_x0_div, _x1_div], [0.0, 0.0])
    if frame < F_SOLAR:
        divider_ln.set_alpha(0.0)                                # hidden
    elif frame < F_SOLAR + DIV_FADE_FRAMES:
        divider_ln.set_alpha(_ss((frame - F_SOLAR) / DIV_FADE_FRAMES))  # fade in
    elif frame >= F_CONT_END:
        # Fade out when green convergence begins (not during straight-line cont)
        divider_ln.set_alpha(max(0.0, 1.0 - (frame - F_CONT_END) / max(CONV_FADE_FRAMES, 1)))
    else:
        divider_ln.set_alpha(1.0)

    # ── Divider pulse ─────────────────────────────────────────────
    _PDUR = 20
    if pulse_ln is not None:
        if F_SOLAR <= frame < F_SOLAR + _PDUR:
            pt = 1.0 - (frame - F_SOLAR) / _PDUR
            pulse_ln.set_data([xlim[0], xlim[1]], [0.0, 0.0])
            pulse_ln.set_alpha(pt * 0.85)
        else:
            pulse_ln.set_alpha(0.0)

    # ── Day markers ───────────────────────────────────────────────
    in_rolling = F_ROLL_TRANS <= frame < F_LOGO
    for x_day, mk in day_markers:
        if in_rolling and n_orig > 0:
            cur_x = t_orig[min(n_orig - 1, TOTAL_POINTS - 1)]
            if x_day <= cur_x and xlim[0] <= x_day <= xlim[1]:
                mk.set_alpha(0.40);  continue
        mk.set_alpha(0.0)

    # ═════════════════════════════════════════════════════════════
    #  LOGO PHASE
    # ═════════════════════════════════════════════════════════════
    if frame >= F_LOGO:
        # _build_conv_data already called above before get_xlim
        _, x_dot_end, _, orig_path, scen_paths, _ = _conv_data_cache[0]
        x_ctr = x_dot_end

        # ── Sub-phase A: straight-line continuation ───────────────
        # Blue historical data is shown at FULL alpha and clips at the axes left
        # boundary (scen_lcs clip_on=True; orig_lc data trimmed to xlim).
        # As the window scrolls right, the blue bumps exit naturally from the left.
        # A single lead-dot on y=0 signals that all lines have merged to flat.
        if frame < F_CONT_END:
            # Historical blue — trim to visible xlim so no left bleed
            n_frozen = orig_pts(F_LOGO)
            _t_all = np.concatenate([[-X_MARGIN_LEFT], t_orig[:n_frozen]]) if n_frozen > 0 else np.array([])
            _v_all = np.concatenate([[0.0],            v_orig[:n_frozen]]) if n_frozen > 0 else np.array([])
            if len(_t_all) > 1:
                _gradient_lc(orig_lc, _t_all, _v_all, ORIG_BLUE, xlim, 1.0, left_buf=0.5)
            else:
                orig_lc.set_segments([])
            for i, (t_s, v_s) in enumerate(scenarios):
                c = SCENARIO_BLUES[i % len(SCENARIO_BLUES)]
                si, ei = scen_range(F_LOGO, i)
                if ei > si:
                    _gradient_lc(scen_lcs[i], t_s[si:ei], v_s[si:ei], c, xlim, 0.88)
                else:
                    scen_lcs[i].set_segments([])

            # Flat y=0 continuation line — spans from screen-left to screen-right.
            # Blue profiles scroll off to the left; the flat line fills the screen
            # until CONV starts and green paths emerge from the right edge.
            t_logo_x_cont = _conv_data_cache[0][0]
            _ax_l_c = get_ax_left(frame)
            _x_left_c = _screen_x_to_data(0.0, xlim, _ax_l_c)
            # Dot sits at xlim[1] (axes right edge in data coords); line ends exactly there
            dot_x = xlim[1]
            orig_ln.set_visible(True)
            orig_ln.set_color(ORIG_BLUE)
            orig_ln.set_data([_x_left_c, dot_x], [0.0, 0.0])
            ba = blink_alpha(frame)
            orig_dot.set_data([dot_x], [0.0])
            orig_dot.set_color(ORIG_BLUE)
            orig_dot.set_alpha(ba)
            orig_glow.set_data([dot_x], [0.0])
            orig_glow.set_color(ORIG_BLUE)
            orig_glow.set_alpha(ba * GLOW_ALPHA_MAX)
            logo_dot.set_alpha(0.0);  logo_glow.set_alpha(0.0)
            for i in range(NUM_SCENARIOS):
                scen_dots[i].set_data([], []);  scen_glows[i].set_data([], [])
            for ln in conv_lns:  ln.set_alpha(0.0)
            if RIPPLE_RINGS:
                for rln in ripple_rings:  rln.set_alpha(0.0)
            return

        # ── Sub-phase B: green convergence ───────────────────────────
        # Flat y=0 line spans from screen-left to the start of the green paths,
        # providing continuity on the left side of the screen as the window pans.
        _, _, _, _op, _, _ = _conv_data_cache[0]
        _conv_x_start = _op[0][0]   # = cont_start_x = first x of green paths
        _ax_l_b = get_ax_left(frame)
        _x_left_b  = _screen_x_to_data(0.0, xlim, _ax_l_b)
        orig_ln.set_visible(True)
        orig_ln.set_color(ORIG_BLUE)
        orig_ln.set_data([_x_left_b, _conv_x_start], [0.0, 0.0])
        orig_dot.set_data([], []);   orig_glow.set_data([], [])
        for i in range(NUM_SCENARIOS):
            scen_dots[i].set_data([], []);  scen_glows[i].set_data([], [])

        # Keep drawing blue historical data — the rolling xlim pans them off-screen
        n_frozen = orig_pts(F_LOGO)
        _t_all = np.concatenate([[-X_MARGIN_LEFT], t_orig[:n_frozen]]) if n_frozen > 0 else np.array([])
        _v_all = np.concatenate([[0.0], v_orig[:n_frozen]]) if n_frozen > 0 else np.array([])
        if len(_t_all) > 1:
            _gradient_lc(orig_lc, _t_all, _v_all, ORIG_BLUE, xlim, 1.0, left_buf=0.5)
        else:
            orig_lc.set_segments([])
        for i, (t_s, v_s) in enumerate(scenarios):
            c = SCENARIO_BLUES[i % len(SCENARIO_BLUES)]
            si, ei = scen_range(F_LOGO, i)
            if ei > si:
                _gradient_lc(scen_lcs[i], t_s[si:ei], v_s[si:ei], c, xlim, 0.88)
            else:
                scen_lcs[i].set_segments([])

        frac_conv    = min((frame - F_CONT_END) / max(CONVERGE_FRAMES, 1), 1.0)
        frac_conv_ss = _ss(frac_conv)
        n_pts        = max(2, int(frac_conv_ss * 120))
        conv_fade_in = min(1.0, (frame - F_CONT_END) / max(CONV_FADE_FRAMES, 1))

        # Organic continuation paths grow left→right; colour shifts blue→green
        src_cols  = [ORIG_BLUE] + list(SCENARIO_BLUES[:NUM_SCENARIOS])
        all_paths = [orig_path] + scen_paths
        for i, ln in enumerate(conv_lns):
            if i >= len(all_paths):
                ln.set_alpha(0.0);  continue
            bx, by = all_paths[i]
            ln.set_data(bx[:n_pts], by[:n_pts])
            src = src_cols[i] if i < len(src_cols) else ORIG_BLUE
            ln.set_color(_blend_color(src, PSR_GREEN, frac_conv_ss))
            ln.set_alpha(conv_fade_in)

        # Logo dot at center
        if frac_conv < 1.0:
            logo_dot.set_alpha(0.0);  logo_glow.set_alpha(0.0)
            if RIPPLE_RINGS:
                for rln in ripple_rings:  rln.set_alpha(0.0)
        elif frame < F_PAUSE_END:
            # Brief steady-dot pause — small green dot, no oscillation.
            # Lines already begin converging here so the pull-into-dot starts
            # before the square expansion, giving a more natural feel.
            logo_dot.set_marker('o')
            logo_dot.set_data([x_ctr], [0.0]);  logo_dot.set_markersize(_dot_pt)
            logo_dot.set_alpha(1.0)
            logo_glow.set_data([x_ctr], [0.0]); logo_glow.set_markersize(_glow_pt)
            logo_glow.set_alpha(GLOW_ALPHA_MAX)
            if RIPPLE_RINGS:
                for rln in ripple_rings:  rln.set_alpha(0.0)
            # Convergence starts during pause — shared logic with expand phase below
            _conv_total_p = CONV_PAUSE_FRAMES + LOGO_EXPAND_FRAMES
            _conv_delays_p = [0, 3, 7, 2, 9, 5]
            _all_paths_p = [orig_path] + scen_paths
            for _i, _ln in enumerate(conv_lns):
                if _i >= len(_all_paths_p):  _ln.set_alpha(0.0);  continue
                _bx, _by = _all_paths_p[_i]
                _dl = _conv_delays_p[_i] if _i < len(_conv_delays_p) else 0
                _eff = max(_conv_total_p - _dl, 1)
                _fr = _ss(min(max(frame - F_CONV_END - _dl, 0) / _eff, 1.0))
                _ns = int(_fr * 120)
                if 120 - _ns > 1:
                    _ln.set_data(_bx[_ns:], _by[_ns:]);  _ln.set_alpha(1.0)
                else:
                    _ln.set_alpha(0.0)
        elif frame < F_BLINK_END:
            ba = blink_alpha(frame)
            logo_dot.set_marker('o')
            logo_dot.set_data([x_ctr], [0.0]);  logo_dot.set_markersize(_dot_pt)
            logo_dot.set_alpha(ba)
            logo_glow.set_data([x_ctr], [0.0]); logo_glow.set_markersize(_glow_pt)
            logo_glow.set_alpha(ba * GLOW_ALPHA_MAX)
        else:
            frac_exp    = min((frame - F_BLINK_END) / max(LOGO_EXPAND_FRAMES, 1), 1.0)
            frac_exp_ss = _ss(frac_exp)
            cur_sz      = _dot_pt + frac_exp_ss * (_logo_pt - _dot_pt)

            # Morph from near-circle → rounded square as the dot expands
            _r_circle = 0.499
            _r_cur    = _r_circle - frac_exp_ss * (_r_circle - LOGO_CORNER_RADIUS)
            logo_dot.set_marker(_make_rounded_square_path(_r_cur))
            logo_dot.set_data([x_ctr], [0.0]);  logo_dot.set_markersize(cur_sz)
            logo_dot.set_alpha(1.0);  logo_glow.set_alpha(0.0)

            # Green paths converge INTO the dot — same logic as pause phase above,
            # referenced from F_CONV_END so convergence started during the pause and
            # continues here at a slower, more natural pace.
            _conv_total_e  = CONV_PAUSE_FRAMES + LOGO_EXPAND_FRAMES
            _conv_delays_e = [0, 3, 7, 2, 9, 5]
            all_paths_exp  = [orig_path] + scen_paths
            for i, ln in enumerate(conv_lns):
                if i >= len(all_paths_exp):
                    ln.set_alpha(0.0);  continue
                bx_e, by_e = all_paths_exp[i]
                delay_i    = _conv_delays_e[i] if i < len(_conv_delays_e) else 0
                eff_frames = max(_conv_total_e - delay_i, 1)
                frac_raw   = max(frame - F_CONV_END - delay_i, 0) / eff_frames
                frac_i     = _ss(min(frac_raw, 1.0))
                n_skip_i   = int(frac_i * 120)
                if 120 - n_skip_i > 1:
                    ln.set_data(bx_e[n_skip_i:], by_e[n_skip_i:])
                    ln.set_alpha(1.0)
                else:
                    ln.set_alpha(0.0)

            if RIPPLE_RINGS:
                _ring_marker = _make_rounded_square_path(LOGO_CORNER_RADIUS)
                if frame < F_EXPAND_END:
                    for r, rln in enumerate(ripple_rings):
                        rf = min(max(frame - F_BLINK_END - r * 18, 0) /
                                 max(LOGO_EXPAND_FRAMES, 1), 1.0)
                        if rf > 0:
                            rln.set_marker(_ring_marker)
                            rln.set_data([x_ctr], [0.0])
                            # Ring starts at the current dot edge and expands outward
                            rln.set_markersize(cur_sz + rf * _logo_pt * 0.6)
                            rln.set_alpha((1.0 - rf) * 0.45)
                        else:
                            rln.set_alpha(0.0)
                elif frame < F_ECO_END:
                    eco_frame   = frame - F_EXPAND_END
                    eco_overall = 1.0 - eco_frame / max(RING_ECO_FRAMES, 1)
                    n_rings     = len(ripple_rings)
                    # Also keep logo dot as final rounded square in eco phase
                    logo_dot.set_marker(_make_rounded_square_path(LOGO_CORNER_RADIUS))
                    for r, rln in enumerate(ripple_rings):
                        offset     = r * (RING_ECO_CYCLE // max(n_rings, 1))
                        cf         = (eco_frame + offset) % RING_ECO_CYCLE
                        phase_frac = cf / RING_ECO_CYCLE
                        rln.set_marker(_ring_marker)
                        rln.set_data([x_ctr], [0.0])
                        rln.set_markersize(_logo_pt * (1.0 + phase_frac * 0.6))
                        rln.set_alpha(eco_overall * (1.0 - phase_frac) * 0.40)
                else:
                    for rln in ripple_rings:  rln.set_alpha(0.0)
        return

    # ── Hide logo artists ─────────────────────────────────────────
    logo_dot.set_alpha(0.0);  logo_glow.set_alpha(0.0)
    for ln in conv_lns:  ln.set_alpha(0.0)
    if RIPPLE_RINGS:
        for rln in ripple_rings:  rln.set_alpha(0.0)

    # ═════════════════════════════════════════════════════════════
    #  PHASE 0 — flat line only
    # ═════════════════════════════════════════════════════════════
    if n_orig == 0:
        # White lead dot starts at FAR LEFT of screen (clip_on=False) → x=0 (solar start).
        frac          = frame / max(F_SOLAR, 1)
        _ax_l         = get_ax_left(frame)
        _xlim_i       = (-X_MARGIN_LEFT, 24.0)
        _x_scr_left   = _screen_x_to_data(0.0, _xlim_i, _ax_l)  # data coord of screen-left
        flat_x        = _x_scr_left + frac * (0.0 - _x_scr_left)  # screen-left → x=0
        orig_ln.set_visible(True);  orig_ln.set_color('white')
        orig_ln.set_data([_x_scr_left, flat_x], [0.0, 0.0])
        orig_lc.set_segments([])
        ba = blink_alpha(frame)
        orig_dot.set_data([flat_x], [0.0]);  orig_dot.set_color('white')
        orig_dot.set_alpha(ba)
        orig_glow.set_data([flat_x], [0.0]); orig_glow.set_color('white')
        orig_glow.set_alpha(ba * GLOW_ALPHA_MAX)
        for i in range(NUM_SCENARIOS):
            scen_lcs[i].set_segments([])
            scen_dots[i].set_data([], []);  scen_glows[i].set_data([], [])
        return

    # ═════════════════════════════════════════════════════════════
    #  SOLAR DRAWING PHASE
    # ═════════════════════════════════════════════════════════════
    in_roll = frame >= F_ROLL_TRANS
    # White → gold intro: the solar line starts as white and transitions to gold
    _intro_frac = min(max(frame - F_SOLAR, 0) / max(DOT_INTRO_TRANS, 1), 1.0)
    col = _blend_color('white', get_orig_color(frame), _intro_frac)

    if n_orig > 0:
        # Prepend screen-left data coordinate — matches exactly where the phase-0 flat
        # line ends, so there is no gap or pop at the white→gold transition.
        _ax_l_s   = get_ax_left(frame)
        _x_sl     = _screen_x_to_data(0.0, xlim, _ax_l_s)
        _t_draw = np.concatenate([[_x_sl], t_orig[:n_orig]])
        _v_draw = np.concatenate([[0.0],   v_orig[:n_orig]])
        if in_roll:
            orig_ln.set_visible(False)
            _gradient_lc(orig_lc, _t_draw, _v_draw, col, xlim, 1.0)
        else:
            orig_ln.set_visible(True);  orig_ln.set_color(col)
            orig_ln.set_data(_t_draw, _v_draw)
            orig_lc.set_segments([])
    else:
        orig_ln.set_visible(False);  orig_lc.set_segments([])

    if n_orig > 0:
        ba = blink_alpha(frame)
        xd = t_orig[n_orig - 1];  yd = v_orig[n_orig - 1]
        orig_dot.set_data([xd], [yd]);  orig_dot.set_color(col);  orig_dot.set_alpha(ba)
        orig_glow.set_data([xd], [yd]); orig_glow.set_color(col); orig_glow.set_alpha(ba * GLOW_ALPHA_MAX)
    else:
        orig_dot.set_data([], []);  orig_glow.set_data([], [])

    for i, (t_s, v_s) in enumerate(scenarios):
        c              = SCENARIO_BLUES[i % len(SCENARIO_BLUES)]
        s_idx, e_idx   = scen_range(frame, i)
        fa             = scen_alpha(frame, i)
        start_frame_i  = F4_START + i * SCEN_STAGGER_FRAMES

        if frame < start_frame_i:
            scen_lcs[i].set_segments([])
            scen_dots[i].set_data([], []);  scen_glows[i].set_data([], [])
            continue

        if e_idx > s_idx:
            _gradient_lc(scen_lcs[i], t_s[s_idx:e_idx], v_s[s_idx:e_idx], c, xlim, fa)
            ba = blink_alpha(frame, phase=i * 15)
            xd = t_s[e_idx - 1];  yd = v_s[e_idx - 1]
            scen_dots[i].set_data([xd], [yd]);  scen_dots[i].set_alpha(ba * fa)
            scen_glows[i].set_data([xd], [yd]); scen_glows[i].set_alpha(ba * fa * GLOW_ALPHA_MAX)
        else:
            scen_lcs[i].set_segments([])
            if s_idx < len(t_s):
                ba = blink_alpha(frame, phase=i * 15) * fa
                scen_dots[i].set_data([t_s[s_idx]], [v_s[s_idx]]);  scen_dots[i].set_alpha(ba)
                scen_glows[i].set_data([t_s[s_idx]], [v_s[s_idx]]); scen_glows[i].set_alpha(ba * GLOW_ALPHA_MAX)
            else:
                scen_dots[i].set_data([], []);  scen_glows[i].set_data([], [])


# ═══════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════

if PREVIEW_MODE:
    print(f"\nPreview — {int(WIDTH*_scale)}×{int(HEIGHT*_scale)}  {FPS}fps  {DURATION}s")
    if SLIDER_MODE:
        print("SLIDER MODE — drag the bar to scrub frames. Close window to exit.\n")
        # Bottom control strip: [▶] button on far left, slider fills the rest.
        # Use fig.add_axes with absolute figure coords — unaffected by subplots_adjust.
        from matplotlib.widgets import Button

        # Play/pause button — tight square so it doesn't overlap the slider label
        ax_btn   = fig.add_axes([0.005, 0.005, 0.028, 0.030], facecolor='#1e2530')
        btn_play = Button(ax_btn, '▶', color='#1e2530', hovercolor='#2e3540')
        btn_play.label.set_color('white')
        btn_play.label.set_fontsize(9)

        # Slider starts well to the right of the button; no 'Frame' label to save space
        ax_slider = fig.add_axes([0.040, 0.005, 0.955, 0.030], facecolor='#1e2530')
        slider = Slider(ax_slider, '', 0, TOTAL_FRAMES - 1,
                        valinit=0, valstep=1, color='#4a7fa5')
        slider.valtext.set_color('white')
        slider.valtext.set_fontsize(8)

        _play_state = [False]   # mutable container so inner functions can write it
        _play_anim  = [None]

        def _on_slider(val):
            update(int(slider.val))
            fig.canvas.draw_idle()
        slider.on_changed(_on_slider)

        def _advance(_frame):
            """Called by FuncAnimation during playback — increments slider by 1."""
            nxt = int(slider.val) + 1
            if nxt >= TOTAL_FRAMES:
                nxt = 0
            slider.set_val(nxt)   # triggers _on_slider automatically

        def _toggle_play(_event):
            if _play_state[0]:
                # Stop playback
                _play_state[0] = False
                btn_play.label.set_text('▶')
                if _play_anim[0] is not None:
                    _play_anim[0].event_source.stop()
                    _play_anim[0] = None
            else:
                # Start playback
                _play_state[0] = True
                btn_play.label.set_text('⏸')
                _play_anim[0] = animation.FuncAnimation(
                    fig, _advance, interval=1000 / PREVIEW_FPS, blit=False)
            fig.canvas.draw_idle()

        btn_play.on_clicked(_toggle_play)
        update(0)
        plt.show()
    else:
        print("Close the window to exit.\n")
        anim = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES,
                                       interval=1000 / PREVIEW_FPS, blit=False)
        plt.show()
else:
    os.makedirs(PNG_DIR, exist_ok=True)
    print(f"\nExport — {WIDTH}×{HEIGHT}  {FPS}fps  {DURATION}s  ({TOTAL_FRAMES} frames)")
    for f in range(TOTAL_FRAMES):
        update(f)
        fig.savefig(os.path.join(PNG_DIR, f'frame_{f:04d}.png'),
                    dpi=DPI, transparent=True)
        if f % 60 == 0:
            print(f"  {f:4d}/{TOTAL_FRAMES}  ({f/TOTAL_FRAMES*100:.0f}%)")
    print("\nEncoding MOV with alpha channel...")
    subprocess.run([FFMPEG_PATH, '-y',
                    '-framerate', str(FPS),
                    '-i', os.path.join(PNG_DIR, 'frame_%04d.png'),
                    '-vcodec', 'png', '-pix_fmt', 'rgba',
                    MOV_PATH], check=True)
    print(f"\nDone!\n  PNG: {PNG_DIR}/\n  MOV: {MOV_PATH}")
