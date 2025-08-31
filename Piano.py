import sys, math, time
import pygame
import numpy as np

# ---------------------------
# Config
# ---------------------------
SAMPLE_RATE = 44100
BITS = -16               # signed 16-bit
CHANNELS = 1             # mono for lower CPU
BUFFER = 256             # mixer buffer (smaller = lower latency)
BASE_OCTAVES = 2         # draw 2 octaves starting C4..B5
START_MIDI = 60          # C4
WHITE_KEY_W = 50
WHITE_KEY_H = 220
BLACK_KEY_W = 32
BLACK_KEY_H = 130

BG = (24, 26, 27)
WHITE = (245, 245, 245)
BLACK = (30, 30, 30)
GRAY = (90, 90, 90)
GREEN = (40, 180, 120)
BLUE = (60, 140, 230)
RED = (220, 80, 80)
YELLOW = (240, 210, 60)

# Keyboard mapping (QWERTY) for two octaves:
# White keys row: Z X C V B N M , . /
WHITE_KEYS_ORDER = ['C', 'D', 'E', 'F', 'G', 'A', 'B'] * BASE_OCTAVES
WHITE_KEYS_SCANCODES = [
    pygame.K_z, pygame.K_x, pygame.K_c, pygame.K_v, pygame.K_b, pygame.K_n, pygame.K_m,
    pygame.K_COMMA, pygame.K_PERIOD, pygame.K_SLASH,  # continues into octave 2
]
# fill dynamically to match white count
while len(WHITE_KEYS_SCANCODES) < BASE_OCTAVES * 7:
    WHITE_KEYS_SCANCODES.append(pygame.K_SEMICOLON)  # fallback fillers if needed (won't be reached for 2 octaves)

# Black keys are placed over gaps: C#, D#, F#, G#, A# per octave
# map to number row keys: S D   G H J   then for octave2: 2 3   5 6 7 (keeps them reachable)
BLACK_KEYS_SCANCODES = [
    pygame.K_s, pygame.K_d, pygame.K_g, pygame.K_h, pygame.K_j,
    pygame.K_2, pygame.K_3, pygame.K_5, pygame.K_6, pygame.K_7
]

# Utility to convert MIDI -> frequency
def midi_to_freq(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))

# Generate a short single-cycle buffer for a note with a piano-ish envelope
# We'll create ~2.0 seconds to allow sustain; early release will fade out.
def synth_note(freq, seconds=2.0, volume=0.8):
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), False)

    # Harmonics to approximate piano timbre a bit (very light)
    wave = (
        0.64*np.sin(2*np.pi*freq*t) +
        0.20*np.sin(2*np.pi*freq*2*t) +
        0.10*np.sin(2*np.pi*freq*3*t) +
        0.06*np.sin(2*np.pi*freq*4*t)
    )

    # ADSR-like envelope (fast attack, quick decay, long sustain, gentle release baked in)
    attack = 0.005
    decay = 0.12
    sustain_level = 0.65
    release = 0.25
    env = np.ones_like(t) * sustain_level
    a_len = max(1, int(SAMPLE_RATE * attack))
    d_len = max(1, int(SAMPLE_RATE * decay))
    r_len = max(1, int(SAMPLE_RATE * release))

    # Attack
    env[:a_len] = np.linspace(0.0, 1.0, a_len)
    # Decay to sustain
    env[a_len:a_len+d_len] = np.linspace(1.0, sustain_level, d_len)
    # Release at end
    env[-r_len:] = np.linspace(sustain_level, 0.0, r_len)

    audio = wave * env * volume

    # Normalize to int16
    audio = np.clip(audio, -1.0, 1.0)
    audio = (audio * 32767).astype(np.int16)

    return audio

# Precompute notes for 2 octaves C4..B5 (including accidentals)
def build_scale(start_midi=START_MIDI, octaves=BASE_OCTAVES):
    names = ['C', 'C#', 'D', 'D#', 'E', 'F',
             'F#', 'G', 'G#', 'A', 'A#', 'B']
    midi_notes = []
    note_names = []
    for o in range(octaves):
        for i in range(12):
            midi_notes.append(start_midi + o*12 + i)
            note_names.append(names[i] + str(4 + o))
    return midi_notes, note_names

def is_black(name):
    return '#' in name

# Build keyboard UI geometry
def layout_keys(note_names):
    whites = []
    blacks = []
    white_x = 0
    idx_white = 0
    octave_offsets = {'C':0, 'D':1, 'E':2, 'F':3, 'G':4, 'A':5, 'B':6}
    black_offsets = {'C#':0.75, 'D#':1.75, 'F#':3.75, 'G#':4.75, 'A#':5.75}

    # We'll walk through names and place whites sequentially,
    # blacks positioned relative to their surrounding whites.
    for i, nm in enumerate(note_names):
        base = nm[:-1] if nm[-2] != '#' else nm[:-2]  # letter or letter#
        letter = base if '#' not in base else base  # plain
        octave = int(nm[-1])
        if '#' not in nm:
            # White key
            rect = pygame.Rect(white_x, 60, WHITE_KEY_W, WHITE_KEY_H)
            whites.append((i, nm, rect))
            white_x += WHITE_KEY_W
        else:
            # place later after whites exist; compute approx position
            # find previous white count within the current octave
            letter_plain = base.replace('#', '')
            # compute white index within all whites so far using octave & offsets
            # simpler: place relative to accumulated white_x via octave*7 + offset
            # Count whites placed so far at this point:
            pass

    # Build whites first properly:
    whites = []
    white_positions = []
    white_x = 0
    for i, nm in enumerate(note_names):
        if not is_black(nm):
            rect = pygame.Rect(white_x, 60, WHITE_KEY_W, WHITE_KEY_H)
            whites.append((i, nm, rect))
            white_positions.append((i, nm, white_x))
            white_x += WHITE_KEY_W

    # Now blacks: compute position between certain whites
    blacks = []
    # for each octave chunk of 12 semitones, place 5 black keys
    for o in range(BASE_OCTAVES):
        base_i = o*12
        octave_notes = note_names[base_i:base_i+12]
        # map names to white x
        octave_white_map = {}
        wcount = 0
        for j, nm in enumerate(octave_notes):
            if not is_black(nm):
                octave_white_map[nm[:-1]] = wcount  # C,D,E,F,G,A,B -> index
                wcount += 1
        # now place black keys at offsets
        for sharp, offset in black_offsets.items():
            nm = sharp + str(4 + o)
            if nm in octave_notes:
                left_white_index = octave_white_map[sharp[0]]  # C for C#, D for D#, etc.
                x = (o*7 + left_white_index) * WHITE_KEY_W + int(WHITE_KEY_W * 0.67)
                rect = pygame.Rect(x, 60, BLACK_KEY_W, BLACK_KEY_H)
                i_global = base_i + ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'].index(sharp)
                blacks.append((i_global, nm, rect))

    return whites, blacks

# Map PC keyboard to note indices in our scale
def build_keymap(note_names):
    white_notes = [i for i,nm in enumerate(note_names) if not is_black(nm)]
    black_notes = [i for i,nm in enumerate(note_names) if is_black(nm)]

    keymap = {}
    # whites first
    for k_sc, idx in zip(WHITE_KEYS_SCANCODES, white_notes):
        keymap[k_sc] = idx
    # blacks
    for k_sc, idx in zip(BLACK_KEYS_SCANCODES, black_notes):
        keymap[k_sc] = idx
    return keymap

# ---------------------------
# Pygame Init
# ---------------------------
pygame.mixer.pre_init(SAMPLE_RATE, BITS, CHANNELS, BUFFER)
pygame.init()
pygame.mixer.init()

midi_notes, note_names = build_scale()
keymap = build_keymap(note_names)
whites, blacks = layout_keys(note_names)

WINDOW_W = max(800, len([n for n in note_names if not is_black(n)]) * WHITE_KEY_W)
WINDOW_H = 320
screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
pygame.display.set_caption("Python Piano – Sustain[Space], Record[R], Play[P], Vol[-/+], Quit[Esc]")

font = pygame.font.SysFont(None, 22)
big = pygame.font.SysFont(None, 26)

# Pre-synthesize audio for each note and create pygame Sound objects
note_sounds = {}
default_volume = 0.8
for i, nm in enumerate(note_names):
    freq = midi_to_freq(midi_notes[i])
    buf = synth_note(freq, seconds=2.2, volume=default_volume)
    sound = pygame.mixer.Sound(buffer=buf)
    sound.set_volume(default_volume)
    note_sounds[i] = sound

# Track state
active_keys = set()     # indices currently held
sustain = False
volume = default_volume

# Recording
is_recording = False
record_events = []      # list of (time_offset, "on"/"off", note_index)
record_t0 = 0.0

def draw_ui():
    screen.fill(BG)

    # Header
    title = big.render("Python Piano", True, WHITE)
    screen.blit(title, (10, 10))
    hint = font.render("Sustain[Space]  Record[R]  Play[P]  Clear[L]  Vol[-/+]  Mouse or Keyboard", True, GRAY)
    screen.blit(hint, (10, 34))

    # White keys
    for idx, nm, rect in whites:
        color = WHITE
        if idx in active_keys:
            color = YELLOW
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, BLACK, rect, 2)
        # label
        lbl = font.render(nm, True, BLACK)
        screen.blit(lbl, (rect.x + rect.w//2 - lbl.get_width()//2, rect.y + rect.h - 24))

    # Black keys (draw after whites so they overlay)
    for idx, nm, rect in blacks:
        color = BLACK
        if idx in active_keys:
            color = BLUE
        pygame.draw.rect(screen, color, rect)
        pygame.draw.rect(screen, GRAY, rect, 2)

    # Status row
    sustain_txt = f"Sustain: {'ON' if sustain else 'OFF'}"
    rec_txt = f"Recording: {'ON' if is_recording else 'OFF'}"
    vol_txt = f"Vol: {volume:.2f}"
    s1 = font.render(sustain_txt, True, GREEN if sustain else GRAY)
    s2 = font.render(rec_txt, True, RED if is_recording else GRAY)
    s3 = font.render(vol_txt, True, WHITE)
    screen.blit(s1, (WINDOW_W - 260, 10))
    screen.blit(s2, (WINDOW_W - 260, 30))
    screen.blit(s3, (WINDOW_W - 110, 20))

    pygame.display.flip()

def note_on(idx):
    if idx not in note_sounds:
        return
    active_keys.add(idx)
    snd = note_sounds[idx]
    # reset volume in case it changed
    snd.set_volume(volume)
    snd.play(fade_ms=2)

def note_off(idx):
    if idx in active_keys:
        active_keys.discard(idx)
        # let mixer release naturally; we can fade quickly
        note_sounds[idx].fadeout(120)

def find_note_by_mouse(pos):
    # check blacks first (they overlay)
    for idx, nm, rect in blacks:
        if rect.collidepoint(pos):
            return idx
    for idx, nm, rect in whites:
        if rect.collidepoint(pos):
            return idx
    return None

def start_recording():
    global is_recording, record_events, record_t0
    is_recording = True
    record_events = []
    record_t0 = time.perf_counter()

def stop_recording():
    global is_recording
    is_recording = False

def add_event(kind, idx):
    if is_recording:
        t = time.perf_counter() - record_t0
        record_events.append((t, kind, idx))

def playback():
    if not record_events:
        return
    # simple synchronous playback
    t0 = time.perf_counter()
    # Make sure all are off
    for idx in list(active_keys):
        note_off(idx)
    while True:
        elapsed = time.perf_counter() - t0
        to_fire = [e for e in record_events if abs(e[0] - elapsed) < 0.01]
        for _, kind, idx in to_fire:
            if kind == "on":
                note_on(idx)
            else:
                if not sustain:
                    note_off(idx)
        draw_ui()
        if elapsed > record_events[-1][0] + 2.0:
            break

clock = pygame.time.Clock()

# ---------------------------
# Main Loop
# ---------------------------
running = True
mouse_down_idx = None

while running:
    clock.tick(120)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                sustain = not sustain
            elif event.key in (pygame.K_r,):
                # toggle record
                if is_recording:
                    stop_recording()
                else:
                    start_recording()
            elif event.key in (pygame.K_p,):
                # stop recording (if any) and play
                if is_recording:
                    stop_recording()
                playback()
            elif event.key in (pygame.K_l,):
                record_events = []
            elif event.key == pygame.K_MINUS or event.key == pygame.K_KP_MINUS:
                volume = max(0.0, volume - 0.05)
            elif event.key == pygame.K_EQUALS or event.key == pygame.K_PLUS or event.key == pygame.K_KP_PLUS:
                volume = min(1.0, volume + 0.05)
            else:
                # note keys
                if event.key in keymap:
                    idx = keymap[event.key]
                    note_on(idx)
                    add_event("on", idx)

        elif event.type == pygame.KEYUP:
            if event.key in keymap:
                idx = keymap[event.key]
                if not sustain:
                    note_off(idx)
                add_event("off", idx)

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            idx = find_note_by_mouse(event.pos)
            if idx is not None:
                mouse_down_idx = idx
                note_on(idx)
                add_event("on", idx)

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if mouse_down_idx is not None:
                if not sustain:
                    note_off(mouse_down_idx)
                add_event("off", mouse_down_idx)
                mouse_down_idx = None

        elif event.type == pygame.MOUSEMOTION and mouse_down_idx is not None:
            # allow glissando by dragging across keys
            idx = find_note_by_mouse(event.pos)
            if idx is not None and idx != mouse_down_idx:
                if not sustain:
                    note_off(mouse_down_idx)
                add_event("off", mouse_down_idx)
                mouse_down_idx = idx
                note_on(idx)
                add_event("on", idx)

    draw_ui()

pygame.quit()
sys.exit()
