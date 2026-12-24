# Lyre

Play strings in the air. Lyre watches your hands through the webcam, draws
glowing strings over the picture, and sounds them when you touch them.

## Start

Needs Python 3.10 or newer and a webcam.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m lyre
```

On Windows you can double-click `play.bat` once the packages are installed.
The hand tracking model (8 MB) downloads by itself the first time.

## Play

**Harp** (press `1`)

- **Sweep** open fingertips across the strings. Faster is louder. Only extended
  fingers play, so point with one finger for a melody or open your hand for a
  shimmer.
- **Pinch** a string between thumb and index finger, **pull** it sideways and
  let go. A longer pull is louder, and a string pulled too far slips out.
- Close your hand, or move below the strings, to travel without playing.
- Close **both** hands to silence everything.

**Guitar** (press `2`)

- On the left of the picture, raise 1 to 5 fingers to pick a chord. A fist
  mutes. The chord stays when you take the hand away.
- On the right, strum up or down with your index finger.

| Key | Action |
| --- | --- |
| `I` | Next sound: harp, nylon guitar, steel guitar, music box |
| `S` | Next scale |
| `K` | Next key |
| `-` / `+` | Fewer / more harp strings |
| `Space` | Silence |
| `R` | Record to a WAV file in `recordings` |
| `H` | Help |
| `Q` or `Esc` | Quit |

## If something is off

- **Notes are missed:** add light. In a dim room the camera blurs moving hands.
- **Sound feels late:** use wired headphones or the built-in speakers, because
  Bluetooth adds a lot of delay. You can also predict further ahead with
  `--lookahead 50` (milliseconds, default 30). Too much causes false notes.
- **Wrong speakers:** `--list-audio` shows the devices, `--audio-device N` picks one.
- **Wrong camera:** `--camera 1`.

## How it works

| File | Job |
| --- | --- |
| `lyre/tracking.py` | Camera thread, MediaPipe hand landmarks, smoothing, finger and pinch detection |
| `lyre/instruments.py` | Decides which strings were plucked, when and how hard |
| `lyre/music.py` | Scales and chords |
| `lyre/synth.py` | Renders each note in advance, with reverb |
| `lyre/audio.py` | Mixes notes in real time, records |
| `lyre/render.py` | Drawing |
| `lyre/app.py` | Ties it together, keyboard, window |

To add an instrument, write a class like `Harp` in `instruments.py` with
`strings`, `pitches` and `update()`. To add a sound, add a `Preset` in
`synth.py`.

Run the tests with `pip install -r requirements-dev.txt`, then `python -m pytest`.
