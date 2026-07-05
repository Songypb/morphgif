<div align="center">

# morphgif

**Turn one photo into an animated GIF of different expressions and poses.**

![screenshot](https://img.shields.io/badge/Python-3.10%2B-blue)
![screenshot](https://img.shields.io/badge/license-MIT-green)

<br>

```
python morphgif.py portrait.jpg -o come_alive.gif
```

----

</div>

## What it does

Give it a single photo. It generates a set of variations — different head tilts, expressions, gestures — then stitches them into a looping GIF. Your photo comes alive.

Two modes:

| Mode | Engine | What it generates | Needs API key? |
|------|--------|-------------------|:---:|
| **AI** (default) | Replicate SDXL 3.5 img2img | New poses, expressions, gazes | Yes |
| **Transform** | PIL + NumPy | Rotate, zoom, color shift, blur, perspective tilt | No |

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Just works — offline, any photo
python morphgif.py your-photo.jpg --transform -o output.gif

# 3. Or generate real AI variations
export REPLICATE_API_TOKEN=r8_...   # get one at replicate.com/account
python morphgif.py your-photo.jpg -o output.gif
```

## Examples

### AI mode — change expressions and gaze

```
python morphgif.py me.jpg
```

The AI mode generates 7 frames: neutral, smiling, laughing, looking left, looking right, winking, surprised.

Custom actions:

```
python morphgif.py me.jpg --actions "serious,grinning,squinting,whistling"
```

### Transform mode — cinematic motion effects

```
python morphgif.py me.jpg --transform
```

Applies 5 motion stages in sequence — head rotation oscillation, zoom breathe, color temperature shift, blur pulse, perspective lean — producing a smooth ~60-frame GIF with no AI needed.

## Options

| Argument | Description |
|----------|-------------|
| `input` | Path to source image |
| `-o, --output` | Output GIF path (default: `{stem}_ai.gif` or `{stem}_trans.gif`) |
| `--transform` | Use PIL transforms instead of AI |
| `--actions` | Comma-separated action prompts for AI mode |

## How it works

**AI mode** passes your source image as the init image to SDXL 3.5 img2img, changing only the prompt while keeping subject identity and scene consistent. Each generated frame is downloaded, resized, and assembled into a GIF with Pillow.

**Transform mode** applies 5 sequential transforms in camera-post-production style — rotate oscillation, zoom breathe, color grade shift, blur pulse, and perspective lean — all composed from pure PIL operations. The result is a smooth, cinematic loop.

## License

MIT
