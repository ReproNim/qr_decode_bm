# QR Video Decoder

High-performance QR code extraction from video files with GPU acceleration support.

## Features

- **GPU-accelerated video decoding** via NVIDIA NVDEC (ffmpeg CUDA)
- **GPU-accelerated QR detection** via QRDet (YOLOv8-based)
- **Multi-threaded processing** with producer-consumer pattern
- **Frame skipping** for faster processing
- **JSONL output** compatible with reprostim tools

## Installation

```bash
# Clone and setup with uv
cd qr_decode
uv sync
```

## Usage

### Recommended Commands

```bash
# Fastest configuration (GPU video + GPU QR detection, 2 workers)
uv run qr_video_decoder.py video.mkv -m ffmpeg-gpu --gpu-qr -w 2

# Fast CPU-only alternative (8 workers)
uv run qr_video_decoder.py video.mkv -m ffmpeg -w 8

# Output to file
uv run qr_video_decoder.py video.mkv -m ffmpeg-gpu --gpu-qr -w 2 -o output.qrinfo.jsonl

# Run benchmark to compare configurations
uv run qr_video_decoder.py video.mkv --benchmark
```

### CLI Options

| Option | Description |
|--------|-------------|
| `-m, --mode` | Video decoding mode: `ffmpeg-gpu`, `ffmpeg`, `gpu`, `cpu`, `opencv` |
| `-w, --workers` | Number of QR detection workers (default: 4) |
| `-s, --skip` | Process every Nth frame (default: 1 = all frames) |
| `-o, --output` | Output file (default: stdout) |
| `--gpu-qr` | Enable GPU-accelerated QR detection (YOLOv8-based) |
| `--qr-model` | QRDet model size: `n` (nano), `s` (small), `m` (medium), `l` (large) |
| `--video-name` | Override filename for timestamp parsing (useful for symlinks) |
| `--benchmark` | Run benchmark comparing all modes |

## Benchmark Results

Tested on NVIDIA A100-PCIE-40GB with a 1920x1080 @ 60fps video (23,820 frames):

| Configuration | Time | FPS | QR Codes |
|--------------|------|-----|----------|
| ffmpeg CPU + OpenCV QR (4 workers) | 450.0s | 52.9 | 47 |
| ffmpeg GPU + OpenCV QR (4 workers) | 458.5s | 51.9 | 47 |
| ffmpeg CPU + OpenCV QR (8 workers) | 259.0s | 92.0 | 47 |
| ffmpeg GPU + OpenCV QR (8 workers) | 254.6s | 93.6 | 47 |
| ffmpeg GPU + QRDet GPU (1 worker) | 292.1s | 81.6 | 46 |
| **ffmpeg GPU + QRDet GPU (2 workers)** | **199.7s** | **119.3** | 46 |
| ffmpeg GPU + QRDet GPU (4 workers) | 315.8s | 75.4 | 46 |
| ffmpeg GPU + QRDet-nano (1 worker) | 292.5s | 81.4 | 46 |

### Key Findings

1. **Best performance**: QRDet GPU with 2 workers achieves **119.3 fps** - **27% faster** than the best CPU-only setup
2. **Optimal worker count for GPU QR**: 2 workers is optimal; more workers cause GPU contention
3. **Detection accuracy**: QRDet finds slightly fewer codes (46 vs 47) due to different detection thresholds
4. **Video decoding**: GPU vs CPU video decoding shows minimal difference when QR detection is the bottleneck

## Output Format

Output is in JSONL format with `QrRecord` entries followed by a `ParseSummary`:

```json
{"type": "QrRecord", "index": 0, "frame_start": 2452, "frame_end": 2520, "isotime_start": "...", "isotime_end": "...", "time_start": 40.867, "time_end": 42.0, "duration": 1.133, "data": {...}}
{"type": "ParseSummary", "qr_count": 47, "parsing_duration": 199700.0, "video_frame_count": 23820, ...}
```

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA support (for GPU acceleration)
- ffmpeg with CUDA/NVDEC support
- Dependencies managed via uv (see pyproject.toml)

## Dependencies

- `opencv-python-headless` - Video processing and QR decoding
- `qrdet` - GPU-accelerated QR detection (YOLOv8-based)
- `torch` - PyTorch for GPU inference
- `av` - PyAV for alternative video decoding
- `numpy` - Array operations

---

*This project was developed with [Claude Code](https://claude.ai/code) using Claude Opus 4.5 (claude-opus-4-5-20251101).*
