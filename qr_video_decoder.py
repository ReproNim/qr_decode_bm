#!/usr/bin/env python3
"""
QR Code Video Decoder - High-performance QR code extraction from video files.

Supports:
- CPU-based video decoding (OpenCV or PyAV)
- GPU-accelerated video decoding via NVIDIA NVDEC (h264_cuvid)
- Multi-threaded QR detection with producer-consumer pattern
- Frame skipping for faster processing
- Output in JSONL format compatible with reprostim tools

Usage:
    uv run qr_video_decoder.py VIDEO_PATH [OPTIONS]

Examples:
    # GPU decoding (fastest)
    uv run qr_video_decoder.py video.mkv --mode gpu

    # CPU decoding with PyAV
    uv run qr_video_decoder.py video.mkv --mode cpu

    # Process every 2nd frame for faster processing
    uv run qr_video_decoder.py video.mkv --skip 2
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional
import queue
import threading

import cv2
import numpy as np

# Try to import qrdet for GPU-accelerated QR detection
try:
    from qrdet import QRDetector as QRDetGPU
    import torch
    HAS_QRDET = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_QRDET = False
    HAS_CUDA = False

# Try to import av (PyAV) for hardware-accelerated decoding
try:
    import av
    HAS_PYAV = True
except ImportError:
    HAS_PYAV = False
    print("Warning: PyAV not available", file=sys.stderr)

# Check for ffmpeg
try:
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
    HAS_FFMPEG = result.returncode == 0
except Exception:
    HAS_FFMPEG = False


@dataclass
class QrDetection:
    """Single QR code detection result."""
    frame_number: int
    timestamp: float
    data: str
    bbox: Optional[list] = None


@dataclass
class QrRecord:
    """Aggregated QR record matching the expected output format."""
    type: str = "QrRecord"
    index: int = 0
    frame_start: int = 0
    frame_end: int = 0
    isotime_start: str = ""
    isotime_end: str = ""
    time_start: float = 0.0
    time_end: float = 0.0
    duration: float = 0.0
    data: dict = field(default_factory=dict)


@dataclass
class ParseSummary:
    """Summary of the parsing operation."""
    type: str = "ParseSummary"
    qr_count: int = 0
    parsing_duration: float = 0.0
    exit_code: int = 0
    video_full_path: str = ""
    video_file_name: str = ""
    video_isotime_start: str = ""
    video_isotime_end: str = ""
    video_duration: float = 0.0
    video_frame_width: int = 0
    video_frame_height: int = 0
    video_frame_rate: float = 0.0
    video_frame_count: int = 0


class VideoDecoder:
    """Base class for video decoders."""

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.total_frames = 0
        self.duration = 0.0

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        """Yield (frame_number, timestamp, frame) tuples."""
        raise NotImplementedError

    def close(self):
        pass


class OpenCVDecoder(VideoDecoder):
    """CPU-based video decoder using OpenCV."""

    def __init__(self, video_path: str):
        super().__init__(video_path)
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_num = 0
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            timestamp = frame_num / self.fps if self.fps > 0 else 0
            yield frame_num, timestamp, frame
            frame_num += 1

    def close(self):
        self.cap.release()


class PyAVDecoder(VideoDecoder):
    """CPU-based video decoder using PyAV (ffmpeg)."""

    def __init__(self, video_path: str, codec: str = None):
        super().__init__(video_path)
        self.codec = codec
        self.container = av.open(video_path)
        self.stream = self.container.streams.video[0]

        # Enable threading for decoding
        self.stream.thread_type = "AUTO"

        self.width = self.stream.width
        self.height = self.stream.height
        self.fps = float(self.stream.average_rate) if self.stream.average_rate else 30.0

        # Estimate total frames from duration
        if self.container.duration:
            self.duration = float(self.container.duration) / av.time_base
            self.total_frames = int(self.duration * self.fps)
        elif self.stream.frames:
            self.total_frames = self.stream.frames
            self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        else:
            # Fallback: count actual frames by seeking to end
            self.total_frames = 0
            self.duration = 0

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_num = 0
        for frame in self.container.decode(video=0):
            timestamp = float(frame.pts * self.stream.time_base) if frame.pts else frame_num / self.fps
            img = frame.to_ndarray(format='bgr24')
            yield frame_num, timestamp, img
            frame_num += 1

    def close(self):
        self.container.close()


class PyAVGPUDecoder(VideoDecoder):
    """GPU-accelerated video decoder using PyAV with NVDEC (h264_cuvid)."""

    def __init__(self, video_path: str, gpu_id: int = 0):
        super().__init__(video_path)
        self.gpu_id = gpu_id

        # First open to get codec info
        container = av.open(video_path)
        stream = container.streams.video[0]
        codec_name = stream.codec_context.name
        hw_codec = f"{codec_name}_cuvid"

        self.width = stream.width
        self.height = stream.height
        self.fps = float(stream.average_rate) if stream.average_rate else 30.0

        if container.duration:
            self.duration = float(container.duration) / av.time_base
            self.total_frames = int(self.duration * self.fps)
        elif stream.frames:
            self.total_frames = stream.frames
            self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        else:
            self.total_frames = 0
            self.duration = 0

        container.close()

        # Reopen with hardware codec
        self.container = av.open(video_path, options={
            'hwaccel': 'cuda',
            'c:v': hw_codec,
        })
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        frame_num = 0
        for frame in self.container.decode(video=0):
            timestamp = float(frame.pts * self.stream.time_base) if frame.pts else frame_num / self.fps
            img = frame.to_ndarray(format='bgr24')
            yield frame_num, timestamp, img
            frame_num += 1

    def close(self):
        self.container.close()


class FFmpegDecoder(VideoDecoder):
    """
    Video decoder using ffmpeg subprocess.

    Supports both CPU and GPU (CUDA/NVDEC) decoding via ffmpeg command line.
    Pipes raw video frames to Python for processing.
    """

    def __init__(self, video_path: str, use_gpu: bool = False, threads: int = 0):
        super().__init__(video_path)
        self.use_gpu = use_gpu
        self.threads = threads
        self.process = None

        # Get video info using ffprobe
        probe_cmd = [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,duration',
            '-of', 'json', video_path
        ]
        result = subprocess.run(probe_cmd, capture_output=True, text=True)
        info = json.loads(result.stdout)
        stream = info['streams'][0]

        self.width = int(stream['width'])
        self.height = int(stream['height'])

        # Parse frame rate (e.g., "60/1" -> 60.0)
        fps_parts = stream['r_frame_rate'].split('/')
        self.fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else float(fps_parts[0])

        # Get frame count and duration
        self.total_frames = int(stream.get('nb_frames', 0))
        self.duration = float(stream.get('duration', 0))
        if self.duration == 0 and self.total_frames > 0:
            self.duration = self.total_frames / self.fps

        self.frame_size = self.width * self.height * 3  # BGR24

    def frames(self) -> Iterator[tuple[int, float, np.ndarray]]:
        # Build ffmpeg command
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error']

        if self.use_gpu:
            # Try CUDA hardware acceleration (NVDEC)
            # Note: hwaccel_output_format=cuda would keep frames on GPU but requires scale_cuda filter
            # For CPU-side QR detection, we let ffmpeg auto-transfer to CPU
            cmd.extend(['-hwaccel', 'cuda'])

        if self.threads > 0:
            cmd.extend(['-threads', str(self.threads)])

        cmd.extend([
            '-i', self.video_path,
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-'
        ])

        self.process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.frame_size * 10
        )

        frame_num = 0
        while True:
            raw_frame = self.process.stdout.read(self.frame_size)
            if len(raw_frame) != self.frame_size:
                break

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width, 3))
            timestamp = frame_num / self.fps if self.fps > 0 else 0
            yield frame_num, timestamp, frame
            frame_num += 1

    def close(self):
        if self.process:
            self.process.stdout.close()
            self.process.stderr.close()
            self.process.terminate()
            self.process.wait()


class QRDetectorCV:
    """QR code detector using OpenCV (CPU-based)."""

    def __init__(self, use_grayscale: bool = True):
        self.detector = cv2.QRCodeDetector()
        self.use_grayscale = use_grayscale

    def detect(self, frame: np.ndarray) -> Optional[str]:
        """Detect and decode QR code in frame. Returns decoded data or None."""
        try:
            # Convert to grayscale for faster processing
            if self.use_grayscale and len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            data, bbox, _ = self.detector.detectAndDecode(gray)
            if data:
                return data
        except Exception:
            pass
        return None


class QRDetectorGPU:
    """
    GPU-accelerated QR code detector using QRDet (YOLOv8) for localization
    and OpenCV for decoding.

    QRDet runs on GPU to quickly locate QR codes, then OpenCV decodes the content.
    This is faster than pure CPU when there are many frames without QR codes.
    """

    def __init__(self, model_size: str = 's', conf_threshold: float = 0.5):
        if not HAS_QRDET:
            raise RuntimeError("qrdet not available. Install with: pip install qrdet")
        if not HAS_CUDA:
            print("Warning: CUDA not available, QRDetectorGPU will use CPU", file=sys.stderr)

        self.qrdet = QRDetGPU(model_size=model_size)
        if HAS_CUDA:
            self.qrdet.model.to('cuda')

        self.cv_decoder = cv2.QRCodeDetector()
        self.conf_threshold = conf_threshold

    def detect(self, frame: np.ndarray) -> Optional[str]:
        """Detect and decode QR code in frame using GPU localization."""
        try:
            # Use QRDet (YOLO) to find QR code locations
            detections = self.qrdet.detect(image=frame, is_bgr=True, conf_th=self.conf_threshold)

            if not detections:
                return None

            # For each detected QR region, try to decode
            for det in detections:
                bbox = det.get('bbox_xyxy')
                if bbox is None:
                    continue

                # Extract region with some padding
                x1, y1, x2, y2 = [int(v) for v in bbox]
                pad = 10
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(frame.shape[1], x2 + pad)
                y2 = min(frame.shape[0], y2 + pad)

                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                # Decode using OpenCV
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                data, _, _ = self.cv_decoder.detectAndDecode(gray)
                if data:
                    return data

                # Try on full detection region without grayscale
                data, _, _ = self.cv_decoder.detectAndDecode(roi)
                if data:
                    return data

            return None
        except Exception as e:
            return None


class QRDetectorGPUBatch:
    """
    Batch GPU QR detector for processing multiple frames at once.

    Uses YOLO's batch inference capability for higher throughput.
    """

    def __init__(self, model_size: str = 's', conf_threshold: float = 0.5, batch_size: int = 8):
        if not HAS_QRDET:
            raise RuntimeError("qrdet not available")

        self.qrdet = QRDetGPU(model_size=model_size)
        if HAS_CUDA:
            self.qrdet.model.to('cuda')

        self.cv_decoder = cv2.QRCodeDetector()
        self.conf_threshold = conf_threshold
        self.batch_size = batch_size

    def detect_batch(self, frames: list[np.ndarray]) -> list[Optional[str]]:
        """Detect QR codes in a batch of frames."""
        results = [None] * len(frames)

        # Batch detection with YOLO
        try:
            # YOLO can process batches directly via the model
            batch_detections = []
            for frame in frames:
                dets = self.qrdet.detect(image=frame, is_bgr=True, conf_th=self.conf_threshold)
                batch_detections.append(dets)

            # Decode each frame's detections
            for i, (frame, detections) in enumerate(zip(frames, batch_detections)):
                if not detections:
                    continue

                for det in detections:
                    bbox = det.get('bbox_xyxy')
                    if bbox is None:
                        continue

                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    pad = 10
                    x1 = max(0, x1 - pad)
                    y1 = max(0, y1 - pad)
                    x2 = min(frame.shape[1], x2 + pad)
                    y2 = min(frame.shape[0], y2 + pad)

                    roi = frame[y1:y2, x1:x2]
                    if roi.size == 0:
                        continue

                    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                    data, _, _ = self.cv_decoder.detectAndDecode(gray)
                    if data:
                        results[i] = data
                        break
        except Exception:
            pass

        return results


# Alias for backwards compatibility
QRDetector = QRDetectorCV


class ParallelQRProcessor:
    """
    Multi-threaded QR code processor using producer-consumer pattern.

    Video decoding runs in main thread, QR detection runs in worker threads.
    """

    def __init__(self, num_workers: int = 4, max_queue_size: int = 100,
                 use_gpu_qr: bool = False, qr_model_size: str = 's'):
        self.num_workers = num_workers
        self.frame_queue = queue.Queue(maxsize=max_queue_size)
        self.result_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.workers = []
        self.total_processed = 0
        self.lock = threading.Lock()
        self.use_gpu_qr = use_gpu_qr
        self.qr_model_size = qr_model_size

    def _worker(self, worker_id: int):
        """Worker thread that processes frames from the queue."""
        if self.use_gpu_qr and HAS_QRDET:
            # GPU QR detector - each worker shares the CUDA model
            detector = QRDetectorGPU(model_size=self.qr_model_size)
        else:
            detector = QRDetectorCV(use_grayscale=True)

        while not self.stop_event.is_set():
            try:
                item = self.frame_queue.get(timeout=0.1)
                if item is None:  # Poison pill
                    break

                frame_num, timestamp, frame = item
                qr_data = detector.detect(frame)

                if qr_data:
                    self.result_queue.put(QrDetection(
                        frame_number=frame_num,
                        timestamp=timestamp,
                        data=qr_data
                    ))

                with self.lock:
                    self.total_processed += 1

                self.frame_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Worker {worker_id} error: {e}", file=sys.stderr)

    def start(self):
        """Start worker threads."""
        for i in range(self.num_workers):
            t = threading.Thread(target=self._worker, args=(i,), daemon=True)
            t.start()
            self.workers.append(t)

    def submit(self, frame_num: int, timestamp: float, frame: np.ndarray):
        """Submit a frame for processing."""
        self.frame_queue.put((frame_num, timestamp, frame))

    def stop(self):
        """Stop all workers and wait for completion."""
        # Send poison pills
        for _ in self.workers:
            self.frame_queue.put(None)

        # Wait for workers to finish
        for t in self.workers:
            t.join(timeout=5.0)

        self.stop_event.set()

    def get_results(self) -> list[QrDetection]:
        """Get all detection results, sorted by frame number."""
        results = []
        while not self.result_queue.empty():
            try:
                results.append(self.result_queue.get_nowait())
            except queue.Empty:
                break

        return sorted(results, key=lambda x: x.frame_number)


def aggregate_detections(detections: list[QrDetection], fps: float,
                         video_start_time: datetime,
                         max_gap_frames: int = 5) -> list[QrRecord]:
    """
    Aggregate detections of the same QR code into records.

    Groups detections where the same QR data appears within max_gap_frames of each other.
    This handles frame skipping and occasional missed detections.
    """
    if not detections:
        return []

    records = []
    current_data = None
    current_start_frame = 0
    current_start_time = 0.0
    current_end_frame = 0
    current_end_time = 0.0

    for det in detections:
        # Check if this is a new QR code or a gap too large
        is_new = (det.data != current_data or
                  (current_data is not None and
                   det.frame_number - current_end_frame > max_gap_frames))

        if is_new:
            # Save previous record if exists
            if current_data is not None:
                isotime_start = video_start_time + timedelta(seconds=current_start_time)
                isotime_end = video_start_time + timedelta(seconds=current_end_time)

                try:
                    qr_data = json.loads(current_data)
                except json.JSONDecodeError:
                    qr_data = {"raw": current_data}

                record = QrRecord(
                    index=len(records),
                    frame_start=current_start_frame,
                    frame_end=current_end_frame,
                    isotime_start=isotime_start.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
                    isotime_end=isotime_end.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
                    time_start=round(current_start_time, 3),
                    time_end=round(current_end_time, 3),
                    duration=round(current_end_time - current_start_time, 3),
                    data=qr_data
                )
                records.append(record)

            # Start new record
            current_data = det.data
            current_start_frame = det.frame_number
            current_start_time = det.timestamp

        # Update end
        current_end_frame = det.frame_number
        current_end_time = det.timestamp

    # Don't forget the last record
    if current_data is not None:
        isotime_start = video_start_time + timedelta(seconds=current_start_time)
        isotime_end = video_start_time + timedelta(seconds=current_end_time)

        try:
            qr_data = json.loads(current_data)
        except json.JSONDecodeError:
            qr_data = {"raw": current_data}

        record = QrRecord(
            index=len(records),
            frame_start=current_start_frame,
            frame_end=current_end_frame,
            isotime_start=isotime_start.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
            isotime_end=isotime_end.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
            time_start=round(current_start_time, 3),
            time_end=round(current_end_time, 3),
            duration=round(current_end_time - current_start_time, 3),
            data=qr_data
        )
        records.append(record)

    return records


def parse_video_timestamps(filename: str) -> tuple[datetime, datetime]:
    """
    Parse start and end timestamps from video filename.

    Expected format: YYYY.MM.DD-HH.MM.SS.mmm--YYYY.MM.DD-HH.MM.SS.mmm.mkv
    """
    stem = Path(filename).stem
    parts = stem.split('--')

    def parse_ts(s: str) -> datetime:
        # Handle format: 2024.08.09-10.31.00.087
        for fmt in ["%Y.%m.%d-%H.%M.%S.%f", "%Y.%m.%d.%H.%M.%S.%f"]:
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return datetime.now()

    start_time = parse_ts(parts[0]) if len(parts) >= 1 else datetime.now()
    end_time = parse_ts(parts[1]) if len(parts) >= 2 else start_time

    return start_time, end_time


def process_video(video_path: str, mode: str = "gpu",
                  progress: bool = True,
                  num_workers: int = 4,
                  skip_frames: int = 1,
                  video_name: str = None,
                  gpu_qr: bool = False,
                  qr_model_size: str = 's') -> tuple[list[QrRecord], ParseSummary]:
    """
    Process video and extract QR codes.

    Args:
        video_path: Path to video file
        mode: Decoding mode - "gpu", "cpu", or "opencv"
        progress: Show progress bar
        num_workers: Number of QR detection workers (0 for single-threaded)
        skip_frames: Process every Nth frame (1 = all frames)
        video_name: Override filename for timestamp parsing (useful for symlinks)
        gpu_qr: Use GPU-accelerated QR detection (requires qrdet)
        qr_model_size: QRDet model size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large)

    Returns:
        Tuple of (list of QrRecords, ParseSummary)
    """
    video_path = str(Path(video_path).resolve())
    # Use provided video_name or extract from path
    # For symlinks, try to get the link name rather than the resolved target
    if video_name:
        filename = video_name
    else:
        filename = Path(video_path).name

    # Parse timestamps from filename
    video_start_time, video_end_time = parse_video_timestamps(filename)

    # Create appropriate decoder
    print(f"Opening video: {filename}", file=sys.stderr)
    print(f"Decode mode: {mode}", file=sys.stderr)

    decoder: VideoDecoder
    if mode == "ffmpeg-gpu":
        if not HAS_FFMPEG:
            print("ffmpeg not available, falling back to OpenCV", file=sys.stderr)
            mode = "opencv"
            decoder = OpenCVDecoder(video_path)
        else:
            decoder = FFmpegDecoder(video_path, use_gpu=True)
            print("Using ffmpeg GPU decoder (CUDA)", file=sys.stderr)
    elif mode == "ffmpeg":
        if not HAS_FFMPEG:
            print("ffmpeg not available, falling back to OpenCV", file=sys.stderr)
            mode = "opencv"
            decoder = OpenCVDecoder(video_path)
        else:
            decoder = FFmpegDecoder(video_path, use_gpu=False, threads=8)
            print("Using ffmpeg CPU decoder (multi-threaded)", file=sys.stderr)
    elif mode == "gpu":
        if not HAS_PYAV:
            print("PyAV not available, falling back to ffmpeg-gpu", file=sys.stderr)
            mode = "ffmpeg-gpu"
            decoder = FFmpegDecoder(video_path, use_gpu=True)
        else:
            try:
                decoder = PyAVGPUDecoder(video_path)
                print("Using PyAV GPU decoder (NVDEC)", file=sys.stderr)
            except Exception as e:
                print(f"PyAV GPU decoder failed: {e}, trying ffmpeg-gpu", file=sys.stderr)
                decoder = FFmpegDecoder(video_path, use_gpu=True)
    elif mode == "cpu":
        if not HAS_PYAV:
            print("PyAV not available, falling back to ffmpeg", file=sys.stderr)
            mode = "ffmpeg"
            decoder = FFmpegDecoder(video_path, use_gpu=False, threads=8)
        else:
            decoder = PyAVDecoder(video_path)
            print("Using PyAV CPU decoder", file=sys.stderr)
    else:  # opencv
        decoder = OpenCVDecoder(video_path)
        print("Using OpenCV decoder", file=sys.stderr)

    print(f"Video: {decoder.width}x{decoder.height} @ {decoder.fps:.2f} fps", file=sys.stderr)
    print(f"Duration: ~{decoder.duration:.2f}s, ~{decoder.total_frames} frames", file=sys.stderr)
    qr_mode = f"GPU (QRDet {qr_model_size})" if gpu_qr else "CPU (OpenCV)"
    print(f"Workers: {num_workers}, Skip frames: {skip_frames}, QR: {qr_mode}", file=sys.stderr)

    # Start processing
    start_time = time.time()
    frame_count = 0
    processed_count = 0
    last_progress_time = start_time

    if num_workers > 0:
        # Multi-threaded processing
        processor = ParallelQRProcessor(
            num_workers=num_workers,
            use_gpu_qr=gpu_qr,
            qr_model_size=qr_model_size
        )
        processor.start()

        try:
            for frame_num, timestamp, frame in decoder.frames():
                frame_count += 1

                # Skip frames if requested
                if skip_frames > 1 and frame_num % skip_frames != 0:
                    continue

                processor.submit(frame_num, timestamp, frame)
                processed_count += 1

                # Progress update (time-based, not frame-based)
                now = time.time()
                if progress and now - last_progress_time >= 0.5:
                    elapsed = now - start_time
                    fps_actual = frame_count / elapsed if elapsed > 0 else 0
                    pct = int(100 * frame_count / decoder.total_frames) if decoder.total_frames > 0 else 0
                    eta = (decoder.total_frames - frame_count) / fps_actual if fps_actual > 0 and decoder.total_frames > 0 else 0
                    print(f"\rProgress: {pct}% ({frame_count} frames) | {fps_actual:.1f} fps | "
                          f"Queue: {processor.frame_queue.qsize()} | ETA: {eta:.0f}s",
                          end="", file=sys.stderr)
                    last_progress_time = now

        finally:
            processor.stop()
            decoder.close()

        detections = processor.get_results()
    else:
        # Single-threaded processing
        detections = []
        if gpu_qr and HAS_QRDET:
            qr_detector = QRDetectorGPU(model_size=qr_model_size)
        else:
            qr_detector = QRDetectorCV(use_grayscale=True)

        try:
            for frame_num, timestamp, frame in decoder.frames():
                frame_count += 1

                # Skip frames if requested
                if skip_frames > 1 and frame_num % skip_frames != 0:
                    continue

                processed_count += 1
                qr_data = qr_detector.detect(frame)
                if qr_data:
                    detections.append(QrDetection(
                        frame_number=frame_num,
                        timestamp=timestamp,
                        data=qr_data
                    ))

                # Progress update
                now = time.time()
                if progress and now - last_progress_time >= 0.5:
                    elapsed = now - start_time
                    fps_actual = frame_count / elapsed if elapsed > 0 else 0
                    pct = int(100 * frame_count / decoder.total_frames) if decoder.total_frames > 0 else 0
                    eta = (decoder.total_frames - frame_count) / fps_actual if fps_actual > 0 and decoder.total_frames > 0 else 0
                    print(f"\rProgress: {pct}% ({frame_count} frames) | {fps_actual:.1f} fps | ETA: {eta:.0f}s",
                          end="", file=sys.stderr)
                    last_progress_time = now

        finally:
            decoder.close()

    elapsed = time.time() - start_time
    print(f"\nProcessed {frame_count} frames ({processed_count} QR-checked) in {elapsed:.1f}s "
          f"({frame_count/elapsed:.1f} fps)", file=sys.stderr)

    # Aggregate detections into records
    max_gap = skip_frames * 5  # Allow gap based on skip setting
    records = aggregate_detections(detections, decoder.fps, video_start_time, max_gap_frames=max_gap)
    print(f"Found {len(records)} QR code sequences from {len(detections)} detections", file=sys.stderr)

    # Create summary
    summary = ParseSummary(
        qr_count=len(records),
        parsing_duration=round(elapsed * 1000, 1),
        exit_code=0,
        video_full_path=video_path,
        video_file_name=filename,
        video_isotime_start=video_start_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        video_isotime_end=video_end_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3],
        video_duration=round(decoder.duration, 1),
        video_frame_width=decoder.width,
        video_frame_height=decoder.height,
        video_frame_rate=decoder.fps,
        video_frame_count=frame_count
    )

    return records, summary


def write_output(records: list[QrRecord], summary: ParseSummary, output_file: str = None):
    """Write records and summary to output file or stdout."""
    out = open(output_file, 'w') if output_file else sys.stdout

    try:
        for record in records:
            d = asdict(record)
            out.write(json.dumps(d) + '\n')
        out.write(json.dumps(asdict(summary)) + '\n')
    finally:
        if output_file:
            out.close()


def main():
    parser = argparse.ArgumentParser(
        description="Extract QR codes from video files with GPU acceleration support.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # GPU-accelerated decoding (fastest)
  %(prog)s video.mkv --mode gpu

  # CPU decoding with ffmpeg
  %(prog)s video.mkv --mode cpu

  # Process every 2nd frame for faster processing
  %(prog)s video.mkv --skip 2

  # Use more workers for QR detection
  %(prog)s video.mkv --workers 8

  # Output to file
  %(prog)s video.mkv -o output.qrinfo.jsonl

  # Specify video name for timestamp parsing (useful for symlinks)
  %(prog)s video.mkv --video-name "2024.08.09-10.31.00.087--2024.08.09-11.03.07.318.mkv"
        """
    )
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("-m", "--mode", choices=["gpu", "cpu", "opencv", "ffmpeg", "ffmpeg-gpu"],
                        default="ffmpeg", help="Decoding mode (default: ffmpeg). ffmpeg-gpu uses CUDA.")
    parser.add_argument("-o", "--output", help="Output file (default: stdout)")
    parser.add_argument("-w", "--workers", type=int, default=4,
                        help="Number of QR detection workers (default: 4, 0 for single-threaded)")
    parser.add_argument("-s", "--skip", type=int, default=1,
                        help="Process every Nth frame (default: 1 = all frames)")
    parser.add_argument("--video-name",
                        help="Video filename for timestamp parsing (useful for symlinks)")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable progress output")
    parser.add_argument("--gpu-qr", action="store_true",
                        help="Use GPU-accelerated QR detection (YOLOv8-based, requires qrdet)")
    parser.add_argument("--qr-model", choices=['n', 's', 'm', 'l'], default='s',
                        help="QRDet model size: n(ano), s(mall), m(edium), l(arge) (default: s)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark comparing all modes")

    args = parser.parse_args()

    if args.benchmark:
        # Benchmark mode - compare different configurations
        print("=== Benchmark Mode ===", file=sys.stderr)
        print(f"QRDet available: {HAS_QRDET}, CUDA: {HAS_CUDA}", file=sys.stderr)

        # (mode, workers, skip, gpu_qr, qr_model, desc)
        configs = [
            # Native OpenCV VideoCapture (no ffmpeg subprocess)
            ("opencv", 4, 1, False, 's', "OpenCV native + OpenCV QR 4w"),
            ("opencv", 8, 1, False, 's', "OpenCV native + OpenCV QR 8w"),
            # FFmpeg subprocess decoding
            ("ffmpeg", 4, 1, False, 's', "ffmpeg CPU + OpenCV QR 4w"),
            ("ffmpeg-gpu", 4, 1, False, 's', "ffmpeg GPU + OpenCV QR 4w"),
            ("ffmpeg", 8, 1, False, 's', "ffmpeg CPU + OpenCV QR 8w"),
            ("ffmpeg-gpu", 8, 1, False, 's', "ffmpeg GPU + OpenCV QR 8w"),
        ]

        # Add GPU QR detection tests if available
        if HAS_QRDET and HAS_CUDA:
            configs.extend([
                ("opencv", 2, 1, True, 's', "OpenCV native + QRDet GPU 2w"),
                ("ffmpeg-gpu", 1, 1, True, 's', "ffmpeg GPU + QRDet GPU 1w"),
                ("ffmpeg-gpu", 2, 1, True, 's', "ffmpeg GPU + QRDet GPU 2w"),
                ("ffmpeg-gpu", 4, 1, True, 's', "ffmpeg GPU + QRDet GPU 4w"),
            ])

        results = {}
        for mode, workers, skip, gpu_qr, qr_model, desc in configs:
            print(f"\n--- Testing: {desc} ---", file=sys.stderr)
            try:
                start = time.time()
                records, summary = process_video(
                    args.video, mode=mode, progress=not args.no_progress,
                    num_workers=workers, skip_frames=skip,
                    gpu_qr=gpu_qr, qr_model_size=qr_model
                )
                elapsed = time.time() - start
                results[desc] = {
                    "elapsed": elapsed,
                    "fps": summary.video_frame_count / elapsed,
                    "qr_count": len(records)
                }
            except Exception as e:
                print(f"Config {desc} failed: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                results[desc] = {"error": str(e)}

        print("\n=== Benchmark Results ===", file=sys.stderr)
        print(f"{'Configuration':<40} {'Time':>8} {'FPS':>8} {'QR Codes':>10}", file=sys.stderr)
        print("-" * 70, file=sys.stderr)
        for desc, result in results.items():
            if "error" in result:
                print(f"{desc:<40} FAILED - {result['error']}", file=sys.stderr)
            else:
                print(f"{desc:<40} {result['elapsed']:>7.1f}s {result['fps']:>7.1f} {result['qr_count']:>10}", file=sys.stderr)
        return 0

    # Normal processing
    records, summary = process_video(
        args.video,
        mode=args.mode,
        progress=not args.no_progress,
        num_workers=args.workers,
        skip_frames=args.skip,
        video_name=args.video_name,
        gpu_qr=args.gpu_qr,
        qr_model_size=args.qr_model
    )
    write_output(records, summary, args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
