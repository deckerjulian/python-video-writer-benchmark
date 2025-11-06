# python-video-writer-benchmark

A comprehensive benchmarking tool for evaluating different Python storage backends when writing high-throughput RGB video frames.

## 📋 Overview

This script benchmarks various storage formats and techniques for writing 300 RGB frames (1280×1204 pixels) to disk. It compares write speeds, read speeds, file sizes, and potential framerates across different backends including NumPy, HDF5, Zarr, TIFF, video formats, and custom binary formats.

**Key Features:**
- 🚀 Tests 13+ different storage backends
- 📊 Compares write/read performance and file sizes
- 🧵 Includes threaded and multiprocessing optimizations
- 💾 Memory-efficient: generates frames on-the-fly
- 🔄 Deterministic frame generation for reproducible benchmarks

## 🎯 Use Cases

- Finding the fastest storage method for high-speed camera data
- Evaluating compression trade-offs for video storage
- Comparing sequential vs. parallel writing approaches
- Benchmarking different file formats for scientific imaging

## 🛠️ Installation

### Basic Installation (NumPy only)
```bash
pip install numpy
```

### Full Installation (all backends)
```bash
pip install -r requirements.txt
```

### Manual Installation
Choose only the backends you need:
```bash
# Core (required)
pip install numpy

# HDF5 support
pip install h5py

# Zarr support (cloud-optimized arrays)
pip install zarr

# TIFF multipage support
pip install tifffile

# Video encoding (MP4)
pip install imageio imageio-ffmpeg

# LMDB (Lightning Memory-Mapped Database)
pip install lmdb
```

## 🚀 Usage

Simply run the script:
```bash
python main.py
```

The script will:
1. Test each available backend (skips if dependencies are missing)
2. Write 300 frames to disk using each method
3. Measure write time, file size, and read time
4. Display results sorted by potential framerate
5. Clean up temporary files automatically

## 📊 Tested Backends

| Backend | Description | Compression | Threading |
|---------|-------------|-------------|-----------|
| **npy_full** | NumPy `.npy` format (full array) | No | No |
| **memmap** | NumPy memory-mapped files | No | No |
| **memmap_threaded** | Memory-mapped with async writes | No | Yes |
| **npz_compressed** | Compressed NumPy archive | Yes (ZIP) | No |
| **npz_compressed_mp** | Compressed NPZ with multiprocessing | Yes (ZIP) | Yes |
| **binary_simple** | Custom binary format | No | No |
| **binary_threaded** | Custom binary with async writes | No | Yes |
| **h5_none** | HDF5 (uncompressed) | No | No |
| **h5_gzip** | HDF5 (gzip compression) | Yes (gzip) | No |
| **zarr_none** | Zarr (uncompressed) | No | No |
| **tifffile** | Multi-page TIFF | No | No |
| **mp4** | Video encoding (lossy) | Yes (H.264) | No |
| **lmdb** | Lightning Memory-Mapped Database | No | No |

## 📈 Example Output

```
--- binary_threaded -> images.bin ---
size=1396.88 MB, write_time=2.34s, read_time=0.01s, potential_fps=128.2

================================================================================
SUMMARY - Potential Framerates:
================================================================================
Method               FPS        Write Time    File Size    
--------------------------------------------------------------------------------
binary_threaded       128.2      2.34s          1396.88 MB
memmap_threaded       115.4      2.60s          1396.88 MB
binary_simple         108.7      2.76s          1396.88 MB
memmap                 95.3      3.15s          1396.88 MB
...
```

## 🔧 Customization

You can modify the benchmark parameters in the script:

```python
N_FRAMES = 300      # Number of frames to write
H = 1204            # Frame height
W = 1280            # Frame width
C = 3               # Channels (RGB)
DTYPE = np.uint8    # Data type
```

## 🧪 Custom Binary Format

The script includes two custom binary formats optimized for high-speed sequential writes:

**Format Structure:**
```
[Header (22 bytes)] [dtype_name (variable)] [frame_bytes]
```

**Header Layout (little-endian):**
- Timestamp (8 bytes, uint64)
- Height (4 bytes, uint32)
- Width (4 bytes, uint32)
- Channels (4 bytes, uint32)
- Dtype length (2 bytes, uint16)

The threaded version uses an async writer thread with a queue for non-blocking writes.

## ⚡ Performance Tips

1. **For maximum speed**: Use `binary_threaded` or `memmap_threaded`
2. **For compression**: Use `npz_compressed_mp` or `h5_gzip`
3. **For portability**: Use `h5_none` (HDF5 is widely supported)
4. **For video playback**: Use `mp4` (but note it's lossy)
5. **For cloud storage**: Use `zarr_none` (cloud-optimized)

## 🔬 Technical Details

- **Memory Efficiency**: Frames are generated on-the-fly using deterministic patterns, avoiding the need to hold all frames in memory
- **Deterministic Generation**: Each frame is generated using a mathematical pattern based on frame index, ensuring reproducible results
- **Thread Safety**: Threaded implementations use proper locking and queue mechanisms
- **Cleanup**: All temporary files are automatically deleted after benchmarking

## 📝 License

This is a benchmarking script - feel free to use and modify as needed.

## 🤝 Contributing

Suggestions for additional backends or optimizations are welcome!

## ⚠️ Notes

- Some backends (MP4) use lossy compression and may not preserve exact pixel values
- LMDB requires sufficient map_size (default: 2GB) - adjust if needed
- Zarr v3 support is included with automatic fallback to v2 API
- File sizes vary significantly between uncompressed (~1.4GB) and compressed (~50-200MB) formats

## 🔍 Requirements

- Python 3.6+
- NumPy (required)
- Optional: h5py, zarr, tifffile, imageio, imageio-ffmpeg, lmdb

## 📧 Support

If you encounter issues with specific backends, ensure the required dependencies are installed and compatible with your Python version.
