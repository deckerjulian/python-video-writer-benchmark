#!/usr/bin/env python3
"""
Benchmark script: writes 300 RGB frames (1280x1204) with different backends
Required libs (optional): numpy, h5py, tifffile, zarr, numcodecs, imageio, lmdb, cv2
The script generates deterministic frames on-the-fly to keep RAM usage low.
"""
import os
import time
import numpy as np
import struct
import threading
import queue
import multiprocessing as mp
from multiprocessing import Pool

N_FRAMES = 300
H = 1204
W = 1280
C = 3
DTYPE = np.uint8

def frame(i):
    # Deterministic pattern (no random RAM load)
    y = np.arange(H, dtype=np.uint16).reshape(H,1)
    x = np.arange(W, dtype=np.uint16).reshape(1,W)
    r = ((y + i) % 256).astype(np.uint8)
    g = ((x + i) % 256).astype(np.uint8)
    b = ((y + x + i) % 256).astype(np.uint8)
    return np.dstack((r.repeat(W,axis=1), g.repeat(H,axis=0), b))

def measure(func):
    t0 = time.time()
    res = func()
    t1 = time.time()
    return res, t1 - t0

def size_bytes(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    elif os.path.isdir(path):
        # for directories (zarr/LMDB) sum files
        total = 0
        for root, dirs, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
        return total
    return 0

# 1) np.save of full array (requires building full array in memory)
def test_npy_full(out="images.npy"):
    def write():
        arr = np.empty((N_FRAMES,H,W,C), dtype=DTYPE)
        for i in range(N_FRAMES):
            arr[i] = frame(i)
        np.save(out, arr)
    def read():
        a = np.load(out, mmap_mode=None)
        # touch to emulate full read
        s = a[0].sum()
        return s
    return out, write, read

# 2) np.memmap frame-by-frame
def test_memmap(out="images_memmap.dat"):
    shape = (N_FRAMES,H,W,C)
    def write():
        mp = np.memmap(out, dtype=DTYPE, mode='w+', shape=shape)
        for i in range(N_FRAMES):
            mp[i] = frame(i)
        mp.flush()
    def read():
        mpr = np.memmap(out, dtype=DTYPE, mode='r', shape=shape)
        s = 0
        for i in range(N_FRAMES):
            s += int(mpr[i,0,0,0])
        return s
    return out, write, read

# 2b) np.memmap with threading
def test_memmap_threaded(out="images_memmap_threaded.dat"):
    shape = (N_FRAMES,H,W,C)
    def write():
        mp_file = np.memmap(out, dtype=DTYPE, mode='w+', shape=shape)
        write_queue = queue.Queue(maxsize=20)
        stop_flag = threading.Event()
        
        def writer_worker():
            while not stop_flag.is_set():
                try:
                    item = write_queue.get(timeout=1.0)
                    if item is None:
                        break
                    i, frm = item
                    mp_file[i] = frm
                    write_queue.task_done()
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Error in memmap writer thread: {e}")
        
        writer_thread = threading.Thread(target=writer_worker, daemon=True)
        writer_thread.start()
        
        for i in range(N_FRAMES):
            write_queue.put((i, frame(i)))
        
        write_queue.put(None)
        writer_thread.join(timeout=30)
        stop_flag.set()
        mp_file.flush()
        del mp_file
    
    def read():
        mpr = np.memmap(out, dtype=DTYPE, mode='r', shape=shape)
        s = 0
        for i in range(N_FRAMES):
            s += int(mpr[i,0,0,0])
        return s
    return out, write, read

# 3) np.savez_compressed (single large array; memory heavy)
def test_npz_compressed(out="images.npz"):
    def write():
        arr = np.empty((N_FRAMES,H,W,C), dtype=DTYPE)
        for i in range(N_FRAMES):
            arr[i] = frame(i)
        np.savez_compressed(out, images=arr)
    def read():
        with np.load(out) as d:
            a = d['images']
            s = int(a[0,0,0,0])
            return s
    return out, write, read

# 3b) np.savez_compressed with multiprocessing for frame generation
def _generate_frame_chunk(args):
    """Helper for multiprocessing frame generation"""
    start_idx, end_idx = args
    chunk = np.empty((end_idx - start_idx, H, W, C), dtype=DTYPE)
    for i in range(start_idx, end_idx):
        chunk[i - start_idx] = frame(i)
    return start_idx, chunk

def test_npz_compressed_multiprocess(out="images_mp.npz"):
    def write():
        num_processes = min(4, mp.cpu_count())
        chunk_size = N_FRAMES // num_processes
        chunks_args = [(i * chunk_size, min((i + 1) * chunk_size, N_FRAMES)) 
                       for i in range(num_processes)]
        
        # Use multiprocessing to generate frames in parallel
        with Pool(processes=num_processes) as pool:
            results = pool.map(_generate_frame_chunk, chunks_args)
        
        # Combine results
        arr = np.empty((N_FRAMES, H, W, C), dtype=DTYPE)
        for start_idx, chunk in results:
            end_idx = start_idx + len(chunk)
            arr[start_idx:end_idx] = chunk
        
        np.savez_compressed(out, images=arr)
    
    def read():
        with np.load(out) as d:
            a = d['images']
            s = int(a[0,0,0,0])
            return s
    return out, write, read

# 4) HDF5 (if available)
def test_h5(out="images.h5", compression=None):
    try:
        import h5py
    except:
        return None
    shape = (N_FRAMES,H,W,C)
    def write():
        with h5py.File(out, 'w') as f:
            dset = f.create_dataset('images', shape=shape, dtype=DTYPE,
                                    chunks=(1,H,W,C), compression=compression)
            for i in range(N_FRAMES):
                dset[i] = frame(i)
    def read():
        with h5py.File(out,'r') as f:
            d = f['images']
            s = int(d[0,0,0,0])
            return s
    return out, write, read

# 5) Zarr (if available)
def test_zarr(out="images.zarr", compressor=None):
    try:
        import zarr
    except:
        return None
    
    shape = (N_FRAMES,H,W,C)
    def write():
        # Handle zarr v3 API changes
        try:
            # Try Zarr v3 API (without compressor parameter)
            if compressor is None:
                z = zarr.open(out, mode='w', shape=shape, dtype=DTYPE, chunks=(1,H,W,C))
            else:
                # For v3, use codecs instead of compressor
                from zarr.codecs import GzipCodec
                z = zarr.open(out, mode='w', shape=shape, dtype=DTYPE, chunks=(1,H,W,C), 
                             codecs=[GzipCodec()])
        except TypeError:
            # Fallback to Zarr v2 API
            z = zarr.open(out, mode='w', shape=shape, dtype=DTYPE, chunks=(1,H,W,C), compressor=compressor)
        
        for i in range(N_FRAMES):
            z[i] = frame(i)
    
    def read():
        z2 = zarr.open(out, mode='r')
        s = int(z2[0,0,0,0])
        return s
    return out, write, read

# 6) TIFF multipage (tifffile)
def test_tiff(out="images.tif"):
    try:
        import tifffile
    except:
        return None
    def write():
        arr = np.empty((N_FRAMES,H,W,C), dtype=DTYPE)
        for i in range(N_FRAMES):
            arr[i] = frame(i)
        tifffile.imwrite(out, arr, photometric='rgb')
    def read():
        stack = tifffile.imread(out)
        s = int(stack[0,0,0,0])
        return s
    return out, write, read

# 7) MP4 (imageio/ffmpeg) - lossy video
def test_mp4(out="images.mp4"):
    try:
        import imageio
    except:
        return None
    def write():
        writer = imageio.get_writer(out, fps=1, codec='libx264', quality=8)
        for i in range(N_FRAMES):
            writer.append_data(frame(i))
        writer.close()
    def read():
        r = imageio.get_reader(out)
        f = r.get_data(0)
        return int(f[0,0,0])
    return out, write, read

# 9) Binary format with threading and queue (custom fast binary format)
def test_binary_threaded(out="images.bin"):
    """
    Custom binary format with async writer thread.
    Format: [header][dtype_name][frame_bytes] per frame
    Header: '<QIIIH' = timestamp_ns(8), height(4), width(4), channels(4), dtype_len(2)
    """
    def write():
        write_queue = queue.Queue(maxsize=10)
        lock = threading.Lock()
        stop_flag = threading.Event()
        
        def writer_worker(file_handle):
            pack_header = struct.pack
            while not stop_flag.is_set():
                try:
                    item = write_queue.get(timeout=1.0)
                    if item is None:
                        break
                    
                    timestamp_ns, frm = item
                    
                    # Extract frame metadata
                    height = int(frm.shape[0])
                    width = int(frm.shape[1])
                    channels = int(frm.shape[2]) if frm.ndim > 2 else 1
                    dtype_name = str(frm.dtype).encode('ascii')
                    dtype_len = len(dtype_name)
                    
                    # Convert frame to bytes
                    frame_bytes = frm.tobytes()
                    
                    # Prepare header: little-endian: uint64, uint32, uint32, uint32, uint16
                    header = pack_header('<QIIIH', timestamp_ns, height, width, channels, dtype_len)
                    
                    with lock:
                        file_handle.write(header)
                        file_handle.write(dtype_name)
                        file_handle.write(frame_bytes)
                        file_handle.flush()
                    
                    try:
                        write_queue.task_done()
                    except Exception:
                        pass
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Error in binary writer thread: {e}")
        
        # Write frames
        with open(out, 'wb') as f:
            writer_thread = threading.Thread(target=writer_worker, args=(f,), daemon=True)
            writer_thread.start()
            
            for i in range(N_FRAMES):
                timestamp_ns = time.time_ns()
                frm = frame(i)
                write_queue.put((timestamp_ns, frm))
            
            # Signal end
            write_queue.put(None)
            writer_thread.join(timeout=30)
            stop_flag.set()
    
    def read():
        unpack_header = struct.unpack
        with open(out, 'rb') as f:
            # Read first frame
            header_bytes = f.read(22)  # 8+4+4+4+2
            if len(header_bytes) < 22:
                return 0
            
            timestamp_ns, height, width, channels, dtype_len = unpack_header('<QIIIH', header_bytes)
            dtype_name = f.read(dtype_len).decode('ascii')
            
            frame_size = height * width * channels * np.dtype(dtype_name).itemsize
            frame_bytes = f.read(frame_size)
            
            arr = np.frombuffer(frame_bytes, dtype=dtype_name).reshape(height, width, channels)
            return int(arr[0, 0, 0])
    
    return out, write, read

# 10) Simple binary format without threading (for comparison)
def test_binary_simple(out="images_simple.bin"):
    """Simple binary format without threading for comparison"""
    def write():
        pack_header = struct.pack
        with open(out, 'wb') as f:
            for i in range(N_FRAMES):
                timestamp_ns = time.time_ns()
                frm = frame(i)
                
                height = int(frm.shape[0])
                width = int(frm.shape[1])
                channels = int(frm.shape[2]) if frm.ndim > 2 else 1
                dtype_name = str(frm.dtype).encode('ascii')
                dtype_len = len(dtype_name)
                
                frame_bytes = frm.tobytes()
                header = pack_header('<QIIIH', timestamp_ns, height, width, channels, dtype_len)
                
                f.write(header)
                f.write(dtype_name)
                f.write(frame_bytes)
            f.flush()
    
    def read():
        unpack_header = struct.unpack
        with open(out, 'rb') as f:
            header_bytes = f.read(22)
            if len(header_bytes) < 22:
                return 0
            
            timestamp_ns, height, width, channels, dtype_len = unpack_header('<QIIIH', header_bytes)
            dtype_name = f.read(dtype_len).decode('ascii')
            
            frame_size = height * width * channels * np.dtype(dtype_name).itemsize
            frame_bytes = f.read(frame_size)
            
            arr = np.frombuffer(frame_bytes, dtype=dtype_name).reshape(height, width, channels)
            return int(arr[0, 0, 0])
    
    return out, write, read

# 8) LMDB (frame per key)
def test_lmdb(out="images_lmdb"):
    try:
        import lmdb
    except:
        return None
    map_size = 2 * 1024**3  # 2GB (tune if needed)
    def write():
        env = lmdb.open(out, map_size=map_size)
        with env.begin(write=True) as txn:
            for i in range(N_FRAMES):
                key = f"f{i:06d}".encode()
                val = frame(i).tobytes()
                txn.put(key, val)
        env.close()
    def read():
        env2 = lmdb.open(out, readonly=True)
        with env2.begin() as txn:
            v = txn.get(b"f000000")
            env2.close()
            return int(v[0])
    return out, write, read

# Runner
def run_test(name, creator):
    if creator is None:
        print(f"{name}: SKIPPED (dependency missing)")
        return None
    result = creator()
    if result is None:
        print(f"{name}: SKIPPED (dependency missing)")
        return None
    out_path, writer, reader = result
    print(f"--- {name} -> {out_path} ---")
    # measure write time
    _, wt = measure(writer)
    # measure file size
    sz = size_bytes(out_path)
    # measure read
    _, rt = measure(lambda: reader())
    # calculate potential framerate
    fps = N_FRAMES / wt if wt > 0 else float('inf')
    print(f"size={sz/1024**2:.2f} MB, write_time={wt:.2f}s, read_time={rt:.2f}s, potential_fps={fps:.1f}")
    # cleanup for some outputs
    # don't auto-delete; user can inspect files
    return (name, out_path, sz, wt, rt, fps)

if __name__ == "__main__":
    tests = [
        ("npy_full", test_npy_full),
        ("memmap", test_memmap),
        ("memmap_threaded", test_memmap_threaded),
        ("npz_compressed", test_npz_compressed),
        ("npz_compressed_mp", test_npz_compressed_multiprocess),
        ("binary_simple", test_binary_simple),
        ("binary_threaded", test_binary_threaded),
        ("h5_none", lambda: test_h5(compression=None)),
        ("h5_gzip", lambda: test_h5(compression="gzip")),
        ("zarr_none", lambda: test_zarr(compressor=None)),
        ("tifffile", test_tiff),
        ("mp4", test_mp4),
        ("lmdb", test_lmdb),
    ]
    results = []
    for name, fn in tests:
        try:
            r = run_test(name, fn)
            results.append(r)
        except Exception as e:
            print(f"{name} FAILED: {e}")
    
    print("\n" + "="*80)
    print("SUMMARY - Potential Framerates:")
    print("="*80)
    valid_results = [r for r in results if r is not None]
    if valid_results:
        # Sort by fps descending
        sorted_results = sorted(valid_results, key=lambda x: x[5], reverse=True)
        print(f"{'Method':<20} {'FPS':<10} {'Write Time':<12} {'File Size':<12}")
        print("-"*80)
        for name, path, sz, wt, rt, fps in sorted_results:
            print(f"{name:<20} {fps:>8.1f}   {wt:>8.2f}s      {sz/1024**2:>8.2f} MB")
    
    print("\nDONE.")
    
    # Cleanup temporary files
    print("\n" + "="*80)
    print("CLEANUP - Deleting temporary files...")
    print("="*80)
    import shutil
    for name, path, sz, wt, rt, fps in valid_results:
        try:
            if os.path.isfile(path):
                os.remove(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)
        except Exception as e:
            print(f"✗ Error deleting {path}: {e}")
    print("Cleanup completed.")
