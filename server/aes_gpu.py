"""AES-128 known-plaintext key search on the NVIDIA GPU (CuPy RawKernel).

The attacker knows the first 16 bytes of one AES-GCM message. In GCM the first
keystream block is AES_K(IV || 00000002), so a candidate key K is correct when
AES_K(IV || 00000002) XOR C[0:16] == P[0:16].

Only the low `bits` bits of the key are unknown (the demo's deliberately small
key space); the attacker scans 0 .. 2^bits - 1.
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys
import time

import numpy as np


def _preload_cuda_libs():
    """Ensure pip-installed NVIDIA CUDA runtime & NVRTC libs are visible to CuPy."""
    roots = [p for p in sys.path if p and os.path.isdir(os.path.join(p, "nvidia"))]
    for root in roots:
        for sub, pat in (
            ("nvidia/cuda_runtime/lib", "libcudart.so*"),
            ("nvidia/cuda_nvrtc/lib", "libnvrtc-builtins.so*"),
            ("nvidia/cuda_nvrtc/lib", "libnvrtc.so*"),
        ):
            for path in sorted(glob.glob(os.path.join(root, sub, pat))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


_preload_cuda_libs()

try:
    import cupy as cp
except Exception:  # pragma: no cover - GPU optional
    cp = None

SBOX = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
]


def _te0() -> list[int]:
    def xt(b: int) -> int:
        b <<= 1
        return (b ^ 0x11B) & 0xFF if b & 0x100 else b

    out = []
    for s in SBOX:
        s2 = xt(s)
        s3 = s2 ^ s
        out.append((s2 << 24) | (s << 16) | (s << 8) | s3)
    return out


_KERNEL_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 rotr8(u32 x) { return (x >> 8) | (x << 24); }

extern "C" __global__ void aes128_search(
    const u32* __restrict__ g_te0, const unsigned char* __restrict__ g_sbox,
    const u32* __restrict__ blk,      // 4 words: counter block (IV||00000002), big-endian
    const u32* __restrict__ target,   // 4 words: C[0:16] XOR P[0:16], big-endian
    const u32* __restrict__ base,     // 4 words: known key bits (low bits zero)
    u64 start, u64 count, unsigned long long* found)
{
    __shared__ u32 T0[256], T1[256], T2[256], T3[256];
    __shared__ unsigned char S[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        u32 t = g_te0[i];
        T0[i] = t; T1[i] = rotr8(t); T2[i] = rotr8(rotr8(t)); T3[i] = rotr8(rotr8(rotr8(t)));
        S[i] = g_sbox[i];
    }
    __syncthreads();

    const u32 RC[10] = {0x01000000u,0x02000000u,0x04000000u,0x08000000u,0x10000000u,
                        0x20000000u,0x40000000u,0x80000000u,0x1b000000u,0x36000000u};
    u64 stride = (u64)blockDim.x * gridDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (*found != 0xFFFFFFFFFFFFFFFFull) return;
        u64 idx = start + i;
        u32 k0 = base[0], k1 = base[1];
        u32 k2 = base[2] | (u32)(idx >> 32), k3 = base[3] | (u32)idx;

        u32 s0 = blk[0] ^ k0, s1 = blk[1] ^ k1, s2 = blk[2] ^ k2, s3 = blk[3] ^ k3;
        #pragma unroll
        for (int r = 0; r < 10; r++) {
            u32 t = k3;
            t = ((u32)S[(t >> 16) & 0xff] << 24) | ((u32)S[(t >> 8) & 0xff] << 16) |
                ((u32)S[t & 0xff] << 8) | (u32)S[t >> 24];
            k0 ^= t ^ RC[r]; k1 ^= k0; k2 ^= k1; k3 ^= k2;
            u32 n0, n1, n2, n3;
            if (r < 9) {
                n0 = T0[s0 >> 24] ^ T1[(s1 >> 16) & 0xff] ^ T2[(s2 >> 8) & 0xff] ^ T3[s3 & 0xff] ^ k0;
                n1 = T0[s1 >> 24] ^ T1[(s2 >> 16) & 0xff] ^ T2[(s3 >> 8) & 0xff] ^ T3[s0 & 0xff] ^ k1;
                n2 = T0[s2 >> 24] ^ T1[(s3 >> 16) & 0xff] ^ T2[(s0 >> 8) & 0xff] ^ T3[s1 & 0xff] ^ k2;
                n3 = T0[s3 >> 24] ^ T1[(s0 >> 16) & 0xff] ^ T2[(s1 >> 8) & 0xff] ^ T3[s2 & 0xff] ^ k3;
            } else {
                n0 = ((u32)S[s0 >> 24] << 24 | (u32)S[(s1 >> 16) & 0xff] << 16 | (u32)S[(s2 >> 8) & 0xff] << 8 | S[s3 & 0xff]) ^ k0;
                n1 = ((u32)S[s1 >> 24] << 24 | (u32)S[(s2 >> 16) & 0xff] << 16 | (u32)S[(s3 >> 8) & 0xff] << 8 | S[s0 & 0xff]) ^ k1;
                n2 = ((u32)S[s2 >> 24] << 24 | (u32)S[(s3 >> 16) & 0xff] << 16 | (u32)S[(s0 >> 8) & 0xff] << 8 | S[s1 & 0xff]) ^ k2;
                n3 = ((u32)S[s3 >> 24] << 24 | (u32)S[(s0 >> 16) & 0xff] << 16 | (u32)S[(s1 >> 8) & 0xff] << 8 | S[s2 & 0xff]) ^ k3;
            }
            s0 = n0; s1 = n1; s2 = n2; s3 = n3;
        }
        if (s0 == target[0] && s1 == target[1] && s2 == target[2] && s3 == target[3])
            atomicMin(found, idx);
    }
}
"""

_kernel = None
_te0_gpu = None
_sbox_gpu = None


def available() -> bool:
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def device_name() -> str:
    if not available():
        return "CPU only"
    return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()


def _words(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=">u4").astype(np.uint32)


def _setup():
    global _kernel, _te0_gpu, _sbox_gpu
    if _kernel is None:
        _kernel = cp.RawKernel(_KERNEL_SRC, "aes128_search")
        _te0_gpu = cp.asarray(np.array(_te0(), dtype=np.uint32))
        _sbox_gpu = cp.asarray(np.array(SBOX, dtype=np.uint8))


def search(iv: bytes, c16: bytes, p16: bytes, base_key: bytes, bits: int,
           progress=None, should_stop=None, chunk: int = 1 << 30,
           start: int = 0, limit: int | None = None):
    """Scan the 2^bits key space. Returns (key or None, tried, seconds).

    `start` and `limit` bound the scan to one candidate range; this lets a
    persistent worker process chew through a huge space in chunks.
    """
    _setup()
    ctr = iv + b"\x00\x00\x00\x02"
    target = bytes(a ^ b for a, b in zip(c16, p16))
    d_blk = cp.asarray(_words(ctr))
    d_tgt = cp.asarray(_words(target))
    d_base = cp.asarray(_words(base_key))
    found = cp.full(1, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
    total = 1 << bits
    scan_total = total - start
    if limit is not None:
        scan_total = min(scan_total, limit)
    threads, blocks = 256, 128 * 16 * 4
    t0 = time.perf_counter()
    scanned = 0
    while scanned < scan_total:
        current = start + scanned
        n = min(chunk, scan_total - scanned)
        _kernel((blocks,), (threads,),
                (_te0_gpu, _sbox_gpu, d_blk, d_tgt, d_base,
                 np.uint64(current), np.uint64(n), found))
        cp.cuda.Stream.null.synchronize()
        scanned += n
        f = int(found.get()[0])
        elapsed = time.perf_counter() - t0
        if progress:
            progress(start + scanned, total, elapsed)
        if f != 0xFFFFFFFFFFFFFFFF:
            key = bytearray(base_key)
            key[8:16] = (int.from_bytes(key[8:16], "big") | f).to_bytes(8, "big")
            return bytes(key), f - start + 1, elapsed
        if should_stop and should_stop():
            break
    return None, scanned, time.perf_counter() - t0


_KERNEL256_SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 rotr8b(u32 x) { return (x >> 8) | (x << 24); }

extern "C" __global__ void aes256_search(
    const u32* __restrict__ g_te0, const unsigned char* __restrict__ g_sbox,
    const u32* __restrict__ blk, const u32* __restrict__ target,
    const u32* __restrict__ base, u64 start, u64 count, unsigned long long* found)
{
    __shared__ u32 T0[256], T1[256], T2[256], T3[256];
    __shared__ unsigned char S[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        u32 t = g_te0[i];
        T0[i] = t; T1[i] = rotr8b(t); T2[i] = rotr8b(rotr8b(t)); T3[i] = rotr8b(rotr8b(rotr8b(t)));
        S[i] = g_sbox[i];
    }
    __syncthreads();
    const u32 RC[7] = {0x01000000u,0x02000000u,0x04000000u,0x08000000u,0x10000000u,0x20000000u,0x40000000u};
    u64 stride = (u64)blockDim.x * gridDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        if (*found != 0xFFFFFFFFFFFFFFFFull) return;
        u64 idx = start + i;
        u32 rk[60];
        for (int j = 0; j < 8; j++) rk[j] = base[j];
        rk[6] |= (u32)(idx >> 32); rk[7] |= (u32)idx;
        for (int j = 8; j < 60; j++) {
            u32 t = rk[j-1];
            if (j % 8 == 0) {
                t = ((u32)S[(t >> 16) & 0xff] << 24) | ((u32)S[(t >> 8) & 0xff] << 16) |
                    ((u32)S[t & 0xff] << 8) | (u32)S[t >> 24];
                t ^= RC[j/8 - 1];
            } else if (j % 8 == 4) {
                t = ((u32)S[t >> 24] << 24) | ((u32)S[(t >> 16) & 0xff] << 16) |
                    ((u32)S[(t >> 8) & 0xff] << 8) | (u32)S[t & 0xff];
            }
            rk[j] = rk[j-8] ^ t;
        }
        u32 s0 = blk[0] ^ rk[0], s1 = blk[1] ^ rk[1], s2 = blk[2] ^ rk[2], s3 = blk[3] ^ rk[3];
        #pragma unroll
        for (int r = 1; r < 14; r++) {
            u32 n0 = T0[s0 >> 24] ^ T1[(s1 >> 16) & 0xff] ^ T2[(s2 >> 8) & 0xff] ^ T3[s3 & 0xff] ^ rk[4*r];
            u32 n1 = T0[s1 >> 24] ^ T1[(s2 >> 16) & 0xff] ^ T2[(s3 >> 8) & 0xff] ^ T3[s0 & 0xff] ^ rk[4*r+1];
            u32 n2 = T0[s2 >> 24] ^ T1[(s3 >> 16) & 0xff] ^ T2[(s0 >> 8) & 0xff] ^ T3[s1 & 0xff] ^ rk[4*r+2];
            u32 n3 = T0[s3 >> 24] ^ T1[(s0 >> 16) & 0xff] ^ T2[(s1 >> 8) & 0xff] ^ T3[s2 & 0xff] ^ rk[4*r+3];
            s0 = n0; s1 = n1; s2 = n2; s3 = n3;
        }
        u32 n0 = ((u32)S[s0 >> 24] << 24 | (u32)S[(s1 >> 16) & 0xff] << 16 | (u32)S[(s2 >> 8) & 0xff] << 8 | S[s3 & 0xff]) ^ rk[56];
        u32 n1 = ((u32)S[s1 >> 24] << 24 | (u32)S[(s2 >> 16) & 0xff] << 16 | (u32)S[(s3 >> 8) & 0xff] << 8 | S[s0 & 0xff]) ^ rk[57];
        u32 n2 = ((u32)S[s2 >> 24] << 24 | (u32)S[(s3 >> 16) & 0xff] << 16 | (u32)S[(s0 >> 8) & 0xff] << 8 | S[s1 & 0xff]) ^ rk[58];
        u32 n3 = ((u32)S[s3 >> 24] << 24 | (u32)S[(s0 >> 16) & 0xff] << 16 | (u32)S[(s1 >> 8) & 0xff] << 8 | S[s2 & 0xff]) ^ rk[59];
        if (n0 == target[0] && n1 == target[1] && n2 == target[2] && n3 == target[3])
            atomicMin(found, idx);
    }
}
"""

_kernel256 = None


def _setup256():
    global _kernel256
    _setup()
    if _kernel256 is None:
        _kernel256 = cp.RawKernel(_KERNEL256_SRC, "aes256_search")


def search256(iv: bytes, c16: bytes, p16: bytes, base_key: bytes, bits: int,
              progress=None, should_stop=None, chunk: int = 1 << 28,
              start: int = 0, limit: int | None = None):
    """AES-256 variant of search(); unknown bits are the low `bits` of the key."""
    _setup256()
    ctr = iv + b"\x00\x00\x00\x02"
    target = bytes(a ^ b for a, b in zip(c16, p16))
    d_blk = cp.asarray(_words(ctr))
    d_tgt = cp.asarray(_words(target))
    d_base = cp.asarray(_words(base_key))
    found = cp.full(1, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=cp.uint64)
    total = 1 << bits
    scan_total = total - start
    if limit is not None:
        scan_total = min(scan_total, limit)
    threads, blocks = 256, 128 * 16 * 4
    t0 = time.perf_counter()
    scanned = 0
    while scanned < scan_total:
        current = start + scanned
        n = min(chunk, scan_total - scanned)
        _kernel256((blocks,), (threads,),
                   (_te0_gpu, _sbox_gpu, d_blk, d_tgt, d_base,
                    np.uint64(current), np.uint64(n), found))
        cp.cuda.Stream.null.synchronize()
        scanned += n
        f = int(found.get()[0])
        elapsed = time.perf_counter() - t0
        if progress:
            progress(start + scanned, total, elapsed)
        if f != 0xFFFFFFFFFFFFFFFF:
            key = bytearray(base_key)
            key[24:32] = (int.from_bytes(key[24:32], "big") | f).to_bytes(8, "big")
            return bytes(key), f - start + 1, elapsed
        if should_stop and should_stop():
            break
    return None, scanned, time.perf_counter() - t0


def benchmark(seconds: float = 0.5) -> float:
    """Measured keys/second on this GPU (no match possible)."""
    _setup()
    n = 1 << 28
    search(bytes(12), bytes(16), b"\xff" * 16, bytes(16), 20)  # warm-up / JIT
    t0 = time.perf_counter()
    tried = 0
    while time.perf_counter() - t0 < seconds:
        _, t, _ = search(bytes(12), bytes(16), b"\xff" * 16, bytes(16), 28, chunk=n)
        tried += t
    return tried / (time.perf_counter() - t0)


if __name__ == "__main__":
    import os
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    bits = 32
    secret = int.from_bytes(os.urandom(8), "big") & ((1 << bits) - 1)
    key = bytes(8) + secret.to_bytes(8, "big")
    iv = os.urandom(12)
    pt = b'{"from":"jetson","text":"hi"}'
    ct = AESGCM(key).encrypt(iv, pt, None)
    k, tried, sec = search(iv, ct[:16], pt[:16], bytes(16), bits)
    print(f"found={k == key} tried={tried} sec={sec:.2f} rate={tried / max(sec, 1e-9):.2e}/s")
    print(f"device={device_name()} bench={benchmark(0.4):.2e} keys/s")
