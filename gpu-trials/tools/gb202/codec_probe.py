#!/usr/bin/env python3
"""NVENC session open + NVDEC decoder caps via staged 580 userspace (ctypes, no nvcc)."""
from __future__ import annotations

import ctypes
import json
import sys

CUDA_SUCCESS = 0
NVENC_SUCCESS = 0

CUDA_VIDEO_CODEC_H264 = 4
CUDA_VIDEO_CODEC_HEVC = 8
CUDA_VIDEO_CODEC_AV1 = 11
CUDA_VIDEO_CHROMA_420 = 1

GUID_H264 = (0x6BC82762, 0x4E63, 0x4CA4, (0xAA, 0x85, 0x1E, 0x50, 0xF3, 0x21, 0xF6, 0xBF))
GUID_HEVC = (0x790CDC88, 0x4522, 0x4D7B, (0x94, 0x25, 0xBD, 0xA9, 0x97, 0x5F, 0x76, 0x03))


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_uint8 * 8),
    ]

    @staticmethod
    def from_tuple(t) -> "GUID":
        g = GUID()
        g.Data1, g.Data2, g.Data3 = t[0], t[1], t[2]
        for i, b in enumerate(t[3]):
            g.Data4[i] = b
        return g


class CUVIDDECODECAPS(ctypes.Structure):
    _fields_ = [
        ("eCodecType", ctypes.c_int),
        ("eChromaFormat", ctypes.c_int),
        ("nBitDepthMinus8", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32 * 3),
        ("bIsSupported", ctypes.c_uint8),
        ("nNumNVDECs", ctypes.c_uint8),
        ("nOutputFormatMask", ctypes.c_uint16),
        ("nMaxWidth", ctypes.c_uint32),
        ("nMaxHeight", ctypes.c_uint32),
        ("nMaxMBCount", ctypes.c_uint32),
        ("nMinWidth", ctypes.c_uint16),
        ("nMinHeight", ctypes.c_uint16),
        ("bIsHistogramSupported", ctypes.c_uint8),
        ("nCounterBitDepth", ctypes.c_uint8),
        ("nMaxHistogramBins", ctypes.c_uint16),
        ("reserved3", ctypes.c_uint32 * 10),
    ]


class NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("deviceType", ctypes.c_uint32),
        ("device", ctypes.c_void_p),
        ("reserved", ctypes.c_void_p),
        ("apiVersion", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32 * 253),
        ("reserved2", ctypes.c_void_p * 64),
    ]


class NV_ENCODE_API_FUNCTION_LIST(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("fn", ctypes.c_void_p * 318),
    ]


NVENC_FN_OPEN_ENCODE_SESSION_EX = 29
NVENC_FN_DESTROY_ENCODER = 27


def nvenc_api_version(max_ver: int) -> int:
    major = max_ver >> 4
    minor = max_ver & 0xF
    return major | (minor << 24)


def nvenc_struct_version(api_ver: int, struct_ver: int) -> int:
    return api_ver | (struct_ver << 16) | (0x7 << 28)


def caps_to_dict(c: CUVIDDECODECAPS, rc: int) -> dict:
    return {
        "rc": rc,
        "supported": bool(c.bIsSupported),
        "num_nvdecs": int(c.nNumNVDECs),
        "max_w": int(c.nMaxWidth),
        "max_h": int(c.nMaxHeight),
        "min_w": int(c.nMinWidth),
        "min_h": int(c.nMinHeight),
        "max_mb": int(c.nMaxMBCount),
        "out_fmt_mask": int(c.nOutputFormatMask),
    }


def phase(name: str) -> None:
    sys.stderr.write("probe_phase %s\n" % name)
    sys.stderr.flush()


def query_nvdec(cuvid, name: str, codec: int, bit_depth: int) -> dict:
    phase("cuvidGetDecoderCaps_%s" % name)
    caps = CUVIDDECODECAPS()
    caps.eCodecType = codec
    caps.eChromaFormat = CUDA_VIDEO_CHROMA_420
    caps.nBitDepthMinus8 = bit_depth
    rc = cuvid.cuvidGetDecoderCaps(ctypes.byref(caps))
    return caps_to_dict(caps, rc)


def main() -> int:
    out: dict = {
        "check": "codec_probe",
        "passed": False,
        "nvdec": {},
        "nvenc": {},
    }

    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        out["error"] = f"libcuda:{e}"
        print(json.dumps(out))
        return 0

    cuInit = libcuda.cuInit
    cuInit.argtypes = [ctypes.c_uint]
    cuInit.restype = ctypes.c_int
    cuDeviceGet = libcuda.cuDeviceGet
    cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuDeviceGet.restype = ctypes.c_int
    cuCtxCreate = libcuda.cuCtxCreate_v2
    cuCtxCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cuCtxCreate.restype = ctypes.c_int
    cuCtxDestroy = libcuda.cuCtxDestroy_v2
    cuCtxDestroy.argtypes = [ctypes.c_void_p]
    cuCtxDestroy.restype = ctypes.c_int

    phase("cuInit")
    rc = cuInit(0)
    if rc != CUDA_SUCCESS:
        out["error"] = f"cuInit:{rc}"
        print(json.dumps(out))
        return 0
    dev = ctypes.c_int(0)
    phase("cuDeviceGet")
    rc = cuDeviceGet(ctypes.byref(dev), 0)
    if rc != CUDA_SUCCESS:
        out["error"] = f"cuDeviceGet:{rc}"
        print(json.dumps(out))
        return 0
    ctx = ctypes.c_void_p()
    phase("cuCtxCreate")
    rc = cuCtxCreate(ctypes.byref(ctx), 0, dev)
    if rc != CUDA_SUCCESS:
        out["error"] = f"cuCtxCreate:{rc}"
        print(json.dumps(out))
        return 0

    cuvid_ok = False
    try:
        phase("libnvcuvid")
        libcuvid = ctypes.CDLL("libnvcuvid.so.1")
        cuvidGetDecoderCaps = libcuvid.cuvidGetDecoderCaps
        cuvidGetDecoderCaps.argtypes = [ctypes.POINTER(CUVIDDECODECAPS)]
        cuvidGetDecoderCaps.restype = ctypes.c_int
        import types
        cuv = types.SimpleNamespace(cuvidGetDecoderCaps=cuvidGetDecoderCaps)
        out["nvdec"]["h264"] = query_nvdec(cuv, "h264", CUDA_VIDEO_CODEC_H264, 0)
        out["nvdec"]["hevc"] = query_nvdec(cuv, "hevc", CUDA_VIDEO_CODEC_HEVC, 0)
        out["nvdec"]["av1"] = query_nvdec(cuv, "av1", CUDA_VIDEO_CODEC_AV1, 0)
        cuvid_ok = all(
            out["nvdec"][k]["rc"] == 0 for k in ("h264", "hevc", "av1")
        )
    except OSError as e:
        out["nvdec"]["error"] = str(e)

    nvenc_ok = False
    try:
        libnvenc = ctypes.CDLL("libnvidia-encode.so.1")
        get_max = libnvenc.NvEncodeAPIGetMaxSupportedVersion
        get_max.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        get_max.restype = ctypes.c_uint32
        create_inst = libnvenc.NvEncodeAPICreateInstance
        create_inst.argtypes = [ctypes.POINTER(NV_ENCODE_API_FUNCTION_LIST)]
        create_inst.restype = ctypes.c_uint32

        max_ver = ctypes.c_uint32(0)
        max_rc = get_max(ctypes.byref(max_ver))
        out["nvenc"]["max_ver_rc"] = max_rc
        out["nvenc"]["max_ver"] = int(max_ver.value)
        api_ver = nvenc_api_version(int(max_ver.value))
        fl = NV_ENCODE_API_FUNCTION_LIST()
        fl.version = nvenc_struct_version(api_ver, 2)
        inst_rc = create_inst(ctypes.byref(fl))
        out["nvenc"]["create_inst_rc"] = inst_rc
        open_ptr = fl.fn[NVENC_FN_OPEN_ENCODE_SESSION_EX]
        destroy_ptr = fl.fn[NVENC_FN_DESTROY_ENCODER]
        if not open_ptr or not destroy_ptr:
            out["nvenc"]["error"] = "null_fn"
            print(json.dumps(out), flush=True)
        else:
            out["nvenc"]["phase"] = "before_open"
            print(json.dumps(out), flush=True)
            phase("nvenc_open")
            open_fn = ctypes.CFUNCTYPE(
                ctypes.c_uint32,
                ctypes.POINTER(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS),
                ctypes.POINTER(ctypes.c_void_p),
            )(open_ptr)
            destroy_fn = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(destroy_ptr)

            op = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS()
            op.version = nvenc_struct_version(api_ver, 1)
            op.deviceType = 1
            op.device = ctx
            op.apiVersion = api_ver
            enc = ctypes.c_void_p()
            open_rc = open_fn(ctypes.byref(op), ctypes.byref(enc))
            out["nvenc"]["open_rc"] = open_rc
            destroy_rc = 999
            if open_rc == NVENC_SUCCESS and enc.value:
                destroy_rc = destroy_fn(enc)
            out["nvenc"]["destroy_rc"] = destroy_rc
            out["nvenc"].pop("phase", None)
            nvenc_ok = open_rc == NVENC_SUCCESS and destroy_rc == NVENC_SUCCESS
    except (OSError, Exception) as e:
        out["nvenc"]["error"] = str(e)
        print(json.dumps(out), flush=True)

    cuCtxDestroy(ctx)

    dec_supported = any(
        out["nvdec"].get(k, {}).get("supported")
        for k in ("h264", "hevc", "av1")
        if isinstance(out["nvdec"].get(k), dict)
    )
    out["passed"] = bool(cuvid_ok and nvenc_ok and dec_supported)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())