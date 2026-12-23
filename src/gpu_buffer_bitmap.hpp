#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifndef LMFLOW_LLAMA_HAS_GPU_BUFFER
#if defined(__has_include)
#if __has_include(<lmflow/gpu_buffer.hpp>)
#define LMFLOW_LLAMA_HAS_GPU_BUFFER 1
#endif
#endif
#endif
#ifndef LMFLOW_LLAMA_HAS_GPU_BUFFER
#define LMFLOW_LLAMA_HAS_GPU_BUFFER 0
#endif
#if LMFLOW_LLAMA_HAS_GPU_BUFFER
#include <lmflow/gpu_buffer.hpp>
#endif

#if LMFLOW_LLAMA_HAS_MTMD
#include "mtmd.h"
#endif

namespace lmflow_llama {

#if LMFLOW_LLAMA_HAS_GPU_BUFFER && LMFLOW_LLAMA_HAS_MTMD

struct GpuBitmapStats {
  bool direct_host_ptr = false;
  bool rgb_zero_copy = false;
};

namespace detail {

inline unsigned char ClampU8(int v) {
  return static_cast<unsigned char>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline unsigned char FloatUnitToU8(float v) {
  if (!(v >= 0.0f)) return 0;
  if (v >= 1.0f) return 255;
  return static_cast<unsigned char>(v * 255.0f + 0.5f);
}

inline bool CheckPlaneBounds(uint64_t buf_size, uint64_t offset,
                             uint64_t stride, uint64_t min_row_bytes,
                             uint64_t rows) {
  if (rows == 0 || min_row_bytes == 0 || stride < min_row_bytes) return false;
  if (offset > buf_size) return false;
  const uint64_t avail = buf_size - offset;
  if (rows == 1) return min_row_bytes <= avail;
  if ((rows - 1) > (std::numeric_limits<uint64_t>::max() - min_row_bytes) / stride) {
    return false;
  }
  const uint64_t needed = (rows - 1) * stride + min_row_bytes;
  return needed <= avail;
}

inline void YuvToRgbPixel(unsigned char y_val, unsigned char u_val,
                          unsigned char v_val, unsigned char* dst) {
  const int c = static_cast<int>(y_val) - 16;
  const int d = static_cast<int>(u_val) - 128;
  const int e = static_cast<int>(v_val) - 128;
  dst[0] = ClampU8((298 * c + 409 * e + 128) >> 8);
  dst[1] = ClampU8((298 * c - 100 * d - 208 * e + 128) >> 8);
  dst[2] = ClampU8((298 * c + 516 * d + 128) >> 8);
}

}  // namespace detail

// Converts an incoming lmflow.gpu.Buffer descriptor into an mtmd_bitmap.
//
// Sync semantics:
// - Uses lmflow::gpu::HostMapGuard, which waits on any producer sync primitive
//   (sync_fd / fence callback) before reading bytes and unmaps cleanly on exit.
// - Fast path: tightly packed RGB8 (or [H, W, 3] U8 NHWC tensor) with
//   direct host_ptr or mapped host address is passed directly to
//   mtmd_bitmap_init() without an intermediate RGB staging vector.
// - Also supports strided RGB8, BGR8, RGBA8, BGRA8, R8, RGB_F32 (NHWC/NCHW),
//   NV12, NV21, and I420 (common outputs of FFmpeg VideoDecodeHw, Android
//   CameraX AHardwareBuffer, and Vulkan/OpenCL bridges).
inline mtmd_bitmap* CreateMtmdBitmapFromGpuBuffer(const LMFlowGpuBuffer& gpu,
                                                  GpuBitmapStats* stats,
                                                  std::string* err_out) {
  auto fail = [&](const std::string& msg) -> mtmd_bitmap* {
    if (err_out != nullptr) *err_out = msg;
    return nullptr;
  };

  if (stats != nullptr) *stats = GpuBitmapStats{};

  const int val_rc = lmflow_gpu_buffer_validate(&gpu);
  if (val_rc != LMFLOW_OK) {
    return fail("invalid LMFlowGpuBuffer descriptor (code=" +
                std::to_string(val_rc) + ")");
  }

  std::unique_ptr<lmflow::gpu::HostMapGuard> map_guard;
  try {
    map_guard = std::make_unique<lmflow::gpu::HostMapGuard>(gpu);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  if (map_guard->data() == nullptr || map_guard->byte_size() == 0) {
    return fail("LMFlowGpuBuffer mapped to null or empty host memory");
  }
  if (stats != nullptr) {
    stats->direct_host_ptr = (gpu.host_ptr != nullptr);
  }

  uint32_t width = gpu.width;
  uint32_t height = gpu.height;
  uint32_t fmt = gpu.format;
  bool nchw_f32 = false;

  if (fmt == LMFLOW_GPU_FORMAT_TENSOR || fmt == LMFLOW_GPU_FORMAT_UNKNOWN) {
    const bool is_nchw = (gpu.layout == LMFLOW_GPU_LAYOUT_NCHW);
    if (gpu.ndim == 3 && !is_nchw) {
      const int64_t h = gpu.tensor_shape[0];
      const int64_t w = gpu.tensor_shape[1];
      const int64_t c = gpu.tensor_shape[2];
      if (h > 0 && w > 0 && h <= 16384 && w <= 16384) {
        height = static_cast<uint32_t>(h);
        width = static_cast<uint32_t>(w);
        if (gpu.dtype == LMFLOW_DTYPE_U8 && c == 3) {
          fmt = LMFLOW_GPU_FORMAT_RGB8;
        } else if (gpu.dtype == LMFLOW_DTYPE_U8 && c == 4) {
          fmt = LMFLOW_GPU_FORMAT_RGBA8;
        } else if (gpu.dtype == LMFLOW_DTYPE_F32 && c == 3) {
          fmt = LMFLOW_GPU_FORMAT_RGB_F32;
        }
      }
    } else if (gpu.ndim == 4 && gpu.tensor_shape[0] == 1 && !is_nchw) {
      const int64_t h = gpu.tensor_shape[1];
      const int64_t w = gpu.tensor_shape[2];
      const int64_t c = gpu.tensor_shape[3];
      if (h > 0 && w > 0 && h <= 16384 && w <= 16384) {
        height = static_cast<uint32_t>(h);
        width = static_cast<uint32_t>(w);
        if (gpu.dtype == LMFLOW_DTYPE_U8 && c == 3) {
          fmt = LMFLOW_GPU_FORMAT_RGB8;
        } else if (gpu.dtype == LMFLOW_DTYPE_U8 && c == 4) {
          fmt = LMFLOW_GPU_FORMAT_RGBA8;
        } else if (gpu.dtype == LMFLOW_DTYPE_F32 && c == 3) {
          fmt = LMFLOW_GPU_FORMAT_RGB_F32;
        }
      }
    } else if (is_nchw && gpu.dtype == LMFLOW_DTYPE_F32 &&
               ((gpu.ndim == 3 && gpu.tensor_shape[0] == 3) ||
                (gpu.ndim == 4 && gpu.tensor_shape[0] == 1 &&
                 gpu.tensor_shape[1] == 3))) {
      const int64_t h = (gpu.ndim == 3) ? gpu.tensor_shape[1] : gpu.tensor_shape[2];
      const int64_t w = (gpu.ndim == 3) ? gpu.tensor_shape[2] : gpu.tensor_shape[3];
      if (h > 0 && w > 0 && h <= 16384 && w <= 16384) {
        height = static_cast<uint32_t>(h);
        width = static_cast<uint32_t>(w);
        fmt = LMFLOW_GPU_FORMAT_RGB_F32;
        nchw_f32 = true;
      }
    }
  } else if (fmt == LMFLOW_GPU_FORMAT_RGB_F32 &&
             gpu.layout == LMFLOW_GPU_LAYOUT_NCHW) {
    nchw_f32 = true;
  }

  if (width == 0 || height == 0 || width > 16384 || height > 16384) {
    return fail("LMFlowGpuBuffer has invalid image dimensions (" +
                std::to_string(width) + "x" + std::to_string(height) + ")");
  }

  const uint64_t total_pixels =
      static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
  if (total_pixels >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / 3) {
    return fail("LMFlowGpuBuffer image exceeds maximum RGB bitmap size");
  }

  const auto* base = static_cast<const unsigned char*>(map_guard->data());
  const uint64_t map_size = static_cast<uint64_t>(map_guard->byte_size());
  const uint64_t plane0_off = (gpu.plane_count >= 1) ? gpu.planes[0].offset : 0;

  // Fast path: tightly packed RGB8 goes directly into mtmd_bitmap_init without
  // allocating or copying an intermediate RGB staging buffer.
  if (fmt == LMFLOW_GPU_FORMAT_RGB8) {
    const uint64_t row_bytes = static_cast<uint64_t>(width) * 3;
    const uint64_t stride =
        (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
            ? static_cast<uint64_t>(gpu.planes[0].stride)
            : row_bytes;
    if (!detail::CheckPlaneBounds(map_size, plane0_off, stride, row_bytes,
                                  height)) {
      return fail("LMFlowGpuBuffer RGB8 plane exceeds mapped buffer bounds");
    }
    if (stride == row_bytes) {
      if (stats != nullptr) stats->rgb_zero_copy = true;
      mtmd_bitmap* bmp = mtmd_bitmap_init(width, height, base + plane0_off);
      if (bmp == nullptr) {
        return fail("mtmd_bitmap_init returned null for RGB8 GPU buffer");
      }
      return bmp;
    }
    std::vector<unsigned char> rgb(static_cast<size_t>(total_pixels * 3));
    for (uint32_t y = 0; y < height; ++y) {
      std::memcpy(rgb.data() + static_cast<size_t>(y) * row_bytes,
                  base + plane0_off + static_cast<uint64_t>(y) * stride,
                  static_cast<size_t>(row_bytes));
    }
    mtmd_bitmap* bmp = mtmd_bitmap_init(width, height, rgb.data());
    if (bmp == nullptr) {
      return fail("mtmd_bitmap_init returned null for strided RGB8 GPU buffer");
    }
    return bmp;
  }

  std::vector<unsigned char> rgb(static_cast<size_t>(total_pixels * 3));

  switch (fmt) {
    case LMFLOW_GPU_FORMAT_BGR8: {
      const uint64_t row_bytes = static_cast<uint64_t>(width) * 3;
      const uint64_t stride =
          (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[0].stride)
              : row_bytes;
      if (!detail::CheckPlaneBounds(map_size, plane0_off, stride, row_bytes,
                                    height)) {
        return fail("LMFlowGpuBuffer BGR8 plane exceeds mapped buffer bounds");
      }
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* src =
            base + plane0_off + static_cast<uint64_t>(y) * stride;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
        for (uint32_t x = 0; x < width; ++x) {
          dst[x * 3 + 0] = src[x * 3 + 2];
          dst[x * 3 + 1] = src[x * 3 + 1];
          dst[x * 3 + 2] = src[x * 3 + 0];
        }
      }
      break;
    }

    case LMFLOW_GPU_FORMAT_RGBA8:
    case LMFLOW_GPU_FORMAT_BGRA8: {
      const bool swap_rb = (fmt == LMFLOW_GPU_FORMAT_BGRA8);
      const uint64_t row_bytes = static_cast<uint64_t>(width) * 4;
      const uint64_t stride =
          (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[0].stride)
              : row_bytes;
      if (!detail::CheckPlaneBounds(map_size, plane0_off, stride, row_bytes,
                                    height)) {
        return fail(
            "LMFlowGpuBuffer RGBA8/BGRA8 plane exceeds mapped buffer bounds");
      }
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* src =
            base + plane0_off + static_cast<uint64_t>(y) * stride;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
        for (uint32_t x = 0; x < width; ++x) {
          dst[x * 3 + 0] = src[x * 4 + (swap_rb ? 2 : 0)];
          dst[x * 3 + 1] = src[x * 4 + 1];
          dst[x * 3 + 2] = src[x * 4 + (swap_rb ? 0 : 2)];
        }
      }
      break;
    }

    case LMFLOW_GPU_FORMAT_R8: {
      const uint64_t row_bytes = static_cast<uint64_t>(width);
      const uint64_t stride =
          (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[0].stride)
              : row_bytes;
      if (!detail::CheckPlaneBounds(map_size, plane0_off, stride, row_bytes,
                                    height)) {
        return fail("LMFlowGpuBuffer R8 plane exceeds mapped buffer bounds");
      }
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* src =
            base + plane0_off + static_cast<uint64_t>(y) * stride;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
        for (uint32_t x = 0; x < width; ++x) {
          const unsigned char v = src[x];
          dst[x * 3 + 0] = v;
          dst[x * 3 + 1] = v;
          dst[x * 3 + 2] = v;
        }
      }
      break;
    }

    case LMFLOW_GPU_FORMAT_RGB_F32: {
      if (nchw_f32) {
        const uint64_t plane_bytes = total_pixels * sizeof(float);
        if (plane0_off > map_size || plane_bytes * 3 > map_size - plane0_off) {
          return fail(
              "LMFlowGpuBuffer NCHW RGB_F32 tensor exceeds mapped buffer bounds");
        }
        const unsigned char* p0 = base + plane0_off;
        const unsigned char* p1 = p0 + plane_bytes;
        const unsigned char* p2 = p1 + plane_bytes;
        for (uint64_t i = 0; i < total_pixels; ++i) {
          float r = 0.0f, g = 0.0f, b = 0.0f;
          std::memcpy(&r, p0 + i * sizeof(float), sizeof(float));
          std::memcpy(&g, p1 + i * sizeof(float), sizeof(float));
          std::memcpy(&b, p2 + i * sizeof(float), sizeof(float));
          rgb[static_cast<size_t>(i * 3 + 0)] = detail::FloatUnitToU8(r);
          rgb[static_cast<size_t>(i * 3 + 1)] = detail::FloatUnitToU8(g);
          rgb[static_cast<size_t>(i * 3 + 2)] = detail::FloatUnitToU8(b);
        }
      } else {
        const uint64_t row_bytes =
            static_cast<uint64_t>(width) * 3 * sizeof(float);
        const uint64_t stride =
            (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
                ? static_cast<uint64_t>(gpu.planes[0].stride)
                : row_bytes;
        if (!detail::CheckPlaneBounds(map_size, plane0_off, stride, row_bytes,
                                      height)) {
          return fail(
              "LMFlowGpuBuffer RGB_F32 plane exceeds mapped buffer bounds");
        }
        for (uint32_t y = 0; y < height; ++y) {
          const unsigned char* src =
              base + plane0_off + static_cast<uint64_t>(y) * stride;
          unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
          for (uint32_t x = 0; x < width; ++x) {
            float px[3] = {0.0f, 0.0f, 0.0f};
            std::memcpy(px, src + static_cast<size_t>(x) * 3 * sizeof(float),
                        sizeof(px));
            dst[x * 3 + 0] = detail::FloatUnitToU8(px[0]);
            dst[x * 3 + 1] = detail::FloatUnitToU8(px[1]);
            dst[x * 3 + 2] = detail::FloatUnitToU8(px[2]);
          }
        }
      }
      break;
    }

    case LMFLOW_GPU_FORMAT_NV12:
    case LMFLOW_GPU_FORMAT_NV21: {
      const bool swap_uv = (fmt == LMFLOW_GPU_FORMAT_NV21);
      const uint64_t y_stride =
          (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[0].stride)
              : static_cast<uint64_t>(width);
      const uint32_t uv_w = (width + 1) / 2;
      const uint32_t uv_h = (height + 1) / 2;
      const uint64_t uv_min_row = static_cast<uint64_t>(uv_w) * 2;
      const uint64_t uv_off = (gpu.plane_count >= 2)
                                  ? gpu.planes[1].offset
                                  : (plane0_off + y_stride * height);
      const uint64_t uv_stride =
          (gpu.plane_count >= 2 && gpu.planes[1].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[1].stride)
              : uv_min_row;
      if (!detail::CheckPlaneBounds(map_size, plane0_off, y_stride, width,
                                    height) ||
          !detail::CheckPlaneBounds(map_size, uv_off, uv_stride, uv_min_row,
                                    uv_h)) {
        return fail(
            "LMFlowGpuBuffer NV12/NV21 planes exceed mapped buffer bounds");
      }
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* y_row =
            base + plane0_off + static_cast<uint64_t>(y) * y_stride;
        const unsigned char* uv_row =
            base + uv_off + static_cast<uint64_t>(y / 2) * uv_stride;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
        for (uint32_t x = 0; x < width; ++x) {
          const uint32_t uv_idx = (x / 2) * 2;
          const unsigned char u = uv_row[uv_idx + (swap_uv ? 1 : 0)];
          const unsigned char v = uv_row[uv_idx + (swap_uv ? 0 : 1)];
          detail::YuvToRgbPixel(y_row[x], u, v, dst + x * 3);
        }
      }
      break;
    }

    case LMFLOW_GPU_FORMAT_I420: {
      const uint64_t y_stride =
          (gpu.plane_count >= 1 && gpu.planes[0].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[0].stride)
              : static_cast<uint64_t>(width);
      const uint32_t uv_w = (width + 1) / 2;
      const uint32_t uv_h = (height + 1) / 2;
      const uint64_t u_off = (gpu.plane_count >= 2)
                                 ? gpu.planes[1].offset
                                 : (plane0_off + y_stride * height);
      const uint64_t u_stride =
          (gpu.plane_count >= 2 && gpu.planes[1].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[1].stride)
              : static_cast<uint64_t>(uv_w);
      const uint64_t v_off = (gpu.plane_count >= 3)
                                 ? gpu.planes[2].offset
                                 : (u_off + u_stride * uv_h);
      const uint64_t v_stride =
          (gpu.plane_count >= 3 && gpu.planes[2].stride > 0)
              ? static_cast<uint64_t>(gpu.planes[2].stride)
              : static_cast<uint64_t>(uv_w);
      if (!detail::CheckPlaneBounds(map_size, plane0_off, y_stride, width,
                                    height) ||
          !detail::CheckPlaneBounds(map_size, u_off, u_stride, uv_w, uv_h) ||
          !detail::CheckPlaneBounds(map_size, v_off, v_stride, uv_w, uv_h)) {
        return fail("LMFlowGpuBuffer I420 planes exceed mapped buffer bounds");
      }
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* y_row =
            base + plane0_off + static_cast<uint64_t>(y) * y_stride;
        const unsigned char* u_row =
            base + u_off + static_cast<uint64_t>(y / 2) * u_stride;
        const unsigned char* v_row =
            base + v_off + static_cast<uint64_t>(y / 2) * v_stride;
        unsigned char* dst = rgb.data() + static_cast<size_t>(y) * width * 3;
        for (uint32_t x = 0; x < width; ++x) {
          detail::YuvToRgbPixel(y_row[x], u_row[x / 2], v_row[x / 2],
                                dst + x * 3);
        }
      }
      break;
    }

    default:
      return fail("unsupported LMFlowGpuBuffer format (" +
                  std::to_string(fmt) + ")");
  }

  mtmd_bitmap* bmp = mtmd_bitmap_init(width, height, rgb.data());
  if (bmp == nullptr) {
    return fail("mtmd_bitmap_init returned null");
  }
  return bmp;
}

#endif  // LMFLOW_LLAMA_HAS_GPU_BUFFER && LMFLOW_LLAMA_HAS_MTMD

}  // namespace lmflow_llama
