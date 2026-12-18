/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "mm_codec.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>
#include <type_traits>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/opt.h>
#include <libavutil/rational.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include "core/framework/config/multimodal_config.h"
#include "core/framework/multimodal/image_decode_limits.h"
#include "core/util/scope_guard.h"

extern char** environ;

namespace xllm {

namespace {

// Size of the AVIO buffer shared by all in-memory format contexts in this
// file.
constexpr int32_t kAvioBufferSize = 1 << 16;

struct MemCtx {
  const uint8_t* mem_ptr;
  int64_t size;
  int64_t offset;
};

struct Reader {
  // AVIO read callback
  static int32_t read(void* opaque, uint8_t* buf, int32_t buf_size) {
    auto* mc = static_cast<MemCtx*>(opaque);
    if (mc->offset < 0) {
      return AVERROR(EINVAL);
    }
    int64_t remain = mc->size - mc->offset;
    int64_t n = std::min(remain, static_cast<int64_t>(buf_size));
    if (n <= 0) {
      return AVERROR_EOF;
    }
    std::memcpy(buf, mc->mem_ptr + mc->offset, static_cast<size_t>(n));
    mc->offset += n;
    return static_cast<int32_t>(n);
  }

  // AVIO seek callback
  static int64_t seek(void* opaque, int64_t offset, int32_t whence) {
    auto* mc = static_cast<MemCtx*>(opaque);

    if (whence == AVSEEK_SIZE) {
      return mc->size;
    }

    int64_t pos = 0;
    switch (whence) {
      case SEEK_SET:
        pos = offset;
        break;
      case SEEK_CUR:
        pos = mc->offset + offset;
        break;
      case SEEK_END:
        pos = mc->size + offset;
        break;
      default:
        return AVERROR(EINVAL);
    }

    if (pos < 0 || pos > mc->size) {
      return AVERROR(EINVAL);
    }

    mc->offset = pos;
    return pos;
  }
};

}  // namespace

class MemoryMediaReader {
 public:
  MemoryMediaReader(const uint8_t* data, size_t size) {
    mc_.mem_ptr = data;
    if (size > static_cast<size_t>(INT64_MAX)) {
      LOG(FATAL) << "MemCtx size too large";
    }
    mc_.size = static_cast<int64_t>(size);
    mc_.offset = 0;
  }

  ~MemoryMediaReader() {
    if (frm_) {
      av_frame_free(&frm_);
    }
    if (pkt_) {
      av_packet_free(&pkt_);
    }
    if (codec_ctx_) {
      avcodec_free_context(&codec_ctx_);
    }
    if (fmt_ctx_) {
      avformat_close_input(&fmt_ctx_);
    }
    if (avio_ctx_) {
      av_freep(&avio_ctx_->buffer);
      avio_context_free(&avio_ctx_);
    } else if (avio_buf_) {
      av_freep(reinterpret_cast<void**>(&avio_buf_));
    }
  }

  bool init(AVMediaType type) {
    fmt_ctx_ = avformat_alloc_context();
    if (!fmt_ctx_) {
      return false;
    }
    avio_buf_ =
        static_cast<uint8_t*>(av_malloc(static_cast<size_t>(kAvioBufferSize)));
    if (!avio_buf_) {
      return false;
    }

    avio_ctx_ = avio_alloc_context(avio_buf_,
                                   kAvioBufferSize,
                                   0,
                                   &mc_,
                                   &Reader::read,
                                   nullptr,
                                   &Reader::seek);
    if (!avio_ctx_) {
      return false;
    }
    avio_buf_ = nullptr;

    avio_ctx_->seekable = AVIO_SEEKABLE_NORMAL;
    fmt_ctx_->pb = avio_ctx_;
    fmt_ctx_->flags |= AVFMT_FLAG_CUSTOM_IO;

    if (avformat_open_input(&fmt_ctx_, nullptr, nullptr, nullptr) < 0) {
      return false;
    }

    if (avformat_find_stream_info(fmt_ctx_, nullptr) < 0) {
      return false;
    }

    stream_index_ = av_find_best_stream(fmt_ctx_, type, -1, -1, nullptr, 0);
    if (stream_index_ < 0) {
      return false;
    }

    AVStream* st = fmt_ctx_->streams[stream_index_];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) {
      return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }

    if (avcodec_parameters_to_context(codec_ctx_, st->codecpar) < 0 ||
        avcodec_open2(codec_ctx_, codec, nullptr) < 0) {
      return false;
    }

    pkt_ = av_packet_alloc();
    frm_ = av_frame_alloc();
    if (!pkt_ || !frm_) {
      return false;
    }

    return true;
  }

  bool decode() {
    CHECK(fmt_ctx_ && codec_ctx_ && pkt_ && frm_) << "ffmpeg init failed";
    CHECK_GE(stream_index_, 0) << "stream index not found";

    // read packets, send to decoder, pull frames
    while (av_read_frame(fmt_ctx_, pkt_) >= 0) {
      if (pkt_->stream_index == stream_index_) {
        if (avcodec_send_packet(codec_ctx_, pkt_) == 0) {
          while (avcodec_receive_frame(codec_ctx_, frm_) == 0) {
            // handle_frame: video->push RGB frame, audio->append PCM
            if (!handle_frame(frm_)) {
              av_packet_unref(pkt_);
              return false;
            }
          }
        }
      }
      av_packet_unref(pkt_);
    }

    // flush decoder at end of stream
    avcodec_send_packet(codec_ctx_, nullptr);
    while (avcodec_receive_frame(codec_ctx_, frm_) == 0) {
      if (!handle_frame(frm_)) {
        return false;
      }
    }

    return true;
  }

  // video->RGB tensor, audio->PCM samples
  virtual bool handle_frame(AVFrame* f) = 0;

 protected:
  AVFormatContext* fmt_ctx_ = nullptr;
  uint8_t* avio_buf_ = nullptr;
  AVIOContext* avio_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVFrame* frm_ = nullptr;
  MemCtx mc_{nullptr, 0, 0};
  int32_t stream_index_ = -1;
};

class MemoryVideoReader : public MemoryMediaReader {
 public:
  MemoryVideoReader(const uint8_t* data, size_t size)
      : MemoryMediaReader(data, size) {}

  ~MemoryVideoReader() {
    if (sws_ctx_) {
      sws_freeContext(sws_ctx_);
    }
    if (rgb_frame_) {
      av_frame_free(&rgb_frame_);
    }
  }

  bool init(VideoMetadata& metadata) {
    if (!MemoryMediaReader::init(AVMEDIA_TYPE_VIDEO)) {
      return false;
    }

    // init VideoMetadata
    AVStream* st = fmt_ctx_->streams[stream_index_];
    AVRational r =
        st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
    metadata.fps = (r.num && r.den) ? av_q2d(r) : 0.0;
    metadata.total_num_frames = 0;
    metadata.duration = 0.0;
    return true;
  }

  bool read(torch::Tensor& tensor, VideoMetadata& metadata) {
    CHECK(frames_.empty()) << "frames is not cleared before read";

    if (!decode()) {
      return false;
    }
    if (frames_.empty()) {
      return false;
    }

    tensor = torch::stack(frames_);  // [T,C,H,W]
    metadata.total_num_frames = static_cast<int32_t>(frames_.size());
    metadata.duration =
        (metadata.fps > 0.0)
            ? static_cast<double>(metadata.total_num_frames) / metadata.fps
            : 0.0;
    return true;
  }

  bool handle_frame(AVFrame* f) override {
    // init colorspace converter once based on first frame
    if (!sws_ctx_) {
      sws_ctx_ = sws_getContext(f->width,
                                f->height,
                                static_cast<AVPixelFormat>(f->format),
                                f->width,
                                f->height,
                                AV_PIX_FMT_RGB24,
                                SWS_BILINEAR,
                                nullptr,
                                nullptr,
                                nullptr);
      if (!sws_ctx_) {
        return false;
      }
    }

    // use an FFmpeg-allocated frame so sws_scale writes into a buffer with the
    // correct padded linesize
    if (!rgb_frame_) {
      rgb_frame_ = av_frame_alloc();
      if (!rgb_frame_) {
        return false;
      }
    }

    // (re)allocate the RGB buffer when input changes
    if (rgb_frame_->width != f->width || rgb_frame_->height != f->height ||
        rgb_frame_->format != AV_PIX_FMT_RGB24 || !rgb_frame_->data[0]) {
      av_frame_unref(rgb_frame_);
      rgb_frame_->format = AV_PIX_FMT_RGB24;
      rgb_frame_->width = f->width;
      rgb_frame_->height = f->height;
      if (av_frame_get_buffer(rgb_frame_, 0) < 0) {
        return false;
      }
    }
    if (av_frame_make_writable(rgb_frame_) < 0) {
      return false;
    }

    // convert the current decoded frame into RGB24
    if (sws_scale(sws_ctx_,
                  f->data,
                  f->linesize,
                  0,
                  f->height,
                  rgb_frame_->data,
                  rgb_frame_->linesize) != f->height) {
      return false;
    }

    // build CHW uint8 tensor
    const int64_t H = f->height;
    const int64_t W = f->width;
    const int64_t src_ls = rgb_frame_->linesize[0];

    auto rgb = torch::from_blob(rgb_frame_->data[0],
                                {3, H, W},  // [C,H,W]
                                {1, src_ls, 3},
                                torch::TensorOptions().dtype(torch::kUInt8))
                   .contiguous();

    frames_.emplace_back(rgb.clone());
    return true;
  }

 private:
  SwsContext* sws_ctx_ = nullptr;
  AVFrame* rgb_frame_ = nullptr;
  std::vector<torch::Tensor> frames_;
};

class MemoryAudioReader : public MemoryMediaReader {
 public:
  MemoryAudioReader(const uint8_t* data,
                    size_t size,
                    int64_t target_sr = 16000,
                    int32_t target_channels = 1,
                    double max_duration_s = 0.0)
      : MemoryMediaReader(data, size) {
    target_sr_ = target_sr;
    target_ch_ = target_channels;
    max_pcm_values_ =
        max_duration_s > 0.0
            ? static_cast<int64_t>(max_duration_s * target_sr_) * target_ch_
            : -1;
  }

  ~MemoryAudioReader() {
    if (swr_ctx_) {
      swr_free(&swr_ctx_);
    }
  }

  bool init(AudioMetadata& metadata) {
    if (!MemoryMediaReader::init(AVMEDIA_TYPE_AUDIO)) {
      return false;
    }

    AVStream* st = fmt_ctx_->streams[stream_index_];
    codec_ctx_->pkt_timebase = st->time_base;

    // setup resampler
    swr_ctx_ = swr_alloc();
    if (!swr_ctx_) {
      return false;
    }

    AVChannelLayout in_layout;
    if (av_channel_layout_copy(&in_layout, &codec_ctx_->ch_layout) < 0) {
      return false;
    }

    AVChannelLayout out_layout;
    av_channel_layout_default(&out_layout, target_ch_);

    if (swr_alloc_set_opts2(&swr_ctx_,
                            &out_layout,
                            AV_SAMPLE_FMT_FLT,
                            target_sr_,
                            &in_layout,
                            codec_ctx_->sample_fmt,
                            codec_ctx_->sample_rate,
                            0,
                            nullptr) < 0) {
      av_channel_layout_uninit(&out_layout);
      av_channel_layout_uninit(&in_layout);
      return false;
    }

    av_channel_layout_uninit(&out_layout);
    av_channel_layout_uninit(&in_layout);

    // if downmixing stereo -> mono, use customized remix matrix (L+R)/2
    int32_t in_ch = codec_ctx_->ch_layout.nb_channels;
    if (target_ch_ == 1 && in_ch == 2) {
      constexpr double matrix[2] = {0.5, 0.5};
      if (swr_set_matrix(swr_ctx_, matrix, in_ch) < 0) {
        return false;
      }
    }

    if (swr_init(swr_ctx_) < 0) {
      return false;
    }

    // init AudioMetadata
    metadata.sample_rate = target_sr_;
    metadata.num_channels = target_ch_;
    metadata.duration = 0.0;
    return true;
  }

  bool read(torch::Tensor& tensor, AudioMetadata& metadata) {
    CHECK(swr_ctx_) << "SwrContext is null";
    CHECK(pcm_.empty()) << "PCM buffer is not cleared before read";

    const bool decoded = decode();
    int32_t flushed = 0;
    if (decoded) {
      do {
        flushed = resample_to_pcm(nullptr, 0);
      } while (flushed > 0);
    }
    if (!decoded || flushed < 0) {
      metadata.duration = exceeded_duration_s_;
      return false;
    }

    if (pcm_.empty()) {
      return false;
    }

    CHECK_EQ(pcm_.size() % static_cast<size_t>(target_ch_), 0);
    const int64_t sample_count =
        static_cast<int64_t>(pcm_.size() / static_cast<size_t>(target_ch_));
    if (target_ch_ == 1) {
      tensor = torch::from_blob(pcm_.data(),
                                {sample_count},
                                torch::TensorOptions().dtype(torch::kFloat32))
                   .clone();
    } else {
      tensor = torch::from_blob(pcm_.data(),
                                {sample_count, target_ch_},
                                torch::TensorOptions().dtype(torch::kFloat32))
                   .permute({1, 0})
                   .clone()
                   .contiguous();
    }
    metadata.duration = static_cast<double>(sample_count) / target_sr_;
    metadata.sample_rate = target_sr_;
    metadata.num_channels = target_ch_;
    return true;
  }

  bool handle_frame(AVFrame* f) override {
    return resample_to_pcm((const uint8_t**)f->extended_data, f->nb_samples) >=
           0;
  }

  int32_t resample_to_pcm(const uint8_t** in_data, int32_t nb_samples) {
    int32_t out_nb = swr_get_out_samples(swr_ctx_, nb_samples);
    if (out_nb < 0) {
      return out_nb;
    }
    if (out_nb == 0) {
      return 0;
    }

    std::vector<float> out_buf(static_cast<size_t>(out_nb) *
                               static_cast<size_t>(target_ch_));
    uint8_t* out_data[1] = {reinterpret_cast<uint8_t*>(out_buf.data())};

    // convert input frame samples to target format
    int32_t converted =
        swr_convert(swr_ctx_, out_data, out_nb, in_data, nb_samples);
    if (converted < 0) {
      return converted;
    }
    if (converted == 0) {
      return 0;
    }

    const int64_t n = static_cast<int64_t>(converted) * target_ch_;
    if (max_pcm_values_ >= 0 &&
        n > max_pcm_values_ - static_cast<int64_t>(pcm_.size())) {
      exceeded_duration_s_ =
          static_cast<double>(pcm_.size() + n) / target_ch_ / target_sr_;
      return -1;
    }

    pcm_.insert(pcm_.end(), out_buf.data(), out_buf.data() + n);
    return converted;
  }

 private:
  SwrContext* swr_ctx_ = nullptr;
  int32_t target_sr_ = 16000;
  int32_t target_ch_ = 1;
  int64_t max_pcm_values_ = -1;
  double exceeded_duration_s_ = 0.0;
  std::vector<float> pcm_;
};

namespace {

std::atomic<uint64_t> inflight_image_bytes{0};

class DecodeMemoryReservation final {
 public:
  explicit DecodeMemoryReservation(std::atomic<uint64_t>& used) : used_(used) {}
  DecodeMemoryReservation(const DecodeMemoryReservation&) = delete;
  DecodeMemoryReservation& operator=(const DecodeMemoryReservation&) = delete;

  ~DecodeMemoryReservation() {
    used_.fetch_sub(bytes_, std::memory_order_relaxed);
  }

  bool acquire(uint64_t bytes, uint64_t budget) {
    if (bytes > budget) {
      return false;
    }
    uint64_t used = used_.load(std::memory_order_relaxed);
    while (used <= budget - bytes) {
      if (used_.compare_exchange_weak(
              used, used + bytes, std::memory_order_relaxed)) {
        bytes_ = bytes;
        return true;
      }
    }
    return false;
  }

 private:
  std::atomic<uint64_t>& used_;
  uint64_t bytes_ = 0;
};

uint32_t read_image_uint(std::string_view data,
                         size_t offset,
                         size_t count,
                         bool little_endian) {
  uint32_t value = 0;
  for (size_t index = 0; index < count; ++index) {
    const size_t source = little_endian ? count - index - 1 : index;
    value = (value << 8) | static_cast<uint8_t>(data[offset + source]);
  }
  return value;
}

std::optional<cv::Size> jpeg_dimensions(std::string_view data) {
  size_t offset = 2;
  std::optional<cv::Size> dimensions;
  while (offset < data.size()) {
    if (static_cast<uint8_t>(data[offset++]) != 0xff) {
      return std::nullopt;
    }
    while (offset < data.size() && static_cast<uint8_t>(data[offset]) == 0xff) {
      ++offset;
    }
    if (offset >= data.size()) {
      return std::nullopt;
    }
    const uint8_t marker = static_cast<uint8_t>(data[offset++]);
    if (marker == 0xda) {
      return dimensions;
    }
    if (marker == 0xd9 || marker == 0 || marker == 0xd8 ||
        data.size() - offset < 2) {
      return std::nullopt;
    }
    const uint32_t length = read_image_uint(data, offset, 2, false);
    if (length < 2 || length > data.size() - offset) {
      return std::nullopt;
    }
    if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 &&
        marker != 0xcc) {
      if (dimensions || length < 8 || data[offset + 2] != 8) {
        return std::nullopt;
      }
      const uint32_t components = static_cast<uint8_t>(data[offset + 7]);
      if ((components != 1 && components != 3 && components != 4) ||
          length != 8 + components * 3) {
        return std::nullopt;
      }
      dimensions = cv::Size(read_image_uint(data, offset + 5, 2, false),
                            read_image_uint(data, offset + 3, 2, false));
    }
    offset += length;
  }
  return std::nullopt;
}

std::optional<cv::Size> webp_dimensions(std::string_view data) {
  if (data.size() < 20 ||
      read_image_uint(data, 4, 4, true) != data.size() - 8) {
    return std::nullopt;
  }
  std::optional<cv::Size> canvas;
  std::optional<cv::Size> dimensions;
  size_t offset = 12;
  while (data.size() - offset >= 8) {
    const std::string_view chunk = data.substr(offset, 4);
    const uint32_t length = read_image_uint(data, offset + 4, 4, true);
    offset += 8;
    if (length > data.size() - offset) {
      return std::nullopt;
    }
    if (chunk == "ANIM" || chunk == "ANMF") {
      return std::nullopt;
    }
    if (chunk == "VP8X") {
      if (canvas || length != 10 || (data[offset] & 2) != 0) {
        return std::nullopt;
      }
      canvas = cv::Size(1 + read_image_uint(data, offset + 4, 3, true),
                        1 + read_image_uint(data, offset + 7, 3, true));
    } else if (chunk == "VP8 ") {
      if (dimensions || length < 10 || (data[offset] & 1) != 0 ||
          data.substr(offset + 3, 3) != "\x9d\x01\x2a") {
        return std::nullopt;
      }
      dimensions =
          cv::Size(read_image_uint(data, offset + 6, 2, true) & 0x3fff,
                   read_image_uint(data, offset + 8, 2, true) & 0x3fff);
    } else if (chunk == "VP8L") {
      if (dimensions || length < 5 ||
          static_cast<uint8_t>(data[offset]) != 0x2f) {
        return std::nullopt;
      }
      const uint32_t bits = read_image_uint(data, offset + 1, 4, true);
      if ((bits >> 29) != 0) {
        return std::nullopt;
      }
      dimensions = cv::Size(1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff));
    }
    const uint64_t padded_length = static_cast<uint64_t>(length) + (length & 1);
    if (padded_length > data.size() - offset) {
      return std::nullopt;
    }
    offset += padded_length;
  }
  if (offset != data.size() || (canvas && dimensions != canvas)) {
    return std::nullopt;
  }
  return dimensions;
}

std::optional<cv::Size> image_dimensions(std::string_view data) {
  if (data.size() >= 33 && data.substr(0, 8) == "\x89PNG\r\n\x1a\n" &&
      read_image_uint(data, 8, 4, false) == 13 &&
      data.substr(12, 4) == "IHDR") {
    const uint32_t width = read_image_uint(data, 16, 4, false);
    const uint32_t height = read_image_uint(data, 20, 4, false);
    if (width > INT32_MAX || height > INT32_MAX ||
        static_cast<uint8_t>(data[24]) > 8) {
      return std::nullopt;
    }
    constexpr size_t kChunkOverhead = 12;
    for (size_t offset = 33; data.size() - offset >= kChunkOverhead;) {
      const uint32_t length = read_image_uint(data, offset, 4, false);
      const std::string_view type = data.substr(offset + 4, 4);
      if (length > data.size() - offset - kChunkOverhead || type == "acTL" ||
          type == "fcTL" || type == "fdAT") {
        return std::nullopt;
      }
      if (type == "IEND") {
        if (length == 0 && data.size() - offset == kChunkOverhead) {
          return cv::Size(width, height);
        }
        return std::nullopt;
      }
      offset += length + kChunkOverhead;
    }
    return std::nullopt;
  }
  if (data.size() >= 2 && static_cast<uint8_t>(data[0]) == 0xff &&
      static_cast<uint8_t>(data[1]) == 0xd8) {
    return jpeg_dimensions(data);
  }
  if (data.size() >= 12 && data.substr(0, 4) == "RIFF" &&
      data.substr(8, 4) == "WEBP") {
    return webp_dimensions(data);
  }
  return std::nullopt;
}

int32_t open_decoder_buffer(const char* name) {
  const int32_t fd = memfd_create(name, MFD_CLOEXEC);
  if (fd < 0 || fd > STDERR_FILENO) {
    return fd;
  }
  const int32_t relocated = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
  close(fd);
  return relocated;
}

bool wait_for_decoder(pid_t pid,
                      std::chrono::steady_clock::time_point deadline) {
  int32_t status = 0;
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t result = waitpid(pid, &status, WNOHANG);
    if (result == pid) {
      return WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    if (result < 0 && errno != EINTR) {
      return false;
    }
    std::this_thread::sleep_until(std::min(
        deadline,
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1)));
  }
  // Check ownership before signalling in case the child already exited.
  pid_t result;
  do {
    result = waitpid(pid, &status, WNOHANG);
  } while (result < 0 && errno == EINTR);
  if (result == 0) {
    kill(pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
  }
  LOG(WARNING) << "Image decoder exceeded its wall-clock deadline";
  return false;
}

std::string image_decode_worker_path() {
  if (const char* path = std::getenv("XLLM_IMAGE_DECODE_WORKER");
      path && *path) {
    return path;
  }
  const auto find_sibling = [](const std::filesystem::path& binary) {
    const auto sibling = binary.parent_path() / "xllm_image_decode_worker";
    return !binary.empty() && access(sibling.c_str(), X_OK) == 0
               ? sibling.string()
               : std::string{};
  };
  std::error_code error;
  const auto executable =
      std::filesystem::read_symlink("/proc/self/exe", error);
  if (std::string path = find_sibling(executable); !path.empty()) {
    return path;
  }
  static int32_t library_anchor = 0;
  Dl_info library_info{};
  if (dladdr(&library_anchor, &library_info) != 0) {
    if (std::string path = find_sibling(library_info.dli_fname);
        !path.empty()) {
      return path;
    }
  }
#ifdef XLLM_IMAGE_DECODE_WORKER_BUILD_PATH
  return XLLM_IMAGE_DECODE_WORKER_BUILD_PATH;
#else
  return {};
#endif
}

bool decode_in_worker(std::string_view input,
                      cv::Size size,
                      int32_t channels,
                      int32_t timeout_ms,
                      int32_t memory_mib,
                      torch::Tensor& output) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  const int32_t in = open_decoder_buffer("xllm-image-input");
  if (in < 0) {
    return false;
  }
  ScopeGuard close_in([in] { close(in); });
  const int32_t out = open_decoder_buffer("xllm-image-output");
  if (out < 0) {
    return false;
  }
  ScopeGuard close_out([out] { close(out); });
  size_t offset = 0;
  while (offset < input.size()) {
    const ssize_t n =
        pwrite(in, input.data() + offset, input.size() - offset, offset);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return false;
    }
    offset += n;
  }

  posix_spawn_file_actions_t actions;
  if (posix_spawn_file_actions_init(&actions) != 0) {
    return false;
  }
  ScopeGuard destroy_actions(
      [&actions] { posix_spawn_file_actions_destroy(&actions); });
  if (posix_spawn_file_actions_adddup2(&actions, in, STDIN_FILENO) != 0 ||
      posix_spawn_file_actions_adddup2(&actions, out, STDOUT_FILENO) != 0) {
    return false;
  }
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 34)
  if (posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1) !=
      0) {
    return false;
  }
#endif
  std::string path = image_decode_worker_path();
  std::string width = std::to_string(size.width);
  std::string height = std::to_string(size.height);
  std::string depth = std::to_string(channels);
  std::string limit = std::to_string(memory_mib);
  char* args[] = {path.data(),
                  width.data(),
                  height.data(),
                  depth.data(),
                  limit.data(),
                  nullptr};
  pid_t pid = 0;
  const int32_t error =
      posix_spawn(&pid, path.c_str(), &actions, nullptr, args, environ);
  if (error != 0) {
    LOG(WARNING) << "Could not start image decoder: " << strerror(error);
    return false;
  }
  if (!wait_for_decoder(pid, deadline)) {
    return false;
  }
  const size_t bytes = static_cast<size_t>(size.width) * size.height * channels;
  struct stat result;
  if (fstat(out, &result) != 0 || result.st_size != static_cast<off_t>(bytes)) {
    return false;
  }
  auto tensor =
      torch::empty({size.height, size.width, channels}, torch::kUInt8);
  auto* pixels = tensor.data_ptr<uint8_t>();
  offset = 0;
  while (offset < bytes) {
    const ssize_t n = pread(out, pixels + offset, bytes - offset, offset);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n <= 0) {
      return false;
    }
    offset += n;
  }
  output = tensor.permute({2, 0, 1});
  return true;
}

}  // namespace

ImageDecodeBudget::ImageDecodeBudget()
    : ImageDecodeBudget(
          static_cast<uint64_t>(std::max(
              0,
              MultimodalConfig::get_instance().image_decode_request_mib())) *
          1024 * 1024) {}

bool ImageDecodeBudget::reserve(uint64_t bytes) {
  if (bytes > max_bytes_) {
    return false;
  }
  uint64_t used = used_bytes_.load(std::memory_order_relaxed);
  while (used <= max_bytes_ - bytes) {
    if (used_bytes_.compare_exchange_weak(
            used, used + bytes, std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

bool OpenCVImageDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                bool preserve_alpha,
                                ImageDecodeBudget* budget) {
  t.reset();
  if (raw_data.empty() || raw_data.size() > kMaxEncodedImageBytes) {
    LOG(ERROR) << "opencv image decode got empty or oversized data";
    return false;
  }
  const auto dimensions = image_dimensions(raw_data);
  const auto& config = MultimodalConfig::get_instance();
  if (config.image_decode_max_pixels() <= 0 ||
      config.image_decode_max_dimension() <= 0 ||
      config.image_decode_request_mib() <= 0 ||
      config.image_decode_total_mib() <= 0 ||
      config.image_decode_timeout_ms() <= 0 ||
      config.image_decode_worker_mib() <= 0) {
    LOG(ERROR) << "Image decode configuration requires positive pixel, "
                  "dimension, request budget, process budget, worker memory "
                  "and timeout limits";
    return false;
  }
  if (!dimensions || dimensions->width <= 0 || dimensions->height <= 0 ||
      dimensions->width > config.image_decode_max_dimension() ||
      dimensions->height > config.image_decode_max_dimension()) {
    LOG(WARNING)
        << "Image requires a supported JPEG, static PNG, or static WebP header "
           "within the original dimension limits";
    return false;
  }
  const uint64_t pixels = static_cast<uint64_t>(dimensions->width) *
                          static_cast<uint64_t>(dimensions->height);
  constexpr uint64_t kDecodeBytesPerPixel = 16;
  if (pixels > static_cast<uint64_t>(config.image_decode_max_pixels()) ||
      pixels > UINT64_MAX / kDecodeBytesPerPixel) {
    LOG(WARNING) << "Image exceeds original pixel limit";
    return false;
  }
  const uint64_t decode_bytes = pixels * kDecodeBytesPerPixel;
  const uint64_t total_budget =
      static_cast<uint64_t>(config.image_decode_total_mib()) * 1024 * 1024;
  DecodeMemoryReservation reservation(inflight_image_bytes);
  if (!reservation.acquire(decode_bytes, total_budget)) {
    LOG(WARNING) << "Image exceeds process-wide in-flight decode budget";
    return false;
  }
  const int32_t channels = preserve_alpha ? 4 : 3;
  const uint64_t output_bytes = pixels * channels;
  ImageDecodeBudget local_budget;
  if (!(budget ? budget : &local_budget)->reserve(output_bytes)) {
    LOG(WARNING) << "Image exceeds cumulative request decoded image budget";
    return false;
  }
  try {
    return decode_in_worker(raw_data,
                            *dimensions,
                            channels,
                            config.image_decode_timeout_ms(),
                            config.image_decode_worker_mib(),
                            t);
  } catch (const std::bad_alloc&) {
    LOG(WARNING) << "Could not allocate image decoder output";
  } catch (const c10::Error& error) {
    LOG(WARNING) << "Could not create image decoder output: "
                 << error.what_without_backtrace();
  }
  return false;
}

bool OpenCVImageEncoder::encode(const torch::Tensor& t, std::string& raw_data) {
  if (!valid(t)) {
    return false;
  }

  auto img = t.permute({1, 2, 0}).contiguous();
  cv::Mat mat(img.size(0), img.size(1), CV_32FC3, img.data_ptr<float>());

  cv::Mat mat_8u;
  mat.convertTo(mat_8u, CV_8UC3, 255.0);

  // rgb -> bgr
  cv::cvtColor(mat_8u, mat_8u, cv::COLOR_RGB2BGR);

  std::vector<uchar> data;
  if (!cv::imencode(".png", mat_8u, data)) {
    LOG(ERROR) << "image encode failed";
    return false;
  }

  raw_data.assign(data.begin(), data.end());
  return true;
}

bool OpenCVImageEncoder::valid(const torch::Tensor& t) {
  if (t.dim() != 3 || t.size(0) != 3) {
    LOG(ERROR) << "input tensor must be 3HW  tensor";
    return false;
  }

  if (t.scalar_type() != torch::kFloat32 || !t.device().is_cpu()) {
    LOG(ERROR) << "tensor must be cpu float32";
    return false;
  }

  return true;
}

bool FFmpegVideoDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                VideoMetadata& metadata) {
  MemoryVideoReader reader(reinterpret_cast<const uint8_t*>(raw_data.data()),
                           raw_data.size());

  if (!reader.init(metadata) || !reader.read(t, metadata)) {
    LOG(INFO) << "video decode failed";
    return false;
  }
  return true;
}

bool FFmpegAudioDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                AudioMetadata& metadata,
                                int64_t target_sr,
                                int32_t target_channels) {
  MemoryAudioReader reader(reinterpret_cast<const uint8_t*>(raw_data.data()),
                           raw_data.size(),
                           target_sr,
                           target_channels,
                           max_duration_s_);

  if (!reader.init(metadata) || !reader.read(t, metadata)) {
    LOG(INFO) << "audio decode failed";
    return false;
  }
  return true;
}

// ---- MemoryMediaWriter (in-memory encoding base class) ----

namespace {

struct MemWriteCtx {
  std::vector<uint8_t>* buf;
  int64_t pos;
};

struct Writer {
  static int32_t write(void* opaque, uint8_t* buf, int32_t buf_size) {
    auto* mc = static_cast<MemWriteCtx*>(opaque);
    int64_t end_pos = mc->pos + buf_size;
    if (end_pos > static_cast<int64_t>(mc->buf->size())) {
      mc->buf->resize(static_cast<size_t>(end_pos), 0);
    }
    std::memcpy(mc->buf->data() + mc->pos, buf, static_cast<size_t>(buf_size));
    mc->pos = end_pos;
    return buf_size;
  }

  static int64_t seek(void* opaque, int64_t offset, int32_t whence) {
    auto* mc = static_cast<MemWriteCtx*>(opaque);
    if (whence == AVSEEK_SIZE) {
      return static_cast<int64_t>(mc->buf->size());
    }
    int64_t pos = 0;
    switch (whence) {
      case SEEK_SET:
        pos = offset;
        break;
      case SEEK_CUR:
        pos = mc->pos + offset;
        break;
      case SEEK_END:
        pos = static_cast<int64_t>(mc->buf->size()) + offset;
        break;
      default:
        return AVERROR(EINVAL);
    }
    if (pos < 0) {
      return AVERROR(EINVAL);
    }
    mc->pos = pos;
    return pos;
  }
};

// Adds a stream carrying codec_ctx's parameters to the output format.
AVStream* add_stream(AVFormatContext* out, AVCodecContext* codec_ctx) {
  AVStream* stream = avformat_new_stream(out, nullptr);
  if (!stream) {
    return nullptr;
  }
  stream->time_base = codec_ctx->time_base;
  if (avcodec_parameters_from_context(stream->codecpar, codec_ctx) < 0) {
    return nullptr;
  }
  return stream;
}

// Both encoders hand packet ownership and stream interleaving to the muxer.
int32_t write_encoded_packets(AVFormatContext* format,
                              AVCodecContext* codec,
                              AVStream* stream,
                              AVPacket* packet) {
  int32_t packet_count = 0;
  int32_t result = 0;
  while ((result = avcodec_receive_packet(codec, packet)) >= 0) {
    // CFR video uses one codec time-base tick per frame. Without a duration,
    // MP4 can exclude the last frame from its presentation interval.
    if (codec->codec_type == AVMEDIA_TYPE_VIDEO && packet->duration == 0) {
      packet->duration = 1;
    }
    av_packet_rescale_ts(packet, codec->time_base, stream->time_base);
    packet->stream_index = stream->index;
    result = av_interleaved_write_frame(format, packet);
    av_packet_unref(packet);
    if (result < 0) {
      return result;
    }
    ++packet_count;
  }
  return result == AVERROR(EAGAIN) || result == AVERROR_EOF ? packet_count
                                                            : result;
}

}  // namespace

class MemoryMediaWriter {
 public:
  MemoryMediaWriter() = default;

  virtual ~MemoryMediaWriter() {
    if (pkt_) {
      av_packet_free(&pkt_);
    }
    if (codec_ctx_) {
      avcodec_free_context(&codec_ctx_);
    }
    if (fmt_ctx_) {
      if (header_written_ && !finished_) {
        av_write_trailer(fmt_ctx_);
      }
      avformat_free_context(fmt_ctx_);
    }
    if (avio_ctx_) {
      av_freep(&avio_ctx_->buffer);
      avio_context_free(&avio_ctx_);
    }
  }

 protected:
  bool init_memory_output_context(const char* format) {
    uint8_t* avio_buffer =
        static_cast<uint8_t*>(av_malloc(static_cast<size_t>(kAvioBufferSize)));
    if (avio_buffer == nullptr) {
      return false;
    }

    avio_ctx_ = avio_alloc_context(avio_buffer,
                                   kAvioBufferSize,
                                   1,
                                   &write_ctx_,
                                   nullptr,
                                   &Writer::write,
                                   &Writer::seek);
    if (avio_ctx_ == nullptr) {
      av_freep(reinterpret_cast<void**>(&avio_buffer));
      return false;
    }
    avio_ctx_->seekable = AVIO_SEEKABLE_NORMAL;

    const AVOutputFormat* output_format =
        av_guess_format(format, nullptr, nullptr);
    if (output_format == nullptr) {
      LOG(ERROR) << "MemoryMediaWriter: no muxer for " << format;
      return false;
    }

    if (avformat_alloc_output_context2(
            &fmt_ctx_, output_format, nullptr, nullptr) < 0 ||
        fmt_ctx_ == nullptr) {
      return false;
    }
    fmt_ctx_->pb = avio_ctx_;
    fmt_ctx_->flags |= AVFMT_FLAG_CUSTOM_IO;
    return true;
  }

  bool init(const char* format,
            AVCodecID codec_id,
            int32_t width,
            int32_t height,
            double fps,
            AVPixelFormat pix_fmt,
            AVDictionary** opts = nullptr) {
    const AVCodec* codec = avcodec_find_encoder(codec_id);
    if (!codec) {
      LOG(ERROR) << "MemoryMediaWriter: encoder not found, codec_id="
                 << avcodec_get_name(codec_id);
      return false;
    }

    if (!init_memory_output_context(format)) {
      return false;
    }

    if (!std::isfinite(fps) || fps <= 0.0) {
      LOG(ERROR) << "MemoryMediaWriter: fps must be finite and positive";
      return false;
    }
    const AVRational frame_rate = av_d2q(fps, 1000000);
    if (frame_rate.num <= 0 || frame_rate.den <= 0) {
      LOG(ERROR) << "MemoryMediaWriter: invalid fps " << fps;
      return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }

    codec_ctx_->width = width;
    codec_ctx_->height = height;
    codec_ctx_->time_base = av_inv_q(frame_rate);
    codec_ctx_->framerate = frame_rate;
    codec_ctx_->pix_fmt = pix_fmt;

    if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
      codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    if (avcodec_open2(codec_ctx_, codec, opts) < 0) {
      LOG(ERROR) << "MemoryMediaWriter: avcodec_open2 failed for "
                 << codec->name;
      return false;
    }

    stream_ = xllm::add_stream(fmt_ctx_, codec_ctx_);
    if (!stream_) {
      return false;
    }

    pkt_ = av_packet_alloc();
    if (!pkt_) {
      return false;
    }

    LOG(INFO) << "MemoryMediaWriter: initialized " << codec->name << " ["
              << format << "] " << width << "x" << height << " @ " << fps
              << " fps";
    return true;
  }

  bool send_frame(AVFrame* frame) {
    if (avcodec_send_frame(codec_ctx_, frame) < 0) {
      return false;
    }
    return drain_packets();
  }

  bool finish() {
    const int32_t result = av_write_trailer(fmt_ctx_);
    finished_ = true;
    avio_flush(avio_ctx_);
    return result >= 0;
  }

  bool write_header() {
    if (header_written_) {
      return true;
    }
    if (avformat_write_header(fmt_ctx_, nullptr) < 0) {
      LOG(ERROR) << "MemoryMediaWriter: avformat_write_header failed";
      return false;
    }
    header_written_ = true;
    return true;
  }

  std::vector<uint8_t> take_output() { return std::move(out_buf_); }

  bool drain_packets() {
    return write_encoded_packets(fmt_ctx_, codec_ctx_, stream_, pkt_) >= 0;
  }

  AVFormatContext* fmt_ctx_ = nullptr;
  AVIOContext* avio_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVStream* stream_ = nullptr;
  MemWriteCtx write_ctx_{&out_buf_, 0};
  std::vector<uint8_t> out_buf_;
  bool header_written_ = false;
  bool finished_ = false;
};

class MemoryAudioWriter final {
 public:
  MemoryAudioWriter() = default;

  ~MemoryAudioWriter() {
    av_packet_free(&packet_);
    av_frame_free(&frame_);
    swr_free(&swr_ctx_);
    avcodec_free_context(&codec_ctx_);
  }

  // Set up the AAC encoder and a FLTP resampler for `channels` planar-float
  // input at `sample_rate`.
  bool open(int32_t sample_rate, int32_t channels, AVFormatContext* format) {
    const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!codec) {
      LOG(ERROR) << "MemoryAudioWriter: AAC encoder not available";
      return false;
    }
    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }
    codec_ctx_->bit_rate = 192000;
    codec_ctx_->sample_rate = sample_rate;
    codec_ctx_->time_base = {1, sample_rate};
    codec_ctx_->sample_fmt = AV_SAMPLE_FMT_FLTP;
    if (codec->sample_fmts) {
      codec_ctx_->sample_fmt = codec->sample_fmts[0];
      for (const AVSampleFormat* sample_fmt = codec->sample_fmts;
           *sample_fmt != AV_SAMPLE_FMT_NONE;
           ++sample_fmt) {
        if (*sample_fmt == AV_SAMPLE_FMT_FLTP) {
          codec_ctx_->sample_fmt = *sample_fmt;
          break;
        }
      }
    }
    av_channel_layout_default(&codec_ctx_->ch_layout, channels);
    if (format->oformat->flags & AVFMT_GLOBALHEADER) {
      codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    if (avcodec_open2(codec_ctx_, codec, nullptr) < 0) {
      LOG(ERROR) << "MemoryAudioWriter: failed to open AAC encoder";
      return false;
    }

    AVChannelLayout input_layout;
    av_channel_layout_default(&input_layout, channels);
    const bool swr_ok = swr_alloc_set_opts2(&swr_ctx_,
                                            &codec_ctx_->ch_layout,
                                            codec_ctx_->sample_fmt,
                                            sample_rate,
                                            &input_layout,
                                            AV_SAMPLE_FMT_FLTP,
                                            sample_rate,
                                            0,
                                            nullptr) >= 0 &&
                        swr_ctx_ && swr_init(swr_ctx_) >= 0;
    av_channel_layout_uninit(&input_layout);
    if (!swr_ok) {
      LOG(ERROR) << "MemoryAudioWriter: failed to initialize audio resampler";
      return false;
    }

    frame_size_ = codec_ctx_->frame_size > 0 ? codec_ctx_->frame_size : 1024;
    frame_ = av_frame_alloc();
    if (!frame_) {
      return false;
    }
    frame_->format = codec_ctx_->sample_fmt;
    frame_->sample_rate = sample_rate;
    frame_->nb_samples = frame_size_;
    if (av_channel_layout_copy(&frame_->ch_layout, &codec_ctx_->ch_layout) <
            0 ||
        av_frame_get_buffer(frame_, 0) < 0) {
      return false;
    }
    packet_ = av_packet_alloc();
    if (!packet_) {
      return false;
    }
    stream_ = xllm::add_stream(format, codec_ctx_);
    if (!stream_) {
      return false;
    }
    format_ = format;
    channels_ = channels;
    return true;
  }

  bool write_frame(const float* audio_ptr,
                   int64_t samples,
                   int32_t valid_samples) {
    if (av_frame_make_writable(frame_) < 0 ||
        av_samples_set_silence(
            frame_->data, 0, frame_size_, channels_, codec_ctx_->sample_fmt) <
            0) {
      return false;
    }
    const uint8_t* input_data[AV_NUM_DATA_POINTERS] = {};
    for (int32_t channel = 0; channel < channels_; ++channel) {
      input_data[channel] = reinterpret_cast<const uint8_t*>(
          audio_ptr + channel * samples + sample_offset_);
    }
    const int32_t converted_samples = swr_convert(
        swr_ctx_, frame_->data, frame_size_, input_data, valid_samples);
    if (converted_samples != valid_samples) {
      LOG(ERROR) << "MemoryAudioWriter: audio conversion failed";
      return false;
    }
    frame_->nb_samples = frame_size_;
    frame_->pts = audio_pts_;
    if (!send_frame(frame_)) {
      return false;
    }
    sample_offset_ += valid_samples;
    audio_pts_ += frame_size_;
    return true;
  }

  // Encode complete AAC frames through a video-frame boundary. A partial
  // frame is retained until the next boundary and padded only during finish.
  bool write_until(const torch::Tensor& audio,
                   int64_t end_sample,
                   bool pad_final = false) {
    const int64_t samples = audio.size(1);
    const float* audio_ptr = audio.data_ptr<float>();
    const int64_t target_sample = std::min(end_sample, samples);
    while (target_sample - sample_offset_ >= frame_size_) {
      if (!write_frame(audio_ptr, samples, frame_size_)) {
        return false;
      }
    }
    if (pad_final && sample_offset_ < target_sample) {
      return write_frame(audio_ptr,
                         samples,
                         static_cast<int32_t>(target_sample - sample_offset_));
    }
    return true;
  }

  bool finish(const torch::Tensor& audio) {
    return write_until(audio, audio.size(1), /*pad_final=*/true) &&
           send_frame(nullptr) && packet_count_ > 0;
  }

 private:
  bool send_frame(AVFrame* frame) {
    if (avcodec_send_frame(codec_ctx_, frame) < 0) {
      return false;
    }
    const int32_t packets =
        write_encoded_packets(format_, codec_ctx_, stream_, packet_);
    if (packets < 0) {
      return false;
    }
    packet_count_ += packets;
    return true;
  }

  // The muxer owns the format and stream; this encoder only borrows them.
  AVFormatContext* format_ = nullptr;
  AVStream* stream_ = nullptr;
  AVPacket* packet_ = nullptr;
  int64_t sample_offset_ = 0;
  int64_t audio_pts_ = 0;
  int64_t packet_count_ = 0;
  AVCodecContext* codec_ctx_ = nullptr;
  SwrContext* swr_ctx_ = nullptr;
  AVFrame* frame_ = nullptr;
  int32_t frame_size_ = 1024;
  int32_t channels_ = 0;
};

template <typename Pixel>
void interleave_rgb_frame(const torch::TensorAccessor<Pixel, 3>& frame,
                          int64_t height,
                          int64_t width,
                          std::vector<uint8_t>& rgb) {
  size_t offset = 0;
  for (int64_t y = 0; y < height; ++y) {
    for (int64_t x = 0; x < width; ++x) {
      for (int64_t channel = 0; channel < 3; ++channel) {
        const Pixel value = frame[channel][y][x];
        if constexpr (std::is_same_v<Pixel, float>) {
          rgb[offset++] =
              static_cast<uint8_t>(std::clamp(value * 255.0f, 0.0f, 255.0f));
        } else {
          rgb[offset++] = value;
        }
      }
    }
  }
}

class MemoryVideoWriter final : public MemoryMediaWriter {
 public:
  MemoryVideoWriter() = default;

  ~MemoryVideoWriter() override {
    if (sws_ctx_) {
      sws_freeContext(sws_ctx_);
    }
    if (yuv_frame_) {
      av_frame_free(&yuv_frame_);
    }
  }

  bool write(const torch::Tensor& video,
             double fps,
             const std::string& format,
             std::string& raw_data) {
    return write(video, fps, format, raw_data, torch::Tensor(), 0);
  }

  bool write(const torch::Tensor& video,
             double fps,
             const std::string& format,
             std::string& raw_data,
             const torch::Tensor& audio_in,
             int32_t sample_rate) {
    torch::Tensor audio;
    if (audio_in.defined()) {
      audio = audio_in.cpu().to(torch::kFloat32).contiguous();
      if (audio.dim() == 1) {
        audio = audio.unsqueeze(0);
      }
      if (audio.dim() != 2 || audio.size(0) <= 0 ||
          audio.size(0) > AV_NUM_DATA_POINTERS || audio.size(1) <= 0 ||
          sample_rate <= 0) {
        LOG(ERROR) << "MemoryVideoWriter: invalid audio tensor "
                   << audio.sizes();
        return false;
      }
    }
    const bool packed_rgb = FFmpegVideoEncoder::is_packed_rgb24(video);
    if (video.dim() != 4 || video.size(packed_rgb ? 3 : 1) != 3) {
      LOG(ERROR)
          << "MemoryVideoWriter: expects [T,3,H,W] or packed [T,H,W,3], got "
          << video.sizes();
      return false;
    }
    const bool is_rgb8 = video.scalar_type() == torch::kUInt8;
    if ((!is_rgb8 && video.scalar_type() != torch::kFloat32) ||
        !video.device().is_cpu() || (packed_rgb && !video.is_contiguous())) {
      LOG(ERROR) << "MemoryVideoWriter: expects CPU float32 or uint8 frames "
                    "with contiguous packed RGB";
      return false;
    }

    const int64_t T = video.size(0);
    const int64_t H = video.size(packed_rgb ? 1 : 2);
    const int64_t W = video.size(packed_rgb ? 2 : 3);
    if (T == 0 || H == 0 || W == 0) {
      LOG(ERROR) << "MemoryVideoWriter: empty dimensions T=" << T << " H=" << H
                 << " W=" << W;
      return false;
    }

    AVCodecID codec_id;
    AVPixelFormat pix_fmt;
    AVDictionary* opts = nullptr;
    ScopeGuard opts_guard([&opts] { av_dict_free(&opts); });

    if (format == "avi") {
      codec_id = AV_CODEC_ID_MJPEG;
      pix_fmt = AV_PIX_FMT_YUVJ420P;
    } else {
      const AVCodec* x264_codec = avcodec_find_encoder_by_name("libx264");

      if (x264_codec) {
        codec_id = x264_codec->id;
        pix_fmt = AV_PIX_FMT_YUV420P;
        av_dict_set(&opts, "crf", "18", 0);
        av_dict_set(&opts, "preset", "medium", 0);
        av_dict_set(&opts, "profile", "high", 0);
        av_dict_set(&opts, "level", "4.1", 0);
        LOG(INFO) << "Using libx264 H.264 encoder with CRF=18";
      } else {
        codec_id = AV_CODEC_ID_MPEG4;
        pix_fmt = AV_PIX_FMT_YUV420P;
        av_dict_set(&opts, "mbd", "2", 0);
        LOG(WARNING) << "libx264 not available, using MPEG4 fallback";
      }
    }

    if (!init(format.c_str(),
              codec_id,
              static_cast<int32_t>(W),
              static_cast<int32_t>(H),
              fps,
              pix_fmt,
              &opts)) {
      return false;
    }

    MemoryAudioWriter audio_writer;
    if (audio.defined() && !audio_writer.open(
                               /*sample_rate=*/sample_rate,
                               /*channels=*/static_cast<int32_t>(audio.size(0)),
                               fmt_ctx_)) {
      return false;
    }
    if (!write_header()) {
      return false;
    }

    sws_ctx_ = sws_getContext(static_cast<int32_t>(W),
                              static_cast<int32_t>(H),
                              AV_PIX_FMT_RGB24,
                              static_cast<int32_t>(W),
                              static_cast<int32_t>(H),
                              pix_fmt,
                              SWS_BILINEAR,
                              nullptr,
                              nullptr,
                              nullptr);
    if (!sws_ctx_) {
      LOG(ERROR) << "MemoryVideoWriter: sws_getContext failed";
      return false;
    }

    yuv_frame_ = av_frame_alloc();
    if (!yuv_frame_) {
      return false;
    }
    yuv_frame_->format = pix_fmt;
    yuv_frame_->width = static_cast<int32_t>(W);
    yuv_frame_->height = static_cast<int32_t>(H);
    if (av_frame_get_buffer(yuv_frame_, 0) < 0) {
      return false;
    }

    const int64_t stride = W * 3;
    const int64_t frame_bytes = H * stride;
    // swscale may read up to 16 bytes beyond the input plane.
    constexpr int64_t kRgbPlanePadding = 16;
    std::vector<uint8_t> rgb_buf(
        static_cast<size_t>(frame_bytes + kRgbPlanePadding));
    const uint8_t* packed_data =
        packed_rgb ? video.const_data_ptr<uint8_t>() : nullptr;
    int64_t pts = 0;

    for (int64_t t = 0; t < T; ++t) {
      const uint8_t* rgb_data = rgb_buf.data();
      if (packed_rgb) {
        rgb_data = packed_data + t * frame_bytes;
        if (t == T - 1) {
          std::memcpy(
              rgb_buf.data(), rgb_data, static_cast<size_t>(frame_bytes));
          rgb_data = rgb_buf.data();
        }
      } else if (is_rgb8) {
        interleave_rgb_frame(video.accessor<uint8_t, 4>()[t], H, W, rgb_buf);
      } else {
        interleave_rgb_frame(video.accessor<float, 4>()[t], H, W, rgb_buf);
      }

      const uint8_t* src_data[1] = {rgb_data};
      int32_t src_linesize[1] = {static_cast<int32_t>(stride)};

      if (av_frame_make_writable(yuv_frame_) < 0) {
        return false;
      }
      sws_scale(sws_ctx_,
                src_data,
                src_linesize,
                0,
                static_cast<int32_t>(H),
                yuv_frame_->data,
                yuv_frame_->linesize);
      yuv_frame_->pts = pts++;

      if (!send_frame(yuv_frame_)) {
        return false;
      }
      if (audio.defined() &&
          !audio_writer.write_until(
              audio,
              av_rescale_q(
                  pts, codec_ctx_->time_base, AVRational{1, sample_rate}))) {
        return false;
      }
    }

    if (!send_frame(nullptr) ||
        (audio.defined() && !audio_writer.finish(audio)) || !finish()) {
      return false;
    }

    auto out = take_output();
    raw_data.assign(out.begin(), out.end());

    LOG(INFO) << "MemoryVideoWriter: encoded " << T << " frames (" << W << "x"
              << H << ") at " << fps << " fps [" << format << "], output "
              << out.size() << " bytes";
    return true;
  }

 private:
  SwsContext* sws_ctx_ = nullptr;
  AVFrame* yuv_frame_ = nullptr;
};

bool FFmpegVideoEncoder::encode(const torch::Tensor& video,
                                double fps,
                                const std::string& format,
                                std::string& raw_data) {
  MemoryVideoWriter writer;
  return writer.write(video, fps, format, raw_data);
}

bool FFmpegVideoEncoder::encode(const torch::Tensor& video,
                                const torch::Tensor& audio,
                                double fps,
                                int32_t sample_rate,
                                const std::string& format,
                                std::string& raw_data) {
  if (!audio.defined()) {
    return false;
  }
  MemoryVideoWriter writer;
  return writer.write(video,
                      fps,
                      format,
                      raw_data,
                      audio,
                      /*sample_rate=*/sample_rate);
}

}  // namespace xllm
