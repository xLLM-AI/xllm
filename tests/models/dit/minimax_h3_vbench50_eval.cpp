/* Copyright 2026 The xLLM Authors.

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

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <torch/torch.h>

#if defined(USE_NPU)
#include <acl/acl.h>
#include <pybind11/embed.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/config/dit_config.h"
#include "core/framework/dit_cache/dit_cache_config.h"
#include "core/framework/model/dit_model_output.h"
#include "core/framework/model/dit_model_params.h"
#include "core/framework/model_context/dit_model_context.h"
#include "core/framework/model_loader/dit_model_loader.h"
#include "core/framework/parallel_state/dit_collective_communicator.h"
#include "core/platform/device.h"
#if defined(USE_NPU)
#include "core/platform/npu/startup.h"
#endif
#include "core/util/utils.h"
#include "models/model_registry.h"

DEFINE_int32(eval_global_rank, 0, "Global rank in [0, eval_world_size).");
DEFINE_int32(eval_world_size, 8, "Total number of DiT ranks.");
DEFINE_int32(eval_tp_size, 4, "DiT tensor-parallel size.");
DEFINE_int32(eval_sp_size, 2, "DiT sequence-parallel size.");
DEFINE_int32(eval_cfg_size, 1, "DiT CFG-parallel size.");
DEFINE_int32(eval_vae_size, 1, "DiT VAE-parallel size.");
DEFINE_int32(eval_device_index, 0, "Local NPU device index.");
DEFINE_string(eval_master_addr, "127.0.0.1:29500", "TCPStore master addr:port.");
DEFINE_string(eval_model_dir, "", "Path to MiniMax-H3 FL2VA model_index root.");
DEFINE_string(eval_prompt_manifest, "", "Path to prompt_embeds/manifest.json.");
DEFINE_string(eval_output_dir, "", "Directory for raw outputs and rank JSONL.");
DEFINE_int32(eval_width, 960, "Output video width.");
DEFINE_int32(eval_height, 544, "Output video height.");
DEFINE_int32(eval_num_frames, 124, "Output video frame count.");
DEFINE_double(eval_video_fps, 24.0, "Output video FPS.");
DEFINE_int32(eval_audio_sampling_rate, 32000, "Output audio sampling rate.");
DEFINE_int32(eval_num_inference_steps,
             49,
             "Joint DiT steps (50 sigma points => 49 steps).");
DEFINE_string(eval_mode,
              "both_sequential",
              "baseline | candidate | both_sequential | both_paired.");
DEFINE_int32(eval_warmup_count,
             2,
             "Number of leading manifest samples used for untimed warmup.");
DEFINE_int32(eval_max_samples,
             0,
             "Max timed samples to run (0 = all samples in manifest).");
DEFINE_string(eval_only_ids,
              "",
              "Optional comma-separated sample IDs (overrides max_samples).");
DEFINE_bool(eval_dump_raw, true, "Save raw frames.npy and audio.npy on rank 0.");
DEFINE_double(eval_accel_threshold, 0.3, "Candidate spectral gate threshold.");
DEFINE_double(eval_accel_power, 3.0, "Candidate spectral gate power.");
DEFINE_double(eval_accel_raic_gain, 1.0, "Candidate RAIC gain.");
DEFINE_double(eval_accel_raic_gain_audio,
              -1.0,
              "Candidate audio RAIC gain (<0 inherits eval_accel_raic_gain).");
DEFINE_int64(eval_accel_max_consecutive_reuse,
             0,
             "Candidate max consecutive reuse steps (0 = unlimited).");
DEFINE_bool(eval_accel_force_last_step_refresh,
            true,
            "Candidate force refresh on final joint step(s).");
DEFINE_int64(eval_accel_warmup_full_steps,
             1,
             "Candidate leading full-DiT warmup steps.");
DEFINE_int64(eval_accel_tail_full_steps,
             1,
             "Candidate trailing full-DiT steps when force_last_step_refresh=true.");
DEFINE_double(eval_accel_sgve_beta_video,
              1.0,
              "Candidate video SGVE extrapolation damping factor.");
DEFINE_double(eval_accel_sgve_beta_audio,
              1.0,
              "Candidate audio SGVE extrapolation damping factor.");
DEFINE_bool(eval_accel_use_denoised_x0_extrap,
            false,
            "Candidate extrapolate/hold in clean denoised x1 prediction space.");
DEFINE_double(eval_accel_audio_gate_weight,
              0.0,
              "Candidate audio latent relative L1 weight in joint gate.");
DEFINE_double(eval_accel_alpha_max, 4.0, "Candidate SGVE alpha bound.");
DEFINE_double(eval_accel_min_secant_norm_sq,
              1e-12,
              "Candidate SGVE min secant norm squared.");
DEFINE_bool(eval_accel_use_3d_fft,
            true,
            "Candidate enable 3D FFT spectral gate.");
DEFINE_bool(eval_accel_log_steps,
            true,
            "Emit H3_DENOISE_SUMMARY / H3_DENOISE_STEP logs.");

namespace {

struct PromptEntry final {
  int32_t id = 0;
  int32_t index = 0;
  int64_t seed = 0;
  int64_t seq_len = 0;
  int64_t hidden_dim = 0;
  int64_t tag_fill = 1;
  std::string file_path;
  std::string sha256;
};

struct MemorySnapshot final {
  int64_t allocated_peak_bytes = 0;
  int64_t reserved_peak_bytes = 0;
  int64_t acl_used_bytes = 0;
  int64_t acl_free_bytes = 0;
  int64_t acl_total_bytes = 0;
};

std::unordered_set<int32_t> parse_id_filter(const std::string& raw) {
  std::unordered_set<int32_t> ids;
  if (raw.empty()) {
    return ids;
  }
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      ids.insert(static_cast<int32_t>(std::stoi(item)));
    }
  }
  return ids;
}

std::vector<PromptEntry> load_manifest(const std::string& manifest_path) {
  std::ifstream input(manifest_path);
  CHECK(input.good()) << "Failed to open prompt manifest: " << manifest_path;
  nlohmann::json root;
  input >> root;
  const std::filesystem::path base_dir =
      std::filesystem::path(manifest_path).parent_path();
  std::vector<PromptEntry> entries;
  const auto& samples = root.at("samples");
  entries.reserve(samples.size());
  for (const auto& s : samples) {
    PromptEntry e;
    e.id = s.at("id").get<int32_t>();
    e.index = s.at("index").get<int32_t>();
    e.seed = s.at("seed").get<int64_t>();
    e.seq_len = s.at("seq_len").get<int64_t>();
    const auto shape = s.at("shape").get<std::vector<int64_t>>();
    CHECK_EQ(shape.size(), static_cast<size_t>(3));
    CHECK_EQ(shape[0], 1);
    CHECK_EQ(shape[1], e.seq_len);
    e.hidden_dim = shape[2];
    e.tag_fill = s.value("prompt_token_tags_fill", int64_t{1});
    e.file_path = (base_dir / s.at("file").get<std::string>()).string();
    e.sha256 = s.at("sha256").get<std::string>();
    entries.emplace_back(std::move(e));
  }
  return entries;
}

torch::Tensor load_bf16_prompt_embed(const PromptEntry& entry) {
  std::ifstream input(entry.file_path, std::ios::binary | std::ios::ate);
  CHECK(input.good()) << "Failed to open prompt embed: " << entry.file_path;
  const std::streamsize file_size = input.tellg();
  const int64_t expected_bytes =
      entry.seq_len * entry.hidden_dim * static_cast<int64_t>(sizeof(uint16_t));
  CHECK_EQ(static_cast<int64_t>(file_size), expected_bytes)
      << "Prompt embed byte size mismatch: " << entry.file_path;
  input.seekg(0, std::ios::beg);
  torch::Tensor out = torch::empty(
      {1, entry.seq_len, entry.hidden_dim},
      torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
  CHECK(input.read(reinterpret_cast<char*>(out.data_ptr()), file_size).good())
      << "Failed to read prompt embed: " << entry.file_path;
  return out;
}

void write_npy(const std::filesystem::path& path,
               const char* descr,
               const std::vector<int64_t>& shape,
               const void* data,
               size_t num_bytes) {
  std::filesystem::create_directories(path.parent_path());
  std::ostringstream shape_ss;
  shape_ss << "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    shape_ss << shape[i];
    if (shape.size() == 1 || i + 1 < shape.size()) {
      shape_ss << ",";
    }
    if (i + 1 < shape.size()) {
      shape_ss << " ";
    }
  }
  shape_ss << ")";
  std::string header = "{'descr': '" + std::string(descr) +
                       "', 'fortran_order': False, 'shape': " + shape_ss.str() +
                       ", }";
  // Pad total (10-byte preamble + header + '\n') to a multiple of 64 bytes.
  const size_t base_len = 10 + header.size() + 1;
  const size_t pad = (64 - (base_len % 64)) % 64;
  header.append(pad, ' ');
  header.push_back('\n');
  const uint16_t header_len = static_cast<uint16_t>(header.size());

  const std::filesystem::path tmp_path = path.string() + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
  CHECK(out.good()) << "Failed to open output NPY: " << tmp_path;
  const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 0x01, 0x00};
  out.write(reinterpret_cast<const char*>(magic), sizeof(magic));
  out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(num_bytes));
  out.flush();
  CHECK(out.good()) << "Failed to write output NPY: " << tmp_path;
  out.close();
  std::filesystem::rename(tmp_path, path);
}

void reset_memory_peaks(int32_t device_index) {
#if defined(USE_NPU)
  c10_npu::NPUCachingAllocator::resetPeakStats(device_index);
#else
  (void)device_index;
#endif
}

MemorySnapshot capture_memory_snapshot(int32_t device_index) {
  MemorySnapshot snap;
#if defined(USE_NPU)
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const aclError mem_res =
      aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes);
  if (mem_res == ACL_SUCCESS) {
    snap.acl_free_bytes = static_cast<int64_t>(free_bytes);
    snap.acl_total_bytes = static_cast<int64_t>(total_bytes);
    snap.acl_used_bytes =
        static_cast<int64_t>(total_bytes >= free_bytes ? total_bytes - free_bytes
                                                       : 0);
  }
  auto* allocator = c10_npu::NPUCachingAllocator::get();
  if (allocator != nullptr && allocator->initialized()) {
    const auto stats = allocator->getDeviceStats(device_index);
    const size_t agg = static_cast<size_t>(
        c10_npu::NPUCachingAllocator::StatType::AGGREGATE);
    snap.allocated_peak_bytes =
        static_cast<int64_t>(stats.allocated_bytes[agg].peak);
    snap.reserved_peak_bytes =
        static_cast<int64_t>(stats.reserved_bytes[agg].peak);
  }
#else
  (void)device_index;
#endif
  return snap;
}

void sync_device() {
#if defined(USE_NPU)
  const aclError res = aclrtSynchronizeDevice();
  CHECK_EQ(res, ACL_SUCCESS) << "aclrtSynchronizeDevice failed: " << res;
#endif
}

void configure_accel(bool enabled, bool log_steps) {
  xllm::DiTConfig& cfg = xllm::DiTConfig::get_instance();
  cfg.dit_h3_task_type("fl2va");
  cfg.dit_h3_accel_enabled(enabled);
  cfg.dit_h3_accel_threshold(FLAGS_eval_accel_threshold);
  cfg.dit_h3_accel_power(FLAGS_eval_accel_power);
  cfg.dit_h3_accel_raic_gain(FLAGS_eval_accel_raic_gain);
  cfg.dit_h3_accel_raic_gain_audio(FLAGS_eval_accel_raic_gain_audio);
  cfg.dit_h3_accel_max_consecutive_reuse(FLAGS_eval_accel_max_consecutive_reuse);
  cfg.dit_h3_accel_force_last_step_refresh(
      FLAGS_eval_accel_force_last_step_refresh);
  cfg.dit_h3_accel_warmup_full_steps(FLAGS_eval_accel_warmup_full_steps);
  cfg.dit_h3_accel_tail_full_steps(FLAGS_eval_accel_tail_full_steps);
  cfg.dit_h3_accel_sgve_beta_video(FLAGS_eval_accel_sgve_beta_video);
  cfg.dit_h3_accel_sgve_beta_audio(FLAGS_eval_accel_sgve_beta_audio);
  cfg.dit_h3_accel_use_denoised_x0_extrap(
      FLAGS_eval_accel_use_denoised_x0_extrap);
  cfg.dit_h3_accel_audio_gate_weight(FLAGS_eval_accel_audio_gate_weight);
  cfg.dit_h3_accel_alpha_max(FLAGS_eval_accel_alpha_max);
  cfg.dit_h3_accel_min_secant_norm_sq(FLAGS_eval_accel_min_secant_norm_sq);
  cfg.dit_h3_accel_use_3d_fft(FLAGS_eval_accel_use_3d_fft);
  cfg.dit_h3_accel_log_steps(log_steps);
}

std::string format_id_tag(int32_t id) {
  std::ostringstream oss;
  oss << "id_" << std::setw(4) << std::setfill('0') << id;
  return oss.str();
}

void run_single_sample(xllm::DiTModel& model,
                       const PromptEntry& entry,
                       const torch::Device& device,
                       int32_t device_index,
                       int32_t global_rank,
                       const std::string& mode_label,
                       bool accel_enabled,
                       bool is_warmup,
                       bool dump_raw,
                       const std::filesystem::path& output_dir,
                       std::ofstream& rank_jsonl) {
  torch::NoGradGuard no_grad;
  configure_accel(accel_enabled, /*log_steps=*/!is_warmup &&
                                     FLAGS_eval_accel_log_steps);

  torch::Tensor embed_cpu = load_bf16_prompt_embed(entry);
  torch::Tensor embed_dev = embed_cpu.to(device, torch::kBFloat16).contiguous();
  xllm::TensorParameters embed_params;
  embed_params["prompt_token_tags"] =
      std::vector<int64_t>(static_cast<size_t>(entry.seq_len), entry.tag_fill);

  xllm::DiTModelParams model_params;
  model_params.batch_size = 1;
  model_params.tensor_sources.add(
      "prompt_embed", embed_dev, std::move(embed_params));
  model_params.generation_params.width = FLAGS_eval_width;
  model_params.generation_params.height = FLAGS_eval_height;
  model_params.generation_params.num_frames = FLAGS_eval_num_frames;
  model_params.generation_params.video_fps = FLAGS_eval_video_fps;
  model_params.generation_params.audio_sampling_rate =
      FLAGS_eval_audio_sampling_rate;
  model_params.generation_params.num_inference_steps =
      FLAGS_eval_num_inference_steps;
  model_params.generation_params.num_videos_per_prompt = 1;
  model_params.generation_params.seed = entry.seed;
  model_params.generation_params.seed_is_set = true;

  sync_device();
  reset_memory_peaks(device_index);
  const auto wall_start = std::chrono::steady_clock::now();
  xllm::DiTForwardOutput output = model.forward(model_params);
  sync_device();
  const double forward_wall_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - wall_start)
          .count();
  const MemorySnapshot mem = capture_memory_snapshot(device_index);

  std::vector<int64_t> video_shape;
  std::vector<int64_t> audio_shape;
  if (!is_warmup && global_rank == 0) {
    CHECK_EQ(output.tensors.size(), static_cast<size_t>(1));
    CHECK_EQ(output.audio_tensors.size(), static_cast<size_t>(1));
    torch::Tensor video = output.tensors[0]
                              .squeeze(0)
                              .to(torch::kFloat32)
                              .permute({0, 2, 3, 1})
                              .clamp(0.0, 1.0)
                              .mul(255.0)
                              .round()
                              .to(torch::kUInt8)
                              .contiguous()
                              .cpu();
    CHECK_EQ(video.dim(), 4);
    video_shape = {
        video.size(0), video.size(1), video.size(2), video.size(3)};

    torch::Tensor audio = output.audio_tensors[0].to(torch::kFloat32).cpu();
    if (audio.dim() == 3 && audio.size(1) == 1) {
      audio = audio.squeeze(1);
    }
    audio = audio.contiguous();
    CHECK_EQ(audio.dim(), 2);
    audio_shape = {audio.size(0), audio.size(1)};

    if (dump_raw) {
      const std::filesystem::path sample_dir =
          output_dir / mode_label / format_id_tag(entry.id);
      write_npy(sample_dir / "frames.npy",
                "|u1",
                video_shape,
                video.data_ptr<uint8_t>(),
                video.nbytes());
      write_npy(sample_dir / "audio.npy",
                "<f4",
                audio_shape,
                audio.data_ptr<float>(),
                audio.nbytes());
    }
  }

  nlohmann::ordered_json rec;
  rec["id"] = entry.id;
  rec["index"] = entry.index;
  rec["seed"] = entry.seed;
  rec["mode"] = mode_label;
  rec["accel_enabled"] = accel_enabled;
  rec["is_warmup"] = is_warmup;
  rec["rank"] = global_rank;
  rec["prompt_embed_sha256"] = entry.sha256;
  rec["forward_wall_ms"] = forward_wall_ms;
  rec["allocated_peak_bytes"] = mem.allocated_peak_bytes;
  rec["reserved_peak_bytes"] = mem.reserved_peak_bytes;
  rec["acl_used_bytes"] = mem.acl_used_bytes;
  rec["acl_free_bytes"] = mem.acl_free_bytes;
  rec["acl_total_bytes"] = mem.acl_total_bytes;
  if (!video_shape.empty()) {
    rec["video_shape"] = video_shape;
    rec["audio_shape"] = audio_shape;
  }
  rank_jsonl << rec.dump() << "\n";
  rank_jsonl.flush();
}

}  // namespace

int main(int argc, char** argv) {
  FLAGS_logtostderr = 1;
  google::InitGoogleLogging(argv[0]);
  gflags::ParseCommandLineFlags(&argc, &argv, true);

  CHECK(!FLAGS_eval_model_dir.empty()) << "--eval_model_dir is required";
  CHECK(!FLAGS_eval_prompt_manifest.empty())
      << "--eval_prompt_manifest is required";
  CHECK(!FLAGS_eval_output_dir.empty()) << "--eval_output_dir is required";
  CHECK_EQ(FLAGS_eval_tp_size * FLAGS_eval_sp_size * FLAGS_eval_cfg_size,
           FLAGS_eval_world_size)
      << "tp * sp * cfg must equal world_size";

#if defined(USE_NPU)
  pybind11::scoped_interpreter interpreter(/*init_signal_handlers=*/false);
  if (!xllm::initialize_npu_startup()) {
    LOG(FATAL) << "initialize_npu_startup failed";
  }
  pybind11::gil_scoped_release release;
  const torch::Device device(torch::kPrivateUse1, FLAGS_eval_device_index);
#else
  const torch::Device device(torch::kCPU);
#endif
  xllm::Device xllm_device(device);
  xllm_device.set_device();
  xllm_device.set_seed(42);

  LOG(INFO) << "H3_EVAL_INIT rank=" << FLAGS_eval_global_rank
            << " world_size=" << FLAGS_eval_world_size
            << " tp=" << FLAGS_eval_tp_size << " sp=" << FLAGS_eval_sp_size
            << " cfg=" << FLAGS_eval_cfg_size << " vae=" << FLAGS_eval_vae_size
            << " device_index=" << FLAGS_eval_device_index;

  auto dit_comm = std::make_unique<xllm::DiTCollectiveCommunicator>(
      FLAGS_eval_global_rank,
      FLAGS_eval_world_size,
      /*dit_dp_size=*/1,
      FLAGS_eval_tp_size,
      FLAGS_eval_sp_size,
      FLAGS_eval_cfg_size,
      FLAGS_eval_vae_size,
      /*dit_text_encoder_tp_size=*/1);
  dit_comm->create_process_groups(FLAGS_eval_master_addr, device);
  const xllm::ParallelArgs* parallel_args = dit_comm->parallel_args();

  auto loader = std::make_unique<xllm::DiTModelLoader>(FLAGS_eval_model_dir);
  const torch::ScalarType dtype =
      xllm::util::parse_dtype(loader->get_torch_dtype(), device);
  const torch::TensorOptions tensor_options =
      torch::dtype(dtype).device(device);
  xllm::DiTCacheConfig cache_config;
  cache_config.selected_policy = xllm::PolicyType::None;
  const std::string model_type = loader->get_model_type();
  CHECK(xllm::ModelRegistry::has_dit_model_factory(model_type))
      << "No DiT factory registered for model_type=" << model_type;

  xllm::DiTModelContext dit_context(*parallel_args,
                                    loader->get_model_args(),
                                    loader->get_quant_args(),
                                    tensor_options,
                                    cache_config,
                                    model_type);
  std::unique_ptr<xllm::DiTModel> dit_model =
      xllm::create_dit_model(dit_context);
  CHECK(dit_model != nullptr) << "Failed to create MiniMax-H3 pipeline";
  dit_model->load_model(std::move(loader));
  sync_device();

  const std::vector<PromptEntry> all_entries =
      load_manifest(FLAGS_eval_prompt_manifest);
  CHECK(!all_entries.empty()) << "Prompt manifest has zero samples";

  std::vector<PromptEntry> warmup_entries;
  const int32_t warmup_count =
      std::min<int32_t>(FLAGS_eval_warmup_count,
                        static_cast<int32_t>(all_entries.size()));
  for (int32_t i = 0; i < warmup_count; ++i) {
    warmup_entries.push_back(all_entries[static_cast<size_t>(i)]);
  }

  const std::unordered_set<int32_t> id_filter =
      parse_id_filter(FLAGS_eval_only_ids);
  std::vector<PromptEntry> timed_entries;
  for (const PromptEntry& entry : all_entries) {
    if (!id_filter.empty() && id_filter.count(entry.id) == 0) {
      continue;
    }
    timed_entries.push_back(entry);
    if (id_filter.empty() && FLAGS_eval_max_samples > 0 &&
        static_cast<int32_t>(timed_entries.size()) >= FLAGS_eval_max_samples) {
      break;
    }
  }
  CHECK(!timed_entries.empty()) << "No timed samples selected";

  const std::filesystem::path output_dir(FLAGS_eval_output_dir);
  std::filesystem::create_directories(output_dir);
  const std::filesystem::path jsonl_path =
      output_dir / ("rank_" + std::to_string(FLAGS_eval_global_rank) + ".jsonl");
  std::ofstream rank_jsonl(jsonl_path, std::ios::trunc);
  CHECK(rank_jsonl.good()) << "Failed to open rank JSONL: " << jsonl_path;

  const bool run_baseline = (FLAGS_eval_mode == "baseline" ||
                             FLAGS_eval_mode == "both_sequential" ||
                             FLAGS_eval_mode == "both_paired");
  const bool run_candidate = (FLAGS_eval_mode == "candidate" ||
                              FLAGS_eval_mode == "both_sequential" ||
                              FLAGS_eval_mode == "both_paired");
  CHECK(run_baseline || run_candidate)
      << "Invalid --eval_mode: " << FLAGS_eval_mode;

  // Untimed warmup on both branches used in this session.
  for (const PromptEntry& entry : warmup_entries) {
    if (run_baseline) {
      run_single_sample(*dit_model,
                        entry,
                        device,
                        FLAGS_eval_device_index,
                        FLAGS_eval_global_rank,
                        "baseline",
                        /*accel_enabled=*/false,
                        /*is_warmup=*/true,
                        /*dump_raw=*/false,
                        output_dir,
                        rank_jsonl);
    }
    if (run_candidate) {
      run_single_sample(*dit_model,
                        entry,
                        device,
                        FLAGS_eval_device_index,
                        FLAGS_eval_global_rank,
                        "candidate",
                        /*accel_enabled=*/true,
                        /*is_warmup=*/true,
                        /*dump_raw=*/false,
                        output_dir,
                        rank_jsonl);
    }
  }

  if (FLAGS_eval_mode == "both_paired") {
    for (const PromptEntry& entry : timed_entries) {
      run_single_sample(*dit_model,
                        entry,
                        device,
                        FLAGS_eval_device_index,
                        FLAGS_eval_global_rank,
                        "baseline",
                        /*accel_enabled=*/false,
                        /*is_warmup=*/false,
                        FLAGS_eval_dump_raw,
                        output_dir,
                        rank_jsonl);
      run_single_sample(*dit_model,
                        entry,
                        device,
                        FLAGS_eval_device_index,
                        FLAGS_eval_global_rank,
                        "candidate",
                        /*accel_enabled=*/true,
                        /*is_warmup=*/false,
                        FLAGS_eval_dump_raw,
                        output_dir,
                        rank_jsonl);
    }
  } else {
    if (run_baseline) {
      for (const PromptEntry& entry : timed_entries) {
        run_single_sample(*dit_model,
                          entry,
                          device,
                          FLAGS_eval_device_index,
                          FLAGS_eval_global_rank,
                          "baseline",
                          /*accel_enabled=*/false,
                          /*is_warmup=*/false,
                          FLAGS_eval_dump_raw,
                          output_dir,
                          rank_jsonl);
      }
    }
    if (run_candidate) {
      for (const PromptEntry& entry : timed_entries) {
        run_single_sample(*dit_model,
                          entry,
                          device,
                          FLAGS_eval_device_index,
                          FLAGS_eval_global_rank,
                          "candidate",
                          /*accel_enabled=*/true,
                          /*is_warmup=*/false,
                          FLAGS_eval_dump_raw,
                          output_dir,
                          rank_jsonl);
      }
    }
  }

  rank_jsonl.close();
  LOG(INFO) << "H3_EVAL_DONE rank=" << FLAGS_eval_global_rank
            << " timed_samples=" << timed_entries.size();
  return 0;
}
