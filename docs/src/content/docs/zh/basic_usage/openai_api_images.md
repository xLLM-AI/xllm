---
title: "图像生成与编辑"
---

在 xLLM-Omni 图像服务上调用以下接口。示例中，8000 端口运行 FLUX.1-dev 用于文生图，8001 端口运行 FLUX.1 Fill 用于编辑。原生请求仍可使用 `/v1/image/generation`。

| 方法和路径 | 返回结果 |
| --- | --- |
| `POST /v1/images/generations` | 提交 JSON，等待生成结果。 |
| `POST /v1/images/edits` | 提交 multipart 表单，等待编辑结果。 |
| `POST /v1/images` | 提交文生图 JSON，立即获取任务 ID。 |
| `GET /v1/images/{id}` | 查询状态、进度、下载地址或失败原因。 |
| `GET /v1/images/{id}/content?index=0` | 下载一张 PNG。索引从 0 开始，默认取第 0 张。 |
| `DELETE /v1/images/{id}` | 请求取消并移除任务，或删除已保存的结果。 |

## 生成与下载

```bash
base=http://localhost:8000
body='{"prompt":"A tram in the rain","size":"1024x1024","seed":42,"n":2,"num_inference_steps":28,"guidance_scale":3.5,"true_cfg_scale":1}'
curl -fsS "$base/v1/images/generations" -H 'Content-Type: application/json' -d "$body" > result.json

id=$(curl -fsS "$base/v1/images" -H 'Content-Type: application/json' -d "$body" | jq -er .id)
job="$base/v1/images/$id"
while state=$(curl -fsS "$job"); do
  case $(echo "$state" | jq -r .status) in
    completed) curl -fsS "$job/content?index=1" -o second.png && curl -fsS -X DELETE "$job"; break ;;
    failed) echo "$state" | jq .error; break ;;
    queued|in_progress) sleep 1 ;;
    *) break ;;
  esac
done
```

| 字段 | 默认值与限制 |
| --- | --- |
| `model`、`prompt`、`negative_prompt` | 默认使用当前模型 ID。提示词必填，支持负向提示词的模型可选填该字段。 |
| `n`、`seed` | 默认 1 张，可选 1～10 张。每张占用一个请求名额。种子默认从 42 开始逐张加 1，所有种子都须在非负 int64 范围内。 |
| `size` | 默认使用模型配置。按 `宽x高` 填写，每边为 1～4096，且须满足模型对齐要求。 |
| `num_inference_steps` | 默认使用模型配置，取值 1～1000。 |
| `guidance_scale`、`true_cfg_scale` | 默认使用模型配置。FLUX.1-dev 要求 `true_cfg_scale=1`。Qwen Image Edit 支持 true CFG。 |
| `response_format` | 同步默认返回 `data[].b64_json`，设为 `url` 可获取 `data[].url`。异步只支持 URL。相对路径需拼接服务的协议、主机和端口。 |

## 编辑图像

使用 `@` 上传客户端文件，也可以在文本字段中填写 HTTP(S) 地址。远程下载默认关闭，启动服务时可指定可信来源，例如 `--mm_allowed_media_origins='{"https://images.example.org":{}}'`。服务拒绝重定向和服务器本地路径。

```bash
curl -fsS http://localhost:8001/v1/images/edits \
  -F 'prompt=Replace the sky with stars' -F image=@scene.png -F mask=@mask.png \
  -F response_format=url

curl -fsS http://localhost:8001/v1/images/edits \
  -F 'prompt=Replace the sky with stars' -F url=https://images.example.org/scene.png \
  -F mask=https://images.example.org/mask.png -F response_format=url
```

FLUX.1 Fill 需要一张图和一张遮罩。Canny 和 Qwen Image Edit 请省略遮罩。多参考图模型可重复提交 `image`。JSON 请求上限为 1 MiB，multipart 请求体和全部图像的字节总量各自不能超过 32 MiB。最多提交 8 个 PNG、JPEG 或 WebP 文件，总像素数不超过 16,777,216。PNG 图片和遮罩的每个通道最多支持 8 位。

## 任务保留时间

查询和下载须路由到同一进程。每个进程在内存中最多保存 128 个任务和 512 MiB 的 PNG 数据。任务结束 600 秒后过期，重启会清空记录。同步 Base64 结果不保存。服务繁忙时可能返回 429。下载未完成或失败的任务返回 409，任务删除或过期后返回 404。推理可能要到下一次检查取消信号时才停止。
