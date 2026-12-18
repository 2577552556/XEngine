# One-container SM120 inference

This Linux amd64 image includes XEngine 1.7.0, EvoKernels 0.2.1 and Nebula. Mount the checkpoint directory read-only at `/weights`. Only the authenticated Nebula API listens on a non-loopback interface inside the container. Keep the host port on loopback.

## DeepSeek V4.1 Flash 1214 on eight RTX 5090 GPUs

Set `MODEL_DIR` to the directory containing config.json, tokenizer files and all weight shards. Use a host with NVIDIA Container Toolkit and enough host RAM for model loading and pinned experts. The reference 1214 checkpoint occupies about 475 GiB on disk. Weights are not included.

```sh
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
export NEBULA_TOKEN="$(openssl rand -hex 32)"
docker run -d --name xengine --gpus all --shm-size=32g --ulimit memlock=-1 \
  --stop-timeout 45 -p 127.0.0.1:8081:8081 -e NEBULA_TOKEN \
  -e PROFILE=deepseek-v41-5090 -e MODEL_UID=ds41 \
  --mount "type=bind,source=$MODEL_DIR,target=/weights,readonly" \
  crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/xengine:v1.7.0-agentic-sm120
```

Check startup with `docker logs -f xengine`. Initial weight loading and JIT compilation can take several minutes. Wait for the container to become healthy before sending requests.

```sh
curl -fsS http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer $NEBULA_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"ds41","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The 5090 preset uses node EP, 12 host expert layers, host embeddings, 160 KV pages, 16,384 total tokens, one sequence and 2,048-token prefill chunks. Prefix caching and speculative decoding are disabled in this conservative configuration. See [earlier eight-card measurements](https://github.com/EeroEternal/XEngine/pull/75). The exact combined image still needs validation on eight 5090 GPUs. A single 5090 cannot hold this checkpoint.

## Other supported configurations

Omit `PROFILE` for the standard XEngine defaults with prefix caching. `WORLD_SIZE` defaults to the visible GPU count, `MAX_MODEL_LEN` to 32768 and `MODEL_UID` to xengine. Select a checkpoint and memory budget appropriate for the hardware. If either service exits the container stops. The health check requires both a ready engine and a registered model.
