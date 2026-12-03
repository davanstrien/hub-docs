# Run LLM Inference on Jobs

A lot of inference is a batch with an end: building a synthetic dataset, labelling or scoring rows, running an evaluation, or checking a model before you [fine-tune it](./jobs-training). A Job loads the model on a GPU, runs your prompts through it, writes the answers to storage that outlives it, and stops — you pay only for the minutes it runs. If you have not run a Job before, start with the [Quickstart](./jobs-quickstart).

> [!TIP]
> For a long-lived HTTP endpoint instead of a one-shot batch, use [Serve Models](./jobs-serving) (a temporary server on an exposed port) or [Inference Endpoints](https://huggingface.co/docs/inference-endpoints) (managed, autoscaling, stable URL).

## Run a batch over a dataset

This Job runs the first 20 prompts of [trl-lib/Capybara](https://huggingface.co/datasets/trl-lib/Capybara) through [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with [vLLM](https://docs.vllm.ai) and writes JSON Lines chunks to a [Storage Bucket](./storage-buckets). Replace `your-username` with your Hub username or an organization you can write to:

```bash
hf buckets create your-username/inference-output --exist-ok

hf jobs run --flavor a10g-small -s HF_TOKEN \
  -v hf://buckets/your-username/inference-output:/output \
  vllm/vllm-openai -- \
  bash -c "curl -fsSL https://raw.githubusercontent.com/huggingface/hub-docs/main/examples/jobs/vllm_batch_generate.py -o /tmp/batch.py && \
    uv pip install --system --quiet datasets && exec python3 /tmp/batch.py --chunk-size 10"
```

A run this size takes a few minutes, most of it pulling the image and starting the engine. Download the output when it finishes:

```bash
hf buckets sync hf://buckets/your-username/inference-output ./answers
```

```json
{"row": 0, "prompt": "Recommend a movie to watch.\n", "answer": "Sure! What kind of movie do you prefer? I can recommend movies based on your interests or preferences."}
```

- **`vllm/vllm-openai`** ships vLLM and its CUDA libraries. Jobs runs your command directly in place of the image's entrypoint, and the image's interpreter is `python3`.
- **`uv pip install --system --quiet datasets`** installs a package the image does not ship. To declare extra packages in a script header instead, see [Reuse the image's packages and add dependencies with uv](./jobs-images#reuse-the-images-packages-and-add-dependencies-with-uv).
- **`-s HF_TOKEN`** forwards your token for gated or private models and higher Hub rate limits.
- **`-v hf://buckets/...:/output`** mounts the bucket so outputs survive when the Job's ephemeral disk is discarded. See [Volumes](./jobs-configuration#volumes) and [Persist your results](./jobs-manage#persist-your-results).

> [!TIP]
> If the engine fails to start, the tail of the logs often only shows a generic wrapper error. Save the full logs (`hf jobs logs <job_id> > job.log`) and search upward for the root exception.

## Adapt it to your data

Copy the [script](https://github.com/huggingface/hub-docs/blob/main/examples/jobs/vllm_batch_generate.py), edit it, and mount its directory into the Job (it stays capped at `--split train[:20]` until you pass `--split train`):

```bash
mkdir my-job
curl -fsSL https://raw.githubusercontent.com/huggingface/hub-docs/main/examples/jobs/vllm_batch_generate.py -o my-job/batch.py

hf jobs run --flavor a10g-small -s HF_TOKEN \
  -v ./my-job:/job \
  -v hf://buckets/your-username/inference-output:/output \
  vllm/vllm-openai -- \
  bash -c "uv pip install --system --quiet datasets && exec python3 /job/batch.py --dataset your-username/your-dataset --output-dir /output/my-run"
```

- **Prompt format:** edit the `conversations = ...` line for your schema (e.g. `[{"role": "user", "content": row["prompt"]}]` for a plain `prompt` column). `llm.chat()` applies the model's chat template and defaults to the sampling settings in `generation_config.json`.
- **Reasoning models:** thinking tokens count toward `--max-tokens` — budget for them, or disable thinking where the template supports `llm.chat(..., chat_template_kwargs={"enable_thinking": False})`.
- **Image inputs or failure isolation:** in offline `llm.chat()`, one bad row crashes the whole call. Running `vllm serve` inside the Job with a concurrent client fails only that request — several [uv-scripts](./jobs-examples#uv-scripts) recipes use this pattern.

## Scale it up

- **Smoke-test and size `--timeout`:** run with `--split train[:20]` first, inspect a few output rows, and set `--timeout` above the generation time (from vLLM's progress bar) plus image pull and startup.
- **Shard across Jobs:** each Job pays image pull and model load once, so put a full slice in one Job; to go wider, run several Jobs with distinct `--split` and `--output-dir` values (use `-d` and [Manage Jobs](./jobs-manage) to track them).
- **Resume by chunk:** the script writes one file per chunk and skips existing files, so rerunning the same command after a timeout carries on. Matching is by position only — use a new `--output-dir` if you change the split, chunk size, model, or settings.

### When the model does not fit

A model needs GPU memory for its weights (~2 GB per billion parameters in bf16) plus KV cache for sequences in flight; see [Pricing and Billing](./jobs-pricing) for each flavor's GPU memory, RAM, and disk.

- **Cap the context:** lower `--max-model-len` to what your prompts and answers actually need.
- **Use a quantized checkpoint:** vLLM reads `quantization_config` from `config.json` automatically (~half the memory at 8-bit, ~a quarter at 4-bit); see [vLLM's quantization docs](https://docs.vllm.ai/en/latest/features/quantization/) for GPU support.
- **Split across GPUs:** on `x2`, `x4`, or `x8` flavors (where VRAM is per GPU), pass `--tensor-parallel-size 2` (or `4` / `8`).

## SGLang

[SGLang](https://docs.sglang.ai) runs from its own image the same way. This Job runs SGLang's [offline batch example](https://github.com/sgl-project/sglang/blob/v0.5.23/examples/runtime/engine/offline_batch_inference.py), pinned to the same release as the image:

```bash
hf jobs run --flavor a10g-small -s HF_TOKEN \
  lmsysorg/sglang:v0.5.23 -- \
  bash -c "curl -fsSL https://raw.githubusercontent.com/sgl-project/sglang/v0.5.23/examples/runtime/engine/offline_batch_inference.py -o /tmp/offline.py && \
    exec python3 /tmp/offline.py --model-path Qwen/Qwen2.5-0.5B-Instruct"
```

It prints four sample completions to the logs to verify the image on the flavor. To run your own batch and write outputs to a mounted bucket, see SGLang's [offline engine API](https://docs.sglang.ai/basic_usage/offline_engine_api.html).

## Going further

- [Serve Models](./jobs-serving) to keep vLLM, SGLang, or [llama.cpp for GGUF models](./jobs-serving#serve-gguf-models-with-llamacpp) up on an exposed port.
- [Examples & Tutorials](./jobs-examples) for ready-made [uv-scripts](./jobs-examples#uv-scripts) and distributed [DataTrove](./jobs-examples#process-data-at-scale) pipelines, or [Data Designer](./datasets-data-designer) for synthetic data generation.
- [Train Models on Jobs](./jobs-training) and [Process Large Datasets](./jobs-large-datasets) for fine-tuning and out-of-disk data workflows.
- [Schedule Jobs](./jobs-schedule) and [Webhook Automation](./jobs-webhooks) to rerun a batch on a timer or on repo updates.
