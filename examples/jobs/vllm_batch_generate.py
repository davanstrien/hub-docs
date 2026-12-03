"""Generate answers for the prompts of a chat dataset, with vLLM.

Loads the model once, runs the prompts through it in chunks, and writes one
JSON Lines file per chunk to the output directory. Chunks whose file already
exists are skipped, so rerunning the same command after a stop carries on from
there. Chunks are matched by position only: if you change the split, the chunk
size, the model or the settings, use a new output directory.

On Jobs, run it with an image that provides vLLM and `datasets`, and mount a
bucket for the output: https://huggingface.co/docs/hub/jobs-inference
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from vllm import LLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", default="trl-lib/Capybara")
    parser.add_argument("--split", default="train[:20]")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--output-dir", default="/output")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, split=args.split)
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    # Start from the sampling settings in the model's generation_config.json,
    # and change only the length.
    sampling_params = llm.get_default_sampling_params()
    sampling_params.max_tokens = args.max_tokens

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(dataset), args.chunk_size):
        path = output_dir / f"answers-{start:08d}.jsonl"
        if path.exists():
            print(f"skipping {path}, already written")
            continue

        rows = dataset.select(range(start, min(start + args.chunk_size, len(dataset))))
        # One conversation per row, from the first message of the row's `messages`
        # column. Change this line to match your dataset's columns.
        conversations = [[{"role": "user", "content": row["messages"][0]["content"]}] for row in rows]
        outputs = llm.chat(conversations, sampling_params)

        lines = [
            json.dumps(
                {
                    "row": start + offset,
                    "prompt": conversation[-1]["content"],
                    "answer": output.outputs[0].text,
                }
            )
            for offset, (conversation, output) in enumerate(zip(conversations, outputs))
        ]
        path.write_text("\n".join(lines) + "\n")
        print(f"wrote {len(outputs)} rows to {path}")


if __name__ == "__main__":
    main()
