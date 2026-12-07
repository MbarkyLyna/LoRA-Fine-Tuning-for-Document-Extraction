"""60-second end-to-end smoke test of the LoRA code path (train -> save adapter -> merge -> infer -> score).

Needs NO model download: it builds a tiny random-weight Qwen2 model and a local BPE tokenizer with a ChatML template,
then runs the real train_lora.py and infer.py as subprocesses on a few synthetic docs. It checks that the plumbing works
(shapes, label masking, peft wrapping, adapter save/merge, generation, JSON parsing, output format), NOT accuracy.
Run it on Colab/Kaggle BEFORE the 40-minute benchmark; any version-specific breakage shows up here in a minute:

    pip install -e ".[llm]" && python scripts/smoke_test_llm.py

If it fails, the traceback shows exactly which library API changed.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from docextract.synth import build_all, load

CHATML = ("{% for m in messages %}{{'<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"
          "{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}")


def main():
    tmp = Path(tempfile.mkdtemp())
    data = tmp / "data"
    build_all(data, n_train=24, n_val=8, n_test=8, n_ood=8, seed=3)
    corpus = [d["text"] + json.dumps(d["gold"]) for d in load(data / "train.jsonl")]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<|endoftext|>", eos_token="<|im_end|>",
                                  chat_template=CHATML)
    mdir = tmp / "tiny"
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    Qwen2ForCausalLM(cfg).save_pretrained(mdir)
    tok.save_pretrained(mdir)
    py = sys.executable
    run = lambda *a: subprocess.run([py, "-m", *a], check=True)  # noqa: E731
    run("docextract.llm.train_lora", "--data", str(data), "--model", str(mdir), "--out", str(tmp / "ad"), "--rank", "4",
        "--epochs", "1", "--bs", "2", "--grad-accum", "1", "--max-len", "1536", "--seed", "0")
    for extra in ([], ["--adapter", str(tmp / "ad")]):
        run("docextract.llm.infer", "--data", str(data), "--model", str(mdir), "--name", "smoke", "--testset", "test_id_n00",
            "--limit", "4", "--bs", "2", "--max-new-tokens", "24", "--out", str(tmp / "preds"), *extra)
    rec = json.loads(next((tmp / "preds").glob("smoke__test_id_n00.jsonl")).read_text().splitlines()[0])
    assert {"id", "pred", "confidence", "latency_s", "raw"} <= set(rec), rec.keys()
    assert (tmp / "ad" / "train_log.json").exists()
    print("SMOKE TEST PASSED (plumbing only; accuracy is meaningless for a random tiny model)")


if __name__ == "__main__":
    main()
