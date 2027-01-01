These unmodified upstream templates exercise the startup probe and the structural
patch for system messages after the first message (`server/chat_templates.py`,
tested by `dev/tests/server/test_chat_templates.py`). They are test fixtures,
not templates distributed with the runtime.

- `qwen36.jinja`: [mlx-community/Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/blob/38740b847e4cb78f352aba30aa41c76e08e6eb46/chat_template.jinja),
  revision `38740b847e4cb78f352aba30aa41c76e08e6eb46`.
- `qwen38.jinja`: [mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/blob/3e6447f082e89cc7f0bc6e5441afd38dfce760ff/chat_template.jinja),
  revision `3e6447f082e89cc7f0bc6e5441afd38dfce760ff`.
- `qwen36_gguf.jinja`: embedded `tokenizer.chat_template` of
  `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` in `unsloth/Qwen3.6-35B-A3B-GGUF`,
  file SHA-256 `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61`.
- `qwen38_gguf.jinja`: embedded `tokenizer.chat_template` of
  `Qwen3.8-27B-UD-Q4_K_M.gguf` in `unsloth/Qwen3.8-27B-GGUF`,
  file SHA-256 `322e194ff79741c7baa497c240f677f54b201b0efab44ca8e50f122b39123482`.
- `qwen4.jinja`: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c06f0c19d9411aba77f8d5948f69ae825c7161cb/tokenizer-compat/chat_template.jinja)'s
  `tokenizer-compat/chat_template.jinja`, revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`,
  which [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/blob/8f55c0174eea7d6ee46ccaefdc1b59b219800209/chat_template.jinja)
  (revision `8f55c0174eea7d6ee46ccaefdc1b59b219800209`) holds with CRLF line ends.
- `qwen4_gguf.jinja`: embedded `tokenizer.chat_template` of
  `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` in `unsloth/Qwen4-35B-A3B-GGUF`
  (revision `a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3`), file SHA-256
  `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`.
- `flint.jinja`: [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint/blob/2a247be0c0aec895ccb0ac7ca92229ec6df37288/chat_template.jinja),
  revision `2a247be0c0aec895ccb0ac7ca92229ec6df37288`, which the
  `tokenizer.chat_template` of `flint-UD-Q4_K_XL.gguf` in `unsloth/flint-GGUF`
  (revision `20468edfc38ab43d6914cc88b08cbecb05d0fc62`) holds byte for byte.
  The chat format tests (`dev/tests/server/test_chat_formats.py`) render it
  too.
- `deepseek41.jinja`: embedded `tokenizer.chat_template` of
  `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00004.gguf` in
  `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`, revision
  `653a9874aa38c356233c5f3cc8c96b19a43b57eb`, which adapts Unsloth's
  DeepSeek-V4.1 template to DeepSeek's `encoding/encoding.py`.
- `deepseek41-encoding/`: the cases of DeepSeek's reference encoder,
  `encoding/tests/test_input_N.json` with the prompts it renders,
  `test_output_N.txt`, in
  [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170/encoding/tests)
  (MIT license), revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, which
  `deepseek41.jinja` renders alike (`dev/tests/server/test_deepseek_format.py`).
- `inkling2.jinja`: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/chat_template.jinja),
  revision `b85c3cfa615fc413cc9af3379f491b963f3b586a`, which the `tokenizer.chat_template` of
  `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf_file` in
  `unsloth/Inkling-2-Mini-GGUF` (revision
  `ae9327c5fbc7333116ba32eee78bb5d2bbefae4f`) holds byte for byte.
- `muse_glimmer.jinja`: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja),
  revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (17,034 bytes, SHA-256
  `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3`), released under Apache 2.0.
  The chat format tests (`dev/tests/server/test_chat_formats.py`) render it
  too.
