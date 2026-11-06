# Outputs of cited cells (text only)

Extracted from `onnx_optimization_methods.ipynb` at commit 243fad8 of the source repo `m2m_onnx_with_combined_sessions`. Cell indices are 0-based. Only code-cell outputs are included (stream text, text/plain results, error name/value); no source code, images or HTML. Personal paths replaced by DATA_DIR.

## Cell 0 (execution_count=1)
First source line: `import time`

## Cell 3 (execution_count=4)
First source line: `from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer, pipeline, AutoProcessor`
```
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
```
```
'This is a very difficult day.'
```

## Cell 4 (execution_count=5)
First source line: `t1 = (time.time() * 1000)`
```
This is a very difficult day.
89.31591796875 ms
```

## Cell 5 (execution_count=6)
First source line: `import onnxruntime as ort`
```
['TensorrtExecutionProvider',
 'CUDAExecutionProvider',
 'AzureExecutionProvider',
 'CPUExecutionProvider']
```

## Cell 7 (execution_count=None)
First source line: `translator = pipeline("translation_el_to_en",model=model_onnx,tokenizer=tokenizers, device=0)`
```
2023-11-22 13:04:53.552924714 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-11-22 13:04:53.552939127 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
2023-11-22 13:04:55.815517639 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-11-22 13:04:55.815543306 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
2023-11-22 13:04:57.405531936 [W:onnxruntime:, session_state.cc:1162 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2023-11-22 13:04:57.405543526 [W:onnxruntime:, session_state.cc:1164 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
```

## Cell 8 (execution_count=None)
First source line: `t1 = (time.time() * 1000)`
```
This is a very difficult day.
152.038330078125 ms
```

## Cell 9 (execution_count=8)
First source line: `from optimum.onnxruntime import (`
```
Framework not specified. Using pt to export to ONNX.
Using the export variant default. Available variants are:
    - default: The default ONNX variant.
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> False
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:141: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if max_pos > self.weights.size(0):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:266: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:273: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attention_mask.size() != (bsz, 1, tgt_len, src_len):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:305: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> True
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/modeling_attn_mask_utils.py:66: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if input_shape[-1] > 1 or self.sliding_window is not None:
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/modeling_attn_mask_utils.py:137: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if past_key_values_length > 0:
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> True
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:228: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  and past_key_value[0].shape[2] == key_value_states.shape[1]
Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.
Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/optimum/onnxruntime/configuration.py:770: FutureWarning: disable_embed_layer_norm will be deprecated soon, use disable_embed_layer_norm_fusion instead, disable_embed_layer_norm_fusion is set to True.
  warnings.warn(
Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.
Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained.
Optimizing model...
```
```
:
```

## Cell 16 (execution_count=66)
First source line: `main_export(`
```
Framework not specified. Using pt to export to ONNX.
Automatic task detection to text2text-generation-with-past (possible synonyms are: seq2seq-lm-with-past).
Using the export variant default. Available variants are:
    - default: The default ONNX variant.
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> False
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:141: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if max_pos > self.weights.size(0):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:266: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attn_weights.size() != (bsz * self.num_heads, tgt_len, src_len):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:273: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attention_mask.size() != (bsz, 1, tgt_len, src_len):
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/models/m2m_100/modeling_m2m_100.py:305: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if attn_output.size() != (bsz * self.num_heads, tgt_len, self.head_dim):
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> False
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/modeling_attn_mask_utils.py:66: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if input_shape[-1] > 1 or self.sliding_window is not None:
DATA_DIR/onnx/onnx/lib/python3.10/site-packages/transformers/modeling_attn_mask_utils.py:137: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
  if past_key_values_length > 0:
Using framework PyTorch: 2.1.1+cu121
Overriding 1 configuration item(s)
	- use_cache -> True
Validating ONNX model custom_whisper_onnx/encoder_model.onnx...
	-[✓] ONNX model output names match reference model (encoder_attentions.1, encoder_attentions.4, encoder_attentions.5, last_hidden_state, encoder_attentions.8, encoder_attentions.9, encoder_attentions.2, encoder_attentions.11, encoder_attentions.0, encoder_attentions.7, encoder_attentions.6, encoder_attentions.3, encoder_attentions.10)
	- Validating ONNX Model output "last_hidden_state":
		-[✓] (2, 16, 1024) matches (2, 16, 1024)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.0":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.1":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.2":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.3":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.4":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.5":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.6":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.7":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.8":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.9":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.10":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
	- Validating ONNX Model output "encoder_attentions.11":
		-[✓] (2, 16, 16, 16) matches (2, 16, 16, 16)
		-[✓] all values close (atol: 1e-05)
Validating ONNX model custom_whisper_onnx/decoder_model.onnx...
	-[✓] ONNX model output names match reference model (cross_attentions.1, cross_attentions.11, decoder_attentions.7, decoder_attentions.5, cross_attentions.10, decoder_attentions.0, decoder_attentions.4, cross_attentions.2, cross_attentions.0, logits, cross_attentions.3, decoder_attentions.9, decoder_attentions.2, cross_attentions.4, cross_attentions.9, decoder_attentions.10, decoder_attentions.3, cross_attentions.7, cross_attentions.6, decoder_attentions.8, cross_attentions.5, decoder_attentions.1, cross_attentions.8, decoder_attentions.11, decoder_attentions.6)
	- Validating ONNX Model output "lo
```
