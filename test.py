diff --git a/Qora_my1.py b/Qora_my1.py
--- a/Qora_my1.py
+++ b/Qora_my1.py
@@ class HybridQuantumLayer(nn.Module):
-    def forward(self, hidden_states, attention_mask=None, layer_head_mask=None,
-                output_attentions=False, use_cache=False, past_key_value=None,
-                position_ids=None, force_evaluation_mode=False, **kwargs):
+    # ⚠️ 形参顺序必须与 transformers.models.llama.modeling_llama.LlamaDecoderLayer.forward 对齐
+    def forward(
+        self,
+        hidden_states: torch.Tensor,
+        attention_mask: Optional[torch.Tensor] = None,
+        position_ids: Optional[torch.LongTensor] = None,
+        past_key_value: Optional[Tuple[torch.Tensor]] = None,
+        output_attentions: bool = False,
+        use_cache: bool = False,
+        cache_position: Optional[torch.LongTensor] = None,
+        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
+        **kwargs,
+    ):
 
         residual = hidden_states
 
-        # 注意力层的layer norm
+        # 注意力层的layer norm
         if hasattr(self, 'input_layernorm'):
             hidden_states = self.input_layernorm(hidden_states)
         elif hasattr(self, 'self_attn_layer_norm'):
             hidden_states = self.self_attn_layer_norm(hidden_states)
 
-        # # 🔧 修复 position_ids 维度问题
-        # if position_ids is not None and position_ids.dim() == 1:
-        #     # 如果是1D张量，扩展为2D
-        #     batch_size = hidden_states.shape[0]
-        #     position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
+        # 🔧 兜底：若上游传来的一维 position_ids（老路径），转成 [bs, seq]
+        if position_ids is not None and position_ids.dim() == 1:
+            bs = hidden_states.shape[0]
+            position_ids = position_ids.unsqueeze(0).expand(bs, -1)
 
         # 注意力计算
         if self.quantize_attention:
             try:
                 attn_output = self.attention(hidden_states, attention_mask)
                 hidden_states = residual + self.attn_scale * attn_output
                 attn_weights = None
                 present_key_value = None
             except Exception as e:
                 print(f"局部量子注意力错误: {e}")
                 # 创建fallback注意力
                 if not hasattr(self, '_fallback_attention'):
                     self._fallback_attention = nn.MultiheadAttention(
                         self.d_model, self.n_heads, batch_first=True
                     ).to(hidden_states.device)
 
                 fallback_output, _ = self._fallback_attention(hidden_states, hidden_states, hidden_states)
                 hidden_states = residual + fallback_output
                 attn_weights = None
                 present_key_value = None
         else:
-            # 经典注意力处理...
-
-            attention_outputs = self.attention(
-                hidden_states=hidden_states,
-                attention_mask=attention_mask,
-                position_ids=position_ids,
-                past_key_value=past_key_value,
-                output_attentions=output_attentions,
-                use_cache=use_cache,
-                **kwargs
-            )
+            # 经典注意力处理（严格透传新接口关键参数）
+            attention_outputs = self.attention(
+                hidden_states=hidden_states,
+                attention_mask=attention_mask,
+                position_ids=position_ids,
+                past_key_value=past_key_value,
+                output_attentions=output_attentions,
+                use_cache=use_cache,
+                cache_position=cache_position,
+                position_embeddings=position_embeddings,  # v4.45 之后将强制
+                **kwargs,
+            )
@@
-        routing_loss = torch.tensor(0.0, device=hidden_states.device)
+        routing_loss = torch.tensor(0.0, device=hidden_states.device)
 
-        if self.layer_type == "moe":
+        # 支持从 **kwargs 获取自定义开关（保持向后兼容）
+        force_evaluation_mode = kwargs.pop("force_evaluation_mode", False)
+
+        if self.layer_type == "moe":
             try:
                 ffn_output, routing_loss, phase, temperature = self.ffn(hidden_states, force_evaluation_mode)
                 hidden_states = residual + ffn_output
             except Exception as e:
                 print(f"量子MoE错误: {e}")
                 import traceback
                 traceback.print_exc()
                 hidden_states = residual
@@
-        if self.layer_type == "moe":
-            outputs += (routing_loss,)
+        # ⚠️ 不要改变 LLaMA 层返回元组的长度期望。
+        # 如需记录 routing_loss，可挂到对象属性或由外层汇总。
+        # （保留内部 self.ffn.last_routing_loss / model.get_all_routing_info() 方式）
 
         return outputs
