!> Public library facade for fortransformer: a modern transformer inference
!> engine in 100% standard Fortran 2018 with zero external dependencies.
module fortransformer
  use ft_utf8, only: ft_utf8_valid, ft_display_text, ft_terminal_text
  use ft_kinds, only: FT_VERSION, int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       ft_status_name, FT_OK, FT_ERR_IO, FT_ERR_TRUNCATED, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, &
                       FT_ERR_INVALID_ARG, FT_ERR_CANCELLED
  use ft_f16, only: FT_F16_POS_INF, FT_F16_NEG_INF, FT_F16_QNAN, &
                    FT_BF16_POS_INF, FT_BF16_NEG_INF, FT_BF16_QNAN, &
                    ft_f16_init_lut, ft_f16_lut_ready, &
                    ft_f16_bits_to_f32, ft_f16_bits_to_f32_fast, &
                    ft_f32_bits_to_f16_bits, &
                    ft_f32_to_f16_bits, ft_f16_decode_bytes, ft_f16_encode_bytes, &
                    ft_bf16_bits_to_f32, ft_f32_bits_to_bf16_bits, &
                    ft_f32_to_bf16_bits, ft_bf16_decode_bytes, ft_bf16_encode_bytes
  use ft_sha256, only: ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update, &
                       ft_sha256_update_str, ft_sha256_final, &
                       ft_sha256_bytes, ft_sha256_string, ft_sha256_file, &
                       ft_compiler_version_str, ft_compiler_options_str
  use ft_pqc_hash, only: ft_sha512_ctx_t, ft_keccak_ctx_t, &
                         ft_sha512_init, ft_sha512_update, ft_sha512_update_str, ft_sha512_final, &
                         ft_sha512_bytes, ft_sha512_string, ft_sha512_file, &
                         ft_keccak_init, ft_keccak_absorb, ft_keccak_absorb_str, ft_keccak_squeeze, &
                         ft_sha3_256_bytes, ft_sha3_256_string, ft_sha3_256_file, &
                         ft_sha3_512_bytes, ft_sha3_512_string, ft_sha3_512_file, &
                         ft_shake256_bytes, ft_shake256_string
  use ft_slh_dsa, only: FT_SLH_N, FT_SLH_PK_BYTES, FT_SLH_SK_BYTES, FT_SLH_SIG_BYTES, &
                        ft_slh_keygen_internal, ft_slh_sign_internal, ft_slh_verify_internal, &
                        ft_slh_sign, ft_slh_verify, ft_slh_keygen_from_passphrase, &
                        ft_slh_sign_file, ft_slh_verify_file, &
                        ft_slh_bytes_to_hex, ft_slh_hex_to_bytes
  use ft_sci_tools, only: ft_sci_signal_stats, ft_sci_eval_expr_x, ft_sci_integrate, ft_sci_integrate_str, &
                          ft_sci_solve_linear, ft_sci_solve_str, &
                          ft_sci_fft_power, ft_sci_fft_str, &
                          ft_sci_convert_units, ft_sci_units_str
  use ft_math_portable, only: ft_exp_portable, ft_silu_portable, &
                              ft_swiglu_portable, ft_softmax_portable
  use ft_ui, only: FT_SGR_BOLD, FT_SGR_DIM, FT_SGR_CYAN, FT_SGR_GREEN, &
                   FT_SGR_YELLOW, FT_SGR_RED, FT_SGR_ACCENT, FT_SGR_MAGENTA, &
                   ft_ui_color_enabled, ft_ui_style, ft_ui_bold, ft_ui_dim, &
                   ft_ui_cyan, ft_ui_green, ft_ui_yellow, ft_ui_red, ft_ui_accent, &
                   ft_ui_meter, ft_ui_human_bytes, &
                   ft_ui_edit_distance, ft_ui_suggest_command, &
                   ft_ui_looks_like_model_path, ft_ui_ends_with_ci, &
                   ft_ui_resolve_model_env
  use ft_gguf, only: ft_gguf_kv_t, ft_gguf_tensor_t, ft_gguf_info_t, &
                     ft_gguf_split_t, ft_ggml_type_info, ft_ggml_type_name, &
                     ft_gguf_inspect, ft_gguf_inspect_split, ft_gguf_free, &
                     ft_gguf_split_free, ft_gguf_print_info, ft_gguf_find_kv, &
                     ft_gguf_get_string, ft_gguf_get_int64, &
                     ft_gguf_get_real64, ft_gguf_get_bool, &
                     ft_gguf_get_array_len, ft_gguf_find_tensor, &
                     ft_gguf_read_tensor_bytes, ft_gguf_read_tensor_f32
  use ft_safetensors, only: FT_ST_MAX_HEADER_BYTES, FT_ST_MAX_TENSORS, FT_ST_MAX_DIMS, &
                            ft_st_tensor_t, ft_st_info_t, &
                            ft_safetensors_dtype_bytes, ft_safetensors_inspect, &
                            ft_safetensors_free, ft_safetensors_find_tensor, &
                            ft_safetensors_read_tensor_bytes, ft_safetensors_read_tensor_f32, &
                            ft_safetensors_print_info
  use ft_utf8, only: ft_utf8_decode_strict, ft_utf8_incomplete_tail
  use ft_bpe, only: ft_bpe_byte_to_cp, ft_bpe_cp_to_byte, ft_bpe_encode_bytes, &
                    ft_bpe_decode_utf8, ft_bpe_pretokenize
  use ft_tokenizer, only: ft_tokenizer_t, ft_detok_stream_t, &
                          FT_THINK_NONE, FT_THINK_OPEN, FT_THINK_CLOSED, &
                          ft_tokenizer_load_gguf, ft_tokenizer_free, &
                          ft_tokenizer_lookup, ft_tokenizer_is_eog, &
                          ft_tokenizer_token_text, ft_tokenizer_token_bytes, &
                          ft_tokenizer_encode, ft_tokenizer_detokenize, &
                          ft_detok_stream_init, ft_detok_stream_push, &
                          ft_detok_stream_flush
  use ft_chat, only: FT_CHAT_AUTO, FT_CHAT_CHATML, FT_CHAT_LLAMA3, ft_chat_msg_t, &
                     ft_chat_detect_template, ft_chat_format_tokens, &
                     ft_chat_opens_reasoning, ft_chat_drop_reasoning, ft_chat_find_call
  use ft_kv_cache, only: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK, &
                         FT_RECURRENT_MAX_SNAPS, &
                         ft_kv_cache_t, ft_kv_cache_init, &
                         ft_kv_cache_reset, ft_kv_cache_free, ft_kv_cache_store, &
                         ft_kv_cache_mark, ft_kv_cache_unmark, ft_kv_cache_has_mark, &
                         ft_kv_cache_snap_count, ft_kv_cache_rewind, ft_kv_cache_bytes, &
                         ft_kv_cache_save, ft_kv_cache_load, &
                         ft_kv_radix_key, ft_kv_radix_save, ft_kv_radix_load_longest
  use ft_kv_pool, only: FT_KV_POOL_DEFAULT_BLOCK, FT_KV_POOL_MAX_BYTES, &
                        ft_kv_pool_stats_t, ft_kv_pool_meta_t, ft_kv_pool_t, &
                        ft_kv_pool_state_key, ft_kv_pool_init, ft_kv_pool_free, &
                        ft_kv_pool_reset, ft_kv_pool_invalidate_state, &
                        ft_kv_pool_restore, ft_kv_pool_store, ft_kv_pool_bytes
  use ft_model, only: ft_hparams_t, ft_weight_2d_t, ft_layer_t, ft_model_t, &
                      ft_workspace_t, ft_token_table_t, ft_model_load, ft_model_load_f32, &
                      ft_model_free, ft_workspace_init, ft_workspace_free, ft_workspace_bytes, &
                      ft_model_cache_init, ft_model_cache_bytes
  use ft_memory, only: ft_memory_plan_t, ft_memory_plan, ft_prefill_bytes
  use ft_lora, only: ft_lora_load, ft_lora_free, ft_lora_state_id
  use ft_experts, only: ft_expert_cache_t, ft_expert_cache_init, ft_expert_cache_free, &
                        ft_expert_cache_min_bytes
  use ft_forward, only: ft_token_trace_t, ft_gen_stats_t, ft_token_cb_iface, &
                        ft_forward_token_ref, ft_forward_batch_logits, &
                        ft_project_hidden_to_logits, &
                        ft_prefill_ref, ft_prefill_features, ft_generate_greedy_ref, &
                        ft_generate_sampled_ref, ft_print_token_trace, ft_receipt_replay
  use ft_receipt, only: ft_receipt_t, ft_receipt_step_t, ft_receipt_diff_t, ft_receipt_begin, &
                        ft_receipt_write, ft_receipt_read, ft_receipt_compare, ft_receipt_flags, &
                        FT_RECEIPT_SAME_BITS, FT_RECEIPT_SAME_TOKENS, FT_RECEIPT_DIFFERENT, &
                        FT_RUN_KIND_AGENT, FT_RUN_KIND_TEAM, &
                        FT_RUN_DIVERGE_NONE, FT_RUN_DIVERGE_MODEL, FT_RUN_DIVERGE_TOOL, &
                        FT_RUN_DIVERGE_FILE, FT_RUN_DIVERGE_BOARD, &
                        ft_run_step_receipt_t, ft_board_digest_t, ft_run_receipt_t, &
                        ft_run_receipt_diff_t, ft_receipt_is_run_file, ft_run_receipt_init, &
                        ft_run_receipt_add_step, ft_run_receipt_add_post, ft_run_receipt_write, &
                        ft_run_receipt_read, ft_run_receipt_diverge_name
  use ft_speculative, only: ft_spec_stats_t, ft_generate_speculative, &
                            ft_generate_prompt_lookup
  use ft_agent, only: FT_AGENT_MAX_MEM, FT_AGENT_MAX_STEPS, FT_AGENT_MAX_CALL_RETRIES, &
                      FT_STOP_NONE, FT_STOP_ANSWERED, FT_STOP_STEP_LIMIT, &
                      FT_STOP_MALFORMED_CALL, FT_STOP_TRUNCATED_CALL, FT_STOP_TOOL_ERROR, &
                      FT_STOP_CONTEXT_FULL, FT_STOP_CANCELLED, &
                      FT_TOOL_MAX_TOOLS, FT_TOOL_MAX_ARGS, FT_TOOL_MAX_ALIASES, &
                      FT_TOOL_SCOPE_AGENT, FT_TOOL_SCOPE_MCP, FT_TOOL_SCOPE_BOTH, &
                      ft_mem_entry_t, ft_context_t, ft_tool_call_t, &
                      ft_tool_arg_t, ft_tool_entry_t, ft_tool_registry_t, &
                      ft_tool_handler_iface, ft_progress_iface, ft_step_reply_iface, &
                      ft_agent_step_t, ft_agent_result_t, &
                      ft_eval_case_t, ft_eval_suite_result_t, &
                      ft_tool_arg, ft_tool_registry_init, ft_tool_register, &
                      ft_tool_registry_find, ft_tool_registry_count, &
                      ft_tools_mcp_list_json, ft_json_extract_object, &
                      ft_agent_stop_name, ft_agent_format_json, &
                      ft_calc_eval, ft_context_init, ft_context_add_msg, &
                      ft_context_set_memory, ft_context_get_memory, &
                      ft_context_render_tokens, ft_context_meter, ft_cap_tool_output, &
                      ft_agent_default_system_prompt, ft_parse_tool_call, &
                      ft_agent_exec_tool, ft_agent_run, ft_eval_run_suite, &
                      ft_print_agent_report, ft_print_eval_suite_report, &
                      ft_agent_tool_args_json, ft_run_receipt_replay
  use ft_decision, only: ft_decision_head_t, ft_decision_result_t, ft_decision_fit, &
                         ft_decision_predict, ft_decision_tokens
  use ft_constrained, only: ft_choice_result_t, ft_json_fsm_t, ft_nml_fsm_t, &
                            ft_json_fsm_init, ft_json_fsm_can_accept, &
                            ft_json_fsm_step, ft_json_fsm_is_done, &
                            ft_nml_fsm_init, ft_nml_fsm_can_accept, &
                            ft_nml_fsm_step, ft_nml_fsm_is_done, &
                            ft_generate_choices_constrained, ft_generate_json_constrained, &
                            ft_generate_namelist_constrained, ft_generate_schema_constrained
  use ft_schema, only: ft_schema_t, ft_schema_state_t, ft_schema_compile, &
                       ft_schema_step, ft_schema_is_done
  use ft_team, only: FT_TEAM_MAX_POSTS, FT_TEAM_MAX_ROUNDS, &
                     ft_bb_entry_t, ft_blackboard_t, ft_team_result_t, &
                     ft_bb_init, ft_bb_post, ft_bb_get, ft_bb_snapshot, &
                     ft_team_run, ft_print_team_report, ft_team_format_json, &
                     ft_team_save_trace_md
  use ft_mcp, only: ft_mcp_server_t, ft_mcp_handle_line, ft_mcp_serve_stdio
  use ft_graph, only: FT_KG_MAX_NODES, FT_KG_MAX_EDGES, ft_kg_node_t, ft_kg_edge_t, ft_kg_t, &
                      ft_kg_init, ft_kg_free, ft_kg_add_node, ft_kg_add_triple, &
                      ft_kg_build_csr, ft_kg_index_fortran_file, ft_kg_load_tsv, &
                      ft_kg_query_context, ft_kg_print_summary, ft_kg_format_json
  use ft_a2a, only: ft_a2a_task_t, ft_a2a_agent_card_json, ft_a2a_task_json, &
                    ft_a2a_handle_line, ft_a2a_serve_stdio
  use ft_retrieval, only: ft_citations_valid, ft_documents_t, ft_documents_add, ft_documents_search, ft_documents_clear
  use ft_pi, only: FT_PI_MAX_NODES, ft_session_node_t, ft_session_tree_t, &
                   ft_tree_init, ft_tree_append, ft_tree_fork, ft_tree_checkout, &
                   ft_tree_lineage, ft_tree_print, ft_tree_save_jsonl, ft_pi_repl
  use ft_rng, only: FT_RNG_MASK32, ft_rng_t, ft_rng_seed, ft_rng_set_state, &
                    ft_rng_next_u32, ft_rng_uniform_from_u32, ft_rng_uniform_f32, &
                    ft_rng_gumbel_u_from_u32, ft_rng_gumbel_u_f32, ft_rng_gumbel_f32
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default, ft_sample_next_token
  use ft_parity, only: FT_TIE_MATCH, FT_TIE_CERTIFIED, FT_TIE_FAILURE, &
                       ft_op_diff_t, ft_logit_stats_t, ft_parity_report_t, &
                       ft_compare_tensors, ft_find_first_drift, &
                       ft_compare_logits, ft_t2_matvec_bound, &
                       ft_tie_class_name, ft_parity_print_report
  use ft_bench, only: ft_model_accounting_t, ft_stream_result_t, &
                      ft_bench_stats_t, ft_bench_row_t, ft_dist_drift_t, &
                      ft_model_account, ft_flops_per_token, ft_bytes_per_token, &
                      ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
                      ft_bench_print_model_header, ft_compute_logit_drift, &
                      ft_bench_print_drift_table
  use ft_eval, only: ft_ppl_result_t, ft_topk_entry_t, ft_prob_summary_t, &
                     ft_logit_lens_row_t, ft_diff_result_t, ft_imatrix_layer_t, &
                     ft_eval_perplexity, ft_eval_probs, ft_eval_logit_lens, &
                     ft_eval_embed, ft_embed_tokens, ft_cosine_sim_f32, ft_eval_diff_logits, &
                     ft_eval_attn_map, ft_eval_imatrix, ft_json_escape, ft_json_real64, &
                     ft_json_extract_string, ft_json_extract_id, &
                     ft_json_format_run_object, &
                     ft_print_ppl_report, ft_print_probs_report, &
                     ft_print_logit_lens_report, ft_print_diff_report, &
                     ft_print_attn_map_report, ft_print_imatrix_report, ft_print_doctor_report
  use ft_kernels_ref, only: ft_rope_table_ref, ft_rope_table_yarn_ref, &
                            ft_attention_gqa_q8kv_ref
  use ft_kernels_par, only: ft_repack_w_gpu_f32, ft_matvec_f32_gpu_dc, &
                            ft_attention_gqa_q8kv_dc
  use ft_deltanet, only: ft_deltanet_state_t, &
                         ft_deltanet_state_init, ft_deltanet_state_reset, &
                         ft_deltanet_state_free, ft_deltanet_state_bytes, &
                         ft_conv1d_causal_step, ft_l2_norm_heads_ref, &
                         ft_deltanet_step_ref, ft_deltanet_step_dc, ft_deltanet_chunk_ref
  implicit none
  private

  public :: version, banner
  public :: int8, int16, int32, int64, real32, real64
  public :: ft_receipt_t, ft_receipt_step_t, ft_receipt_diff_t, ft_receipt_begin, ft_receipt_replay, &
            ft_receipt_write, ft_receipt_read, ft_receipt_compare, ft_receipt_flags, &
            FT_RECEIPT_SAME_BITS, FT_RECEIPT_SAME_TOKENS, FT_RECEIPT_DIFFERENT, &
            FT_RUN_KIND_AGENT, FT_RUN_KIND_TEAM, &
            FT_RUN_DIVERGE_NONE, FT_RUN_DIVERGE_MODEL, FT_RUN_DIVERGE_TOOL, &
            FT_RUN_DIVERGE_FILE, FT_RUN_DIVERGE_BOARD, &
            ft_run_step_receipt_t, ft_board_digest_t, ft_run_receipt_t, &
            ft_run_receipt_diff_t, ft_receipt_is_run_file, ft_run_receipt_init, &
            ft_run_receipt_add_step, ft_run_receipt_add_post, ft_run_receipt_write, &
            ft_run_receipt_read, ft_run_receipt_diverge_name
  public :: ft_memory_plan_t, ft_memory_plan, ft_prefill_bytes, ft_workspace_bytes
  public :: ft_model_cache_init, ft_model_cache_bytes
  public :: ft_lora_load, ft_lora_free, ft_lora_state_id
  public :: ft_expert_cache_t, ft_expert_cache_init, ft_expert_cache_free, ft_expert_cache_min_bytes
  public :: ft_utf8_valid, ft_display_text, ft_terminal_text
  public :: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, ft_status_name
  public :: FT_OK, FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_FORMAT, &
            FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, FT_ERR_CANCELLED
  public :: FT_F16_POS_INF, FT_F16_NEG_INF, FT_F16_QNAN, &
            FT_BF16_POS_INF, FT_BF16_NEG_INF, FT_BF16_QNAN, &
            ft_f16_init_lut, ft_f16_lut_ready, &
            ft_f16_bits_to_f32, ft_f16_bits_to_f32_fast, &
            ft_f32_bits_to_f16_bits, &
            ft_f32_to_f16_bits, ft_f16_decode_bytes, ft_f16_encode_bytes, &
            ft_bf16_bits_to_f32, ft_f32_bits_to_bf16_bits, &
            ft_f32_to_bf16_bits, ft_bf16_decode_bytes, ft_bf16_encode_bytes
  public :: ft_sha256_ctx_t, ft_sha256_init, ft_sha256_update, &
            ft_sha256_update_str, ft_sha256_final, &
            ft_sha256_bytes, ft_sha256_string, ft_sha256_file, &
            ft_compiler_version_str, ft_compiler_options_str
  public :: ft_sha512_ctx_t, ft_keccak_ctx_t, &
            ft_sha512_init, ft_sha512_update, ft_sha512_update_str, ft_sha512_final, &
            ft_sha512_bytes, ft_sha512_string, ft_sha512_file, &
            ft_keccak_init, ft_keccak_absorb, ft_keccak_absorb_str, ft_keccak_squeeze, &
            ft_sha3_256_bytes, ft_sha3_256_string, ft_sha3_256_file, &
            ft_sha3_512_bytes, ft_sha3_512_string, ft_sha3_512_file, &
            ft_shake256_bytes, ft_shake256_string
  public :: FT_SLH_N, FT_SLH_PK_BYTES, FT_SLH_SK_BYTES, FT_SLH_SIG_BYTES, &
            ft_slh_keygen_internal, ft_slh_sign_internal, ft_slh_verify_internal, &
            ft_slh_sign, ft_slh_verify, ft_slh_keygen_from_passphrase, &
            ft_slh_sign_file, ft_slh_verify_file, &
            ft_slh_bytes_to_hex, ft_slh_hex_to_bytes
  public :: ft_sci_signal_stats, ft_sci_eval_expr_x, ft_sci_integrate, ft_sci_integrate_str, &
            ft_sci_solve_linear, ft_sci_solve_str, &
            ft_sci_fft_power, ft_sci_fft_str, &
            ft_sci_convert_units, ft_sci_units_str
  public :: ft_exp_portable, ft_silu_portable, ft_swiglu_portable, ft_softmax_portable
  public :: ft_gguf_kv_t, ft_gguf_tensor_t, ft_gguf_info_t, ft_gguf_split_t
  public :: ft_ggml_type_info, ft_ggml_type_name, ft_gguf_inspect, &
            ft_gguf_inspect_split, ft_gguf_free, ft_gguf_split_free, &
            ft_gguf_print_info, ft_gguf_find_kv, ft_gguf_get_string, &
            ft_gguf_get_int64, ft_gguf_get_real64, ft_gguf_get_bool, &
            ft_gguf_get_array_len, ft_gguf_find_tensor, &
            ft_gguf_read_tensor_bytes, ft_gguf_read_tensor_f32
  public :: FT_ST_MAX_HEADER_BYTES, FT_ST_MAX_TENSORS, FT_ST_MAX_DIMS, &
            ft_st_tensor_t, ft_st_info_t, &
            ft_safetensors_dtype_bytes, ft_safetensors_inspect, &
            ft_safetensors_free, ft_safetensors_find_tensor, &
            ft_safetensors_read_tensor_bytes, ft_safetensors_read_tensor_f32, &
            ft_safetensors_print_info
  public :: ft_utf8_decode_strict, ft_utf8_incomplete_tail
  public :: ft_bpe_byte_to_cp, ft_bpe_cp_to_byte, ft_bpe_encode_bytes, &
            ft_bpe_decode_utf8, ft_bpe_pretokenize
  public :: FT_THINK_NONE, FT_THINK_OPEN, FT_THINK_CLOSED
  public :: ft_tokenizer_t, ft_detok_stream_t, ft_tokenizer_load_gguf, &
            ft_tokenizer_free, ft_tokenizer_lookup, ft_tokenizer_is_eog, &
            ft_tokenizer_token_text, ft_tokenizer_token_bytes, &
            ft_tokenizer_encode, ft_tokenizer_detokenize, &
            ft_detok_stream_init, ft_detok_stream_push, ft_detok_stream_flush
  public :: FT_CHAT_AUTO, FT_CHAT_CHATML, FT_CHAT_LLAMA3, ft_chat_msg_t, &
            ft_chat_detect_template, ft_chat_format_tokens, &
            ft_chat_opens_reasoning, ft_chat_drop_reasoning, ft_chat_find_call
  public :: FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, FT_KV_Q8_BLK, FT_RECURRENT_MAX_SNAPS, &
            ft_kv_cache_t, ft_kv_cache_init, &
            ft_kv_cache_reset, ft_kv_cache_free, ft_kv_cache_store, &
            ft_kv_cache_mark, ft_kv_cache_unmark, ft_kv_cache_has_mark, &
            ft_kv_cache_snap_count, ft_kv_cache_rewind, ft_kv_cache_bytes, &
            ft_kv_cache_save, ft_kv_cache_load, &
            ft_kv_radix_key, ft_kv_radix_save, ft_kv_radix_load_longest
  public :: FT_KV_POOL_DEFAULT_BLOCK, FT_KV_POOL_MAX_BYTES, &
            ft_kv_pool_stats_t, ft_kv_pool_meta_t, ft_kv_pool_t, &
            ft_kv_pool_state_key, ft_kv_pool_init, ft_kv_pool_free, &
            ft_kv_pool_reset, ft_kv_pool_invalidate_state, &
            ft_kv_pool_restore, ft_kv_pool_store, ft_kv_pool_bytes
  public :: ft_hparams_t, ft_weight_2d_t, ft_layer_t, ft_model_t, ft_workspace_t, &
            ft_token_table_t, ft_model_load, ft_model_load_f32, ft_model_free, ft_workspace_init, &
            ft_workspace_free
  public :: ft_token_trace_t, ft_gen_stats_t, ft_token_cb_iface, &
            ft_forward_token_ref, ft_forward_batch_logits, &
            ft_project_hidden_to_logits, ft_prefill_ref, ft_prefill_features, &
            ft_generate_greedy_ref, ft_generate_sampled_ref, ft_print_token_trace
  public :: ft_spec_stats_t, ft_generate_speculative, ft_generate_prompt_lookup
  public :: FT_AGENT_MAX_MEM, FT_AGENT_MAX_STEPS, FT_AGENT_MAX_CALL_RETRIES, &
            FT_STOP_NONE, FT_STOP_ANSWERED, FT_STOP_STEP_LIMIT, &
            FT_STOP_MALFORMED_CALL, FT_STOP_TRUNCATED_CALL, FT_STOP_TOOL_ERROR, &
            FT_STOP_CONTEXT_FULL, FT_STOP_CANCELLED, &
            FT_TOOL_MAX_TOOLS, FT_TOOL_MAX_ARGS, FT_TOOL_MAX_ALIASES, &
            FT_TOOL_SCOPE_AGENT, FT_TOOL_SCOPE_MCP, FT_TOOL_SCOPE_BOTH, &
            ft_mem_entry_t, ft_context_t, ft_tool_call_t, &
            ft_tool_arg_t, ft_tool_entry_t, ft_tool_registry_t, &
            ft_tool_handler_iface, ft_progress_iface, ft_step_reply_iface, &
            ft_agent_step_t, ft_agent_result_t, &
            ft_eval_case_t, ft_eval_suite_result_t, &
            ft_tool_arg, ft_tool_registry_init, ft_tool_register, &
            ft_tool_registry_find, ft_tool_registry_count, &
            ft_tools_mcp_list_json, ft_json_extract_object, &
            ft_agent_stop_name, ft_agent_format_json, &
            ft_calc_eval, ft_context_init, ft_context_add_msg, &
            ft_context_set_memory, ft_context_get_memory, &
            ft_context_render_tokens, ft_context_meter, ft_cap_tool_output, &
            ft_agent_default_system_prompt, ft_parse_tool_call, &
            ft_agent_exec_tool, ft_agent_run, ft_eval_run_suite, &
            ft_print_agent_report, ft_print_eval_suite_report, &
            ft_agent_tool_args_json, ft_run_receipt_replay
  public :: ft_decision_head_t, ft_decision_result_t, ft_decision_fit, ft_decision_predict, ft_decision_tokens
  public :: ft_choice_result_t, ft_json_fsm_t, ft_nml_fsm_t, &
            ft_json_fsm_init, ft_json_fsm_can_accept, &
            ft_json_fsm_step, ft_json_fsm_is_done, &
            ft_nml_fsm_init, ft_nml_fsm_can_accept, &
            ft_nml_fsm_step, ft_nml_fsm_is_done, &
            ft_generate_choices_constrained, ft_generate_json_constrained, &
            ft_generate_namelist_constrained, ft_generate_schema_constrained
  public :: ft_schema_t, ft_schema_state_t, ft_schema_compile, ft_schema_step, ft_schema_is_done
  public :: FT_TEAM_MAX_POSTS, FT_TEAM_MAX_ROUNDS, &
            ft_bb_entry_t, ft_blackboard_t, ft_team_result_t, &
            ft_bb_init, ft_bb_post, ft_bb_get, ft_bb_snapshot, &
            ft_team_run, ft_print_team_report, ft_team_format_json, &
            ft_team_save_trace_md
  public :: ft_mcp_server_t, ft_mcp_handle_line, ft_mcp_serve_stdio
  public :: ft_citations_valid, ft_documents_t, ft_documents_add, ft_documents_search, ft_documents_clear
  public :: FT_KG_MAX_NODES, FT_KG_MAX_EDGES, ft_kg_node_t, ft_kg_edge_t, ft_kg_t, &
            ft_kg_init, ft_kg_free, ft_kg_add_node, ft_kg_add_triple, &
            ft_kg_build_csr, ft_kg_index_fortran_file, ft_kg_load_tsv, &
            ft_kg_query_context, ft_kg_print_summary, ft_kg_format_json
  public :: ft_a2a_task_t, ft_a2a_agent_card_json, ft_a2a_task_json, &
            ft_a2a_handle_line, ft_a2a_serve_stdio
  public :: FT_PI_MAX_NODES, ft_session_node_t, ft_session_tree_t, &
            ft_tree_init, ft_tree_append, ft_tree_fork, ft_tree_checkout, &
            ft_tree_lineage, ft_tree_print, ft_tree_save_jsonl, ft_pi_repl
  public :: FT_RNG_MASK32, ft_rng_t, ft_rng_seed, ft_rng_set_state, &
            ft_rng_next_u32, ft_rng_uniform_from_u32, ft_rng_uniform_f32, &
            ft_rng_gumbel_u_from_u32, ft_rng_gumbel_u_f32, ft_rng_gumbel_f32
  public :: ft_sampler_params_t, ft_sampler_default, ft_sample_next_token
  public :: FT_TIE_MATCH, FT_TIE_CERTIFIED, FT_TIE_FAILURE, &
            ft_op_diff_t, ft_logit_stats_t, ft_parity_report_t, &
            ft_compare_tensors, ft_find_first_drift, &
            ft_compare_logits, ft_t2_matvec_bound, &
            ft_tie_class_name, ft_parity_print_report
  public :: ft_model_accounting_t, ft_stream_result_t, &
            ft_bench_stats_t, ft_bench_row_t, ft_dist_drift_t, &
            ft_model_account, ft_flops_per_token, ft_bytes_per_token, &
            ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
            ft_bench_print_model_header, ft_compute_logit_drift, &
            ft_bench_print_drift_table
  public :: ft_ppl_result_t, ft_topk_entry_t, ft_prob_summary_t, &
            ft_logit_lens_row_t, ft_diff_result_t, ft_imatrix_layer_t, &
            ft_eval_perplexity, ft_eval_probs, ft_eval_logit_lens, &
            ft_eval_embed, ft_embed_tokens, ft_cosine_sim_f32, ft_eval_diff_logits, &
            ft_eval_attn_map, ft_eval_imatrix, ft_json_escape, ft_json_real64, &
            ft_json_extract_string, ft_json_extract_id, &
            ft_json_format_run_object, &
            ft_print_ppl_report, ft_print_probs_report, &
            ft_print_logit_lens_report, ft_print_diff_report, &
            ft_print_attn_map_report, ft_print_imatrix_report, ft_print_doctor_report
  public :: ft_repack_w_gpu_f32, ft_matvec_f32_gpu_dc, &
            ft_rope_table_ref, ft_rope_table_yarn_ref, &
            ft_attention_gqa_q8kv_ref, ft_attention_gqa_q8kv_dc
  public :: ft_deltanet_state_t, &
            ft_deltanet_state_init, ft_deltanet_state_reset, &
            ft_deltanet_state_free, ft_deltanet_state_bytes, &
            ft_conv1d_causal_step, ft_l2_norm_heads_ref, &
            ft_deltanet_step_ref, ft_deltanet_step_dc, ft_deltanet_chunk_ref
  public :: FT_SGR_BOLD, FT_SGR_DIM, FT_SGR_CYAN, FT_SGR_GREEN, &
            FT_SGR_YELLOW, FT_SGR_RED, FT_SGR_ACCENT, FT_SGR_MAGENTA, &
            ft_ui_color_enabled, ft_ui_style, ft_ui_bold, ft_ui_dim, &
            ft_ui_cyan, ft_ui_green, ft_ui_yellow, ft_ui_red, ft_ui_accent, &
            ft_ui_meter, ft_ui_human_bytes, &
            ft_ui_edit_distance, ft_ui_suggest_command, &
            ft_ui_looks_like_model_path, ft_ui_ends_with_ci, &
            ft_ui_resolve_model_env

  character(len=*), parameter :: version = FT_VERSION

contains

  !> One line describing the engine and current wave status.
  pure function banner() result(text)
    character(len=:), allocatable :: text

    text = "fortransformer " // version // &
           " (100% standard Fortran 2018 transformer engine, zero dependencies)"
  end function banner

end module fortransformer
