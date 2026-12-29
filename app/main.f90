!> Thin command-line wrapper over the fortransformer library.
!> Usage:
!>   fortransformer                                      Banner & offline hint
!>   fortransformer info [--split] <model.gguf>          Inspect GGUF v3 file
!>   fortransformer tokenize [--bos|--no-bos] [--special] [--ids|--count] [--file] <model.gguf> <text|file>
!>   fortransformer tokenize --decode [--special] <model.gguf> <id1,id2,...>
!>   fortransformer tokenize --vocab <model.gguf> <id|substring>
!>   fortransformer run [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--min-p M]
!>                      [--repeat-penalty R] [--seed S] [--gumbel] [--chat chatml|llama3]
!>                      [--system MSG] [--bos|--no-bos] [--plain] [--kv-f16] [--opt] [--par]
!>                      [--deterministic] <model.gguf> <prompt>
!>   fortransformer chat [--chat chatml|llama3] [--system MSG] [--temp T] [--seed S]
!>                       [--plain] [--kv-f16] [--opt] [--par] <model.gguf>
!>   fortransformer bench [--pp N] [--tg M] [--reps R] [--kv-f16] [--opt] [--par] [--compare] <model.gguf>
!>   fortransformer ppl [--file PATH] [--stride N] [--ctx C] [--kv-f16] [--opt|--par] <model.gguf> [text]
!>   fortransformer probs [--top-k K] [--logit-lens] [--chat auto|chatml|llama3] [--no-think] [--ctx C] <model.gguf> <prompt>
!>   fortransformer embed [--pooling last|mean] [--ctx C] [--opt|--par] <model.gguf> <text1> [text2 ...]
!>   fortransformer diff [--ctx C] [--kv-f16] [--opt|--par] <modelA.gguf> <modelB.gguf> <prompt>
!>   fortransformer attn [--layer L] [--head H] [--ctx C] [--kv-f16] [--opt|--par] <model.gguf> <prompt>
!>   fortransformer agent [--max-steps N] [--max-tokens M] [--ctx C] [--no-think] [--temp T] [--json] <model.gguf> <goal>
!>   fortransformer eval [--suite FILE] [--ctx C] [--no-think] [--opt|--par] <model.gguf>
!>   fortransformer doctor
program main
  use ft_lava, only: ft_lava_terminal, ft_lava_svg, ft_lava_plain
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, error_unit, iostat_eor, iostat_end
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_cli_stream, only: quiet_progress, show_progress, stream_stdout_cb
  use ft_cli_help, only: cli_help_text, cli_has_option, cli_closest_option
  use fortransformer, only: banner, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_gguf_info_t, ft_gguf_split_t, ft_gguf_inspect, &
                            ft_gguf_inspect_split, ft_gguf_print_info, &
                            ft_gguf_get_string, ft_gguf_get_int64, &
                            ft_gguf_free, ft_gguf_split_free, &
                            ft_st_info_t, ft_safetensors_inspect, &
                            ft_safetensors_free, ft_safetensors_print_info, ft_tokenizer_t, &
                            FT_THINK_OPEN, FT_THINK_CLOSED, &
                            ft_tokenizer_load_gguf, ft_tokenizer_free, &
                            ft_tokenizer_token_text, ft_tokenizer_token_bytes, ft_tokenizer_encode, &
                            ft_tokenizer_detokenize, FT_CHAT_AUTO, FT_CHAT_CHATML, &
                            FT_CHAT_LLAMA3, ft_chat_msg_t, ft_chat_detect_template, &
                            ft_chat_format_tokens, ft_chat_opens_reasoning, ft_chat_drop_reasoning, &
                            ft_model_t, ft_kv_cache_t, &
                            FT_KV_F32, FT_KV_F16, FT_KV_Q8_0, &
                            ft_workspace_t, ft_token_trace_t, ft_gen_stats_t, &
                            ft_spec_stats_t, ft_generate_speculative, ft_generate_prompt_lookup, &
                            ft_context_t, ft_agent_result_t, ft_eval_case_t, &
                            ft_eval_suite_result_t, ft_context_init, &
                            ft_agent_run, ft_agent_format_json, ft_eval_run_suite, &
                            ft_print_agent_report, ft_print_eval_suite_report, &
                            ft_choice_result_t, ft_generate_choices_constrained, &
                            ft_generate_json_constrained, ft_generate_namelist_constrained, &
                            ft_schema_t, ft_schema_compile, ft_generate_schema_constrained, &
                            ft_expert_cache_init, ft_lora_load, ft_lora_state_id, &
                            ft_team_result_t, ft_team_run, ft_print_team_report, &
                            ft_team_format_json, ft_team_save_trace_md, &
                            ft_mcp_server_t, ft_mcp_serve_stdio, &
                            ft_kg_t, ft_kg_init, ft_kg_free, ft_kg_index_fortran_file, &
                            ft_kg_load_tsv, ft_kg_build_csr, ft_kg_query_context, &
                            ft_kg_print_summary, ft_kg_format_json, &
                            ft_a2a_agent_card_json, ft_a2a_serve_stdio, &
                            ft_pi_repl, &
                            ft_model_load, ft_model_free, ft_model_cache_init, ft_kv_cache_rewind, &
                            ft_kv_cache_reset, ft_kv_cache_free, ft_kv_cache_bytes, &
                            ft_kv_cache_save, &
                            ft_kv_cache_load, ft_kv_radix_save, ft_kv_radix_load_longest, &
                            FT_KV_POOL_DEFAULT_BLOCK, ft_kv_pool_t, ft_kv_pool_state_key, &
                            ft_kv_pool_init, ft_kv_pool_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_forward_token_ref, ft_prefill_ref, &
                            ft_generate_sampled_ref, ft_print_token_trace, &
                            ft_receipt_t, ft_receipt_diff_t, ft_receipt_begin, ft_receipt_read, &
                            ft_receipt_write, ft_receipt_compare, ft_receipt_replay, &
                            FT_RECEIPT_SAME_BITS, FT_RECEIPT_SAME_TOKENS, &
                            FT_RUN_KIND_AGENT, FT_RUN_KIND_TEAM, &
                            FT_RUN_DIVERGE_MODEL, &
                            ft_run_receipt_t, ft_run_receipt_diff_t, ft_receipt_is_run_file, &
                            ft_run_receipt_init, ft_run_receipt_write, ft_run_receipt_read, &
                            ft_run_receipt_replay, ft_run_receipt_diverge_name, &
                            ft_sha256_file, ft_sha256_string, ft_sha512_file, ft_sha3_512_file, &
                            FT_SLH_PK_BYTES, FT_SLH_SK_BYTES, FT_SLH_SIG_BYTES, &
                            ft_slh_keygen_from_passphrase, ft_slh_sign_file, ft_slh_verify_file, &
                            ft_slh_bytes_to_hex, ft_slh_hex_to_bytes, &
                            ft_compiler_version_str, &
                            ft_compiler_options_str, &
                            ft_rng_t, ft_rng_seed, ft_sampler_params_t, &
                            ft_sampler_default, &
                            ft_model_accounting_t, ft_stream_result_t, &
                            ft_bench_stats_t, ft_bench_row_t, ft_dist_drift_t, &
                            ft_model_account, ft_flops_per_token, ft_bytes_per_token, &
                            ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
                            ft_bench_print_model_header, ft_compute_logit_drift, &
                            ft_bench_print_drift_table, &
                            ft_ppl_result_t, ft_prob_summary_t, &
                            ft_logit_lens_row_t, ft_diff_result_t, ft_imatrix_layer_t, &
                            ft_eval_perplexity, ft_eval_probs, ft_eval_logit_lens, &
                            ft_eval_embed, ft_embed_tokens, ft_cosine_sim_f32, ft_eval_diff_logits, &
                            ft_eval_attn_map, ft_eval_imatrix, ft_json_escape, ft_json_real64, &
                            ft_json_format_run_object, &
                            ft_print_ppl_report, ft_print_probs_report, &
                            ft_print_logit_lens_report, ft_print_diff_report, &
                            ft_print_attn_map_report, ft_print_imatrix_report, ft_print_doctor_report, &
                            ft_ggml_type_name, &
                            ft_ui_color_enabled, ft_ui_bold, ft_ui_dim, ft_ui_cyan, &
                            ft_ui_green, ft_ui_yellow, ft_ui_red, ft_ui_accent, &
                            ft_ui_meter, ft_ui_human_bytes, ft_ui_suggest_command, &
                            ft_ui_looks_like_model_path, ft_ui_ends_with_ci, &
                            ft_ui_resolve_model_env, ft_utf8_valid, ft_display_text, &
                            ft_terminal_text, int8, int32, int64, real32, real64
  implicit none

  interface read_number
    procedure read_int32, read_int64, read_real32, read_real64
  end interface read_number
  integer :: n_args
  logical :: cli_no_color, cli_color
  character(len=:), allocatable :: cmd, arg2, suggestion
  character(len=12), parameter :: KNOWN_CMDS(25) = [ &
    "ask         ", "chat        ", "run         ", "info        ", &
    "models      ", "tokenize    ", "bench       ", "ppl         ", &
    "probs       ", "embed       ", "diff        ", "attn        ", &
    "imatrix     ", "agent       ", "team        ", "pi          ", &
    "graph       ", "eval        ", "mcp         ", "a2a         ", &
    "sign        ", "verify      ", "doctor      ", "lava        ", &
    "replay      " ]

  n_args = command_argument_count()
  cli_no_color = has_no_color_flag(n_args)
  cli_color = ft_ui_color_enabled(cli_no_color)

  if (n_args == 0) then
    call print_welcome(cli_color)
  else
    call get_arg_alloc(1, cmd)
    if (cmd == "--no-color") then
      if (n_args == 1) then
        call print_welcome(.false.)
      else
        call fail_usage("place --no-color after the command (or set NO_COLOR=1)", "--help")
      end if
    else if (ft_ui_looks_like_model_path(cmd)) then
      ! Zero-ceremony direct model shorthand:
      !   fortransformer model.gguf                  -> interactive chat
      !   fortransformer model.gguf "prompt"         -> streamed one-shot ask
      !   fortransformer model.safetensors           -> inspect safetensors
      if (ft_ui_ends_with_ci(cmd, ".safetensors")) then
        if (n_args > 1) call fail_usage("direct Safetensors inspection takes only <model.safetensors>", "info")
        call run_info_cmd(n_args, direct_model=cmd)
      else if (n_args == 1) then
        call run_chat_cmd(n_args, direct_model=cmd)
      else if (n_args == 2) then
        call get_arg_alloc(2, arg2)
        if (arg2 == "-h" .or. arg2 == "--help") then
          call print_subcmd_help("ask")
        else
          call run_ask_cmd(n_args, direct_model=cmd, direct_prompt=arg2)
        end if
      else
        call fail_usage("direct shorthand supports '<model.gguf>' (chat) or '<model.gguf> <prompt>' (ask)", "ask")
      end if
    else if (has_subcmd_help_flag(n_args)) then
      call print_subcmd_help(cmd)
    else
      select case (cmd)
      case ("ask")
        call run_ask_cmd(n_args)
      case ("info")
        call run_info_cmd(n_args)
      case ("models")
        call run_models_cmd(n_args)
      case ("tokenize")
        call run_tokenize_cmd(n_args)
      case ("run")
        call run_generate_cmd(n_args)
      case ("chat")
        call run_chat_cmd(n_args)
      case ("bench")
        call run_bench_cmd(n_args)
      case ("ppl")
        call run_ppl_cmd(n_args)
      case ("lava")
        call run_lava_cmd(n_args)
      case ("probs")
        call run_probs_cmd(n_args)
      case ("embed")
        call run_embed_cmd(n_args)
      case ("diff")
        call run_diff_cmd(n_args)
      case ("attn")
        call run_attn_cmd(n_args)
      case ("imatrix")
        call run_imatrix_cmd(n_args)
      case ("agent")
        call run_agent_cmd(n_args)
      case ("team")
        call run_team_cmd(n_args)
      case ("pi")
        call run_pi_cmd(n_args)
      case ("graph")
        call run_graph_cmd(n_args)
      case ("eval")
        call run_eval_cmd(n_args)
      case ("mcp")
        call run_mcp_cmd(n_args)
      case ("a2a")
        call run_a2a_cmd(n_args)
      case ("sign")
        call run_sign_cmd(n_args)
      case ("verify")
        call run_verify_cmd(n_args)
      case ("replay")
        call run_replay_cmd(n_args)
      case ("doctor")
        if (n_args > 1) call fail_usage("doctor takes no arguments", "doctor")
        call ft_print_doctor_report(output_unit)
      case ("-v", "-V", "--version", "version")
        print '(a)', banner()
      case ("-h", "--help", "help")
        call print_full_help()
      case default
        suggestion = ft_ui_suggest_command(cmd, KNOWN_CMDS)
        if (len_trim(suggestion) > 0) then
          write (error_unit, '(a,a,a)') ft_ui_red("error:", cli_color), &
            " unknown command '", cmd // "'"
          write (error_unit, '(a,a,a)') "Did you mean '", ft_ui_bold(suggestion, cli_color), &
            "'? Run 'fortransformer --help' for all commands."
          stop 2
        end if
        call fail_usage("unknown subcommand '" // cmd // "'", "--help")
      end select
    end if
  end if

contains

  subroutine run_info_cmd(total_args, direct_model)
    integer, intent(in) :: total_args
    character(len=*), intent(in), optional :: direct_model
    integer :: idx
    integer(int64) :: k, n_ctx_v, n_embd_v, n_lay_v
    logical :: do_split, do_sha, do_sha512, do_sha3, do_json, fnd, has_env_m
    character(len=:), allocatable :: a, model_path, arch_s, name_s
    character(len=64) :: digest
    character(len=128) :: digest512, digest3
    type(ft_gguf_info_t) :: info
    type(ft_gguf_split_t) :: split_info
    type(ft_st_info_t) :: st_info
    type(ft_status_t) :: st
    integer :: lp

    do_split = .false.
    do_sha = .false.
    do_sha512 = .false.
    do_sha3 = .false.
    do_json = .false.
    allocate (character(len=0) :: model_path)
    if (present(direct_model)) then
      model_path = direct_model
    else
      idx = 2
      do while (idx <= total_args)
        call get_option(idx, a)
        if (a == "--split") then
          do_split = .true.; idx = idx + 1
        else if (a == "--sha256") then
          do_sha = .true.; idx = idx + 1
        else if (a == "--sha512") then
          do_sha512 = .true.; idx = idx + 1
        else if (a == "--sha3-512") then
          do_sha3 = .true.; idx = idx + 1
        else if (a == "--json") then
          do_json = .true.; idx = idx + 1
        else if (a == "--no-color") then
          idx = idx + 1
        else if (a == "--") then
          idx = idx + 1; exit
        else
          call reject_unknown_opt(a, "info")
          exit
        end if
      end do
      if (idx == total_args) then
        call get_arg_alloc(idx, model_path)
      else if (idx > total_args) then
        call ft_ui_resolve_model_env(model_path, has_env_m)
        if (.not. has_env_m) call fail_usage("info expects <model.gguf|model.safetensors> (or set FORTRANSFORMER_MODEL)", "info")
      else
        call fail_usage("info expects <model.gguf|model.safetensors>", "info")
      end if
    end if

    if (do_split .and. do_json) then
      call fail_usage("--split cannot be combined with --json", "info")
    end if

    ! Auto-detect Safetensors v1 files by .safetensors extension
    lp = len_trim(model_path)
    if (lp >= 12) then
      if (model_path(lp - 11:lp) == ".safetensors" .or. model_path(lp - 11:lp) == ".SAFETENSORS") then
        if (do_split) call fail_usage("--split applies to GGUF files only", "info")
        call ft_safetensors_inspect(model_path, st_info, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
        digest = ""; digest512 = ""; digest3 = ""
        if (do_sha) then
          call ft_sha256_file(model_path, digest, st)
          if (.not. ft_is_ok(st)) call fail_status(st)
        end if
        if (do_sha512) then
          call ft_sha512_file(model_path, digest512, st)
          if (.not. ft_is_ok(st)) call fail_status(st)
        end if
        if (do_sha3) then
          call ft_sha3_512_file(model_path, digest3, st)
          if (.not. ft_is_ok(st)) call fail_status(st)
        end if
        if (do_json) then
          write (output_unit, '(a,a,a,i0,a,i0,a,i0,a,a,a,a,a,a,a)') &
            '{"format":"safetensors","file":"', ft_json_escape(model_path), &
            '","size_bytes":', st_info%file_size, ',"header_bytes":', st_info%header_size, &
            ',"tensor_count":', st_info%tensor_count, ',"sha256":"', trim(digest), &
            '","sha512":"', trim(digest512), '","sha3_512":"', trim(digest3), '"}'
        else
          call ft_safetensors_print_info(st_info, output_unit)
          if (do_sha)    write (output_unit, '(a,a)') "  sha256         ", digest
          if (do_sha512) write (output_unit, '(a,a)') "  sha512         ", digest512
          if (do_sha3)   write (output_unit, '(a,a)') "  sha3-512       ", digest3
          write (output_unit, '(a,a)') "  compiler       ", ft_compiler_version_str()
        end if
        call ft_safetensors_free(st_info)
        return
      end if
    end if

    if (do_json .and. .not. do_split) then
      call ft_gguf_inspect(model_path, info, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_gguf_get_string(info, "general.architecture", arch_s, fnd)
      if (.not. fnd) arch_s = ""
      call ft_gguf_get_string(info, "general.name", name_s, fnd)
      if (.not. fnd) name_s = model_path
      n_ctx_v = 0_int64; n_embd_v = 0_int64; n_lay_v = 0_int64
      if (len(arch_s) > 0) then
        call ft_gguf_get_int64(info, arch_s // ".context_length", n_ctx_v, fnd)
        call ft_gguf_get_int64(info, arch_s // ".embedding_length", n_embd_v, fnd)
        call ft_gguf_get_int64(info, arch_s // ".block_count", n_lay_v, fnd)
      end if
      digest = ""; digest512 = ""; digest3 = ""
      if (do_sha) then
        call ft_sha256_file(model_path, digest, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
      end if
      if (do_sha512) then
        call ft_sha512_file(model_path, digest512, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
      end if
      if (do_sha3) then
        call ft_sha3_512_file(model_path, digest3, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
      end if
      write (output_unit, '(a,a,a,a,a,a,a,i0,a,i0,a,i0,a,i0,a,i0,a,i0,a,a,a,a,a,a,a)') &
        '{"file":"', ft_json_escape(model_path), '","name":"', ft_json_escape(name_s), &
        '","arch":"', ft_json_escape(arch_s), '","size_bytes":', info%file_size, &
        ',"kv_count":', info%kv_count, ',"tensor_count":', info%tensor_count, &
        ',"context_length":', n_ctx_v, ',"embedding_length":', n_embd_v, &
        ',"block_count":', n_lay_v, ',"sha256":"', trim(digest), &
        '","sha512":"', trim(digest512), '","sha3_512":"', trim(digest3), '"}'
      call ft_gguf_free(info)
      return
    end if

    if (do_split) then
      call ft_gguf_inspect_split(model_path, split_info, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      write (output_unit, '(a,i0,a,i0)') "FORTRANSFORMER SPLIT GGUF SET: shards=", &
        split_info%shard_count, " total_tensors=", split_info%total_tensors
      do k = 1_int64, split_info%shard_count
        call ft_gguf_print_info(split_info%shards(k), output_unit)
      end do
      call ft_gguf_split_free(split_info)
    else
      call ft_gguf_inspect(model_path, info, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_gguf_print_info(info, output_unit)
      call ft_gguf_free(info)
    end if

    if (do_sha) then
      call ft_sha256_file(model_path, digest, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      write (output_unit, '(a,a)') "  sha256         ", digest
    end if
    if (do_sha512) then
      call ft_sha512_file(model_path, digest512, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      write (output_unit, '(a,a)') "  sha512         ", digest512
    end if
    if (do_sha3) then
      call ft_sha3_512_file(model_path, digest3, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      write (output_unit, '(a,a)') "  sha3-512       ", digest3
    end if
    write (output_unit, '(a,a)') "  compiler       ", ft_compiler_version_str()
    if (do_sha .or. do_sha512 .or. do_sha3) then
      write (output_unit, '(a,a)') "  flags          ", ft_compiler_options_str()
    end if
  end subroutine run_info_cmd

  subroutine run_tokenize_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, i, bos_mode, ios, n_shown, n_hits, q_id, u, k, p0, p1
    integer(int64) :: ctx_len, fsize
    logical :: add_bos, parse_special, ids_only, count_only, decode_mode, vocab_mode, from_file
    logical :: found_arch, found_ctx, is_num
    character(len=:), allocatable :: a, model_path, arg_val, input_text, tok_piece, detok, arch
    type(ft_gguf_info_t) :: ginfo
    type(ft_tokenizer_t) :: tok
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:), tmp_ids(:)
    integer(int32) :: parsed_id
    real(real64) :: bpt, ctx_pct

    bos_mode = -1
    parse_special = .false.
    ids_only = .false.
    count_only = .false.
    decode_mode = .false.
    vocab_mode = .false.
    from_file = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--no-bos") then
        bos_mode = 0; idx = idx + 1
      else if (a == "--bos") then
        bos_mode = 1; idx = idx + 1
      else if (a == "--special") then
        parse_special = .true.; idx = idx + 1
      else if (a == "--ids") then
        ids_only = .true.; idx = idx + 1
      else if (a == "--count") then
        count_only = .true.; idx = idx + 1
      else if (a == "--decode") then
        decode_mode = .true.; idx = idx + 1
      else if (a == "--vocab") then
        vocab_mode = .true.; idx = idx + 1
      else if (a == "--file") then
        from_file = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "tokenize")
        exit
      end if
    end do

    call take_model(idx, total_args, 1, "tokenize", model_path)
    call take_text(idx, "tokenize", arg_val)

    call ft_gguf_inspect(model_path, ginfo, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_len = 0_int64
    call ft_gguf_get_string(ginfo, "general.architecture", arch, found_arch)
    if (found_arch) then
      call ft_gguf_get_int64(ginfo, arch // ".context_length", ctx_len, found_ctx)
      if (.not. found_ctx) ctx_len = 0_int64
    end if
    call ft_tokenizer_load_gguf(ginfo, tok, st)
    call ft_gguf_free(ginfo)
    if (.not. ft_is_ok(st)) call fail_status(st)

    ! Mode 1: Vocabulary inspector / search (--vocab <id|substring>)
    if (vocab_mode) then
      q_id = -1
      call read_number(arg_val, q_id, ios)
      is_num = (ios == 0 .and. len_trim(arg_val) > 0)
      if (is_num) then
        do i = 1, len_trim(arg_val)
          if (arg_val(i:i) < '0' .or. arg_val(i:i) > '9') is_num = .false.
        end do
      end if
      write (output_unit, '(a)') "=============================================================================="
      write (output_unit, '(a,a,a,i0,a)') "FORTRANSFORMER VOCABULARY INSPECTOR (query=[", &
        arg_val, "]  vocab=", tok%vocab_size, ")"
      write (output_unit, '(a)') "------------------------------------------------------------------------------"
      write (output_unit, '(a)') "        id   type      score   raw_piece"
      write (output_unit, '(a)') "------------------------------------------------------------------------------"
      n_hits = 0
      n_shown = 0
      if (is_num) then
        if (q_id >= 0 .and. q_id < tok%vocab_size) then
          call ft_tokenizer_token_text(tok, int(q_id, int32), tok_piece, st)
          write (output_unit, '(2x,i8,3x,i4,1x,f10.3,3x,a)') q_id, tok%token_types(q_id + 1), &
            tok%scores(q_id + 1), ft_terminal_text(tok_piece)
          n_hits = 1
          n_shown = 1
        end if
      end if
      if (n_hits == 0) then
        do i = 0, tok%vocab_size - 1
          call ft_tokenizer_token_text(tok, int(i, int32), tok_piece, st)
          if (index(tok_piece, arg_val) > 0) then
            n_hits = n_hits + 1
            if (n_shown < 25) then
              write (output_unit, '(2x,i8,3x,i4,1x,f10.3,3x,a)') i, tok%token_types(i + 1), &
                tok%scores(i + 1), ft_terminal_text(tok_piece)
              n_shown = n_shown + 1
            end if
          end if
        end do
      end if
      write (output_unit, '(a)') "------------------------------------------------------------------------------"
      write (output_unit, '(a,i0,a,i0,a)') "  matches        ", n_hits, &
        " (showing ", n_shown, ")"
      write (output_unit, '(a)') "=============================================================================="
      call ft_tokenizer_free(tok)
      return
    end if

    ! Mode 2: Decode token IDs (--decode <id1,id2,...>)
    if (decode_mode) then
      allocate (tmp_ids(max(1, len(arg_val))))
      k = 0
      p0 = 1
      do while (p0 <= len(arg_val))
        do while (p0 <= len(arg_val))
          if (arg_val(p0:p0) /= ',' .and. arg_val(p0:p0) /= ' ' .and. &
              arg_val(p0:p0) /= '[' .and. arg_val(p0:p0) /= ']') exit
          p0 = p0 + 1
        end do
        if (p0 > len(arg_val)) exit
        p1 = p0
        do while (p1 <= len(arg_val))
          if (arg_val(p1:p1) == ',' .or. arg_val(p1:p1) == ' ' .or. &
              arg_val(p1:p1) == ']') exit
          p1 = p1 + 1
        end do
        parsed_id = -1_int32
        call read_number(arg_val(p0:p1 - 1), parsed_id, ios)
        if (ios /= 0) then
          write (error_unit, '(a,a)') "error: invalid token id in --decode: ", arg_val(p0:p1 - 1)
          call ft_tokenizer_free(tok)
          stop 1
        end if
        if (parsed_id < 0_int32 .or. int(parsed_id) >= tok%vocab_size) then
          write (error_unit, '(a,a)') "error: token id out of range in --decode: ", arg_val(p0:p1 - 1)
          call ft_tokenizer_free(tok)
          stop 1
        end if
        k = k + 1
        tmp_ids(k) = parsed_id
        p0 = p1 + 1
      end do
      allocate (ids(k))
      if (k > 0) ids(1:k) = tmp_ids(1:k)
      deallocate (tmp_ids)
      call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=parse_special)
      if (.not. ft_is_ok(st)) then
        call ft_tokenizer_free(tok)
        call fail_status(st)
      end if
      write (output_unit, '(a)') detok
      call ft_tokenizer_free(tok)
      return
    end if

    ! Mode 3: Encode text (from CLI argument or --file via standard stream I/O)
    if (from_file) then
      open (newunit=u, file=arg_val, access="stream", form="unformatted", &
            status="old", action="read", iostat=ios)
      if (ios /= 0) then
        write (error_unit, '(a,a)') "error: cannot open input file: ", arg_val
        call ft_tokenizer_free(tok)
        stop 1
      end if
      inquire (unit=u, size=fsize)
      if (fsize < 0_int64 .or. fsize > 16777216_int64) then
        close (u)
        write (error_unit, '(a)') "error: input file size out of safe bounds (0..16 MiB)"
        call ft_tokenizer_free(tok)
        stop 1
      end if
      allocate (character(len=int(fsize)) :: input_text)
      if (fsize > 0_int64) read (u, iostat=ios) input_text
      close (u)
      if (ios /= 0) then
        write (error_unit, '(a,a)') "error: failed reading input file: ", arg_val
        call ft_tokenizer_free(tok)
        stop 1
      end if
    else
      input_text = arg_val
    end if

    if (bos_mode == 1) then
      add_bos = .true.
    else if (bos_mode == 0) then
      add_bos = .false.
    else
      add_bos = tok%add_bos_default
    end if

    call ft_tokenizer_encode(tok, input_text, add_bos, parse_special, ids, st)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if

    if (ids_only) then
      write (output_unit, '(a)', advance='no') "["
      do i = 1, size(ids)
        if (i > 1) write (output_unit, '(a)', advance='no') ", "
        write (output_unit, '(i0)', advance='no') ids(i)
      end do
      write (output_unit, '(a)') "]"
      call ft_tokenizer_free(tok)
      return
    end if

    if (count_only) then
      if (size(ids) > 0) then
        bpt = real(len(input_text), real64) / real(size(ids), real64)
      else
        bpt = 0.0_real64
      end if
      if (ctx_len > 0_int64) then
        ctx_pct = 100.0_real64 * real(size(ids), real64) / real(ctx_len, real64)
      else
        ctx_pct = 0.0_real64
      end if
      write (output_unit, '(a,i0,a,i0,a,f5.2,a,f6.2,a,i0)') &
        "tokens=", size(ids), "  bytes=", len(input_text), &
        "  bytes/tok=", bpt, "  ctx_pct=", ctx_pct, "%  vocab=", tok%vocab_size
      call ft_tokenizer_free(tok)
      return
    end if

    call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=parse_special)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if

    write (output_unit, '(a)') "=============================================================================="
    if (tok%is_bpe) then
      write (output_unit, '(a,a,a)') "FORTRANSFORMER TOKENIZER (Byte-level BPE, pre=", ft_display_text(tok%pre_name, .true.), ")"
    else
      write (output_unit, '(a)') "FORTRANSFORMER TOKENIZER (SentencePiece)"
    end if
    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a,a)') "  model          ", model_path
    write (output_unit, '(a,i0,a,i0,a,i0)') "  vocab_size     ", tok%vocab_size, &
      "   token_count=", size(ids), "   bytes=", len(input_text)
    write (output_unit, '(a,a)') "  input          ", ft_terminal_text(input_text)
    write (output_unit, '(a,a)') "  detokenized    ", ft_terminal_text(detok)
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    write (output_unit, '(a)') "  pos       id   raw_piece"
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    do i = 1, size(ids)
      call ft_tokenizer_token_text(tok, ids(i), tok_piece, st)
      write (output_unit, '(1x,i4,1x,i8,3x,a)') i, ids(i), ft_terminal_text(tok_piece)
    end do
    write (output_unit, '(a)') "=============================================================================="
    call ft_tokenizer_free(tok)
  end subroutine run_tokenize_cmd

  subroutine run_generate_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, max_new, ios, chat_fmt, bos_mode, ctx_cap, run_ctx, start_p0, i, n_match
    integer(int32) :: kv_mode
    integer(int64) :: seed
    logical :: path_given, add_bos, show_trace, dump_ops, use_opt, use_par, plain_mode, has_sys, det_mode
    logical :: file_exists, default_max
    integer :: expert_mib
    logical :: use_chat, no_think, stream_mode, do_sha, has_save_kv, has_load_kv
    character(len=:), allocatable :: a, val_s, model_path, prompt_text, sys_msg
    character(len=:), allocatable :: p1, p2, detok_gen, detok_all, stop_seq
    character(len=:), allocatable :: receipt_path, prompt_path
    character(len=:), allocatable :: save_kv_path, load_kv_path, kv_dir_path, draft_path
    character(len=:), allocatable :: choices_csv, constrained_json, bias_csv, schema_path
    type(ft_schema_t) :: schema
    character(len=64) :: model_sha, kv_sha
    logical :: has_draft, has_draft_k, has_lookup, json_mode, has_choices, json_obj_mode, nml_mode, has_kv_dir, did_stream
    integer :: draft_k, lookup_n, lookup_k, yarn_orig_override
    real(real32) :: yarn_scale_override
    type(ft_choice_result_t) :: cres
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_token_trace_t) :: trace
    type(ft_gen_stats_t) :: gstats
    type(ft_spec_stats_t) :: sstats
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_receipt_t), allocatable :: receipt ! absent argument while unallocated
    type(ft_chat_msg_t), allocatable :: msgs(:)
    type(ft_status_t) :: st
    character(len=:), allocatable :: lora_path
    real(real32), allocatable :: lora_scale
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:), all_ids(:), loaded_ids(:), delta_ids(:)

    bos_mode = -1
    ctx_cap = 0
    show_trace = .false.
    dump_ops = .false.
    use_opt = .false.
    use_par = .true.
    path_given = .false.
    plain_mode = .false.
    has_sys = .false.
    det_mode = .false.
    use_chat = .false.
    no_think = .false.
    stream_mode = .false.
    do_sha = .false.
    has_save_kv = .false.
    has_load_kv = .false.
    has_draft = .false.
    has_draft_k = .false.
    has_lookup = .false.
    json_mode = .false.
    has_choices = .false.
    json_obj_mode = .false.
    nml_mode = .false.
    has_kv_dir = .false.
    draft_k = 4
    lookup_n = 3
    lookup_k = 4
    did_stream = .false.
    yarn_scale_override = 0.0_real32
    yarn_orig_override = 0
    allocate (character(len=0) :: stop_seq, draft_path, choices_csv, constrained_json, kv_dir_path, bias_csv)
    chat_fmt = 0
    kv_mode = FT_KV_F32
    max_new = -1
    expert_mib = 0
    seed = 42_int64
    sp = ft_sampler_default()
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--no-bos") then
        bos_mode = 0; idx = idx + 1
      else if (a == "--bos") then
        bos_mode = 1; idx = idx + 1
      else if (a == "--trace") then
        show_trace = .true.; idx = idx + 1
      else if (a == "--dump-ops") then
        dump_ops = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_mode = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_mode = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        path_given = .true.
      else if (a == "--gumbel") then
        sp%use_gumbel = .true.; idx = idx + 1
      else if (a == "--no-color") then
        idx = idx + 1 ! run prints no color
      else if (a == "--plain" .or. a == "--quiet") then
        plain_mode = .true.; idx = idx + 1
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--json-object") then
        json_obj_mode = .true.; idx = idx + 1
      else if (a == "--namelist") then
        nml_mode = .true.; idx = idx + 1
      else if (a == "--schema") then
        if (idx + 1 > total_args) call fail_usage("--schema requires a file", "run")
        call get_arg_alloc(idx + 1, schema_path)
        idx = idx + 2
      else if (lora_option(a, idx, total_args, "run", lora_path, lora_scale)) then
        continue
      else if (a == "--prompt-file") then
        if (idx + 1 > total_args) call fail_usage("--prompt-file requires a path", "run")
        call get_arg_alloc(idx + 1, prompt_path)
        idx = idx + 2
      else if (a == "--expert-cache") then
        if (idx + 1 > total_args) call fail_usage("--expert-cache requires a size in MiB", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, expert_mib, ios)
        if (ios /= 0 .or. expert_mib < 1 .or. expert_mib > 16777216) &
          call fail_usage("--expert-cache must be a whole number of MiB from 1", "run")
        idx = idx + 2
      else if (a == "--kv-dir") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, kv_dir_path)
        has_kv_dir = .true.; idx = idx + 2
      else if (a == "--choices") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, choices_csv)
        has_choices = .true.; idx = idx + 2
      else if (a == "--draft") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, draft_path)
        has_draft = .true.; idx = idx + 2
      else if (a == "--draft-k") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, draft_k, ios)
        has_draft_k = .true.
        if (ios /= 0 .or. draft_k < 1 .or. draft_k > 8) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--lookup") then
        has_lookup = .true.; idx = idx + 1
      else if (a == "--lookup-n") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, lookup_n, ios)
        if (ios /= 0 .or. lookup_n < 1 .or. lookup_n > 8) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        has_lookup = .true.; idx = idx + 2
      else if (a == "--lookup-k") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, lookup_k, ios)
        if (ios /= 0 .or. lookup_k < 1 .or. lookup_k > 8) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        has_lookup = .true.; idx = idx + 2
      else if (a == "--stream") then
        stream_mode = .true.; idx = idx + 1
      else if (a == "--sha256") then
        do_sha = .true.; idx = idx + 1
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (a == "--deterministic") then
        det_mode = .true.; idx = idx + 1
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, max_new, ios)
        if (ios /= 0 .or. max_new < 0) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap <= 0) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--temp") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%temperature, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%temperature) .or. &
            sp%temperature < 0.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--top-k") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%top_k, ios)
        if (ios /= 0 .or. sp%top_k < 0) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--top-p") then
        if (idx + 1 > total_args) call fail_usage("--top-p requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        sp%top_p = -1.0_real32
        call read_number(val_s, sp%top_p, ios)
        if (ios /= 0) call fail_usage("--top-p must be a number in (0, 1]", "run")
        if (.not. ieee_is_finite(sp%top_p) .or. sp%top_p <= 0.0_real32 .or. sp%top_p > 1.0_real32) &
          call fail_usage("--top-p must be finite and in (0, 1]", "run")
        idx = idx + 2
      else if (a == "--min-p") then
        if (idx + 1 > total_args) call fail_usage("--min-p requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        sp%min_p = -1.0_real32
        call read_number(val_s, sp%min_p, ios)
        if (ios /= 0) call fail_usage("--min-p must be a number in [0, 1]", "run")
        if (.not. ieee_is_finite(sp%min_p) .or. sp%min_p < 0.0_real32 .or. sp%min_p > 1.0_real32) &
          call fail_usage("--min-p must be finite and in [0, 1]", "run")
        idx = idx + 2
      else if (a == "--repeat-penalty") then
        if (idx + 1 > total_args) call fail_usage("--repeat-penalty requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        sp%repeat_penalty = -1.0_real32
        call read_number(val_s, sp%repeat_penalty, ios)
        if (ios /= 0) call fail_usage("--repeat-penalty must be a positive number", "run")
        if (.not. ieee_is_finite(sp%repeat_penalty) .or. sp%repeat_penalty <= 0.0_real32) &
          call fail_usage("--repeat-penalty must be finite and > 0", "run")
        idx = idx + 2
      else if (a == "--presence-penalty") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%presence_penalty, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%presence_penalty)) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--frequency-penalty") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%frequency_penalty, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%frequency_penalty)) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--dry-multiplier") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%dry_multiplier, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%dry_multiplier) .or. &
            sp%dry_multiplier < 0.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--dry-base") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%dry_base, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%dry_base) .or. &
            sp%dry_base < 1.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--dry-allowed-length") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%dry_allowed_length, ios)
        if (ios /= 0 .or. sp%dry_allowed_length < 1) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--xtc-prob") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%xtc_probability, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%xtc_probability) .or. &
            sp%xtc_probability < 0.0_real32 .or. sp%xtc_probability > 1.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--xtc-threshold") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%xtc_threshold, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%xtc_threshold) .or. &
            sp%xtc_threshold <= 0.0_real32 .or. sp%xtc_threshold > 0.5_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--top-n-sigma") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%top_n_sigma, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%top_n_sigma) .or. &
            sp%top_n_sigma < 0.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--typical-p") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%typical_p, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%typical_p) .or. &
            sp%typical_p <= 0.0_real32 .or. sp%typical_p > 1.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--mirostat-tau") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%mirostat_tau, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%mirostat_tau) .or. &
            sp%mirostat_tau < 0.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--mirostat-eta") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, sp%mirostat_eta, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(sp%mirostat_eta) .or. &
            sp%mirostat_eta <= 0.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--logit-bias") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, bias_csv)
        idx = idx + 2
      else if (a == "--yarn-scale") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, yarn_scale_override, ios)
        if (ios /= 0 .or. .not. ieee_is_finite(yarn_scale_override) .or. &
            yarn_scale_override < 1.0_real32 .or. yarn_scale_override > 1024.0_real32) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--yarn-orig-ctx") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, yarn_orig_override, ios)
        if (ios /= 0 .or. yarn_orig_override < 1) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--stop") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, stop_seq)
        idx = idx + 2
      else if (a == "--save-kv") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, save_kv_path)
        has_save_kv = .true.
        idx = idx + 2
      else if (a == "--receipt") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, receipt_path)
        idx = idx + 2
      else if (a == "--load-kv") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, load_kv_path)
        has_load_kv = .true.
        idx = idx + 2
      else if (a == "--seed") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        call read_number(val_s, seed, ios)
        if (ios /= 0) &
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        idx = idx + 2
      else if (a == "--chat") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, val_s)
        use_chat = .true.
        if (val_s == "auto") then
          chat_fmt = FT_CHAT_AUTO
        else if (val_s == "chatml") then
          chat_fmt = FT_CHAT_CHATML
        else if (val_s == "llama3") then
          chat_fmt = FT_CHAT_LLAMA3
        else
          call fail_usage("bad value for " // a // ": " // val_s, "run")
        end if
        idx = idx + 2
      else if (a == "--system") then
        if (idx + 1 > total_args) call fail_usage(a // " requires a value", "run")
        call get_arg_alloc(idx + 1, sys_msg)
        if (.not. ft_utf8_valid(sys_msg)) call fail_usage("the system message is not valid UTF-8", "run")
        has_sys = .true.
        if (.not. use_chat) then
          use_chat = .true.
          chat_fmt = FT_CHAT_AUTO
        end if
        idx = idx + 2
      else if (a == "--") then
        idx = idx + 1; exit
      else if (index(a, "--") == 1) then
        call reject_unknown_opt(a, "run")
      else
        exit
      end if
    end do

    if (allocated(prompt_path)) then
      call take_model(idx, total_args, 0, "run", model_path)
      call read_prompt_file(prompt_path, prompt_text)
    else
      call take_model(idx, total_args, 1, "run", model_path)
      call take_text(idx, "run", prompt_text)
    end if

    if (len_trim(bias_csv) > 0) then
      call parse_logit_bias_csv(bias_csv, sp%bias_ids, sp%bias_vals, ios)
      if (ios /= 0) then
        write (error_unit, '(a)') "error: --logit-bias expects comma-separated id:val pairs (e.g. 12:-5.0,42:2.5)"
        stop 2
      end if
    end if

    if (json_mode .and. (stream_mode .or. dump_ops)) &
      call fail_usage("--json writes one object, so it takes no --stream or --dump-ops", "run")
    if (show_trace .and. (json_mode .or. plain_mode)) call fail_usage("--json and --plain leave out the --trace lines", "run")
    if (do_sha .and. plain_mode .and. .not. json_mode) call fail_usage("--plain leaves out the --sha256 line", "run")
    if (has_kv_dir .and. has_load_kv) call fail_usage("use --kv-dir or --load-kv, not both", "run")
    if (has_save_kv) then
      inquire (file=save_kv_path, exist=file_exists)
      if (file_exists) call fail_usage("the --save-kv file already exists", "run")
    end if
    if (has_choices .and. (json_obj_mode .or. nml_mode .or. has_draft .or. has_lookup .or. dump_ops .or. &
                           has_save_kv .or. len(stop_seq) > 0 .or. stream_mode .or. &
                           show_trace .or. sampler_uses_history(sp) .or. allocated(sp%bias_ids))) &
      call fail_usage("--choices scores its labels only. It takes no other output, draft, sampler, stop or --save-kv option", &
                      "run")
    if ((has_load_kv .or. has_kv_dir) .and. (has_draft .or. has_lookup)) &
      call fail_usage("drafts start from the full prompt, so they take no --load-kv or --kv-dir", "run")
    if (stream_mode .and. (json_obj_mode .or. nml_mode .or. allocated(schema_path))) &
      call fail_usage("typed output is checked before it is printed, so it takes no --stream", "run")
    if (has_draft_k .and. .not. has_draft) call fail_usage("--draft-k needs --draft", "run")
    if (json_obj_mode .and. nml_mode) call fail_usage("use --json-object or --namelist, not both", "run")
    if ((json_obj_mode .or. nml_mode) .and. &
        (has_draft .or. has_lookup .or. len(stop_seq) > 0 .or. dump_ops .or. show_trace .or. sampler_uses_history(sp))) &
      call fail_usage("--json-object and --namelist take no draft, --stop, --trace, --dump-ops or repetition penalties", "run")
    if (has_draft .or. has_lookup) then
      if (has_draft .and. has_lookup) call fail_usage("use --draft or --lookup, not both", "run")
      if (len(stop_seq) > 0 .or. dump_ops .or. show_trace) &
        call fail_usage("--draft and --lookup take no --stop, --trace or --dump-ops", "run")
      if (sampler_uses_history(sp) .or. allocated(sp%bias_ids)) &
        call fail_usage("--draft and --lookup take no penalties or --logit-bias", "run")
      if (has_lookup .and. sp%temperature > 0.0_real32) call fail_usage("--lookup is greedy, so --temp must be 0", "run")
      if (sp%temperature > 0.0_real32 .and. sampler_filters_changed(sp)) &
        call fail_usage("--draft samples with --temp only, not the other sampler options", "run")
    end if

    if (allocated(schema_path)) then
      if (has_choices .or. json_obj_mode .or. has_draft .or. has_lookup) then
        call fail_usage("--schema cannot be combined with another output mode or a draft", "run")
      end if
      if (len(stop_seq) > 0 .or. dump_ops .or. show_trace .or. sampler_uses_history(sp)) then
        call fail_usage("--schema does not use --stop, --trace, --dump-ops or repetition penalties", "run")
      end if
      call load_schema(schema_path, nml_mode, schema)
    end if
    default_max = max_new < 0
    if (default_max) max_new = merge(256, 16, json_obj_mode .or. nml_mode .or. allocated(schema_path))

    if (allocated(receipt_path)) then
      if (has_draft .or. has_lookup .or. has_choices .or. json_obj_mode .or. nml_mode .or. dump_ops .or. &
          allocated(schema_path) .or. expert_mib > 0 .or. allocated(lora_path) .or. &
          has_load_kv .or. has_kv_dir .or. yarn_scale_override > 0.0_real32 .or. yarn_orig_override > 0) then
        call fail_usage("--receipt records plain generation from an empty cache only", "run")
      end if
      ! Another machine repeats the plain loops most reliably.
      if (.not. path_given) use_par = .false.
      if (max_new < 1) call fail_usage("--receipt needs at least one token", "run")
      inquire (file=receipt_path, exist=file_exists)
      if (file_exists) call fail_usage("the receipt file already exists", "run")
    end if

    call ft_model_load(model_path, model, st, experts_on_demand=expert_mib > 0)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call attach_lora(model, "run", lora_path, lora_scale)
    if (allocated(receipt_path) .and. model%hp%n_shards > 1) then
      call fail_usage("--receipt needs a single-file model", "run")
    end if
    if (yarn_scale_override > 1.0_real32) model%hp%yarn_scale = yarn_scale_override
    if (yarn_orig_override > 0) model%hp%yarn_orig_ctx = yarn_orig_override

    model_sha = repeat("0", 64)
    if (do_sha .or. allocated(receipt_path) .or. has_save_kv .or. has_load_kv .or. has_kv_dir) then
      call ft_sha256_file(model_path, model_sha, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if
    kv_sha = kv_state_id(model, model_sha, yarn_scale_override, yarn_orig_override)

    run_ctx = context_size(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, run_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model); call fail_status(st)
    end if

    call ft_workspace_init(ws, model%hp, st, max_ctx=run_ctx)
    if (ft_is_ok(st) .and. expert_mib > 0) &
      call ft_expert_cache_init(ws%experts, model%experts, int(expert_mib, int64) * 1048576_int64, st)
    if (.not. ft_is_ok(st)) then
      call ft_kv_cache_free(kv); call ft_model_free(model); call fail_status(st)
    end if

    if (use_chat) then
      if (has_sys) then
        allocate (msgs(2))
        msgs(1)%role = "system"; msgs(1)%content = sys_msg
        msgs(2)%role = "user";   msgs(2)%content = prompt_text
      else
        allocate (msgs(1))
        msgs(1)%role = "user";   msgs(1)%content = prompt_text
      end if
      call ft_chat_format_tokens(model%tok, chat_fmt, msgs, .true., prompt_ids, st, no_think=no_think)
      deallocate (msgs)
    else
      if (bos_mode == 1) then
        add_bos = .true.
      else if (bos_mode == 0) then
        add_bos = .false.
      else
        add_bos = model%tok%add_bos_default
      end if
      call ft_tokenizer_encode(model%tok, prompt_text, add_bos, .false., prompt_ids, st)
    end if
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws); call ft_kv_cache_free(kv)
      call ft_model_free(model); call fail_status(st)
    end if
    if (.not. default_max) call check_room(size(prompt_ids), max_new, run_ctx, "run")

    if (default_max) max_new = max(1, min(max_new, run_ctx - size(prompt_ids)))

    start_p0 = 0
    if (has_kv_dir .and. size(prompt_ids) > 1) then
      call ft_kv_radix_load_longest(kv_dir_path, kv, kv_sha, prompt_ids(1:size(prompt_ids) - 1), &
                                    n_match, st)
      if (ft_is_ok(st)) start_p0 = n_match
    else if (has_load_kv) then
      call ft_kv_cache_load(load_kv_path, kv, kv_sha, loaded_ids, st)
      if (.not. ft_is_ok(st)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv)
        call ft_model_free(model); call fail_status(st)
      end if
      n_match = 0
      do i = 1, min(size(loaded_ids), min(size(prompt_ids) - 1, kv%n_used))
        if (loaded_ids(i) /= prompt_ids(i)) exit
        n_match = i
      end do
      start_p0 = n_match
      deallocate (loaded_ids)
    end if

    ! A partial prefix hit invalidates all subsequent cached positions.
    n_match = start_p0
    call ft_kv_cache_rewind(kv, n_match, start_p0)
    allocate (delta_ids(size(prompt_ids) - start_p0))
    delta_ids = prompt_ids(start_p0 + 1:)

    call ft_rng_seed(rng, seed)
    if (allocated(receipt_path)) then
      allocate (receipt)
      call ft_receipt_begin(receipt, model_sha, prompt_ids, max_new, seed, sp, kv_mode, &
                            use_opt, use_par, det_mode, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if
    if (.not. plain_mode .and. .not. dump_ops .and. .not. json_mode) then
      write (output_unit, '(a)') "=============================================================================="
      if (use_par) then
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (parallel path)"
      else if (use_opt) then
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (optimized single-core path)"
      else
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (reference path)"
      end if
      write (output_unit, '(a)') "=============================================================================="
      write (output_unit, '(a,a,a,a,a,a)') "  model          ", model%hp%name, &
        "   arch=", model%hp%arch, "   embd=", ft_ggml_type_name(model%token_embd%ggml_type)
      write (output_unit, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0)') "  geometry       L=", &
        model%hp%n_layers, "  d=", model%hp%n_embd, "  H=", model%hp%n_heads, &
        ":", model%hp%n_kv_heads, "  d_ff=", model%hp%n_ff, "  ctx=", run_ctx
      write (output_unit, '(a,f5.2,a,i0,a,f4.2,a,i0)') "  sampler        temp=", &
        sp%temperature, "  top_k=", sp%top_k, "  top_p=", sp%top_p, "  seed=", seed
      if (has_draft) write (output_unit, '(a,a,a,i0)') "  speculative    draft=", draft_path, "   k=", draft_k
      if (do_sha) write (output_unit, '(a,a)') "  sha256         ", model_sha
      if (model%has_lora) write (output_unit, '(a,a,a,g0.4,a,i0)') "  adapter        ", lora_path, &
        "   scale=", model%lora_scale, "   projections=", model%lora_tensors
      write (output_unit, '(a,a)') "  compiler       ", ft_compiler_version_str()
      write (output_unit, '(a,a)') "  prompt         ", ft_terminal_text(prompt_text)
      write (output_unit, '(a)', advance='no') "  continuation   "
      flush (output_unit)
    end if

    if (has_choices) then
      block
        character(len=128), allocatable :: ch_list(:)
        integer :: nc, p_s, p_c, k_c
        nc = 1
        do k_c = 1, len(choices_csv)
          if (choices_csv(k_c:k_c) == ',') nc = nc + 1
        end do
        allocate (ch_list(nc))
        p_s = 1; k_c = 1
        do
          p_c = index(choices_csv(p_s:), ',')
          if (p_c > 0) then
            ch_list(k_c) = trim(adjustl(choices_csv(p_s:p_s + p_c - 2)))
            p_s = p_s + p_c; k_c = k_c + 1
          else
            ch_list(k_c) = trim(adjustl(choices_csv(p_s:)))
            exit
          end if
        end do
        call ft_generate_choices_constrained(model, kv, ws, delta_ids, ch_list, cres, st, &
                                             use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                             start_pos0=start_p0)
        if (.not. ft_is_ok(st)) then
          deallocate (ch_list, delta_ids)
          call ft_workspace_free(ws); call ft_kv_cache_free(kv)
          call ft_model_free(model); call fail_status(st)
        end if
        if (has_kv_dir .and. size(prompt_ids) - 1 > start_p0 .and. kv%n_used >= size(prompt_ids) - 1) then
          call ft_kv_radix_save(kv_dir_path, kv, kv_sha, prompt_ids, size(prompt_ids) - 1, st)
          if (.not. ft_is_ok(st)) then
            write (error_unit, '(a,a)') "warning: radix KV cache save failed: ", st%message
          end if
        end if
        if (json_mode) then
          write (output_unit, '(a,a,a,a,a,a,a,i0,a)') '{"choice":"', ft_json_escape(cres%chosen_text), &
            '","prob":', ft_json_real64(cres%chosen_prob), &
            ',"entropy_bits":', ft_json_real64(cres%entropy_bits), &
            ',"cached_tokens":', start_p0, '}'
        else
          write (output_unit, '(a)') cres%chosen_text
          if (.not. plain_mode) then
            write (output_unit, '(a,f6.2,a,f6.3,a,i0,a,i0,a)') "  constrained    prob=", &
              cres%chosen_prob * 100.0_real64, "%   H=", cres%entropy_bits, &
              " bits   prompt=", size(prompt_ids), " (cached=", start_p0, ")"
            do k_c = 1, cres%n_choices
              write (output_unit, '(4x,a24,2x,f6.2,a)') ch_list(k_c)(1:24), &
                cres%choice_probs(k_c) * 100.0_real64, "%"
            end do
            write (output_unit, '(a)') "=============================================================================="
          end if
        end if
        deallocate (ch_list)
      end block
      deallocate (delta_ids)
      call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
      return
    else if (allocated(schema_path)) then
      call ft_generate_schema_constrained(model, kv, ws, delta_ids, max_new, sp, rng, schema, &
                                          gen_ids, constrained_json, st, &
                                          use_opt=use_opt, use_par=use_par, &
                                          deterministic=det_mode, gen_stats=gstats, &
                                          start_pos0=start_p0)
      call show_partial(constrained_json, st)
    else if (json_obj_mode) then
      call ft_generate_json_constrained(model, kv, ws, delta_ids, max_new, sp, rng, &
                                        gen_ids, constrained_json, st, &
                                        use_opt=use_opt, use_par=use_par, &
                                        deterministic=det_mode, gen_stats=gstats, &
                                        start_pos0=start_p0)
      call show_partial(constrained_json, st)
    else if (nml_mode) then
      call ft_generate_namelist_constrained(model, kv, ws, delta_ids, max_new, sp, rng, &
                                            gen_ids, constrained_json, st, &
                                            use_opt=use_opt, use_par=use_par, &
                                            deterministic=det_mode, gen_stats=gstats, &
                                            start_pos0=start_p0)
      call show_partial(constrained_json, st)
    else if (has_lookup) then
      did_stream = (stream_mode .or. (.not. plain_mode .and. .not. json_mode))
      if (did_stream) then
        call ft_generate_prompt_lookup(model, kv, ws, prompt_ids, max_new, lookup_n, lookup_k, &
                                       gen_ids, st, use_opt=use_opt, use_par=use_par, &
                                       deterministic=det_mode, on_token=stream_stdout_cb, &
                                       spec_stats=sstats)
      else
        call ft_generate_prompt_lookup(model, kv, ws, prompt_ids, max_new, lookup_n, lookup_k, &
                                       gen_ids, st, use_opt=use_opt, use_par=use_par, &
                                       deterministic=det_mode, spec_stats=sstats)
      end if
      gstats%n_prompt = sstats%n_prompt
      gstats%n_cached = 0
      gstats%n_generated = sstats%n_generated
      gstats%prefill_secs = sstats%prefill_secs
      gstats%decode_secs = sstats%decode_secs
      gstats%ttft_secs = sstats%ttft_secs
      gstats%prefill_tok_s = sstats%prefill_tok_s
      gstats%decode_tok_s = sstats%decode_tok_s
      has_draft = .true.
    else if (has_draft) then
      did_stream = (stream_mode .or. (.not. plain_mode .and. .not. json_mode))
      call run_speculative_helper(model, kv, ws, draft_path, prompt_ids, max_new, draft_k, &
                                  sp%temperature, rng, run_ctx, kv_mode, use_opt, use_par, &
                                  det_mode, did_stream, &
                                  gen_ids, sstats, st)
      gstats%n_prompt = sstats%n_prompt
      gstats%n_cached = 0
      gstats%n_generated = sstats%n_generated
      gstats%prefill_secs = sstats%prefill_secs
      gstats%decode_secs = sstats%decode_secs
      gstats%ttft_secs = sstats%ttft_secs
      gstats%prefill_tok_s = sstats%prefill_tok_s
      gstats%decode_tok_s = sstats%decode_tok_s
    else if (dump_ops) then
      call ft_generate_sampled_ref(model, kv, ws, delta_ids, max_new, sp, rng, gen_ids, st, &
                                   dump_unit=output_unit, first_trace=trace, &
                                   use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                   start_pos0=start_p0, stop_str=stop_seq, gen_stats=gstats, &
                                   cached_ids=prompt_ids(:start_p0))
    else if (stream_mode .or. (.not. plain_mode .and. .not. json_mode)) then
      did_stream = .true.
      call ft_generate_sampled_ref(model, kv, ws, delta_ids, max_new, sp, rng, gen_ids, st, &
                                   first_trace=trace, use_opt=use_opt, use_par=use_par, &
                                   deterministic=det_mode, start_pos0=start_p0, &
                                   stop_str=stop_seq, on_token=stream_stdout_cb, gen_stats=gstats, &
                                   receipt=receipt, &
                                   cached_ids=prompt_ids(:start_p0))
    else
      call ft_generate_sampled_ref(model, kv, ws, delta_ids, max_new, sp, rng, gen_ids, st, &
                                   first_trace=trace, use_opt=use_opt, use_par=use_par, &
                                   deterministic=det_mode, start_pos0=start_p0, &
                                   stop_str=stop_seq, gen_stats=gstats, receipt=receipt, &
                                   cached_ids=prompt_ids(:start_p0))
    end if
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws); call ft_kv_cache_free(kv)
      call ft_model_free(model); call fail_status(st)
    end if

    if (allocated(receipt)) then
      call ft_receipt_write(receipt_path, receipt, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if

    if (has_kv_dir .and. size(prompt_ids) - 1 > start_p0 .and. kv%n_used >= size(prompt_ids) - 1) then
      call ft_kv_radix_save(kv_dir_path, kv, kv_sha, prompt_ids, size(prompt_ids) - 1, st)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "warning: radix KV cache save failed: ", st%message
      end if
    end if

    if (has_save_kv) then
      allocate (all_ids(size(prompt_ids) + size(gen_ids)))
      all_ids(1:size(prompt_ids)) = prompt_ids
      if (size(gen_ids) > 0) all_ids(size(prompt_ids) + 1:) = gen_ids
      call ft_kv_cache_save(save_kv_path, kv, kv_sha, all_ids, st)
      deallocate (all_ids)
      if (.not. ft_is_ok(st)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv)
        call ft_model_free(model); call fail_status(st)
      end if
    end if

    ! The text continues the prompt, so its first space counts.
    call ft_tokenizer_detokenize(model%tok, gen_ids, detok_gen, st, continuation=.not. use_chat)
    if (.not. ft_is_ok(st)) detok_gen = ""
    if (json_mode) then
      if (has_draft) then
        write (output_unit, '(a)') ft_json_format_run_object( &
          model%hp%name, model%hp%arch, prompt_text, detok_gen, &
          size(prompt_ids), gstats, .true., sstats)
      else
        write (output_unit, '(a)') ft_json_format_run_object( &
          model%hp%name, model%hp%arch, prompt_text, detok_gen, &
          size(prompt_ids), gstats, .false.)
      end if
    else if (plain_mode) then
      if (did_stream) then
        write (output_unit, '(a)') ""
      else
        write (output_unit, '(a)') ft_terminal_text(detok_gen)
      end if
    else
      if (did_stream) then
        write (output_unit, '(a)') ""
      else if (.not. dump_ops) then
        write (output_unit, '(a)') ft_terminal_text(detok_gen)
      end if
      allocate (all_ids(size(prompt_ids) + size(gen_ids)))
      all_ids(1:size(prompt_ids)) = prompt_ids
      if (size(gen_ids) > 0) all_ids(size(prompt_ids) + 1:) = gen_ids
      call ft_tokenizer_detokenize(model%tok, all_ids, detok_all, st)
      if (.not. ft_is_ok(st)) detok_all = ""

      if (dump_ops) then
        write (output_unit, '(a,a)') "  continuation   ", ft_terminal_text(detok_gen)
      end if
      write (output_unit, '(a,i0,a,i0,a,i0)') "  tokens         prompt=", size(prompt_ids), &
        " (cached=", gstats%n_cached, ")   generated=", gstats%n_generated
      if (has_draft) then
        write (output_unit, '(a,i0,a,i0,a,f5.1,a,i0)') "  speculative    accepted=", &
          sstats%n_accepted, "/", sstats%n_drafted, " (", sstats%accept_rate * 100.0_real64, &
          "%)   rounds=", sstats%n_rounds
      end if
      write (output_unit, '(a,f8.1,a,f7.1,a,f7.1,a)') "  telemetry      ttft=", &
        gstats%ttft_secs * 1000.0_real64, " ms   prefill=", gstats%prefill_tok_s, &
        " tok/s   decode=", gstats%decode_tok_s, " tok/s"
      if (expert_mib > 0) then
        write (output_unit, '(a,i0,a,i0,a,f0.1,a)') "  expert cache   hits=", ws%experts%hits, &
          "   reads=", ws%experts%misses, "   read=", real(ws%experts%bytes_read, real64) / 1048576.0_real64, " MiB"
      end if
      write (output_unit, '(a,a)') "  full_text      ", ft_terminal_text(detok_all)

      if (show_trace .and. trace%valid) then
        call ft_tokenizer_token_text(model%tok, trace%top1_id, p1, st)
        call ft_tokenizer_token_text(model%tok, trace%top2_id, p2, st)
        call ft_print_token_trace(trace, output_unit, ft_display_text(p1), ft_display_text(p2))
      end if
      write (output_unit, '(a)') "=============================================================================="
    end if

    deallocate (delta_ids)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine run_generate_cmd

  !> Penalties that look back at earlier tokens.
  pure logical function sampler_uses_history(sp) result(yes)
    type(ft_sampler_params_t), intent(in) :: sp

    yes = sp%dry_multiplier > 0.0_real32 .or. abs(sp%repeat_penalty - 1.0_real32) > 0.0_real32 .or. &
          abs(sp%presence_penalty) > 0.0_real32 .or. abs(sp%frequency_penalty) > 0.0_real32
  end function sampler_uses_history

  !> True when an option that only matters above temperature 0 was changed.
  pure logical function sampler_filters_changed(sp) result(yes)
    type(ft_sampler_params_t), intent(in) :: sp
    type(ft_sampler_params_t) :: d

    d = ft_sampler_default()
    yes = sp%top_k /= d%top_k .or. abs(sp%top_p - d%top_p) > 0.0_real32 .or. sp%use_gumbel .or. &
          sp%min_p > 0.0_real32 .or. sp%xtc_probability > 0.0_real32 .or. sp%top_n_sigma > 0.0_real32 .or. &
          sp%typical_p < 1.0_real32 .or. sp%mirostat_tau > 0.0_real32
  end function sampler_filters_changed

  subroutine run_speculative_helper(target_m, target_kv, target_ws, draft_path, prompt_ids, &
                                    max_new, draft_k, temp, rng, run_ctx, kv_mode, &
                                    use_opt, use_par, det_mode, do_stream, gen_ids, sstats, st)
    type(ft_model_t), intent(in) :: target_m
    type(ft_kv_cache_t), intent(inout) :: target_kv
    type(ft_workspace_t), intent(inout) :: target_ws
    character(len=*), intent(in) :: draft_path
    integer(int32), contiguous, intent(in) :: prompt_ids(:)
    integer, intent(in) :: max_new, draft_k, run_ctx
    real(real32), intent(in) :: temp
    type(ft_rng_t), intent(inout) :: rng
    integer(int32), intent(in) :: kv_mode
    logical, intent(in) :: use_opt, use_par, det_mode, do_stream
    integer(int32), allocatable, intent(out) :: gen_ids(:)
    type(ft_spec_stats_t), intent(out) :: sstats
    type(ft_status_t), intent(out) :: st
    type(ft_model_t) :: draft_model
    type(ft_kv_cache_t) :: draft_kv
    type(ft_workspace_t) :: draft_ws

    call ft_model_load(draft_path, draft_model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_model_cache_init(draft_model, draft_kv, min(run_ctx, draft_model%hp%n_ctx), st, kv_mode)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(draft_ws, draft_model%hp, st, min(run_ctx, draft_model%hp%n_ctx))
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (do_stream) then
      call ft_generate_speculative(target_m, target_kv, target_ws, draft_model, draft_kv, draft_ws, &
                                   prompt_ids, max_new, draft_k, temp, rng, gen_ids, st, &
                                   use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                   on_token=stream_stdout_cb, spec_stats=sstats)
    else
      call ft_generate_speculative(target_m, target_kv, target_ws, draft_model, draft_kv, draft_ws, &
                                   prompt_ids, max_new, draft_k, temp, rng, gen_ids, st, &
                                   use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                   spec_stats=sstats)
    end if
    call ft_workspace_free(draft_ws)
    call ft_kv_cache_free(draft_kv)
    call ft_model_free(draft_model)
  end subroutine run_speculative_helper

  !> Wave 21 zero-ceremony one-shot prompt command (`ask` or `fortransformer model.gguf "prompt"`).
  !> Defaults to --par, auto-detected chat template (falls back to raw prompt if base model),
  !> live token streaming, FORTRANSFORMER_MODEL fallback, and a compact dim telemetry footer.
  subroutine run_ask_cmd(total_args, direct_model, direct_prompt)
    integer, intent(in) :: total_args
    character(len=*), intent(in), optional :: direct_model, direct_prompt
    integer :: idx, max_new, ios, chat_fmt, ctx_cap, run_ctx, i
    integer(int32) :: kv_mode
    integer(int64) :: seed
    logical :: use_opt, use_par, use_chat, raw_mode, has_sys, det_mode, no_think
    logical :: quiet_mode, json_mode, json_obj_mode, namelist_mode, has_choices
    logical :: use_color, no_color_opt
    character(len=:), allocatable :: a, val_s, model_path, prompt_text, sys_msg
    character(len=:), allocatable :: choices_csv, detok_gen, stop_seq, path_lbl, schema_path, prompt_path
    type(ft_schema_t) :: schema
    character(len=160) :: footer_buf
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats
    type(ft_choice_result_t) :: ch_res
    type(ft_chat_msg_t), allocatable :: msgs(:)
    type(ft_status_t) :: st
    character(len=:), allocatable :: lora_path
    real(real32), allocatable :: lora_scale
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:)
    character(len=128), allocatable :: choice_items(:)
    integer :: n_ch, p0, pc, k_ch, expert_mib

    expert_mib = 0
    chat_fmt = FT_CHAT_AUTO
    kv_mode = FT_KV_F32
    max_new = -1
    ctx_cap = 0
    seed = 42_int64
    use_opt = .false.
    use_par = .true.
    use_chat = .true.
    raw_mode = .false.
    has_sys = .false.
    det_mode = .false.
    no_think = .false.
    quiet_mode = .false.
    json_mode = .false.
    json_obj_mode = .false.
    namelist_mode = .false.
    has_choices = .false.
    no_color_opt = .false.
    allocate (character(len=0) :: stop_seq, choices_csv, sys_msg, model_path, prompt_text)
    sp = ft_sampler_default()

    if (present(direct_model) .and. present(direct_prompt)) then
      model_path = direct_model
      prompt_text = direct_prompt
    else
      idx = 2
      do while (idx <= total_args)
        call get_option(idx, a)
        if (path_option(a, idx, use_opt, use_par)) then
          continue
        else if (a == "--raw") then
          raw_mode = .true.; use_chat = .false.; idx = idx + 1
        else if (a == "--no-think") then
          no_think = .true.; idx = idx + 1
        else if (a == "--deterministic") then
          det_mode = .true.; idx = idx + 1
        else if (a == "--kv-f16") then
          kv_mode = FT_KV_F16; idx = idx + 1
        else if (a == "--kv-q8") then
          kv_mode = FT_KV_Q8_0; idx = idx + 1
        else if (a == "--json") then
          json_mode = .true.; idx = idx + 1
        else if (a == "--json-object") then
          json_obj_mode = .true.; idx = idx + 1
        else if (a == "--namelist") then
          namelist_mode = .true.; idx = idx + 1
        else if (a == "--schema") then
          if (idx + 1 > total_args) call fail_usage("--schema requires a file", "ask")
          call get_arg_alloc(idx + 1, schema_path)
          idx = idx + 2
        else if (lora_option(a, idx, total_args, "ask", lora_path, lora_scale)) then
          continue
        else if (a == "--prompt-file") then
          if (idx + 1 > total_args) call fail_usage("--prompt-file requires a path", "ask")
          call get_arg_alloc(idx + 1, prompt_path)
          idx = idx + 2
        else if (a == "--expert-cache") then
          if (idx + 1 > total_args) call fail_usage("--expert-cache requires a size in MiB", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, expert_mib, ios)
          if (ios /= 0 .or. expert_mib < 1 .or. expert_mib > 16777216) &
            call fail_usage("--expert-cache must be a whole number of MiB from 1", "ask")
          idx = idx + 2
        else if (a == "--quiet" .or. a == "--plain") then
          quiet_mode = .true.; idx = idx + 1
        else if (a == "--no-color") then
          no_color_opt = .true.; idx = idx + 1
        else if (a == "--max-tokens") then
          if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, max_new, ios)
          if (ios /= 0 .or. max_new <= 0) call fail_usage("--max-tokens must be positive", "ask")
          idx = idx + 2
        else if (a == "--ctx") then
          if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, ctx_cap, ios)
          if (ios /= 0 .or. ctx_cap <= 0) call fail_usage("--ctx must be positive", "ask")
          idx = idx + 2
        else if (a == "--temp") then
          if (idx + 1 > total_args) call fail_usage("--temp requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%temperature, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%temperature) .or. &
              sp%temperature < 0.0_real32) call fail_usage("--temp must be finite and >= 0", "ask")
          idx = idx + 2
        else if (a == "--top-p") then
          if (idx + 1 > total_args) call fail_usage("--top-p requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%top_p, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%top_p) .or. &
              sp%top_p <= 0.0_real32 .or. sp%top_p > 1.0_real32) &
            call fail_usage("--top-p must be in (0, 1]", "ask")
          idx = idx + 2
        else if (a == "--top-k") then
          if (idx + 1 > total_args) call fail_usage("--top-k requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%top_k, ios)
          if (ios /= 0 .or. sp%top_k < 0) call fail_usage("--top-k must be >= 0", "ask")
          idx = idx + 2
        else if (a == "--min-p") then
          if (idx + 1 > total_args) call fail_usage("--min-p requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%min_p, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%min_p) .or. &
              sp%min_p < 0.0_real32 .or. sp%min_p > 1.0_real32) &
            call fail_usage("--min-p must be in [0, 1]", "ask")
          idx = idx + 2
        else if (a == "--seed") then
          if (idx + 1 > total_args) call fail_usage("--seed requires a value", "ask")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, seed, ios)
          if (ios /= 0) call fail_usage("--seed must be an integer", "ask")
          idx = idx + 2
        else if (a == "--stop") then
          if (idx + 1 > total_args) call fail_usage("--stop requires a value", "ask")
          call get_arg_alloc(idx + 1, stop_seq)
          idx = idx + 2
        else if (a == "--system") then
          if (idx + 1 > total_args) call fail_usage("--system requires a value", "ask")
          call get_arg_alloc(idx + 1, sys_msg)
          if (.not. ft_utf8_valid(sys_msg)) call fail_usage("the system message is not valid UTF-8", "ask")
          has_sys = .true.; idx = idx + 2
        else if (a == "--chat") then
          if (idx + 1 > total_args) call fail_usage("--chat requires auto|chatml|llama3", "ask")
          call get_arg_alloc(idx + 1, val_s)
          if (val_s == "auto") then
            chat_fmt = FT_CHAT_AUTO
          else if (val_s == "chatml") then
            chat_fmt = FT_CHAT_CHATML
          else if (val_s == "llama3") then
            chat_fmt = FT_CHAT_LLAMA3
          else
            call fail_usage("--chat must be auto, chatml, or llama3", "ask")
          end if
          use_chat = .true.; raw_mode = .false.; idx = idx + 2
        else if (a == "--choices") then
          if (idx + 1 > total_args) call fail_usage("--choices requires comma-separated labels", "ask")
          call get_arg_alloc(idx + 1, choices_csv)
          has_choices = .true.; idx = idx + 2
        else if (a == "--") then
          idx = idx + 1; exit
        else
          call reject_unknown_opt(a, "ask")
          exit
        end if
      end do

      if (allocated(prompt_path)) then
        call take_model(idx, total_args, 0, "ask", model_path)
        call read_prompt_file(prompt_path, prompt_text)
      else
        call take_model(idx, total_args, 1, "ask", model_path)
        call get_arg_alloc(idx, prompt_text)
      end if
    end if
    if (.not. allocated(prompt_path)) call check_prompt_text(prompt_text, "ask")

    if (has_sys .and. raw_mode) call fail_usage("--raw sends the prompt as is, so it takes no --system", "ask")
    if (json_obj_mode .and. namelist_mode) call fail_usage("use --json-object or --namelist, not both", "ask")
    if (has_choices .and. (json_obj_mode .or. namelist_mode .or. len(stop_seq) > 0)) &
      call fail_usage("--choices scores its labels only. It takes no other output mode or --stop", "ask")
    if ((json_obj_mode .or. namelist_mode) .and. (json_mode .or. len(stop_seq) > 0)) &
      call fail_usage("--json-object and --namelist print only their text, so they take no --json or --stop", "ask")
    if (allocated(schema_path)) then
      if (has_choices .or. json_obj_mode) then
        call fail_usage("--schema cannot be combined with --choices or --json-object", "ask")
      else if (json_mode .or. len(stop_seq) > 0) then
        call fail_usage("--schema prints only the filled fields, so it takes no --json or --stop", "ask")
      end if
      call load_schema(schema_path, namelist_mode, schema)
    end if

    use_color = ft_ui_color_enabled(no_color_opt .or. json_mode .or. quiet_mode)

    call ft_model_load(model_path, model, st, experts_on_demand=expert_mib > 0)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call attach_lora(model, "ask", lora_path, lora_scale)

    run_ctx = context_size(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, run_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model); call fail_status(st)
    end if
    call ft_workspace_init(ws, model%hp, st, max_ctx=run_ctx)
    if (ft_is_ok(st) .and. expert_mib > 0) &
      call ft_expert_cache_init(ws%experts, model%experts, int(expert_mib, int64) * 1048576_int64, st)
    if (.not. ft_is_ok(st)) then
      call ft_kv_cache_free(kv); call ft_model_free(model); call fail_status(st)
    end if

    ! Auto-detect chat template; fall back cleanly to raw prompt on base models
    if (use_chat .and. .not. raw_mode) then
      if (chat_fmt == FT_CHAT_AUTO) then
        chat_fmt = ft_chat_detect_template(model%tok)
        if (chat_fmt == 0) use_chat = .false.
      end if
    end if
    if (has_sys .and. .not. use_chat) then
      write (error_unit, '(a)') "error: this model has no chat template, so --system cannot be used"
      stop 2
    end if

    if (use_chat) then
      if (has_sys) then
        allocate (msgs(2))
        msgs(1)%role = "system"; msgs(1)%content = sys_msg
        msgs(2)%role = "user";   msgs(2)%content = prompt_text
      else
        allocate (msgs(1))
        msgs(1)%role = "user"; msgs(1)%content = prompt_text
      end if
      call ft_chat_format_tokens(model%tok, chat_fmt, msgs, .true., prompt_ids, st, no_think=no_think)
      deallocate (msgs)
    else
      call ft_tokenizer_encode(model%tok, prompt_text, model%tok%add_bos_default, &
                               .false., prompt_ids, st)
    end if
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
      call fail_status(st)
    end if

    if (max_new >= 0) call check_room(size(prompt_ids), max_new, run_ctx, "ask")
    if (max_new < 0) max_new = max(1, min(256, run_ctx - size(prompt_ids)))
    call ft_rng_seed(rng, seed)

    if (has_choices) then
      if (len_trim(choices_csv) == 0) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
        call fail_usage("--choices cannot be empty", "ask")
      end if
      n_ch = 1
      do i = 1, len_trim(choices_csv)
        if (choices_csv(i:i) == ',') n_ch = n_ch + 1
      end do
      allocate (choice_items(n_ch))
      p0 = 1; k_ch = 1
      do
        pc = index(choices_csv(p0:), ',')
        if (pc > 0) then
          choice_items(k_ch) = trim(adjustl(choices_csv(p0:p0 + pc - 2)))
          p0 = p0 + pc
        else
          choice_items(k_ch) = trim(adjustl(choices_csv(p0:)))
        end if
        k_ch = k_ch + 1
        if (pc == 0) exit
      end do
      call ft_generate_choices_constrained(model, kv, ws, prompt_ids, choice_items, &
                                           ch_res, st, use_opt=use_opt, use_par=use_par, &
                                           deterministic=det_mode)
      deallocate (choice_items)
      if (.not. ft_is_ok(st)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
        call fail_status(st)
      end if
      if (json_mode) then
        write (output_unit, '(a,a,a,a,a,a,a)') &
          '{"choice":"', ft_json_escape(ch_res%chosen_text), &
          '","prob":', ft_json_real64(ch_res%chosen_prob), &
          ',"entropy_bits":', ft_json_real64(ch_res%entropy_bits), '}'
      else
        write (output_unit, '(a)') trim(ch_res%chosen_text)
        if (.not. quiet_mode) then
          write (footer_buf, '(a,f5.1,a)') "  [constrained choice | confidence ", &
            100.0_real64 * ch_res%chosen_prob, "%]"
          write (error_unit, '(a)') ft_ui_dim(trim(footer_buf), use_color)
        end if
      end if
    else if (allocated(schema_path) .or. json_obj_mode .or. namelist_mode) then
      if (allocated(schema_path)) then
        call ft_generate_schema_constrained(model, kv, ws, prompt_ids, max_new, sp, rng, schema, &
                                            gen_ids, detok_gen, st, &
                                            use_opt=use_opt, use_par=use_par, &
                                            deterministic=det_mode, gen_stats=gstats)
      else if (json_obj_mode) then
        call ft_generate_json_constrained(model, kv, ws, prompt_ids, max_new, sp, rng, &
                                          gen_ids, detok_gen, st, &
                                          use_opt=use_opt, use_par=use_par, &
                                          deterministic=det_mode, gen_stats=gstats)
      else
        call ft_generate_namelist_constrained(model, kv, ws, prompt_ids, max_new, sp, rng, &
                                              gen_ids, detok_gen, st, &
                                              use_opt=use_opt, use_par=use_par, &
                                              deterministic=det_mode, gen_stats=gstats)
      end if
      if (.not. ft_is_ok(st)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
        call show_partial(detok_gen, st)
        call fail_status(st)
      end if
      write (output_unit, '(a)') ft_terminal_text(detok_gen)
    else
      if (json_mode) then
        call ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new, sp, rng, gen_ids, st, &
                                     use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                     stop_str=stop_seq, gen_stats=gstats)
      else
        call ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new, sp, rng, gen_ids, st, &
                                     use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                     stop_str=stop_seq, on_token=stream_stdout_cb, gen_stats=gstats)
        write (output_unit, '(a)') ""
      end if
      if (.not. ft_is_ok(st)) then
        call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
        call fail_status(st)
      end if
      if (json_mode) then
        call ft_tokenizer_detokenize(model%tok, gen_ids, detok_gen, st, continuation=.not. use_chat)
        if (.not. ft_is_ok(st)) detok_gen = ""
        write (output_unit, '(a)') ft_json_format_run_object(model%hp%name, model%hp%arch, &
          prompt_text, detok_gen, size(prompt_ids), gstats, .false.)
      else if (.not. quiet_mode) then
        if (use_par) then
          path_lbl = "par-dc"
        else if (use_opt) then
          path_lbl = "opt"
        else
          path_lbl = "ref"
        end if
        write (footer_buf, '(a,a,a,a,a,a,a,i0,a,i0,a,i0,a)') &
          "  [", path_lbl, " | tg ", fmt_f1(gstats%decode_tok_s), " tok/s | pp ", &
          fmt_f1(gstats%prefill_tok_s), " tok/s | ", gstats%n_generated, &
          " tok | ctx ", kv%n_used, "/", kv%n_ctx, "]"
        write (error_unit, '(a)') ft_ui_dim(trim(footer_buf), use_color)
      end if
    end if

    if (allocated(prompt_ids)) deallocate (prompt_ids)
    if (allocated(gen_ids)) deallocate (gen_ids)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine run_ask_cmd

  !> Interactive offline chat REPL with auto-template detection, live streaming,
  !> multi-turn KV prefix reuse, live turn telemetry, and interactive slash commands.
  subroutine run_chat_cmd(total_args, direct_model)
    integer, intent(in) :: total_args
    character(len=*), intent(in), optional :: direct_model
    integer :: idx, max_new, ios, chat_fmt, n_msgs, i, ctx_cap, run_ctx, n_match, n_prev
    integer :: yarn_orig_override, n_turns, tot_gen_toks, u_md, close_ios, room
    integer(int32) :: kv_mode
    integer(int64) :: seed
    real(real32) :: yarn_scale_override
    logical :: use_opt, use_par, plain_mode, has_sys, det_mode, no_think
    logical :: no_color_opt, use_color, has_env_m, missed
    character(len=:), allocatable :: a, val_s, model_path, sys_msg, detok_gen, stop_seq
    character(len=:), allocatable :: kv_lbl, path_lbl, save_target
    character(len=2049) :: line_buf
    character(len=180) :: footer_buf
    character(len=64) :: model_sha
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats, last_stats
    type(ft_chat_msg_t), allocatable :: history(:), tmp_h(:), sent(:)
    type(ft_status_t) :: st
    character(len=:), allocatable :: lora_path
    real(real32), allocatable :: lora_scale
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:), cached_ids(:), delta_ids(:)

    chat_fmt = FT_CHAT_AUTO
    kv_mode = FT_KV_F32
    max_new = 256
    ctx_cap = 0
    seed = 42_int64
    use_opt = .false.
    use_par = .true.
    plain_mode = .false.
    has_sys = .false.
    det_mode = .false.
    no_think = .false.
    no_color_opt = .false.
    n_turns = 0
    tot_gen_toks = 0
    yarn_scale_override = 0.0_real32
    yarn_orig_override = 0
    allocate (character(len=0) :: stop_seq, model_path, sys_msg)
    sp = ft_sampler_default()

    if (present(direct_model)) then
      model_path = direct_model
    else
      idx = 2
      do while (idx <= total_args)
        call get_option(idx, a)
        if (lora_option(a, idx, total_args, "chat", lora_path, lora_scale)) then
          continue
        else if (a == "--kv-f16") then
          kv_mode = FT_KV_F16; idx = idx + 1
        else if (a == "--kv-q8") then
          kv_mode = FT_KV_Q8_0; idx = idx + 1
        else if (path_option(a, idx, use_opt, use_par)) then
          continue
        else if (a == "--plain" .or. a == "--quiet") then
          plain_mode = .true.; idx = idx + 1
        else if (a == "--no-color") then
          no_color_opt = .true.; idx = idx + 1
        else if (a == "--no-think") then
          no_think = .true.; idx = idx + 1
        else if (a == "--deterministic") then
          det_mode = .true.; idx = idx + 1
        else if (a == "--max-tokens") then
          if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, max_new, ios)
          if (ios /= 0 .or. max_new <= 0) call fail_usage("--max-tokens must be positive", "chat")
          idx = idx + 2
        else if (a == "--ctx") then
          if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, ctx_cap, ios)
          if (ios /= 0 .or. ctx_cap <= 0) call fail_usage("--ctx must be positive", "chat")
          idx = idx + 2
        else if (a == "--temp") then
          if (idx + 1 > total_args) call fail_usage("--temp requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%temperature, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%temperature) .or. &
              sp%temperature < 0.0_real32) call fail_usage("--temp must be finite and >= 0", "chat")
          idx = idx + 2
        else if (a == "--dry-multiplier") then
          if (idx + 1 > total_args) call fail_usage("--dry-multiplier requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%dry_multiplier, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%dry_multiplier) .or. &
              sp%dry_multiplier < 0.0_real32) call fail_usage("--dry-multiplier must be >= 0", "chat")
          idx = idx + 2
        else if (a == "--xtc-prob") then
          if (idx + 1 > total_args) call fail_usage("--xtc-prob requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%xtc_probability, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%xtc_probability) .or. &
              sp%xtc_probability < 0.0_real32 .or. sp%xtc_probability > 1.0_real32) &
            call fail_usage("--xtc-prob must be in [0, 1]", "chat")
          idx = idx + 2
        else if (a == "--presence-penalty") then
          if (idx + 1 > total_args) call fail_usage("--presence-penalty requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%presence_penalty, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%presence_penalty)) &
            call fail_usage("--presence-penalty must be finite", "chat")
          idx = idx + 2
        else if (a == "--frequency-penalty") then
          if (idx + 1 > total_args) call fail_usage("--frequency-penalty requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, sp%frequency_penalty, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(sp%frequency_penalty)) &
            call fail_usage("--frequency-penalty must be finite", "chat")
          idx = idx + 2
        else if (a == "--yarn-scale") then
          if (idx + 1 > total_args) call fail_usage("--yarn-scale requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, yarn_scale_override, ios)
          if (ios /= 0 .or. .not. ieee_is_finite(yarn_scale_override) .or. &
              yarn_scale_override < 1.0_real32 .or. yarn_scale_override > 1024.0_real32) &
            call fail_usage("--yarn-scale must be in [1, 1024]", "chat")
          idx = idx + 2
        else if (a == "--yarn-orig-ctx") then
          if (idx + 1 > total_args) call fail_usage("--yarn-orig-ctx requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, yarn_orig_override, ios)
          if (ios /= 0 .or. yarn_orig_override < 1) call fail_usage("--yarn-orig-ctx must be >= 1", "chat")
          idx = idx + 2
        else if (a == "--stop") then
          if (idx + 1 > total_args) call fail_usage("--stop requires a value", "chat")
          call get_arg_alloc(idx + 1, stop_seq)
          idx = idx + 2
        else if (a == "--seed") then
          if (idx + 1 > total_args) call fail_usage("--seed requires a value", "chat")
          call get_arg_alloc(idx + 1, val_s)
          call read_number(val_s, seed, ios)
          if (ios /= 0) call fail_usage("--seed must be an integer", "chat")
          idx = idx + 2
        else if (a == "--chat") then
          if (idx + 1 > total_args) call fail_usage("--chat requires auto|chatml|llama3", "chat")
          call get_arg_alloc(idx + 1, val_s)
          if (val_s == "auto") then
            chat_fmt = FT_CHAT_AUTO
          else if (val_s == "chatml") then
            chat_fmt = FT_CHAT_CHATML
          else if (val_s == "llama3") then
            chat_fmt = FT_CHAT_LLAMA3
          else
            call fail_usage("--chat must be auto, chatml, or llama3", "chat")
          end if
          idx = idx + 2
        else if (a == "--system") then
          if (idx + 1 > total_args) call fail_usage("--system requires a value", "chat")
          call get_arg_alloc(idx + 1, sys_msg)
          if (.not. ft_utf8_valid(sys_msg)) call fail_usage("the system message is not valid UTF-8", "chat")
          has_sys = .true.
          idx = idx + 2
        else if (a == "--") then
          idx = idx + 1; exit
        else
          call reject_unknown_opt(a, "chat")
          exit
        end if
      end do

      if (idx == total_args) then
        call get_arg_alloc(idx, model_path)
      else if (idx > total_args) then
        call ft_ui_resolve_model_env(model_path, has_env_m)
        if (.not. has_env_m) then
          call fail_usage("chat expects <model.gguf> (or set FORTRANSFORMER_MODEL)", "chat")
        end if
      else
        call fail_usage("chat expects at most one <model.gguf>", "chat")
      end if
    end if

    use_color = ft_ui_color_enabled(no_color_opt .or. plain_mode)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call attach_lora(model, "chat", lora_path, lora_scale)
    if (yarn_scale_override > 1.0_real32) model%hp%yarn_scale = yarn_scale_override
    if (yarn_orig_override > 0) model%hp%yarn_orig_ctx = yarn_orig_override
    if (chat_fmt == FT_CHAT_AUTO) then
      chat_fmt = ft_chat_detect_template(model%tok)
      if (chat_fmt == 0) chat_fmt = FT_CHAT_CHATML
    end if
    if (model%tok%think == FT_THINK_CLOSED) no_think = .true. ! the file's default, until /think on
    run_ctx = context_size(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, run_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, max_ctx=run_ctx)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_rng_seed(rng, seed)
    allocate (cached_ids(0))
    if (has_sys) then
      allocate (history(1))
      history(1)%role = "system"; history(1)%content = sys_msg
      n_msgs = 1
    else
      allocate (history(0))
      n_msgs = 0
    end if

    if (kv_mode == FT_KV_F16) then
      kv_lbl = "F16"
    else if (kv_mode == FT_KV_Q8_0) then
      kv_lbl = "Q8_0"
    else
      kv_lbl = "F32"
    end if
    if (use_par) then
      path_lbl = "par-dc"
    else if (use_opt) then
      path_lbl = "opt"
    else
      path_lbl = "ref"
    end if

    ! Say now, not after the first message, that the model cannot chat.
    allocate (tmp_h(1))
    tmp_h(1)%role = "user"; tmp_h(1)%content = "hello"
    call ft_chat_format_tokens(model%tok, chat_fmt, tmp_h, .true., prompt_ids, st, no_think=no_think)
    if (.not. ft_is_ok(st)) write (error_unit, '(a,a)') "warning: this model cannot answer in chat: ", st%message
    deallocate (tmp_h)
    missed = .false.

    if (.not. plain_mode) then
      write (output_unit, '(a)') ft_ui_dim( &
        "+----------------------------------------------------------------------------+", use_color)
      write (footer_buf, '(a,a,a,a,a,i0,a)') ", ", path_lbl, ", kv=", kv_lbl, ", ctx=", run_ctx, ")"
      write (output_unit, '(a,a)') ft_ui_accent("  fortransformer chat", use_color), &
        ft_ui_bold("  " // model%hp%name(:min(60, len(model%hp%name))) // "  (" // model%hp%arch // trim(footer_buf), use_color)
      write (output_unit, '(a)') ft_ui_dim( &
        "  100% offline Fortran 2018  |  /help  /stats  /kv  /temp  /think  /save  /quit", use_color)
      write (output_unit, '(a)') ft_ui_dim( &
        "+----------------------------------------------------------------------------+", use_color)
    end if

    do
      if (.not. plain_mode) then
        write (output_unit, '(a)', advance='no') ft_ui_cyan("you> ", use_color)
        flush (output_unit)
      end if
      read (input_unit, '(a)', advance="no", iostat=ios) line_buf
      if (ios == 0) then
        ! Discard the rest of this record. Never execute a truncated command.
        read (input_unit, '(a)', iostat=ios) line_buf
        write (output_unit, '(a)') "Line too long. Limit 2048 bytes."
        cycle
      end if
      if (ios /= iostat_eor) exit
      a = trim(line_buf)
      if (len(a) == 0) cycle
      if (a == "/quit" .or. a == "/exit") exit

      if (a == "/help") then
        write (output_unit, '(a)') ft_ui_bold("  Session commands:", use_color)
        write (output_unit, '(a)') "    /stats             Session totals, TTFT, prefill/decode tok/s, KV reuse"
        write (output_unit, '(a)') "    /kv                Context usage meter and KV cache memory footprint"
        write (output_unit, '(a)') "    /temp <val>        Set sampling temperature (0 = deterministic greedy)"
        write (output_unit, '(a)') "    /top-p <val>       Set nucleus sampling top-p in (0, 1]"
        write (output_unit, '(a)') "    /think on|off      Toggle thinking mode (for reasoning models)"
        write (output_unit, '(a)') "    /system <msg>      Set system prompt and reset conversation"
        write (output_unit, '(a)') "    /save <new file>   Export Markdown (.md/.txt) or KV snapshot (.ftkv)"
        write (output_unit, '(a)') "    /reset             Clear conversation history and KV cache"
        write (output_unit, '(a)') "    /quit              Exit chat"
        cycle
      else if (a == "/reset") then
        call ft_kv_cache_reset(kv)
        deallocate (cached_ids); allocate (cached_ids(0))
        deallocate (history)
        if (has_sys) then
          allocate (history(1))
          history(1)%role = "system"; history(1)%content = sys_msg
          n_msgs = 1
        else
          allocate (history(0))
          n_msgs = 0
        end if
        n_turns = 0; tot_gen_toks = 0
        if (.not. plain_mode) write (output_unit, '(a)') &
          ft_ui_dim("  [chat reset; KV cache cleared]", use_color)
        cycle
      else if (a == "/stats") then
        write (footer_buf, '(a,i0,a,i0,a,i0,a,i0,a,a,a,a,a,a,a)') &
          "  turns=", n_turns, "  total_gen=", tot_gen_toks, &
          "  |  last: prompt=", last_stats%n_prompt, " cached=", last_stats%n_cached, &
          " ttft=", fmt_f1(last_stats%ttft_secs * 1000.0_real64), " ms  pp=", &
          fmt_f1(last_stats%prefill_tok_s), " tok/s  tg=", &
          fmt_f1(last_stats%decode_tok_s), " tok/s"
        write (output_unit, '(a)') ft_ui_dim(trim(footer_buf), use_color)
        cycle
      else if (a == "/kv") then
        write (footer_buf, '(a,a,a,i0,a,i0,a,a,a)') &
          "  kv ", ft_ui_meter(kv%n_used, kv%n_ctx, 20), "  (", &
          kv%n_used, " / ", kv%n_ctx, " tok, ", ft_ui_human_bytes(ft_kv_cache_bytes(kv)), ")"
        write (output_unit, '(a)') ft_ui_dim(trim(footer_buf), use_color)
        cycle
      else if (a == "/temp") then
        write (output_unit, '(a,f6.3,a)') "  [current temperature=", sp%temperature, "; usage: /temp <val>]"
        cycle
      else if (index(a, "/temp ") == 1) then
        block
          real(real32) :: new_temp
          logical :: t_ok
          new_temp = -1.0_real32
          call read_number(a(7:), new_temp, ios)
          t_ok = .false.
          if (ios == 0) then
            if (ieee_is_finite(new_temp) .and. new_temp >= 0.0_real32) t_ok = .true.
          end if
          if (.not. t_ok) then
            write (output_unit, '(a)') ft_ui_yellow("  [invalid temperature: must be finite and >= 0]", use_color)
          else
            sp%temperature = new_temp
            write (output_unit, '(a,f6.3,a)') "  [temperature set to ", sp%temperature, "]"
          end if
        end block
        cycle
      else if (a == "/top-p") then
        write (output_unit, '(a,f6.3,a)') "  [current top-p=", sp%top_p, "; usage: /top-p <val>]"
        cycle
      else if (index(a, "/top-p ") == 1) then
        block
          real(real32) :: new_tp
          logical :: tp_ok
          new_tp = -1.0_real32
          call read_number(a(8:), new_tp, ios)
          tp_ok = .false.
          if (ios == 0) then
            if (ieee_is_finite(new_tp) .and. new_tp > 0.0_real32 .and. new_tp <= 1.0_real32) tp_ok = .true.
          end if
          if (.not. tp_ok) then
            write (output_unit, '(a)') ft_ui_yellow("  [invalid top-p: must be finite and in (0, 1]]", use_color)
          else
            sp%top_p = new_tp
            write (output_unit, '(a,f6.3,a)') "  [top-p set to ", sp%top_p, "]"
          end if
        end block
        cycle
      else if (a == "/think" .or. index(a, "/think ") == 1) then
        if (a == "/think on") then
          no_think = .false.
          if (model%tok%think == FT_THINK_CLOSED) model%tok%think = FT_THINK_OPEN
          write (output_unit, '(a)') "  [thinking mode: on]"
        else if (a == "/think off") then
          no_think = .true.
          write (output_unit, '(a)') "  [thinking mode: off]"
        else
          if (no_think) then
            write (output_unit, '(a)') "  [thinking mode: off; usage: /think on|off]"
          else
            write (output_unit, '(a)') "  [thinking mode: on; usage: /think on|off]"
          end if
        end if
        cycle
      else if (a == "/system") then
        write (output_unit, '(a)') "  [usage: /system <message>]"
        cycle
      else if (index(a, "/system ") == 1) then
        sys_msg = adjustl(a(9:))
        has_sys = .true.
        call ft_kv_cache_reset(kv)
        deallocate (cached_ids); allocate (cached_ids(0))
        deallocate (history); allocate (history(1))
        history(1)%role = "system"; history(1)%content = sys_msg
        n_msgs = 1
        if (.not. plain_mode) write (output_unit, '(a)') &
          ft_ui_dim("  [system prompt updated; KV cache reset]", use_color)
        cycle
      else if (a == "/save") then
        write (output_unit, '(a)') "  [usage: /save <transcript.md|snapshot.ftkv>]"
        cycle
      else if (index(a, "/save ") == 1) then
        save_target = trim(adjustl(a(7:)))
        if (len_trim(save_target) == 0) then
          write (output_unit, '(a)') "  [usage: /save <transcript.md|snapshot.ftkv>]"
          cycle
        end if
        if (ft_ui_ends_with_ci(save_target, ".md") .or. ft_ui_ends_with_ci(save_target, ".txt")) then
          open (newunit=u_md, file=save_target, status="new", action="write", iostat=ios)
          if (ios /= 0) then
            write (error_unit, '(a,a)') "save error: cannot write ", save_target
          else
            if (ios == 0) write (u_md, '(a,a)', iostat=ios) "# fortransformer chat transcript: ", trim(model%hp%name)
            if (ios == 0) write (u_md, '(a)', iostat=ios) ""
            do i = 1, n_msgs
              if (ios == 0) write (u_md, '(a,a)', iostat=ios) "## ", trim(history(i)%role)
              if (ios == 0) write (u_md, '(a)', iostat=ios) trim(history(i)%content)
              if (ios == 0) write (u_md, '(a)', iostat=ios) ""
            end do
            close (u_md, iostat=close_ios)
            if (ios /= 0 .or. close_ios /= 0) then
              write (error_unit, '(a,a)') "save error: write failed for ", save_target
              cycle
            end if
            write (output_unit, '(a,a,a,i0,a)') "  [exported transcript to ", save_target, &
              " (", n_msgs, " messages)]"
          end if
        else
          call ft_sha256_file(model_path, model_sha, st)
          if (.not. ft_is_ok(st)) then
            write (error_unit, '(a,a)') "save error: ", st%message
            cycle
          end if
          model_sha = kv_state_id(model, model_sha, yarn_scale_override, yarn_orig_override)
          call ft_kv_cache_save(save_target, kv, model_sha, cached_ids, st)
          if (ft_is_ok(st)) then
            write (output_unit, '(a,a,a,i0,a)') "  [saved KV snapshot to ", save_target, &
              " (", kv%n_used, " tokens)]"
          else
            write (error_unit, '(a,a)') "save error: ", st%message
          end if
        end if
        cycle
      else if (a(1:1) == "/") then
        write (output_unit, '(a,a,a)') "  [unknown command '", a, "'; type /help for commands]"
        cycle
      end if

      allocate (tmp_h(n_msgs + 1))
      do i = 1, n_msgs
        tmp_h(i) = history(i)
      end do
      tmp_h(n_msgs + 1)%role = "user"
      tmp_h(n_msgs + 1)%content = a
      call move_alloc(tmp_h, history)
      n_msgs = n_msgs + 1

      ! Earlier replies go back without their reasoning, as chat templates do.
      sent = history(1:n_msgs)
      do i = 1, n_msgs
        if (sent(i)%role == "assistant") sent(i)%content = ft_chat_drop_reasoning(sent(i)%content)
      end do
      call ft_chat_format_tokens(model%tok, chat_fmt, sent, .true., prompt_ids, st, no_think=no_think)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "chat format error: ", st%message
        call drop_message(history, n_msgs, missed)
        cycle
      end if
      room = run_ctx - size(prompt_ids)
      if (room < 1) then
        write (error_unit, '(a,i0,a,i0,a)') "context full: this message needs ", size(prompt_ids), " of ", run_ctx, &
          " tokens. It was not sent. Use /save FILE.md to keep the conversation, then /reset, or start with a larger --ctx."
        call drop_message(history, n_msgs, missed)
        cycle
      end if

      ! Multi-turn KV prefix reuse: find longest common token prefix already in KV cache
      n_prev = min(size(cached_ids), kv%n_used)
      n_match = 0
      do i = 1, min(n_prev, size(prompt_ids) - 1)
        if (cached_ids(i) /= prompt_ids(i)) exit
        n_match = i
      end do
      if (n_match == 0) then
        call ft_kv_cache_reset(kv)
      else
        i = n_match
        call ft_kv_cache_rewind(kv, i, n_match)
      end if

      allocate (delta_ids(size(prompt_ids) - n_match))
      delta_ids = prompt_ids(n_match + 1:)

      if (plain_mode) then
        call ft_generate_sampled_ref(model, kv, ws, delta_ids, min(max_new, room), sp, rng, gen_ids, st, &
                                     use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                     start_pos0=n_match, stop_str=stop_seq, gen_stats=gstats, &
                                     cached_ids=prompt_ids(:n_match))
      else
        write (output_unit, '(a)', advance='no') ft_ui_green("assistant> ", use_color)
        flush (output_unit)
        call ft_generate_sampled_ref(model, kv, ws, delta_ids, min(max_new, room), sp, rng, gen_ids, st, &
                                     use_opt=use_opt, use_par=use_par, deterministic=det_mode, &
                                     start_pos0=n_match, stop_str=stop_seq, &
                                     on_token=stream_stdout_cb, gen_stats=gstats, &
                                     cached_ids=prompt_ids(:n_match))
        write (output_unit, '(a)') ""
        write (footer_buf, '(a,a,a,a,a,i0,a,i0,a,i0,a,a,a)') &
          "  [tg ", fmt_f1(gstats%decode_tok_s), " tok/s | pp ", fmt_f1(gstats%prefill_tok_s), &
          " tok/s | ", gstats%n_generated, " tok | ctx ", kv%n_used, "/", kv%n_ctx, " (", &
          fmt_f1(100.0_real64 * real(kv%n_used, real64) / real(max(1, kv%n_ctx), real64)), "%)]"
        write (output_unit, '(a)') ft_ui_dim(trim(footer_buf), use_color)
      end if
      deallocate (delta_ids)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "generation error: ", st%message
        call ft_kv_cache_reset(kv)
        deallocate (cached_ids); allocate (cached_ids(0))
        call drop_message(history, n_msgs, missed)
        cycle
      end if
      last_stats = gstats
      n_turns = n_turns + 1
      tot_gen_toks = tot_gen_toks + gstats%n_generated

      ! Update cached KV token prefix (prompt_ids + generated tokens without trailing EOG)
      deallocate (cached_ids)
      allocate (cached_ids(size(prompt_ids) + max(0, size(gen_ids) - 1)))
      cached_ids(1:size(prompt_ids)) = prompt_ids
      if (size(gen_ids) > 1) cached_ids(size(prompt_ids) + 1:) = gen_ids(1:size(gen_ids) - 1)

      call ft_tokenizer_detokenize(model%tok, gen_ids, detok_gen, st)
      if (.not. ft_is_ok(st)) detok_gen = ""
      if (plain_mode) then
        write (output_unit, '(a)') ft_terminal_text(detok_gen)
      end if

      allocate (tmp_h(n_msgs + 1))
      do i = 1, n_msgs
        tmp_h(i) = history(i)
      end do
      tmp_h(n_msgs + 1)%role = "assistant"
      tmp_h(n_msgs + 1)%content = detok_gen
      if (ft_chat_opens_reasoning(model%tok, chat_fmt, no_think)) &
        tmp_h(n_msgs + 1)%content = "<think>" // new_line("a") // detok_gen
      call move_alloc(tmp_h, history)
      n_msgs = n_msgs + 1
    end do

    deallocate (history, cached_ids)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
    if (missed) stop 1
  end subroutine run_chat_cmd

  subroutine run_bench_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, n_pp, n_tg, n_reps, ios, r, step, cfg, run_ctx
    integer(int32) :: kv_mode, c_kv
    logical :: use_opt, use_par, compare_mode, c_opt, c_par, c_det
    character(len=:), allocatable :: a, val_s, model_path
    character(len=16) :: pp_name, tg_name
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(ft_model_accounting_t) :: acct, acct_cfg
    type(ft_stream_result_t) :: stream_res
    type(ft_bench_stats_t) :: st_pp, st_tg
    type(ft_bench_row_t) :: rows(2), cmp_rows(10)
    type(ft_dist_drift_t) :: drifts(5)
    integer(int32), allocatable :: prompt_ids(:)
    real(real32), allocatable :: ref_logits(:)
    real(real64), allocatable :: pp_rates(:), tg_rates(:)
    real(real64) :: ref_tg_rate, speedup
    integer(int64) :: t0, t1, rate, dt, b_tok, f_tok
    real(real64) :: secs
    character(len=12), parameter :: CMP_LABELS(5) = &
      ["ref-f32kv   ", "opt-f32kv   ", "par-f32kv   ", "opt-f16kv   ", "det-par     "]

    n_pp = 16
    n_tg = 16
    n_reps = 5
    kv_mode = FT_KV_F32
    use_opt = .false.
    use_par = .true.
    compare_mode = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--kv-f16") then
        kv_mode = FT_KV_F16
        idx = idx + 1
      else if (a == "--kv-q8") then
        kv_mode = FT_KV_Q8_0
        idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--compare") then
        compare_mode = .true.
        idx = idx + 1
      else if (a == "--pp") then
        if (idx + 1 > total_args) call fail_usage("--pp requires a value", "bench")
        call get_arg_alloc(idx + 1, val_s)
        n_pp = 0
        call read_number(val_s, n_pp, ios)
        if (ios /= 0 .or. n_pp <= 0 .or. n_pp > 1048576) call fail_usage("--pp must be in 1..1048576", "bench")
        idx = idx + 2
      else if (a == "--tg") then
        if (idx + 1 > total_args) call fail_usage("--tg requires a value", "bench")
        call get_arg_alloc(idx + 1, val_s)
        n_tg = 0
        call read_number(val_s, n_tg, ios)
        if (ios /= 0 .or. n_tg <= 0 .or. n_tg > 1048576) call fail_usage("--tg must be in 1..1048576", "bench")
        idx = idx + 2
      else if (a == "--reps") then
        if (idx + 1 > total_args) call fail_usage("--reps requires a value", "bench")
        call get_arg_alloc(idx + 1, val_s)
        n_reps = 0
        call read_number(val_s, n_reps, ios)
        if (ios /= 0 .or. n_reps <= 0 .or. n_reps > 100000) call fail_usage("--reps must be in 1..100000", "bench")
        idx = idx + 2
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "bench")
        exit
      end if
    end do

    if (compare_mode .and. kv_mode /= FT_KV_F32) &
      call fail_usage("--compare times its own list of cache types, so it takes no --kv-f16 or --kv-q8", "bench")
    call take_model(idx, total_args, 0, "bench", model_path)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (n_pp + n_tg > model%hp%n_ctx) then
      n_pp = max(1, min(n_pp, model%hp%n_ctx / 2))
      n_tg = max(1, min(n_tg, model%hp%n_ctx - n_pp))
    end if

    run_ctx = min(model%hp%n_ctx, max(512, n_pp + n_tg + 16))
    call ft_workspace_init(ws, model%hp, st, max_ctx=run_ctx)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_model_account(model, kv_mode, acct)
    call ft_stream_probe(262144_int64, 5, stream_res, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_bench_print_model_header(model, acct, n_pp + n_tg / 2, kv_mode, output_unit)
    write (output_unit, '(a,a)') "  compiler       ", ft_compiler_version_str()

    allocate (prompt_ids(n_pp), pp_rates(n_reps), tg_rates(n_reps))
    prompt_ids = max(0_int32, model%tok%bos_id)
    if (model%hp%n_vocab > 10) then
      do step = 1, n_pp
        prompt_ids(step) = int(mod(step * 17 + 3, min(model%hp%n_vocab - 1, 256)), int32)
      end do
    end if
    call system_clock(count_rate=rate)
    if (rate <= 0_int64) then
      write (error_unit, '(a)') "error: system_clock unavailable on this platform"
      stop 1
    end if
    if (stream_res%best_gb_s <= 0.0_real64) stream_res%best_gb_s = 1.0_real64
    write (pp_name, '(a,i0)') "pp", n_pp
    write (tg_name, '(a,i0)') "tg", n_tg

    if (compare_mode) then
      allocate (ref_logits(model%hp%n_vocab))
      ref_tg_rate = 1.0_real64
      do cfg = 1, 5
        c_opt = (cfg == 2 .or. cfg == 4)
        c_par = (cfg == 3 .or. cfg == 5)
        c_det = (cfg == 5)
        c_kv  = FT_KV_F32
        if (cfg == 4) c_kv = FT_KV_F16

        call ft_model_cache_init(model, kv, run_ctx, st, kv_type=c_kv)
        if (.not. ft_is_ok(st)) call fail_status(st)
        call ft_model_account(model, c_kv, acct_cfg)

        ! Warm-up + capture full-vocab logits after prefill for live parity matrix
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_opt=c_opt, use_par=c_par, &
                            deterministic=c_det)
        if (.not. ft_is_ok(st)) call fail_status(st)
        if (cfg == 1) ref_logits = ws%logits

        do r = 1, n_reps
          call ft_kv_cache_reset(kv)
          call system_clock(count=t0)
          call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_opt=c_opt, use_par=c_par, &
                              deterministic=c_det)
          call system_clock(count=t1)
          if (.not. ft_is_ok(st)) call fail_status(st)
          dt = t1 - t0
          if (dt <= 0_int64) then
            write (error_unit, '(a)') "error: system_clock returned non-positive delta in pp bench"
            stop 1
          end if
          secs = real(dt, real64) / real(rate, real64)
          pp_rates(r) = real(n_pp, real64) / secs

          call system_clock(count=t0)
          do step = 1, n_tg
            call ft_forward_token_ref(model, kv, ws, prompt_ids(1), n_pp + step - 1, st, &
                                      use_opt=c_opt, use_par=c_par, deterministic=c_det)
            if (.not. ft_is_ok(st)) call fail_status(st)
          end do
          call system_clock(count=t1)
          dt = t1 - t0
          if (dt <= 0_int64) then
            write (error_unit, '(a)') "error: system_clock returned non-positive delta in tg bench"
            stop 1
          end if
          secs = real(dt, real64) / real(rate, real64)
          tg_rates(r) = real(n_tg, real64) / secs
        end do

        call ft_bench_compute_stats(pp_rates, n_reps, st_pp, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
        call ft_bench_compute_stats(tg_rates, n_reps, st_tg, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
        if (cfg == 1) ref_tg_rate = st_tg%mean_tok_s
        speedup = st_tg%mean_tok_s / max(1.0e-12_real64, ref_tg_rate)

        ! Re-eval prefill once cleanly to capture exact logits for drift comparison
        call ft_kv_cache_reset(kv)
        call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_opt=c_opt, use_par=c_par, &
                            deterministic=c_det)
        if (.not. ft_is_ok(st)) call fail_status(st)
        call ft_compute_logit_drift(ref_logits, ws%logits, model%hp%n_vocab, &
                                    trim(CMP_LABELS(cfg)), speedup, drifts(cfg))

        b_tok = ft_bytes_per_token(acct_cfg, n_pp + n_tg / 2)
        f_tok = ft_flops_per_token(acct_cfg, n_pp + n_tg / 2)

        cmp_rows(2 * cfg - 1)%label            = trim(CMP_LABELS(cfg))
        cmp_rows(2 * cfg - 1)%test_name        = trim(pp_name)
        cmp_rows(2 * cfg - 1)%n_reps           = n_reps
        cmp_rows(2 * cfg - 1)%warmup_reps      = 1
        cmp_rows(2 * cfg - 1)%mean_tok_s       = st_pp%mean_tok_s
        cmp_rows(2 * cfg - 1)%stdev_tok_s      = st_pp%stdev_tok_s
        cmp_rows(2 * cfg - 1)%achieved_gb_s    = st_pp%mean_tok_s * real(b_tok, real64) / 1.0e9_real64
        cmp_rows(2 * cfg - 1)%bw_fraction      = cmp_rows(2 * cfg - 1)%achieved_gb_s / stream_res%best_gb_s
        cmp_rows(2 * cfg - 1)%intensity_flop_b = real(f_tok, real64) / real(b_tok, real64)
        if (drifts(cfg)%top1_id < 0) then
          write (error_unit, '(a)') "error: invalid or nonfinite benchmark logits"
          stop 1
        end if
        if (drifts(cfg)%max_abs <= 0.0_real64) then
          cmp_rows(2 * cfg - 1)%parity_status = "equal logits"
        else if (drifts(cfg)%top1_match) then
          cmp_rows(2 * cfg - 1)%parity_status = "top1 match"
        else
          cmp_rows(2 * cfg - 1)%parity_status = "top1 differs"
        end if

        cmp_rows(2 * cfg)%label            = trim(CMP_LABELS(cfg))
        cmp_rows(2 * cfg)%test_name        = trim(tg_name)
        cmp_rows(2 * cfg)%n_reps           = n_reps
        cmp_rows(2 * cfg)%warmup_reps      = 1
        cmp_rows(2 * cfg)%mean_tok_s       = st_tg%mean_tok_s
        cmp_rows(2 * cfg)%stdev_tok_s      = st_tg%stdev_tok_s
        cmp_rows(2 * cfg)%achieved_gb_s    = st_tg%mean_tok_s * real(b_tok, real64) / 1.0e9_real64
        cmp_rows(2 * cfg)%bw_fraction      = cmp_rows(2 * cfg)%achieved_gb_s / stream_res%best_gb_s
        cmp_rows(2 * cfg)%intensity_flop_b = real(f_tok, real64) / real(b_tok, real64)
        cmp_rows(2 * cfg)%parity_status    = "not checked"

        call ft_kv_cache_free(kv)
      end do

      call ft_bench_print_table(cmp_rows, 10, stream_res, output_unit, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_bench_print_drift_table(drifts, 5, output_unit)
      deallocate (ref_logits)
    else
      call ft_model_cache_init(model, kv, run_ctx, st, kv_type=kv_mode)
      if (.not. ft_is_ok(st)) call fail_status(st)

      ! Warm-up (excluded from timed statistics)
      call ft_kv_cache_reset(kv)
      call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_opt=use_opt, use_par=use_par)
      if (.not. ft_is_ok(st)) call fail_status(st)

      do r = 1, n_reps
        call ft_kv_cache_reset(kv)
        call system_clock(count=t0)
        call ft_prefill_ref(model, kv, ws, prompt_ids, st, use_opt=use_opt, use_par=use_par)
        call system_clock(count=t1)
        if (.not. ft_is_ok(st)) call fail_status(st)
        dt = t1 - t0
        if (dt <= 0_int64) then
          write (error_unit, '(a)') "error: system_clock returned non-positive delta in pp bench"
          stop 1
        end if
        secs = real(dt, real64) / real(rate, real64)
        pp_rates(r) = real(n_pp, real64) / secs

        call system_clock(count=t0)
        do step = 1, n_tg
          call ft_forward_token_ref(model, kv, ws, prompt_ids(1), n_pp + step - 1, st, &
                                    use_opt=use_opt, use_par=use_par)
          if (.not. ft_is_ok(st)) call fail_status(st)
        end do
        call system_clock(count=t1)
        dt = t1 - t0
        if (dt <= 0_int64) then
          write (error_unit, '(a)') "error: system_clock returned non-positive delta in tg bench"
          stop 1
        end if
        secs = real(dt, real64) / real(rate, real64)
        tg_rates(r) = real(n_tg, real64) / secs
      end do

      call ft_bench_compute_stats(pp_rates, n_reps, st_pp, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_bench_compute_stats(tg_rates, n_reps, st_tg, st)
      if (.not. ft_is_ok(st)) call fail_status(st)

      b_tok = ft_bytes_per_token(acct, n_pp + n_tg / 2)
      f_tok = ft_flops_per_token(acct, n_pp + n_tg / 2)

      if (use_par) then
        rows(1)%label = "par-dc"
        rows(2)%label = "par-dc"
      else if (use_opt) then
        rows(1)%label = "opt-single"
        rows(2)%label = "opt-single"
      else
        rows(1)%label = "ref-single"
        rows(2)%label = "ref-single"
      end if
      rows(1)%parity_status    = "not checked"
      rows(2)%parity_status    = "not checked"
      rows(1)%test_name        = trim(pp_name)
      rows(1)%n_reps           = n_reps
      rows(1)%warmup_reps      = 1
      rows(1)%mean_tok_s       = st_pp%mean_tok_s
      rows(1)%stdev_tok_s      = st_pp%stdev_tok_s
      rows(1)%achieved_gb_s    = st_pp%mean_tok_s * real(b_tok, real64) / 1.0e9_real64
      rows(1)%bw_fraction      = rows(1)%achieved_gb_s / stream_res%best_gb_s
      rows(1)%intensity_flop_b = real(f_tok, real64) / real(b_tok, real64)

      rows(2)%test_name        = trim(tg_name)
      rows(2)%n_reps           = n_reps
      rows(2)%warmup_reps      = 1
      rows(2)%mean_tok_s       = st_tg%mean_tok_s
      rows(2)%stdev_tok_s      = st_tg%stdev_tok_s
      rows(2)%achieved_gb_s    = st_tg%mean_tok_s * real(b_tok, real64) / 1.0e9_real64
      rows(2)%bw_fraction      = rows(2)%achieved_gb_s / stream_res%best_gb_s
      rows(2)%intensity_flop_b = real(f_tok, real64) / real(b_tok, real64)

      call ft_bench_print_table(rows, 2, stream_res, output_unit, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_kv_cache_free(kv)
    end if

    deallocate (prompt_ids, pp_rates, tg_rates)
    call ft_workspace_free(ws)
    call ft_model_free(model)
  end subroutine run_bench_cmd

  subroutine run_ppl_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, stride_n, kv_type, ios
    logical :: use_opt, use_par, use_det, from_file
    character(len=:), allocatable :: a, v, model_path, text_arg, file_path, text_buf, mode_desc
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_ppl_result_t) :: res
    type(ft_status_t) :: st
    character(len=:), allocatable :: lora_path
    real(real32), allocatable :: lora_scale
    integer(int32), allocatable :: ids(:)

    ctx_cap = 2048
    stride_n = 0
    kv_type = FT_KV_F32
    use_opt = .false.; use_par = .true.; use_det = .false.; from_file = .false.
    allocate (character(len=0) :: file_path, model_path, text_buf)

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--file") then
        if (idx + 1 > total_args) call fail_usage("--file requires a path", "ppl")
        call get_arg_alloc(idx + 1, file_path)
        from_file = .true.; idx = idx + 2
      else if (lora_option(a, idx, total_args, "ppl", lora_path, lora_scale)) then
        continue
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "ppl")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 2 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 2..1048576", "ppl")
        idx = idx + 2
      else if (a == "--stride") then
        if (idx + 1 > total_args) call fail_usage("--stride requires a value", "ppl")
        call get_arg_alloc(idx + 1, v)
        stride_n = 0
        call read_number(v, stride_n, ios)
        if (ios /= 0 .or. stride_n < 1) call fail_usage("--stride must be >= 1", "ppl")
        idx = idx + 2
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "ppl")
        exit
      end if
    end do

    if (from_file) then
      call take_model(idx, total_args, 0, "ppl", model_path)
      call read_entire_file(file_path, text_buf, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (.not. ft_utf8_valid(text_buf)) call fail_usage("the file is not valid UTF-8", "ppl")
    else
      call take_model(idx, total_args, 1, "ppl", model_path)
      call take_text(idx, "ppl", text_arg)
      text_buf = text_arg
    end if

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call attach_lora(model, "ppl", lora_path, lora_scale)
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_tokenizer_encode(model%tok, text_buf, model%tok%add_bos_default, .false., ids, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (stride_n > 0) then
      call ft_eval_perplexity(model, kv, ws, ids, int(len(text_buf), int64), res, st, &
                              stride=stride_n, use_opt=use_opt, use_par=use_par, deterministic=use_det)
    else
      call ft_eval_perplexity(model, kv, ws, ids, int(len(text_buf), int64), res, st, &
                              use_opt=use_opt, use_par=use_par, deterministic=use_det)
    end if
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (use_par) then
      mode_desc = "par-dc"
    else if (use_opt) then
      mode_desc = "opt"
    else
      mode_desc = "ref"
    end if
    if (kv_type == FT_KV_F16) then
      mode_desc = mode_desc // "+kv-f16"
    else if (kv_type == FT_KV_Q8_0) then
      mode_desc = mode_desc // "+kv-q8"
    end if
    if (use_det) mode_desc = mode_desc // "+det"

    call ft_print_ppl_report(model%hp%name, mode_desc, res, output_unit)
    deallocate (ids)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_ppl_cmd

  subroutine run_lava_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: i
    logical :: svg, still
    character(:), allocatable :: arg

    svg = .false.
    still = .false.
    do i = 2, total_args
      call get_arg_alloc(i, arg)
      select case (arg)
      case ("--svg")
        svg = .true.
      case ("--still")
        still = .true.
      case ("--no-color")
        cycle
      case default
        call fail_usage("expected --svg, --still or --no-color", "lava")
      end select
    end do
    if (still .and. .not. svg) call fail_usage("--still requires --svg", "lava")
    if (svg) then
      call ft_lava_svg(output_unit, .not. still)
    else
      call ft_lava_terminal(output_unit, cli_color)
    end if
  end subroutine run_lava_cmd

  subroutine run_probs_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, top_k, ctx_cap, chat_mode, ios
    logical :: do_lens, use_opt, use_par, use_det, no_think, lava, still, plain_lava, json_mode
    character(len=:), allocatable :: a, v, model_path, prompt_text
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_prob_summary_t) :: summary
    type(ft_logit_lens_row_t), allocatable :: rows(:)
    type(ft_chat_msg_t) :: msgs(1)
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)

    top_k = 10
    ctx_cap = 2048
    chat_mode = -1
    do_lens = .false.; use_opt = .false.; use_par = .true.; use_det = .false.; no_think = .false.
    lava = .false.
    json_mode = .false.
    plain_lava = .false.
    still = .false.

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--top-k") then
        if (idx + 1 > total_args) call fail_usage("--top-k requires a value", "probs")
        call get_arg_alloc(idx + 1, v)
        top_k = 0
        call read_number(v, top_k, ios)
        if (ios /= 0 .or. top_k < 1) call fail_usage("--top-k must be >= 1", "probs")
        idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "probs")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 1 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 1..1048576", "probs")
        idx = idx + 2
      else if (a == "--plain") then
        plain_lava = .true.
        idx = idx + 1
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--lava") then
        lava = .true.
        idx = idx + 1
      else if (a == "--still") then
        still = .true.
        idx = idx + 1
      else if (a == "--logit-lens") then
        do_lens = .true.; idx = idx + 1
      else if (a == "--chat") then
        if (idx + 1 > total_args) call fail_usage("--chat requires auto|chatml|llama3", "probs")
        call get_arg_alloc(idx + 1, v)
        if (v == "auto") then
          chat_mode = FT_CHAT_AUTO
        else if (v == "chatml") then
          chat_mode = FT_CHAT_CHATML
        else if (v == "llama3") then
          chat_mode = FT_CHAT_LLAMA3
        else
          call fail_usage("--chat must be auto, chatml, or llama3", "probs")
        end if
        idx = idx + 2
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "probs")
        exit
      end if
    end do

    if (lava .and. json_mode) call fail_usage("--lava and --json cannot be combined", "probs")
    if (lava .and. do_lens) call fail_usage("--lava and --logit-lens cannot be combined", "probs")
    if ((still .or. plain_lava) .and. .not. lava) call fail_usage("--still and --plain require --lava", "probs")
    if (still .and. plain_lava) call fail_usage("choose either --plain or --still", "probs")
    call take_model(idx, total_args, 1, "probs", model_path)
    call take_text(idx, "probs", prompt_text)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (chat_mode >= 0) then
      if (chat_mode == FT_CHAT_AUTO) chat_mode = ft_chat_detect_template(model%tok)
      msgs(1)%role = "user"
      msgs(1)%content = prompt_text
      call ft_chat_format_tokens(model%tok, chat_mode, msgs, .true., ids, st, no_think=no_think)
    else
      call ft_tokenizer_encode(model%tok, prompt_text, model%tok%add_bos_default, .false., ids, st)
    end if
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (do_lens) then
      call ft_eval_logit_lens(model, kv, ws, ids, rows, summary, st, &
                              top_k=top_k, use_opt=use_opt, use_par=use_par, deterministic=use_det)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (json_mode) then
        call print_probs_json(model, prompt_text, size(ids), summary, rows)
      else
        call ft_print_probs_report(model%hp%name, model%tok, summary, output_unit)
        call ft_print_logit_lens_report(model%tok, rows, output_unit)
      end if
      deallocate (rows)
    else
      call ft_prefill_ref(model, kv, ws, ids, st, use_opt=use_opt, use_par=use_par, deterministic=use_det)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_eval_probs(ws%logits, model%hp%n_vocab, top_k, summary, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (json_mode) then
        call print_probs_json(model, prompt_text, size(ids), summary)
      else if (plain_lava) then
        call ft_lava_plain(output_unit, summary)
      else if (lava) then
        call ft_lava_svg(output_unit, .not. still, summary)
      else
        call ft_print_probs_report(model%hp%name, model%tok, summary, output_unit)
      end if
    end if

    deallocate (ids)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_probs_cmd

  subroutine run_embed_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, n_texts, t, j, d, ios
    logical, allocatable :: pool_mean ! absent when not chosen
    logical :: use_opt, use_par, use_det, json_mode, mean
    character(len=:), allocatable :: a, v, model_path, txt
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    integer, allocatable :: n_tokens(:)
    real(real32), allocatable :: emb(:), all_embs(:, :)

    ctx_cap = 2048
    use_opt = .false.; use_par = .true.; use_det = .false.
    json_mode = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--pooling") then
        if (idx + 1 > total_args) call fail_usage("--pooling requires last|mean", "embed")
        call get_arg_alloc(idx + 1, v)
        if (v == "mean") then
          pool_mean = .true.
        else if (v == "last") then
          pool_mean = .false.
        else
          call fail_usage("--pooling must be last or mean", "embed")
        end if
        idx = idx + 2
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "embed")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 1 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 1..1048576", "embed")
        idx = idx + 2
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "embed")
        exit
      end if
    end do

    call take_model(idx, total_args, max(1, total_args - idx), "embed", model_path)
    n_texts = total_args - idx + 1

    do t = 1, n_texts
      call get_arg_alloc(idx + t - 1, txt)
      call check_prompt_text(txt, "embed")
    end do

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    d = model%hp%n_embd
    allocate (all_embs(d, n_texts), n_tokens(n_texts))
    do t = 1, n_texts ! print nothing until every text is done
      call get_arg_alloc(idx + t - 1, txt)
      call ft_embed_tokens(model%tok, txt, ids, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_eval_embed(model, kv, ws, ids, emb, st, &
                         pool_mean=pool_mean, use_opt=use_opt, use_par=use_par, deterministic=use_det)
      if (.not. ft_is_ok(st)) call fail_status(st)
      all_embs(:, t) = emb
      n_tokens(t) = size(ids)
      deallocate (ids, emb)
    end do

    mean = model%hp%pooling == 1
    if (allocated(pool_mean)) mean = pool_mean
    if (json_mode) then
      write (output_unit, '(a,i0,a)', advance="no") '{"model":"' // ft_json_escape(trim(model%hp%name)) // &
        '","pooling":"' // trim(merge("mean", "last", mean)) // '","dim":', d, ',"embeddings":['
    else
      write (output_unit, '(a)') repeat("=", 78)
      write (output_unit, '(a)') "FORTRANSFORMER HIDDEN-STATE EMBEDDINGS (L2-NORMALIZED)"
      write (output_unit, '(a)') repeat("=", 78)
      write (output_unit, '(a,a,a,i0)') "  model          ", trim(model%hp%name), "   dim=", d
    end if
    do t = 1, n_texts
      call get_arg_alloc(idx + t - 1, txt)
      if (json_mode) then
        write (output_unit, '(a,i0,a)', advance="no") trim(merge(",", " ", t > 1)) // '{"text":"' // &
          ft_json_escape(txt) // '","tokens":', n_tokens(t), ',"embedding":['
        write (output_unit, '(*(es0.8e2,:,","))', advance="no") all_embs(:, t)
        write (output_unit, '(a)', advance="no") "]}"
      else
        write (output_unit, '(a,i0,a,i0,a,a)') "  [", t, "] tokens=", n_tokens(t), "  text: ", ft_terminal_text(txt)
        write (output_unit, '(a,6(f8.4,1x))') "      first6: ", all_embs(1:min(6, d), t)
      end if
    end do

    if (json_mode) then
      write (output_unit, '(a)') "]}"
    else if (n_texts >= 2) then
      write (output_unit, '(a)') repeat("-", 78)
      write (output_unit, '(a)') "  PAIRWISE COSINE SIMILARITY"
      do t = 1, n_texts
        write (output_unit, '(a,i2,a)', advance='no') "  [", t, "]"
        do j = 1, n_texts
          write (output_unit, '(2x,f7.4)', advance='no') &
            ft_cosine_sim_f32(all_embs(:, t), all_embs(:, j), d)
        end do
        write (output_unit, '(a)') ""
      end do
    end if
    if (.not. json_mode) write (output_unit, '(a)') repeat("=", 78)

    deallocate (all_embs)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_embed_cmd

  subroutine run_diff_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, kv_type, ios
    logical :: use_opt, use_par, use_det
    character(len=:), allocatable :: a, v, path_a, path_b, prompt_text
    type(ft_model_t) :: ma, mb
    type(ft_kv_cache_t) :: kva, kvb
    type(ft_workspace_t) :: wsa, wsb
    type(ft_diff_result_t) :: dres
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids_a(:), ids_b(:)
    integer(int64) :: c0, c1, crate
    real(real64) :: ta, tb

    ctx_cap = 2048
    kv_type = FT_KV_F32
    use_opt = .false.; use_par = .true.; use_det = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "diff")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 1 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 1..1048576", "diff")
        idx = idx + 2
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "diff")
        exit
      end if
    end do

    if (idx + 2 /= total_args) &
      call fail_usage("diff expects <modelA.gguf> <modelB.gguf> <prompt>" // misplaced(idx, total_args, "diff"), "diff")
    call get_arg_alloc(idx, path_a)
    call get_arg_alloc(idx + 1, path_b)
    idx = idx + 2
    call take_text(idx, "diff", prompt_text)

    call ft_model_load(path_a, ma, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_model_load(path_b, mb, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (ma%hp%n_vocab /= mb%hp%n_vocab) then
      write (error_unit, '(a)') "error: models have different vocab sizes; cannot diff logits"
      stop 1
    end if

    call ft_tokenizer_encode(ma%tok, prompt_text, ma%tok%add_bos_default, .false., ids_a, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_tokenizer_encode(mb%tok, prompt_text, mb%tok%add_bos_default, .false., ids_b, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (size(ids_a) /= size(ids_b)) then
      write (error_unit, '(a)') "error: tokenizers produced different token counts for prompt"
      stop 1
    else if (any(ids_a /= ids_b)) then
      write (error_unit, '(a)') "error: tokenizers produced different token IDs for prompt"
      stop 1
    end if

    call ft_model_cache_init(ma, kva, min(ctx_cap, ma%hp%n_ctx), st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(wsa, ma%hp, st, min(ctx_cap, ma%hp%n_ctx))
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_model_cache_init(mb, kvb, min(ctx_cap, mb%hp%n_ctx), st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(wsb, mb%hp, st, min(ctx_cap, mb%hp%n_ctx))
    if (.not. ft_is_ok(st)) call fail_status(st)

    call system_clock(c0, crate)
    call ft_prefill_ref(ma, kva, wsa, ids_a, st, use_opt=use_opt, use_par=use_par, deterministic=use_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call system_clock(c1)
    ta = 0.0_real64
    if (crate > 0_int64 .and. c1 > c0) ta = real(c1 - c0, real64) / real(crate, real64)

    call system_clock(c0)
    call ft_prefill_ref(mb, kvb, wsb, ids_b, st, use_opt=use_opt, use_par=use_par, deterministic=use_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call system_clock(c1)
    tb = 0.0_real64
    if (crate > 0_int64 .and. c1 > c0) tb = real(c1 - c0, real64) / real(crate, real64)

    call ft_eval_diff_logits(wsa%logits, wsb%logits, ma%hp%n_vocab, ta, tb, dres, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_print_diff_report(path_a, path_b, ma%tok, dres, output_unit)

    deallocate (ids_a, ids_b)
    call ft_workspace_free(wsa); call ft_workspace_free(wsb)
    call ft_kv_cache_free(kva); call ft_kv_cache_free(kvb)
    call ft_model_free(ma); call ft_model_free(mb)
  end subroutine run_diff_cmd

  subroutine run_attn_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, layer_idx, head_idx, ctx_cap, kv_type, ios
    logical :: use_opt, use_par, use_det
    character(len=:), allocatable :: a, v, model_path, prompt_text
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)
    real(real32), allocatable :: attn_mat(:, :)

    layer_idx = 0
    head_idx = 0
    ctx_cap = 2048
    kv_type = FT_KV_F32
    use_opt = .false.; use_par = .true.; use_det = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--layer") then
        if (idx + 1 > total_args) call fail_usage("--layer requires a value", "attn")
        call get_arg_alloc(idx + 1, v)
        layer_idx = 0
        call read_number(v, layer_idx, ios)
        if (ios /= 0 .or. layer_idx < 1) call fail_usage("--layer must be >= 1", "attn")
        idx = idx + 2
      else if (a == "--head") then
        if (idx + 1 > total_args) call fail_usage("--head requires a value", "attn")
        call get_arg_alloc(idx + 1, v)
        head_idx = -1
        call read_number(v, head_idx, ios)
        if (ios /= 0 .or. head_idx < 0) call fail_usage("--head must be >= 0", "attn")
        idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "attn")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 1 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 1..1048576", "attn")
        idx = idx + 2
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "attn")
        exit
      end if
    end do

    call take_model(idx, total_args, 1, "attn", model_path)
    call take_text(idx, "attn", prompt_text)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (layer_idx == 0) layer_idx = model%hp%n_layers
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_tokenizer_encode(model%tok, prompt_text, model%tok%add_bos_default, .false., ids, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_eval_attn_map(model, kv, ws, ids, layer_idx, head_idx, attn_mat, st, &
                          use_opt=use_opt, use_par=use_par, deterministic=use_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_print_attn_map_report(model%hp%name, model%tok, ids, layer_idx, head_idx, attn_mat, output_unit)

    deallocate (ids, attn_mat)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_attn_cmd

  subroutine run_agent_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, max_steps, max_step_tok, ctx_cap, chat_fmt, kv_type, ios
    integer(int64) :: seed
    logical :: use_opt, use_par, use_det, no_think, json_mode, has_receipt, path_given, file_exists
    character(len=:), allocatable :: a, v, model_path, goal_text, receipt_path
    character(len=64) :: model_sha
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_context_t) :: ctx
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_agent_result_t) :: ares
    type(ft_run_receipt_t), allocatable :: run_rec
    type(ft_status_t) :: st

    max_steps = 5
    max_step_tok = 192
    ctx_cap = 2048
    chat_fmt = FT_CHAT_AUTO
    kv_type = FT_KV_F32
    seed = 42_int64
    use_opt = .false.; use_par = .true.; use_det = .false.
    no_think = .false.; json_mode = .false.; has_receipt = .false.; path_given = .false.
    receipt_path = ""
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--max-steps") then
        if (idx + 1 > total_args) call fail_usage("--max-steps requires a value", "agent")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, max_steps, ios)
        if (ios /= 0 .or. max_steps < 1) call fail_usage("--max-steps must be a whole number, at least 1", "agent")
        idx = idx + 2
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "agent")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, max_step_tok, ios)
        if (ios /= 0 .or. max_step_tok < 1) call fail_usage("--max-tokens must be a whole number, at least 1", "agent")
        idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "agent")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64) call fail_usage("--ctx must be a whole number, at least 64", "agent")
        idx = idx + 2
      else if (a == "--temp") then
        if (idx + 1 > total_args) call fail_usage("--temp requires a value", "agent")
        call get_arg_alloc(idx + 1, v)
        sp%temperature = -1.0_real32
        call read_number(v, sp%temperature, ios)
        if (ios /= 0) call fail_usage("--temp must be a finite number >= 0", "agent")
        if (.not. ieee_is_finite(sp%temperature) .or. sp%temperature < 0.0_real32) &
          call fail_usage("--temp must be a finite number >= 0", "agent")
        idx = idx + 2
      else if (a == "--seed") then
        if (idx + 1 > total_args) call fail_usage("--seed requires an integer", "agent")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, seed, ios)
        if (ios /= 0) call fail_usage("--seed must be an integer", "agent")
        idx = idx + 2
      else if (a == "--chat") then
        if (idx + 1 > total_args) call fail_usage("--chat requires auto|chatml|llama3", "agent")
        call get_arg_alloc(idx + 1, v)
        if (v == "auto") then
          chat_fmt = FT_CHAT_AUTO
        else if (v == "chatml") then
          chat_fmt = FT_CHAT_CHATML
        else if (v == "llama3") then
          chat_fmt = FT_CHAT_LLAMA3
        else
          call fail_usage("--chat must be auto, chatml, or llama3", "agent")
        end if
        idx = idx + 2
      else if (a == "--receipt") then
        if (idx + 1 > total_args) call fail_usage("--receipt requires a file path", "agent")
        call get_arg_alloc(idx + 1, receipt_path)
        has_receipt = .true.; idx = idx + 2
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        path_given = .true.
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--quiet") then
        quiet_progress = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "agent")
        exit
      end if
    end do

    call take_model(idx, total_args, 1, "agent", model_path)
    call take_text(idx, "agent", goal_text)
    if (has_receipt) then
      if (sp%temperature > 0.0_real32) &
        call fail_usage("--receipt on agent requires greedy decoding (--temp 0)", "agent")
      if (.not. path_given) use_par = .false.
      inquire (file=receipt_path, exist=file_exists)
      if (file_exists) call fail_usage("the receipt file already exists", "agent")
    end if

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (has_receipt .and. model%hp%n_shards > 1) &
      call fail_usage("--receipt needs a single-file model", "agent")
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_context_init(ctx)
    call ft_rng_seed(rng, seed)
    if (has_receipt) then
      call ft_sha256_file(model_path, model_sha, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      allocate (run_rec)
      call ft_run_receipt_init(run_rec, FT_RUN_KIND_AGENT, model_sha, seed, kv_type, &
                               use_opt, use_par, use_det, .true., st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_agent_run(model, kv, ws, ctx, goal_text, max_steps, max_step_tok, sp, rng, &
                        ares, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                        use_opt=use_opt, use_par=use_par, deterministic=use_det, &
                        run_receipt=run_rec, receipt_role="agent", receipt_round=0, receipt_seed=seed)
    else
      call ft_agent_run(model, kv, ws, ctx, goal_text, max_steps, max_step_tok, sp, rng, &
                        ares, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                        use_opt=use_opt, use_par=use_par, deterministic=use_det)
    end if
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (has_receipt) then
      call ft_run_receipt_write(receipt_path, run_rec, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if

    if (json_mode) then
      write (output_unit, '(a)') ft_agent_format_json(model%hp%name, goal_text, ares)
    else
      call ft_print_agent_report(model%hp%name, ares, output_unit)
    end if

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_agent_cmd

  subroutine run_eval_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, max_tok, kv_type, ios, u, p1, p2, p3, n_c
    logical :: use_opt, use_par, no_think, has_suite
    character(len=:), allocatable :: a, v, model_path, suite_path, line_s
    character(len=1024) :: raw_line
    type(ft_eval_case_t), allocatable :: cases(:), tmp_c(:)

    ctx_cap = 2048
    max_tok = 128
    kv_type = FT_KV_F32
    use_opt = .false.; use_par = .true.; no_think = .false.; has_suite = .false.
    allocate (character(len=0) :: suite_path)

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--suite") then
        if (idx + 1 > total_args) call fail_usage("--suite requires a TSV file path", "eval")
        call get_arg_alloc(idx + 1, suite_path)
        has_suite = .true.; idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "eval")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 64..1048576", "eval")
        idx = idx + 2
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "eval")
        call get_arg_alloc(idx + 1, v)
        max_tok = 0
        call read_number(v, max_tok, ios)
        if (ios /= 0 .or. max_tok < 1 .or. max_tok > 1048576) call fail_usage("--max-tokens must be in 1..1048576", "eval")
        idx = idx + 2
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "eval")
        exit
      end if
    end do

    call take_model(idx, total_args, 0, "eval", model_path)

    if (has_suite) then
      open (newunit=u, file=suite_path, status="old", action="read", iostat=ios)
      if (ios /= 0) then
        write (error_unit, '(a,a)') "error: cannot open suite file: ", suite_path
        stop 1
      end if
      n_c = 0
      allocate (cases(0))
      do
        read (u, '(a)', iostat=ios) raw_line
        if (ios /= 0) exit
        line_s = trim(raw_line)
        do while (len(line_s) > 0)
          if (line_s(len(line_s):len(line_s)) == char(13)) then
            line_s = trim(line_s(1:len(line_s) - 1))
          else
            exit
          end if
        end do
        if (len(line_s) == 0) cycle
        if (line_s(1:1) == "#") cycle
        p1 = index(line_s, char(9))
        if (p1 <= 1) cycle
        p2 = index(line_s(p1 + 1:), char(9))
        if (p2 <= 1) cycle
        p2 = p1 + p2
        p3 = index(line_s(p2 + 1:), char(9))
        allocate (tmp_c(n_c + 1))
        if (n_c > 0) tmp_c(1:n_c) = cases(1:n_c)
        tmp_c(n_c + 1)%id = line_s(1:p1 - 1)
        tmp_c(n_c + 1)%prompt = line_s(p1 + 1:p2 - 1)
        if (p3 > 0) then
          p3 = p2 + p3
          tmp_c(n_c + 1)%expected = line_s(p2 + 1:p3 - 1)
          tmp_c(n_c + 1)%use_agent = (trim(line_s(p3 + 1:)) == "agent")
        else
          tmp_c(n_c + 1)%expected = line_s(p2 + 1:)
          tmp_c(n_c + 1)%use_agent = .false.
        end if
        call move_alloc(tmp_c, cases)
        n_c = n_c + 1
      end do
      close (u)
      if (n_c == 0) then
        write (error_unit, '(a)') "error: no valid TSV cases found in suite file"
        stop 1
      end if
    else
      allocate (cases(4))
      cases(1)%id = "fact_capital";   cases(1)%prompt = "What is the capital of France? Answer in one word."
      cases(1)%expected = "paris";    cases(1)%use_agent = .false.
      cases(2)%id = "fact_fortran";   cases(2)%prompt = "Which company originally created Fortran in the 1950s?"
      cases(2)%expected = "ibm";      cases(2)%use_agent = .false.
      cases(3)%id = "agent_pythag"
      cases(3)%prompt = "Use the calculator tool to compute sqrt(1957^2 + 2026^2) and state the number."
      cases(3)%expected = "2816.8";   cases(3)%use_agent = .true.
      cases(4)%id = "agent_tokcnt"
      cases(4)%prompt = "Use the token_count tool on 'Hello Fortran 2018' and report the token count."
      cases(4)%expected = "token";    cases(4)%use_agent = .true.
    end if

    call run_eval_helper(model_path, cases, ctx_cap, max_tok, kv_type, no_think, use_opt, use_par)
    deallocate (cases)
  end subroutine run_eval_cmd

  subroutine run_eval_helper(model_path, cases, ctx_req, max_tok, kv_type, no_think, use_opt, use_par)
    character(len=*), intent(in) :: model_path
    type(ft_eval_case_t), intent(in) :: cases(:)
    integer, intent(in) :: ctx_req, max_tok, kv_type
    logical, intent(in) :: no_think, use_opt, use_par
    integer :: ctx_cap
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_eval_suite_result_t) :: sres
    type(ft_status_t) :: st

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_req, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    sp = ft_sampler_default()
    sp%temperature = 0.0_real32
    call ft_rng_seed(rng, 42_int64)
    call ft_eval_run_suite(model, kv, ws, cases, max_tok, sp, rng, sres, st, &
                           no_think=no_think, use_opt=use_opt, use_par=use_par)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_print_eval_suite_report(model%hp%name, cases, sres, output_unit)

    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
  end subroutine run_eval_helper

  subroutine run_team_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, max_rounds, max_steps, max_step_tok, ctx_cap, kv_type, chat_fmt, kv_pool_blocks, ios
    integer(int64) :: seed
    logical :: use_opt, use_par, use_det, no_think, json_mode, has_trace, has_receipt, path_given, file_exists
    character(len=:), allocatable :: a, v, model_path, goal_text, trace_path, receipt_path
    type(ft_sampler_params_t) :: sp

    max_rounds = 2; max_steps = 4; max_step_tok = 160; ctx_cap = 2048
    kv_type = FT_KV_F32; chat_fmt = FT_CHAT_AUTO; kv_pool_blocks = 0; seed = 42_int64
    use_opt = .false.; use_par = .true.; use_det = .false.
    no_think = .false.; json_mode = .false.; has_trace = .false.; has_receipt = .false.; path_given = .false.
    allocate (character(len=0) :: trace_path)
    allocate (character(len=0) :: receipt_path)
    sp = ft_sampler_default()
    sp%temperature = 0.0_real32

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--max-rounds") then
        if (idx + 1 > total_args) call fail_usage("--max-rounds requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, max_rounds, ios)
        if (ios /= 0 .or. max_rounds < 1) call fail_usage("--max-rounds must be a whole number, at least 1", "team")
        idx = idx + 2
      else if (a == "--max-steps") then
        if (idx + 1 > total_args) call fail_usage("--max-steps requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, max_steps, ios)
        if (ios /= 0 .or. max_steps < 1) call fail_usage("--max-steps must be a whole number, at least 1", "team")
        idx = idx + 2
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, max_step_tok, ios)
        if (ios /= 0 .or. max_step_tok < 1) call fail_usage("--max-tokens must be a whole number, at least 1", "team")
        idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64) call fail_usage("--ctx must be a whole number, at least 64", "team")
        idx = idx + 2
      else if (a == "--temp") then
        if (idx + 1 > total_args) call fail_usage("--temp requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        sp%temperature = -1.0_real32
        call read_number(v, sp%temperature, ios)
        if (ios /= 0) call fail_usage("--temp must be a finite number >= 0", "team")
        if (.not. ieee_is_finite(sp%temperature) .or. sp%temperature < 0.0_real32) &
          call fail_usage("--temp must be a finite number >= 0", "team")
        idx = idx + 2
      else if (a == "--seed") then
        if (idx + 1 > total_args) call fail_usage("--seed requires an integer", "team")
        call get_arg_alloc(idx + 1, v)
        call read_number(v, seed, ios)
        if (ios /= 0) call fail_usage("--seed must be an integer", "team")
        idx = idx + 2
      else if (a == "--receipt") then
        if (idx + 1 > total_args) call fail_usage("--receipt requires a file path", "team")
        call get_arg_alloc(idx + 1, receipt_path)
        has_receipt = .true.; idx = idx + 2
      else if (a == "--save-trace") then
        if (idx + 1 > total_args) call fail_usage("--save-trace requires a file path", "team")
        call get_arg_alloc(idx + 1, trace_path)
        has_trace = .true.; idx = idx + 2
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (a == "--kv-pool") then
        if (idx + 1 > total_args) call fail_usage("--kv-pool requires a value", "team")
        call get_arg_alloc(idx + 1, v)
        kv_pool_blocks = -1
        call read_number(v, kv_pool_blocks, ios)
        if (ios /= 0 .or. kv_pool_blocks < 0 .or. kv_pool_blocks > 4096) &
          call fail_usage("--kv-pool must be in 0..4096", "team")
        idx = idx + 2
      else if (path_option(a, idx, use_opt, use_par)) then
        path_given = .true.
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--quiet") then
        quiet_progress = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "team")
        exit
      end if
    end do

    call take_model(idx, total_args, 1, "team", model_path)
    call take_text(idx, "team", goal_text)
    if (has_receipt) then
      if (sp%temperature > 0.0_real32) &
        call fail_usage("--receipt on team requires greedy decoding (--temp 0)", "team")
      if (.not. path_given) use_par = .false.
      inquire (file=receipt_path, exist=file_exists)
      if (file_exists) call fail_usage("the receipt file already exists", "team")
    end if
    call run_team_helper(model_path, goal_text, max_rounds, max_steps, max_step_tok, &
                         ctx_cap, kv_type, chat_fmt, kv_pool_blocks, seed, sp, no_think, use_opt, use_par, &
                         use_det, json_mode, has_trace, trace_path, has_receipt, receipt_path)
  end subroutine run_team_cmd

  subroutine run_team_helper(model_path, goal_text, max_rounds, max_steps, max_step_tok, &
                             ctx_req, kv_type, chat_fmt, kv_pool_blocks, seed, sp, no_think, use_opt, use_par, &
                             use_det, json_mode, has_trace, trace_path, has_receipt, receipt_path)
    character(len=*), intent(in) :: model_path, goal_text, trace_path, receipt_path
    integer, intent(in) :: max_rounds, max_steps, max_step_tok, ctx_req, kv_type, chat_fmt, kv_pool_blocks
    integer(int64), intent(in) :: seed
    type(ft_sampler_params_t), intent(in) :: sp
    logical, intent(in) :: no_think, use_opt, use_par, use_det, json_mode, has_trace, has_receipt
    integer :: ctx_cap
    character(len=64) :: model_sha, pool_model_sha, pool_sid
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: kv_pool
    type(ft_workspace_t) :: ws
    type(ft_rng_t) :: rng
    type(ft_team_result_t) :: tres
    type(ft_run_receipt_t), allocatable :: run_rec
    type(ft_status_t) :: st

    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_req, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (has_receipt) then
      if (model%hp%n_shards > 1) call fail_usage("--receipt needs a single-file model", "team")
      call ft_sha256_file(model_path, model_sha, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if
    if (kv_pool_blocks > 0) then
      if (model%hp%n_shards > 1) then
        call ft_sha256_string(model_path, pool_model_sha)
      else if (has_receipt) then
        pool_model_sha = model_sha
      else
        call ft_sha256_file(model_path, pool_model_sha, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
      end if
      call ft_kv_pool_state_key(pool_model_sha, ft_lora_state_id(model, pool_model_sha), &
                                model%hp%yarn_scale, model%hp%yarn_orig_ctx, kv_type, pool_sid)
      call ft_kv_pool_init(kv_pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                           kv_type, FT_KV_POOL_DEFAULT_BLOCK, kv_pool_blocks, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if

    call ft_rng_seed(rng, seed)
    if (has_receipt) then
      allocate (run_rec)
      call ft_run_receipt_init(run_rec, FT_RUN_KIND_TEAM, model_sha, seed, kv_type, &
                               use_opt, use_par, use_det, .true., st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (kv_pool_blocks > 0) then
        call ft_team_run(model, kv, ws, goal_text, max_rounds, max_steps, max_step_tok, &
                         sp, rng, tres, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                         use_opt=use_opt, use_par=use_par, deterministic=use_det, &
                         run_receipt=run_rec, receipt_seed=seed, &
                         kv_pool=kv_pool, pool_state_id=pool_sid)
      else
        call ft_team_run(model, kv, ws, goal_text, max_rounds, max_steps, max_step_tok, &
                         sp, rng, tres, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                         use_opt=use_opt, use_par=use_par, deterministic=use_det, &
                         run_receipt=run_rec, receipt_seed=seed)
      end if
    else if (kv_pool_blocks > 0) then
      call ft_team_run(model, kv, ws, goal_text, max_rounds, max_steps, max_step_tok, &
                       sp, rng, tres, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                       use_opt=use_opt, use_par=use_par, deterministic=use_det, &
                       kv_pool=kv_pool, pool_state_id=pool_sid)
    else
      call ft_team_run(model, kv, ws, goal_text, max_rounds, max_steps, max_step_tok, &
                       sp, rng, tres, st, chat_fmt=chat_fmt, no_think=no_think, on_progress=show_progress, &
                       use_opt=use_opt, use_par=use_par, deterministic=use_det)
    end if
    if (.not. ft_is_ok(st)) call fail_status(st)

    if (has_receipt) then
      call ft_run_receipt_write(receipt_path, run_rec, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if

    if (has_trace) then
      call ft_team_save_trace_md(trace_path, model%hp%name, tres, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
    end if
    if (json_mode) then
      write (output_unit, '(a)') ft_team_format_json(model%hp%name, goal_text, tres)
    else
      call ft_print_team_report(model%hp%name, tres, output_unit)
    end if

    if (kv_pool_blocks > 0) call ft_kv_pool_free(kv_pool)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
    deallocate (model)
  end subroutine run_team_helper

  subroutine run_mcp_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, kv_type, kv_pool_blocks, ios
    character(len=:), allocatable :: a, v, model_path
    type(ft_mcp_server_t) :: srv

    ctx_cap = 2048; kv_type = FT_KV_F32; kv_pool_blocks = 0
    srv%has_model = .false.; srv%use_opt = .false.; srv%use_par = .true.
    srv%no_think = .true.; srv%max_tokens = 128

    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "mcp")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 64..1048576", "mcp")
        idx = idx + 2
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "mcp")
        call get_arg_alloc(idx + 1, v)
        srv%max_tokens = 0
        call read_number(v, srv%max_tokens, ios)
        if (ios /= 0 .or. srv%max_tokens < 1 .or. srv%max_tokens > 1048576) &
          call fail_usage("--max-tokens must be in 1..1048576", "mcp")
        idx = idx + 2
      else if (a == "--allow-files") then
        srv%allow_files = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (a == "--kv-pool") then
        if (idx + 1 > total_args) call fail_usage("--kv-pool requires a value", "mcp")
        call get_arg_alloc(idx + 1, v)
        kv_pool_blocks = -1
        call read_number(v, kv_pool_blocks, ios)
        if (ios /= 0 .or. kv_pool_blocks < 0 .or. kv_pool_blocks > 4096) &
          call fail_usage("--kv-pool must be in 0..4096", "mcp")
        idx = idx + 2
      else if (path_option(a, idx, srv%use_opt, srv%use_par)) then
        continue
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "mcp")
        exit
      end if
    end do

    if (idx < total_args) call fail_usage("mcp accepts at most one [model.gguf]", "mcp")
    if (idx == total_args) then
      call get_arg_alloc(idx, model_path)
      srv%has_model = .true.
      call run_mcp_with_model(model_path, ctx_cap, kv_type, kv_pool_blocks, srv)
    else
      call ft_mcp_serve_stdio(srv)
    end if
  end subroutine run_mcp_cmd

  subroutine run_mcp_with_model(model_path, ctx_req, kv_type, kv_pool_blocks, srv)
    character(len=*), intent(in) :: model_path
    integer, intent(in) :: ctx_req, kv_type, kv_pool_blocks
    type(ft_mcp_server_t), intent(in) :: srv
    integer :: ctx_cap
    character(len=64) :: pool_model_sha, pool_sid
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_kv_pool_t) :: kv_pool
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st

    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_req, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (kv_pool_blocks > 0) then
      if (model%hp%n_shards > 1) then
        call ft_sha256_string(model_path, pool_model_sha)
      else
        call ft_sha256_file(model_path, pool_model_sha, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
      end if
      call ft_kv_pool_state_key(pool_model_sha, ft_lora_state_id(model, pool_model_sha), &
                                model%hp%yarn_scale, model%hp%yarn_orig_ctx, kv_type, pool_sid)
      call ft_kv_pool_init(kv_pool, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                           kv_type, FT_KV_POOL_DEFAULT_BLOCK, kv_pool_blocks, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call ft_mcp_serve_stdio(srv, model, kv, ws, kv_pool=kv_pool, pool_state_id=pool_sid)
      call ft_kv_pool_free(kv_pool)
    else
      call ft_mcp_serve_stdio(srv, model, kv, ws)
    end if
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
    deallocate (model)
  end subroutine run_mcp_with_model

  subroutine run_graph_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, i, hops, n_matched, ios, l_p
    logical :: has_q, json_mode, imports, calls
    character(len=:), allocatable :: a, v, q_str, ctx_out
    type(ft_kg_t) :: kg
    type(ft_status_t) :: st

    hops = 2; has_q = .false.; json_mode = .false.; imports = .false.; calls = .false.
    allocate (character(len=0) :: q_str)
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--imports") then
        imports = .true.; idx = idx + 1
      else if (a == "--calls") then
        calls = .true.; idx = idx + 1
      else if (a == "--hops") then
        if (idx + 1 > total_args) call fail_usage("--hops requires a value", "graph")
        call get_arg_alloc(idx + 1, v)
        hops = 0
        call read_number(v, hops, ios)
        if (ios /= 0 .or. hops < 1 .or. hops > 16) call fail_usage("--hops must be in 1..16", "graph")
        idx = idx + 2
      else if (a == "--query") then
        if (idx + 1 > total_args) call fail_usage("--query requires a value", "graph")
        call get_arg_alloc(idx + 1, q_str)
        has_q = .true.; idx = idx + 2
      else if (a == "--json") then
        json_mode = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "graph")
        exit
      end if
    end do
    if (idx > total_args) call fail_usage("graph expects at least one .f90 or .tsv input", "graph")

    call ft_kg_init(kg)
    do i = idx, total_args
      call get_arg_alloc(i, a)
      l_p = len_trim(a)
      if (l_p >= 4 .and. (a(max(1, l_p - 3):l_p) == ".tsv" .or. a(max(1, l_p - 3):l_p) == ".TSV")) then
        call ft_kg_load_tsv(kg, a, st)
      else
        call ft_kg_index_fortran_file(kg, a, st, imports=imports, calls=calls)
      end if
      if (.not. ft_is_ok(st)) call fail_status(st)
    end do
    call ft_kg_build_csr(kg)

    n_matched = 0
    if (has_q) then
      call ft_kg_query_context(kg, q_str, hops, 4096, ctx_out, n_matched)
    end if
    if (has_q .and. n_matched == 0) write (error_unit, '(a)') "no name in these files matches '" // &
      ft_terminal_text(q_str) // "'"
    if (json_mode) then
      write (output_unit, '(a)') ft_kg_format_json(kg, q_str, n_matched)
    else
      call ft_kg_print_summary(kg, output_unit)
      if (has_q) write (output_unit, '(a)') ctx_out
    end if
    call ft_kg_free(kg)
  end subroutine run_graph_cmd

  subroutine run_a2a_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, kv_type, ios
    logical :: card_only, use_par
    character(len=:), allocatable :: a, v, model_path
    type(ft_gguf_info_t) :: info
    type(ft_status_t) :: st
    character(len=:), allocatable :: mname, arch
    logical :: f1, f2, use_opt, allow_files

    allow_files = .false.
    card_only = .true.; use_par = .true.; use_opt = .false.; ctx_cap = 2048; kv_type = FT_KV_F32
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--card") then
        card_only = .true.; idx = idx + 1
      else if (a == "--serve") then
        card_only = .false.; idx = idx + 1
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "a2a")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 64..1048576", "a2a")
        idx = idx + 2
      else if (a == "--allow-files") then
        allow_files = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "a2a")
        exit
      end if
    end do
    if (idx < total_args) call fail_usage("a2a accepts at most one [model.gguf]", "a2a")

    if (card_only) then
      if (idx <= total_args) then
        call get_arg_alloc(idx, model_path)
        call ft_gguf_inspect(model_path, info, st)
        if (.not. ft_is_ok(st)) call fail_status(st)
        call ft_gguf_get_string(info, "general.name", mname, f1)
        if (.not. f1) mname = model_path
        call ft_gguf_get_string(info, "general.architecture", arch, f2)
        if (.not. f2) arch = "unknown"
        write (output_unit, '(a)') ft_a2a_agent_card_json(mname, arch)
        call ft_gguf_free(info)
      else
        write (output_unit, '(a)') ft_a2a_agent_card_json()
      end if
    else
      if (idx <= total_args) then
        call get_arg_alloc(idx, model_path)
        call run_a2a_with_model(model_path, ctx_cap, kv_type, use_opt, use_par, allow_files)
      else
        call ft_a2a_serve_stdio(.false., use_par, use_opt=use_opt)
      end if
    end if
  end subroutine run_a2a_cmd

  subroutine run_a2a_with_model(model_path, ctx_req, kv_type, use_opt, use_par, allow_files)
    character(len=*), intent(in) :: model_path
    integer, intent(in) :: ctx_req, kv_type
    logical, intent(in) :: use_opt, use_par, allow_files
    integer :: ctx_cap
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st

    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_req, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_a2a_serve_stdio(.true., use_par, model, kv, ws, use_opt=use_opt, allow_files=allow_files)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
    deallocate (model)
  end subroutine run_a2a_with_model

  subroutine run_pi_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, max_tok, kv_type, ios
    logical :: no_think, use_opt, use_par
    character(len=:), allocatable :: a, v, model_path

    ctx_cap = 2048; max_tok = 160; kv_type = FT_KV_F32
    no_think = .false.; use_opt = .false.; use_par = .true.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "pi")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 64 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 64..1048576", "pi")
        idx = idx + 2
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call fail_usage("--max-tokens requires a value", "pi")
        call get_arg_alloc(idx + 1, v)
        max_tok = 0
        call read_number(v, max_tok, ios)
        if (ios /= 0 .or. max_tok < 1 .or. max_tok > 1048576) call fail_usage("--max-tokens must be in 1..1048576", "pi")
        idx = idx + 2
      else if (a == "--no-think") then
        no_think = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "pi")
        exit
      end if
    end do
    call take_model(idx, total_args, 0, "pi", model_path)
    call run_pi_helper(model_path, ctx_cap, max_tok, kv_type, no_think, use_opt, use_par)
  end subroutine run_pi_cmd

  subroutine run_pi_helper(model_path, ctx_req, max_tok, kv_type, no_think, use_opt, use_par)
    character(len=*), intent(in) :: model_path
    integer, intent(in) :: ctx_req, max_tok, kv_type
    logical, intent(in) :: no_think, use_opt, use_par
    integer :: ctx_cap
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_status_t) :: st

    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_req, model%hp%n_ctx)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)
    sp = ft_sampler_default(); sp%temperature = 0.0_real32
    call ft_rng_seed(rng, 42_int64)
    call ft_pi_repl(model, kv, ws, sp, rng, FT_CHAT_AUTO, no_think, use_opt, use_par, max_tok)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
    deallocate (model)
  end subroutine run_pi_helper

  subroutine run_models_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, i, hash_mode
    logical :: f1, f2, f3, f4, failed
    character(len=:), allocatable :: a, arch, mname
    character(len=28) :: col_name
    character(len=10) :: col_arch
    character(len=12) :: col_exp
    character(len=48) :: wide
    character(len=64) :: sha_hex
    character(len=128) :: sha512_hex
    integer(int64) :: n_exp, n_used
    type(ft_gguf_info_t) :: info
    type(ft_status_t) :: st

    failed = .false.
    hash_mode = 0 ! 0=none, 1=sha256, 2=sha512 (CNSA 2.0), 3=sha3-512 (FIPS 202)
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--sha256") then
        hash_mode = 1; idx = idx + 1
      else if (a == "--sha512") then
        hash_mode = 2; idx = idx + 1
      else if (a == "--sha3-512") then
        hash_mode = 3; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "models")
        exit
      end if
    end do
    if (idx > total_args) call fail_usage("models expects at least one <file.gguf>", "models")

    write (output_unit, '(a)') repeat("=", 86)
    write (output_unit, '(a)') "FORTRANSFORMER LOCAL GGUF MODEL INVENTORY (ZERO-DAEMON, PURE FORTRAN)"
    write (output_unit, '(a)') repeat("=", 86)
    write (output_unit, '(a)') "  model                        arch       experts      size(MB)  tensors  status"
    write (output_unit, '(a)') repeat("-", 86)
    do i = idx, total_args
      call get_arg_alloc(i, a)
      call ft_gguf_inspect(a, info, st)
      if (.not. ft_is_ok(st)) then
        write (output_unit, '(2x,a28,1x,a)') a(1:min(28, len(a))), "ERROR: " // ft_display_text(st%message, .true.)
        failed = .true.
        cycle
      end if
      call ft_gguf_get_string(info, "general.architecture", arch, f1)
      if (.not. f1) arch = "unknown"
      call ft_gguf_get_string(info, "general.name", mname, f2)
      if (.not. f2) mname = a
      call ft_gguf_get_int64(info, arch // ".expert_count", n_exp, f3)
      call ft_gguf_get_int64(info, arch // ".expert_used_count", n_used, f4)
      col_name = ft_display_text(mname, .true.)
      col_arch = ft_display_text(arch, .true.)
      if (f3 .and. f4) then
        write (wide, '(i0,"x",i0)') n_exp, n_used
        col_exp = wide(:len(col_exp))
      else
        col_exp = "dense"
      end if
      if (hash_mode == 1) then
        call ft_sha256_file(a, sha_hex, st)
        if (.not. ft_is_ok(st)) sha_hex = "err"
        write (output_unit, '(2x,a28,1x,a10,1x,a12,1x,f8.1,2x,i7,2x,a)') &
          col_name, col_arch, col_exp, real(info%file_size, real64) / 1.0e6_real64, &
          info%tensor_count, sha_hex(1:12)
      else if (hash_mode == 2) then
        call ft_sha512_file(a, sha512_hex, st)
        if (.not. ft_is_ok(st)) sha512_hex = "err"
        write (output_unit, '(2x,a28,1x,a10,1x,a12,1x,f8.1,2x,i7,2x,a)') &
          col_name, col_arch, col_exp, real(info%file_size, real64) / 1.0e6_real64, &
          info%tensor_count, sha512_hex(1:12)
      else if (hash_mode == 3) then
        call ft_sha3_512_file(a, sha512_hex, st)
        if (.not. ft_is_ok(st)) sha512_hex = "err"
        write (output_unit, '(2x,a28,1x,a10,1x,a12,1x,f8.1,2x,i7,2x,a)') &
          col_name, col_arch, col_exp, real(info%file_size, real64) / 1.0e6_real64, &
          info%tensor_count, sha512_hex(1:12)
      else
        write (output_unit, '(2x,a28,1x,a10,1x,a12,1x,f8.1,2x,i7,2x,a)') &
          col_name, col_arch, col_exp, real(info%file_size, real64) / 1.0e6_real64, &
          info%tensor_count, "OK"
      end if
      call ft_gguf_free(info)
    end do
    write (output_unit, '(a)') repeat("=", 86)
    if (failed) stop 1
  end subroutine run_models_cmd

  subroutine run_imatrix_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, ctx_cap, kv_type, ios
    logical :: use_opt, use_par, use_det, from_file
    character(len=:), allocatable :: a, v, model_path, text_arg, file_path, text_buf
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_imatrix_layer_t), allocatable :: rows(:)
    real(real64), allocatable :: ch_energy(:, :)
    integer(int32), allocatable :: ids(:)
    type(ft_status_t) :: st

    ctx_cap = 512; kv_type = FT_KV_F32
    use_opt = .false.; use_par = .true.; use_det = .false.; from_file = .false.
    allocate (character(len=0) :: file_path, model_path, text_buf)
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--file") then
        if (idx + 1 > total_args) call fail_usage("--file requires a path", "imatrix")
        call get_arg_alloc(idx + 1, file_path)
        from_file = .true.; idx = idx + 2
      else if (a == "--ctx") then
        if (idx + 1 > total_args) call fail_usage("--ctx requires a value", "imatrix")
        call get_arg_alloc(idx + 1, v)
        ctx_cap = 0
        call read_number(v, ctx_cap, ios)
        if (ios /= 0 .or. ctx_cap < 2 .or. ctx_cap > 1048576) call fail_usage("--ctx must be in 2..1048576", "imatrix")
        idx = idx + 2
      else if (a == "--kv-f16") then
        kv_type = FT_KV_F16; idx = idx + 1
      else if (a == "--kv-q8") then
        kv_type = FT_KV_Q8_0; idx = idx + 1
      else if (path_option(a, idx, use_opt, use_par)) then
        continue
      else if (a == "--deterministic") then
        use_det = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "imatrix")
        exit
      end if
    end do

    if (from_file) then
      call take_model(idx, total_args, 0, "imatrix", model_path)
      call read_entire_file(file_path, text_buf, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (.not. ft_utf8_valid(text_buf)) call fail_usage("the file is not valid UTF-8", "imatrix")
    else
      call take_model(idx, total_args, 1, "imatrix", model_path)
      call take_text(idx, "imatrix", text_arg)
      text_buf = text_arg
    end if

    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    ctx_cap = min(ctx_cap, model%hp%n_ctx)
    call ft_tokenizer_encode(model%tok, text_buf, model%tok%add_bos_default, .false., ids, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_model_cache_init(model, kv, ctx_cap, st, kv_type)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st, ctx_cap)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_eval_imatrix(model, kv, ws, ids(1:min(size(ids), ctx_cap)), rows, ch_energy, st, &
                         use_opt=use_opt, use_par=use_par, deterministic=use_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_print_imatrix_report(model%hp%name, min(size(ids), ctx_cap), rows, output_unit)

    deallocate (ids, rows, ch_energy)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(model)
    deallocate (model)
  end subroutine run_imatrix_cmd

  subroutine run_sign_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, u, ios, sz, close_ios
    character(len=:), allocatable :: a, pass_s, in_path, sig_path, pk_hex
    character(len=256) :: chunk
    character(len=128) :: sha3_hex
    integer(int8) :: pk(FT_SLH_PK_BYTES), sk(FT_SLH_SK_BYTES), sig(FT_SLH_SIG_BYTES)
    logical :: from_stdin, from_arg, too_long
    type(ft_status_t) :: st

    allocate (character(len=0) :: pass_s)
    from_stdin = .false.
    from_arg = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--passphrase") then
        if (idx + 1 > total_args) call fail_usage("--passphrase requires a value", "sign")
        call get_arg_alloc(idx + 1, pass_s)
        from_arg = .true.
        idx = idx + 2
      else if (a == "--passphrase-stdin") then
        from_stdin = .true.
        idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "sign")
        exit
      end if
    end do
    if (from_stdin .and. from_arg) then
      call fail_usage("cannot specify both --passphrase and --passphrase-stdin", "sign")
    end if
    if (from_stdin) then
      pass_s = ""
      too_long = .false.
      do
        sz = 0
        read (input_unit, '(a)', advance='no', size=sz, iostat=ios) chunk
        if (ios /= 0 .and. ios /= iostat_eor .and. ios /= iostat_end) then
          write (error_unit, '(a)') "error: failed reading passphrase from stdin"
          stop 1
        end if
        if (sz > 0) then
          if (len(pass_s) + sz <= 4096) then
            pass_s = pass_s // chunk(1:sz)
          else
            too_long = .true.
          end if
        end if
        if (ios == iostat_eor .or. ios == iostat_end) exit
      end do
      chunk = ""
      if (too_long) then
        pass_s = ""
        write (error_unit, '(a)') "error: passphrase from stdin exceeds 4096-byte limit"
        stop 1
      end if
      ! Strip trailing CR only (CRLF pipes on Windows), preserving intentional spaces
      do while (len(pass_s) > 0)
        if (pass_s(len(pass_s):len(pass_s)) == char(13)) then
          pass_s = pass_s(1:len(pass_s) - 1)
        else
          exit
        end if
      end do
    end if
    if (idx + 1 /= total_args .or. len(pass_s) == 0) then
      pass_s = ""
      call fail_usage("sign requires --passphrase|--passphrase-stdin <file> <sig.ftsig>", "sign")
    end if
    call get_arg_alloc(idx, in_path)
    call get_arg_alloc(idx + 1, sig_path)
    if (trim(in_path) == trim(sig_path)) then
      pass_s = ""
      write (error_unit, '(a)') "error: refusing to overwrite input file with signature (input == output path)"
      stop 2
    end if

    call ft_slh_keygen_from_passphrase(pass_s, pk, sk)
    pass_s = repeat(achar(0), len(pass_s))
    pass_s = ""
    call ft_slh_sign_file(in_path, sk, sha3_hex, sig, st)
    sk = 0_int8
    if (.not. ft_is_ok(st)) call fail_status(st)

    open (newunit=u, file=sig_path, access="stream", form="unformatted", &
          status="new", action="write", iostat=ios)
    if (ios /= 0) then
      write (error_unit, '(a)') "error: cannot create signature file (choose a new path): " // trim(sig_path)
      stop 1
    end if
    write (u, iostat=ios) "FTSIG205", pk, sig
    close (u, iostat=close_ios)
    if (ios /= 0 .or. close_ios /= 0) then
      write (error_unit, '(a)') "error: write failed for signature file"
      stop 1
    end if

    call ft_slh_bytes_to_hex(pk, FT_SLH_PK_BYTES, pk_hex)
    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a)') "FORTRANSFORMER FIPS 205 SLH-DSA-SHAKE-128f SIGNATURE RECEIPT"
    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a,a)') "  file           ", in_path
    write (output_unit, '(a,a)') "  sha3-512       ", sha3_hex
    write (output_unit, '(a,a)') "  public_key     ", pk_hex
    write (output_unit, '(a,a,a,i0,a)') "  signature      ", sig_path, " (", FT_SLH_SIG_BYTES, " bytes)"
    write (output_unit, '(a)') "=============================================================================="
  end subroutine run_sign_cmd

  subroutine run_verify_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, u, ios
    integer(int64) :: fsz, exp_sz
    character(len=:), allocatable :: a, in_path, sig_path, pk_hex
    character(len=8) :: magic
    character(len=128) :: sha3_hex
    integer(int8) :: file_pk(FT_SLH_PK_BYTES), exp_pk(FT_SLH_PK_BYTES), sig(FT_SLH_SIG_BYTES)
    logical :: ok_sig, has_pk, trust_embedded
    type(ft_status_t) :: st

    trust_embedded = .false.
    idx = 2
    do while (idx <= total_args)
      call get_option(idx, a)
      if (a == "--trust-embedded-key") then
        trust_embedded = .true.; idx = idx + 1
      else if (a == "--") then
        idx = idx + 1; exit
      else
        call reject_unknown_opt(a, "verify")
        exit
      end if
    end do

    has_pk = (total_args - idx + 1 == 3)
    if (.not. has_pk .and. .not. (trust_embedded .and. total_args - idx + 1 == 2)) then
      write (error_unit, '(a)') "usage: fortransformer verify <file> <sig.ftsig> <expected_pk_hex>"
      write (error_unit, '(a)') "   or: fortransformer verify --trust-embedded-key <file> <sig.ftsig>"
      stop 2
    end if
    call get_arg_alloc(idx, in_path)
    call get_arg_alloc(idx + 1, sig_path)
    if (has_pk) call get_arg_alloc(idx + 2, pk_hex)

    exp_sz = 8_int64 + int(FT_SLH_PK_BYTES, int64) + int(FT_SLH_SIG_BYTES, int64)
    open (newunit=u, file=sig_path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      write (error_unit, '(a)') "error: cannot open signature file: " // trim(sig_path)
      stop 1
    end if
    fsz = -1_int64
    inquire (unit=u, size=fsz, iostat=ios)
    if (ios /= 0 .or. fsz /= exp_sz) then
      close (u)
      write (error_unit, '(a)') "error: signature file invalid length (expected 17128 bytes)"
      stop 1
    end if
    magic = ""
    read (u, iostat=ios) magic, file_pk, sig
    close (u)
    if (ios /= 0) then
      write (error_unit, '(a)') "error: failed reading FTSIG205 signature file"
      stop 1
    end if
    if (magic /= "FTSIG205") then
      write (error_unit, '(a)') "error: invalid FTSIG205 signature header"
      stop 1
    end if

    if (has_pk) then
      call ft_slh_hex_to_bytes(pk_hex, exp_pk, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      if (any(file_pk /= exp_pk)) then
        write (error_unit, '(a)') "VERIFY FAIL: public key does not match expected key"
        stop 1
      end if
    else
      exp_pk = file_pk
      write (error_unit, '(a)') "warning: --trust-embedded-key verifies self-consistency only, not signer identity"
    end if

    call ft_slh_verify_file(in_path, sig, exp_pk, sha3_hex, ok_sig, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (ok_sig) then
      if (has_pk) then
        write (output_unit, '(a,a)') "VERIFY PASS (FIPS 205 SLH-DSA-SHAKE-128f): ", trim(in_path)
      else
        write (output_unit, '(a,a)') "VERIFY SELF-CONSISTENT ONLY (embedded key untrusted): ", trim(in_path)
      end if
      write (output_unit, '(a,a)') "  sha3-512       ", sha3_hex
    else
      write (error_unit, '(a,a)') "VERIFY FAIL (FIPS 205 SLH-DSA-SHAKE-128f): ", trim(in_path)
      stop 1
    end if
  end subroutine run_verify_cmd

  !> Repeat a recorded run. Stops with 0 for the same bits, 3 for different logits
  !> with the same tokens and 4 for different tokens.
  subroutine run_replay_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, path_mode
    logical :: force_det, is_run
    character(len=:), allocatable :: a, model_path, receipt_path
    type(ft_receipt_t), allocatable :: old, new
    type(ft_run_receipt_t), allocatable :: old_run
    type(ft_run_receipt_diff_t) :: run_diff
    type(ft_status_t) :: st

    path_mode = -1
    force_det = .false.
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      select case (a)
      case ("--ref")
        path_mode = 0
      case ("--opt")
        path_mode = 1
      case ("--par")
        path_mode = 2
      case ("--deterministic")
        force_det = .true.
      case ("--")
        idx = idx + 1; exit
      case default
        call reject_unknown_opt(a, "replay")
        exit
      end select
      idx = idx + 1
    end do
    call take_model(idx, total_args, 1, "replay", model_path)
    call get_arg_alloc(idx, receipt_path)

    call ft_receipt_is_run_file(receipt_path, is_run, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (is_run) then
      allocate (old_run)
      call ft_run_receipt_read(receipt_path, old_run, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call replay_run_model(model_path, old_run, run_diff, path_mode, force_det)
      call replay_run_report(old_run, run_diff)
    else
      allocate (old, new)
      call ft_receipt_read(receipt_path, old, st)
      if (.not. ft_is_ok(st)) call fail_status(st)
      call replay_model(model_path, old, new, path_mode, force_det)
      call replay_report(old, new)
    end if
  end subroutine run_replay_cmd

  subroutine replay_run_model(model_path, old_run, diff, path_mode, force_det)
    character(len=*), intent(in) :: model_path
    type(ft_run_receipt_t), intent(in) :: old_run
    type(ft_run_receipt_diff_t), intent(out) :: diff
    integer, intent(in) :: path_mode
    logical, intent(in) :: force_det
    character(len=64) :: sha
    logical :: do_opt, do_par
    type(ft_model_t), allocatable :: model
    type(ft_status_t) :: st

    call ft_sha256_file(model_path, sha, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (sha /= old_run%model_sha256) then
      write (error_unit, '(a)') "error: this is not the recorded model"
      write (error_unit, '(a,a)') "  recorded  ", old_run%model_sha256
      write (error_unit, '(a,a)') "  given     ", sha
      stop 1
    end if
    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    do_opt = merge(old_run%use_opt, path_mode == 1, path_mode < 0)
    do_par = merge(old_run%use_par, path_mode == 2, path_mode < 0)
    call ft_run_receipt_replay(model, old_run, diff, st, use_opt=do_opt, use_par=do_par, &
                               deterministic=old_run%deterministic .or. force_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_model_free(model)
  end subroutine replay_run_model

  subroutine replay_run_report(old_run, d)
    type(ft_run_receipt_t), intent(in) :: old_run
    type(ft_run_receipt_diff_t), intent(in) :: d

    write (output_unit, '(a,a)') "kind           ", merge("team ", "agent", old_run%run_kind == FT_RUN_KIND_TEAM)
    write (output_unit, '(a,a)') "recorded with  ", old_run%compiler
    write (output_unit, '(a,a)') "replayed with  ", trim(ft_compiler_version_str())
    if (d%outcome == FT_RECEIPT_SAME_BITS) then
      write (output_unit, '(a,i0,a,i0,a,i0,a,i0,a)') "same bits      all ", d%model_steps_checked, &
        " model steps (", d%tokens_compared, " tokens), ", d%tool_calls_checked, " tools, ", &
        d%files_checked, " files match"
      if (d%posts_checked > 0) then
        write (output_unit, '(a,i0,a)') "board posts    all ", d%posts_checked, " checked digests match"
      end if
    else if (d%outcome == FT_RECEIPT_SAME_TOKENS) then
      write (output_unit, '(a,i0,a,i0,a)') "same tokens    all ", d%tokens_compared, &
        " tokens match across ", d%model_steps_checked, " steps, logits differ"
      write (output_unit, '(a,a,a,i0,a,i0,a,i0,a)') "first diff     model (", d%first_role, &
        ") step ", d%first_step, ", token ", d%first_token, ", equal digests ", d%same_digests, ""
    else
      write (output_unit, '(a,a,a,i0)') "different      first divergence in ", &
        ft_run_receipt_diverge_name(d%divergence_kind), " at step ", d%first_step
      if (d%divergence_kind == FT_RUN_DIVERGE_MODEL) then
        write (output_unit, '(a,a,a,i0)') "location       role ", d%first_role, ", token ", d%first_token
      else
        write (output_unit, '(a,a,a,a)') "location       role ", d%first_role, ", item ", d%first_tool
      end if
      if (allocated(d%detail)) then
        if (len_trim(d%detail) > 0) write (output_unit, '(a,a)') "detail         ", trim(d%detail)
      end if
    end if
    flush (output_unit)
    if (d%outcome == FT_RECEIPT_SAME_TOKENS) stop 3
    if (d%outcome /= FT_RECEIPT_SAME_BITS) stop 4
  end subroutine replay_run_report

  subroutine replay_model(model_path, old, new, path_mode, force_det)
    character(len=*), intent(in) :: model_path
    type(ft_receipt_t), intent(in) :: old
    type(ft_receipt_t), intent(out) :: new
    integer, intent(in) :: path_mode
    logical, intent(in) :: force_det
    character(len=64) :: sha
    logical :: do_opt, do_par
    type(ft_model_t), allocatable :: model
    type(ft_status_t) :: st

    call ft_sha256_file(model_path, sha, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (sha /= old%model_sha256) then
      write (error_unit, '(a)') "error: this is not the recorded model"
      write (error_unit, '(a,a)') "  recorded  ", old%model_sha256
      write (error_unit, '(a,a)') "  given     ", sha
      stop 1
    end if
    allocate (model)
    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    do_opt = merge(old%use_opt, path_mode == 1, path_mode < 0)
    do_par = merge(old%use_par, path_mode == 2, path_mode < 0)
    call ft_receipt_replay(model, old, new, st, do_opt, do_par, old%deterministic .or. force_det)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_model_free(model)
  end subroutine replay_model

  subroutine replay_report(old, new)
    type(ft_receipt_t), intent(in) :: old, new
    type(ft_receipt_diff_t) :: d

    call ft_receipt_compare(old, new, d)
    write (output_unit, '(a,a)') "recorded with  ", old%compiler
    write (output_unit, '(a,a)') "replayed with  ", new%compiler
    if (d%outcome == FT_RECEIPT_SAME_BITS) then
      write (output_unit, '(a,i0,a)') "same bits      all ", d%compared, " steps match"
    else if (d%outcome == FT_RECEIPT_SAME_TOKENS) then
      write (output_unit, '(a,i0,a)') "same tokens    all ", d%compared, " tokens match, logits differ"
      write (output_unit, '(a,i0,a,i0,a)') "logits         first differ at step ", d%bits_step, ", equal at ", &
        d%same_digests, " steps"
    else
      write (output_unit, '(a,i0)') "different      first different token at step ", d%token_step
      if (d%token_step <= min(old%n_steps, new%n_steps)) then
        associate (x => old%steps(d%token_step), y => new%steps(d%token_step))
          write (output_unit, '(a,i0,a,es10.3)') "recorded       token ", x%token, ", logit margin ", x%top1 - x%top2
          write (output_unit, '(a,i0,a,es10.3)') "replayed       token ", y%token, ", logit margin ", y%top1 - y%top2
          if (x%digest == y%digest) then
            write (output_unit, '(a)') "logits         equal at this step, so sampling differs"
          end if
        end associate
      end if
      if (d%bits_step > 0) write (output_unit, '(a,i0)') "logits         first differ at step ", d%bits_step
    end if
    flush (output_unit)
    if (d%outcome == FT_RECEIPT_SAME_TOKENS) stop 3
    if (d%outcome /= FT_RECEIPT_SAME_BITS) stop 4
  end subroutine replay_report

  subroutine parse_logit_bias_csv(csv, ids_out, vals_out, ios)
    character(len=*), intent(in) :: csv
    integer(int32), allocatable, intent(out) :: ids_out(:)
    real(real32), allocatable, intent(out) :: vals_out(:)
    integer, intent(out) :: ios
    integer :: n_pairs, k, p0, p_comma, p_colon, tok_i
    real(real32) :: bval
    character(len=:), allocatable :: item

    ios = 0
    if (len_trim(csv) == 0) then
      allocate (ids_out(0), vals_out(0))
      return
    end if
    n_pairs = 1
    do k = 1, len_trim(csv)
      if (csv(k:k) == ',') n_pairs = n_pairs + 1
    end do
    allocate (ids_out(n_pairs), vals_out(n_pairs))
    p0 = 1
    k = 1
    do
      p_comma = index(csv(p0:), ',')
      if (p_comma > 0) then
        item = trim(adjustl(csv(p0:p0 + p_comma - 2)))
        p0 = p0 + p_comma
      else
        item = trim(adjustl(csv(p0:)))
      end if
      p_colon = index(item, ':')
      if (p_colon <= 1 .or. p_colon >= len(item)) then
        ios = 1; return
      end if
      tok_i = -1
      call read_number(item(1:p_colon - 1), tok_i, ios)
      if (ios /= 0) then
        ios = 1; return
      end if
      if (tok_i < 0) then
        ios = 1; return
      end if
      bval = 0.0_real32
      call read_number(item(p_colon + 1:), bval, ios)
      if (ios /= 0) then
        ios = 1; return
      end if
      if (.not. ieee_is_finite(bval)) then
        ios = 1; return
      end if
      ids_out(k) = int(tok_i, int32)
      vals_out(k) = bval
      k = k + 1
      if (p_comma == 0) exit
    end do
  end subroutine parse_logit_bias_csv

  subroutine load_schema(path, namelist, schema)
    character(len=*), intent(in) :: path
    logical, intent(in) :: namelist
    type(ft_schema_t), intent(out) :: schema
    character(len=:), allocatable :: text
    type(ft_status_t) :: st

    call read_entire_file(path, text, st)
    if (ft_is_ok(st)) call ft_schema_compile(text, schema, st, namelist=namelist)
    if (.not. ft_is_ok(st)) call fail_status(st)
  end subroutine load_schema

  !> Keep unfinished constrained text off standard output, where a program
  !> could take it for a complete result.
  subroutine show_partial(text, st)
    character(len=*), intent(in) :: text
    type(ft_status_t), intent(in) :: st

    if (ft_is_ok(st) .or. len(text) == 0) return
    write (error_unit, '(a,a)') "incomplete output: ", ft_terminal_text(text)
  end subroutine show_partial

  !> A file keeps every character on every system. One final line end is dropped.
  subroutine read_prompt_file(path, text)
    character(len=*), intent(in) :: path
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t) :: st

    call read_entire_file(path, text, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (len(text) > 0) then
      if (text(len(text):) == achar(10)) text = text(:len(text) - 1)
    end if
    if (len(text) > 0) then
      if (text(len(text):) == achar(13)) text = text(:len(text) - 1)
    end if
    if (len(text) == 0) then
      write (error_unit, '(a)') "error: the prompt file is empty"
      stop 1
    else if (.not. ft_utf8_valid(text)) then
      write (error_unit, '(a)') "error: the prompt file is not valid UTF-8"
      stop 1
    end if
  end subroutine read_prompt_file

  !> Some Windows builds receive arguments in an old code page.
  subroutine check_prompt_text(text, cmd)
    character(len=*), intent(in) :: text, cmd

    if (ft_utf8_valid(text)) return
    if (cli_has_option(cmd, "--prompt-file")) then
      call fail_usage("the prompt is not valid UTF-8. Put it in a file and use --prompt-file", cmd)
    else if (cli_has_option(cmd, "--file")) then
      call fail_usage("the text is not valid UTF-8. Put it in a file and use --file", cmd)
    end if
    call fail_usage("the text is not valid UTF-8", cmd)
  end subroutine check_prompt_text

  subroutine read_entire_file(path, text, st)
    character(len=*), intent(in) :: path
    character(len=:), allocatable, intent(out) :: text
    type(ft_status_t), intent(out) :: st
    integer(int64), parameter :: MAX_TEXT_FILE_BYTES = 16777216_int64
    integer :: u, ios, astat
    integer(int64) :: fsz

    st%code = 0_int32; st%message = ""
    open (newunit=u, file=path, access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      st%code = 1_int32; st%message = "cannot open file: " // trim(path)
      allocate (character(len=0) :: text)
      return
    end if
    fsz = -1_int64
    inquire (unit=u, size=fsz, iostat=ios)
    if (ios /= 0) then
      close (u)
      st%code = 1_int32; st%message = "cannot stat file: " // trim(path)
      allocate (character(len=0) :: text)
      return
    end if
    if (fsz < 0_int64) then
      close (u)
      st%code = 1_int32; st%message = "invalid file size: " // trim(path)
      allocate (character(len=0) :: text)
      return
    end if
    if (fsz > MAX_TEXT_FILE_BYTES) then
      close (u)
      st%code = 1_int32; st%message = "input text file exceeds 16 MiB safety limit: " // trim(path)
      allocate (character(len=0) :: text)
      return
    end if
    allocate (character(len=int(fsz)) :: text, stat=astat)
    if (astat /= 0) then
      close (u)
      st%code = 1_int32; st%message = "allocation failed reading file: " // trim(path)
      allocate (character(len=0) :: text)
      return
    end if
    if (fsz == 0_int64) then
      close (u)
      return
    end if
    read (u, iostat=ios) text
    close (u)
    if (ios /= 0) then
      st%code = 1_int32; st%message = "failed reading file: " // trim(path)
    end if
  end subroutine read_entire_file

  logical function has_no_color_flag(total_args) result(yes)
    integer, intent(in) :: total_args
    integer :: k
    character(len=:), allocatable :: a
    yes = .false.
    do k = 1, total_args
      call get_arg_alloc(k, a)
      if (a == "--") return
      if (a == "--no-color" .or. a == "--plain" .or. a == "--json") then
        yes = .true.
        return
      end if
    end do
  end function has_no_color_flag

  pure function fmt_f1(x) result(s)
    real(real64), intent(in) :: x
    character(len=:), allocatable :: s
    character(len=32) :: buf
    write (buf, '(f16.1)') x
    s = trim(adjustl(buf))
  end function fmt_f1

  subroutine print_welcome(use_color)
    logical, intent(in) :: use_color

    print '(a)', ft_ui_accent(banner(), use_color)
    print '(a)', ft_ui_dim("> be FORTRAN  |  1957  |  still doing your matmuls", use_color)
    print '(a)', ""
    print '(a)', ft_ui_bold("Start here:", use_color)
    print '(a)', "  " // ft_ui_cyan("fortransformer <model.gguf>             ", use_color) // &
                 "Interactive chat (auto template + parallel)"
    print '(a)', "  " // ft_ui_cyan("fortransformer <model.gguf> ""<prompt>""  ", use_color) // &
                 "Streamed one-shot answer"
    print '(a)', "  " // ft_ui_cyan("fortransformer ask ""<prompt>""           ", use_color) // &
                 "Uses FORTRANSFORMER_MODEL env var"
    print '(a)', ""
    print '(a)', ft_ui_bold("Commands:", use_color)
    print '(a)', "  " // ft_ui_green("Chat & Run:         ", use_color) // &
                 "ask, chat, run, tokenize"
    print '(a)', "  " // ft_ui_green("Inspect & Verify:   ", use_color) // &
                 "info, models, sign, verify, doctor"
    print '(a)', "  " // ft_ui_green("Workbench & Eval:   ", use_color) // &
                 "bench, ppl, probs, lava, diff, attn, embed, imatrix, eval"
    print '(a)', "  " // ft_ui_green("Agents & Protocols: ", use_color) // &
                 "agent, team, pi, graph, mcp, a2a"
    print '(a)', ""
    print '(a)', ft_ui_dim( &
      "Run 'fortransformer --help' or 'fortransformer <cmd> --help' for all flags.", use_color)
    print '(a)', ft_ui_dim( &
      "Tip: set FORTRANSFORMER_MODEL=/path/to/model.gguf | Set NO_COLOR=1 for plain text | Offline only.", &
      use_color)
  end subroutine print_welcome

  logical function has_subcmd_help_flag(total_args) result(yes)
    integer, intent(in) :: total_args
    integer :: k
    character(len=:), allocatable :: a
    yes = .false.
    do k = 2, total_args
      call get_arg_alloc(k, a)
      if (a == "--") return
      if (a == "-h" .or. a == "--help") then
        yes = .true.
        return
      end if
    end do
  end function has_subcmd_help_flag

  subroutine reject_unknown_opt(a, subcmd)
    character(len=*), intent(in) :: a, subcmd
    character(len=:), allocatable :: hint

    if (len(a) >= 2) then
      if (a(1:1) == "-") then
        hint = cli_closest_option(subcmd, a)
        if (len(hint) > 0) hint = ". Did you mean " // hint // "?"
        call fail_usage("unknown option '" // ft_terminal_text(a) // "'" // hint, subcmd)
      end if
    end if
  end subroutine reject_unknown_opt

  subroutine fail_usage(msg, subcmd)
    character(len=*), intent(in) :: msg, subcmd
    write (error_unit, '(a,a)') "error: ", msg
    if (subcmd == "--help") then
      write (error_unit, '(a)') "Run 'fortransformer --help' for available subcommands."
    else
      write (error_unit, '(a,a,a)') "Run 'fortransformer ", trim(subcmd), " --help' for usage."
    end if
    stop 2
  end subroutine fail_usage

  subroutine print_full_help()
    print '(a)', ft_ui_accent(banner(), cli_color)
    print '(a)', ""
    print '(a)', ft_ui_bold("Quick start", cli_color)
    call help_row("<model.gguf>", "chat with a model")
    call help_row("<model.gguf> ""<prompt>""", "answer one prompt")
    call help_row("<command> --help", "every option of a command")
    print '(a)', ""
    print '(a)', ft_ui_bold("Generate", cli_color)
    call help_row("ask", "answer a prompt, or fill in a choice, JSON or a namelist")
    call help_row("chat", "talk to a model")
    call help_row("run", "continue a prompt with every sampler and cache option")
    call help_row("replay", "repeat a saved run and check every logit")
    print '(a)', ""
    print '(a)', ft_ui_bold("Inspect and measure", cli_color)
    call help_row("info, models", "read the header of one file, or compare several")
    call help_row("tokenize", "show how a model splits text")
    call help_row("probs, attn, lava", "see the next-token distribution and attention")
    call help_row("embed", "embeddings and cosine similarities")
    call help_row("ppl, eval", "perplexity on a text, and a small question set")
    call help_row("diff", "compare two models on one prompt")
    call help_row("imatrix", "activation energy of each layer")
    call help_row("bench, doctor", "speed, and what this build can do")
    call help_row("sign, verify", "hash-based signatures for model files")
    print '(a)', ""
    print '(a)', ft_ui_bold("Agents and protocols", cli_color)
    call help_row("agent, team", "let one or three roles call local tools")
    call help_row("pi, graph", "research session and code relations over local files")
    call help_row("mcp, a2a", "protocol servers on standard input and output")
    print '(a)', ""
    print '(a)', "Options go before the model. Put -- before text that starts with a dash."
    print '(a)', "FORTRANSFORMER_MODEL=<path> sets the model for commands that need one."
    print '(a)', "NO_COLOR=1 or --no-color prints plain text. --version prints the version."
  end subroutine print_full_help

  subroutine help_row(name, meaning)
    character(len=*), intent(in) :: name, meaning
    character(len=26) :: column

    column = name
    print '(a)', "  " // ft_ui_cyan(column, cli_color) // meaning
  end subroutine help_row

  subroutine print_subcmd_help(subcmd)
    character(len=*), intent(in) :: subcmd
    character(len=:), allocatable :: text

    text = cli_help_text(trim(subcmd))
    if (len(text) == 0) then
      call print_full_help()
    else
      write (output_unit, '(a)', advance="no") text
    end if
  end subroutine print_subcmd_help

  !> Read the model path at idx and step past it. n_after counts the arguments a
  !> command needs after the model. The environment can supply a missing model.
  subroutine take_model(idx, total_args, n_after, cmd, model_path)
    integer, intent(inout) :: idx
    integer, intent(in) :: total_args, n_after
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable, intent(out) :: model_path
    character(len=:), allocatable :: first
    integer :: n_left
    logical :: found, named

    n_left = total_args - idx + 1
    if (n_left == n_after + 1) then
      call get_arg_alloc(idx, model_path)
      ! embed takes any number of texts, so its first text may stand here.
      named = .true.
      if (cmd == "embed") named = is_model_file(model_path)
      if (named) then
        ! Text with spaces but no quotes lands here, as does an option after it.
        if (.not. ft_ui_looks_like_model_path(model_path)) then
          inquire (file=model_path, exist=found)
          if (.not. found) call fail_usage("no model file named '" // ft_terminal_text(model_path) // "'" // &
            ". Quote text that has spaces" // misplaced(idx, total_args, cmd), cmd)
        end if
        idx = idx + 1
        call note_options(idx, total_args, cmd)
        return
      end if
      call ft_ui_resolve_model_env(first, found)
      if (.not. found) then
        idx = idx + 1
      else
        model_path = first
      end if
      call note_options(idx, total_args, cmd)
      return
    end if
    if (n_left == n_after) then
      if (n_after > 0) then
        call get_arg_alloc(idx, first)
        if (ft_ui_looks_like_model_path(first)) then
          call fail_usage(cmd // " needs a " // wanted(cmd) // " after " // ft_terminal_text(first), cmd)
        end if
      end if
      call ft_ui_resolve_model_env(model_path, found)
      if (found) return
      call fail_usage("no model given. Name a .gguf file or set FORTRANSFORMER_MODEL", cmd)
    end if
    if (n_left < n_after) call fail_usage(cmd // " needs more arguments", cmd)
    call fail_usage(cmd // " got too many arguments. Quote text that has spaces" // &
                    misplaced(idx, total_args, cmd), cmd)
  end subroutine take_model

  !> Text after the model stays text, even when it looks like an option.
  subroutine note_options(idx, total_args, cmd)
    integer, intent(in) :: idx, total_args
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable :: hint, a

    call get_arg_alloc(max(1, idx - 2), a)
    if (a == "--") return
    hint = misplaced(idx, total_args, cmd)
    if (len(hint) > 2) write (error_unit, '(a)') "note: what follows the model is read as text" // hint
  end subroutine note_options

  !> A model by its name, or by its first bytes when the name does not tell.
  logical function is_model_file(path) result(yes)
    character(len=*), intent(in) :: path
    character(len=4) :: magic
    integer :: u, ios

    yes = ft_ui_looks_like_model_path(path)
    if (yes) return
    inquire (file=path, exist=yes)
    if (.not. yes) return
    yes = .false.
    open (newunit=u, file=path, access="stream", form="unformatted", status="old", action="read", iostat=ios)
    if (ios /= 0) return
    read (u, iostat=ios) magic
    close (u)
    if (ios == 0) yes = magic == "GGUF"
  end function is_model_file

  pure function wanted(cmd) result(noun)
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable :: noun

    select case (cmd)
    case ("agent", "team")
      noun = "goal"
    case ("tokenize", "ppl", "imatrix", "embed")
      noun = "text"
    case ("replay")
      noun = "receipt"
    case default
      noun = "prompt"
    end select
  end function wanted

  !> A hint when a known option follows the model, where it would be text.
  function misplaced(idx, total_args, cmd) result(hint)
    integer, intent(in) :: idx, total_args
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable :: hint, a
    integer :: k

    hint = ""
    do k = idx, total_args
      call get_option(k, a)
      if (cli_has_option(cmd, a)) then
        hint = ". Options go before the model, so move " // a
        return
      end if
    end do
  end function misplaced

  !> Read the last argument as text.
  subroutine take_text(idx, cmd, text)
    integer, intent(in) :: idx
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable, intent(out) :: text

    call get_arg_alloc(idx, text)
    call check_prompt_text(text, cmd)
  end subroutine take_text

  !> --par, --opt and --ref mean the same in every command.
  logical function path_option(a, idx, use_opt, use_par) result(taken)
    character(len=*), intent(in) :: a
    integer, intent(inout) :: idx
    logical, intent(inout) :: use_opt, use_par

    taken = a == "--par" .or. a == "--opt" .or. a == "--ref"
    if (.not. taken) return
    use_par = a == "--par"
    use_opt = a == "--opt"
    idx = idx + 1
  end function path_option

  !> An option by its long name.
  subroutine get_option(idx, a)
    integer, intent(in) :: idx
    character(len=:), allocatable, intent(out) :: a

    call get_arg_alloc(idx, a)
    select case (a)
    case ("-n")
      a = "--max-tokens"
    case ("-s")
      a = "--system"
    case ("-q")
      a = "--quiet"
    end select
  end subroutine get_option

  integer function context_size(asked, limit) result(n)
    integer, intent(in) :: asked, limit

    n = min(merge(asked, 4096, asked > 0), limit)
    if (asked > limit) write (error_unit, '(a,i0,a)') "note: this model has a context of ", limit, " tokens"
  end function context_size

  subroutine check_room(n_prompt, n_new, n_ctx, cmd)
    integer, intent(in) :: n_prompt, n_new, n_ctx
    character(len=*), intent(in) :: cmd
    character(len=160) :: line

    if (int(n_prompt, int64) + int(n_new, int64) <= int(n_ctx, int64)) return
    write (line, '(i0,a,i0,a,i0,a)') n_prompt, " prompt tokens and ", n_new, &
      " new tokens do not fit the context of ", n_ctx, ". See --ctx and --max-tokens"
    call fail_usage(trim(line), cmd)
  end subroutine check_room

  subroutine print_probs_json(model, prompt, n_tokens, summary, rows)
    type(ft_model_t), intent(in) :: model
    character(len=*), intent(in) :: prompt
    integer, intent(in) :: n_tokens
    type(ft_prob_summary_t), intent(in) :: summary
    type(ft_logit_lens_row_t), intent(in), optional :: rows(:)
    character(len=:), allocatable :: piece
    type(ft_status_t) :: st
    integer :: k

    write (output_unit, '(a,i0,a)', advance="no") '{"model":"' // ft_json_escape(trim(model%hp%name)) // &
      '","prompt":"' // ft_json_escape(prompt) // '","prompt_tokens":', n_tokens, &
      ',"entropy_bits":' // ft_json_real64(summary%entropy_bits) // ',"top":['
    do k = 1, size(summary%entries)
      associate (e => summary%entries(k))
        call ft_tokenizer_token_bytes(model%tok, e%token_id, piece, st)
        if (.not. ft_is_ok(st)) piece = ""
        write (output_unit, '(a,i0,a)', advance="no") trim(merge(",", " ", k > 1)) // '{"id":', e%token_id, &
          ',"text":"' // ft_json_escape(piece) // '","prob":' // ft_json_real64(e%prob) // &
          ',"logprob":' // ft_json_real64(e%logprob) // ',"logit":' // ft_json_real64(real(e%logit, real64)) // '}'
      end associate
    end do
    write (output_unit, '(a)', advance="no") "]"
    if (present(rows)) then
      write (output_unit, '(a)', advance="no") ',"layers":['
      do k = 1, size(rows)
        write (output_unit, '(a,i0,a,i0,a)', advance="no") trim(merge(",", " ", k > 1)) // '{"layer":', &
          rows(k)%layer, ',"top1_id":', rows(k)%top1_id, ',"top1_prob":' // ft_json_real64(rows(k)%top1_prob) // &
          ',"entropy_bits":' // ft_json_real64(rows(k)%entropy_bits) // &
          ',"kl_to_final":' // ft_json_real64(rows(k)%kl_to_final) // '}'
      end do
      write (output_unit, '(a)', advance="no") "]"
    end if
    write (output_unit, '(a)') "}"
  end subroutine print_probs_json

  !> Read --lora or --lora-scale at idx and step past it.
  logical function lora_option(a, idx, total_args, cmd, path, scale) result(taken)
    character(len=*), intent(in) :: a, cmd
    integer, intent(inout) :: idx
    integer, intent(in) :: total_args
    character(len=:), allocatable, intent(inout) :: path
    real(real32), allocatable, intent(inout) :: scale
    character(len=:), allocatable :: text
    real(real64) :: value
    integer :: ios

    taken = a == "--lora" .or. a == "--lora-scale"
    if (.not. taken) return
    if (idx + 1 > total_args) call fail_usage(a // " requires a value", cmd)
    call get_arg_alloc(idx + 1, text)
    idx = idx + 2
    if (a == "--lora") then
      if (allocated(path)) call fail_usage("one --lora file at a time", cmd)
      path = text
      return
    end if
    if (.not. allocated(scale)) allocate (scale)
    value = 0.0_real64
    call read_number(text, value, ios)
    if (ios /= 0) call fail_usage("--lora-scale must be a number", cmd)
    if (abs(value) > real(huge(1.0_real32), real64) .or. &
        (abs(value) > 0.0_real64 .and. abs(value) < real(tiny(1.0_real32), real64))) &
      call fail_usage("--lora-scale is out of range", cmd)
    scale = real(value, real32)
  end function lora_option

  subroutine attach_lora(model, cmd, path, scale)
    type(ft_model_t), intent(inout) :: model
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable, intent(in) :: path
    real(real32), allocatable, intent(in) :: scale
    type(ft_status_t) :: st
    real(real32) :: factor

    if (.not. allocated(path)) then
      if (allocated(scale)) call fail_usage("--lora-scale needs --lora", cmd)
      return
    end if
    factor = 1.0_real32
    if (allocated(scale)) factor = scale
    call ft_lora_load(model, path, factor, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
  end subroutine attach_lora

  !> The digest saved KV state is bound to. An adapter or a rope setting changes
  !> the state, so each gives another digest.
  function kv_state_id(model, model_sha, yarn_scale, yarn_orig) result(id)
    type(ft_model_t), intent(in) :: model
    character(len=64), intent(in) :: model_sha
    real(real32), intent(in) :: yarn_scale
    integer, intent(in) :: yarn_orig
    character(len=64) :: id
    character(len=24) :: text

    id = ft_lora_state_id(model, model_sha)
    if (yarn_scale <= 1.0_real32 .and. yarn_orig <= 0) return
    write (text, '(z8.8,1x,i0)') transfer(max(yarn_scale, 1.0_real32), 0_int32), max(yarn_orig, 0)
    call ft_sha256_string("fortransformer-yarn-1 " // id // " " // trim(text), id)
  end function kv_state_id

  subroutine fail_status(st)
    type(ft_status_t), intent(in) :: st

    write (error_unit, '(a,a,a,a)') "error [", ft_status_name(st%code), &
      "]: ", ft_display_text(st%message)
    stop 1
  end subroutine fail_status

  !> Take back a chat message that got no answer. The exit status reports it.
  subroutine drop_message(history, n_msgs, missed)
    type(ft_chat_msg_t), allocatable, intent(inout) :: history(:)
    integer, intent(inout) :: n_msgs
    logical, intent(out) :: missed

    n_msgs = n_msgs - 1
    history = history(:n_msgs)
    missed = .true.
  end subroutine drop_message

  !> List-directed reads take "0,7" as 0, "3,000" as 3 and "1+2" as 1e2.
  !> Accept one complete number, or set ios.
  subroutine read_int32(text, value, ios)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: value
    integer, intent(out) :: ios

    ios = 1
    if (is_number(text, .false.)) read (text, *, iostat=ios) value
  end subroutine read_int32

  subroutine read_int64(text, value, ios)
    character(len=*), intent(in) :: text
    integer(int64), intent(inout) :: value
    integer, intent(out) :: ios

    ios = 1
    if (is_number(text, .false.)) read (text, *, iostat=ios) value
  end subroutine read_int64

  subroutine read_real32(text, value, ios)
    character(len=*), intent(in) :: text
    real(real32), intent(inout) :: value
    integer, intent(out) :: ios

    ios = 1
    if (is_number(text, .true.)) read (text, *, iostat=ios) value
  end subroutine read_real32

  subroutine read_real64(text, value, ios)
    character(len=*), intent(in) :: text
    real(real64), intent(inout) :: value
    integer, intent(out) :: ios

    ios = 1
    if (is_number(text, .true.)) read (text, *, iostat=ios) value
  end subroutine read_real64

  pure logical function is_number(text, real_form) result(ok)
    character(len=*), intent(in) :: text
    logical, intent(in) :: real_form
    character(len=:), allocatable :: t
    integer :: i, digits, dots, exps

    t = trim(adjustl(text))
    digits = 0
    dots = 0
    exps = 0
    ok = .false.
    do i = 1, len(t)
      select case (t(i:i))
      case ("0":"9")
        digits = digits + 1
      case ("+", "-")
        if (i > 1) then
          if (scan(t(i-1:i-1), "eE") == 0) return
        end if
      case (".")
        dots = dots + 1
        if (.not. real_form .or. dots > 1 .or. exps > 0) return
      case ("e", "E")
        exps = exps + 1
        if (.not. real_form .or. exps > 1 .or. digits == 0) return
        digits = 0
      case default
        return
      end select
    end do
    ok = digits > 0
  end function is_number

  subroutine get_arg_alloc(idx, val)
    integer, intent(in) :: idx
    character(len=:), allocatable, intent(out) :: val
    integer :: arg_len, st

    call get_command_argument(idx, length=arg_len, status=st)
    if (st /= 0) then
      val = ""
      return
    end if
    allocate (character(len=arg_len) :: val)
    if (arg_len > 0) call get_command_argument(idx, value=val, status=st)
  end subroutine get_arg_alloc

end program main
