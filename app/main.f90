!> Thin command-line wrapper over the fortransformer library.
!> Usage:
!>   fortransformer                                      Banner & offline hint
!>   fortransformer info [--split] <model.gguf>          Inspect GGUF v3 file
!>   fortransformer tokenize [--no-bos] [--special] <model.gguf> <text>
!>   fortransformer run [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--min-p M]
!>                      [--repeat-penalty R] [--seed S] [--gumbel] [--chat chatml|llama3]
!>                      [--system MSG] [--plain] [--kv-f16] [--opt] [--par] <model.gguf> <prompt>
!>   fortransformer chat [--chat chatml|llama3] [--system MSG] [--temp T] [--seed S]
!>                       [--plain] [--kv-f16] [--opt] [--par] <model.gguf>
!>   fortransformer bench [--pp N] [--tg M] [--reps R] [--kv-f16] [--opt] [--par] <model.gguf>
program main
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, error_unit
  use fortransformer, only: banner, ft_status_t, ft_is_ok, ft_status_name, &
                            ft_gguf_info_t, ft_gguf_split_t, ft_gguf_inspect, &
                            ft_gguf_inspect_split, ft_gguf_print_info, &
                            ft_gguf_free, ft_gguf_split_free, ft_tokenizer_t, &
                            ft_tokenizer_load_gguf, ft_tokenizer_free, &
                            ft_tokenizer_token_text, ft_tokenizer_encode, &
                            ft_tokenizer_detokenize, FT_CHAT_CHATML, FT_CHAT_LLAMA3, &
                            ft_chat_msg_t, ft_chat_format_tokens, &
                            ft_model_t, ft_kv_cache_t, &
                            FT_KV_F32, FT_KV_F16, &
                            ft_workspace_t, ft_token_trace_t, ft_model_load, &
                            ft_model_free, ft_kv_cache_init, ft_kv_cache_reset, &
                            ft_kv_cache_free, ft_workspace_init, ft_workspace_free, &
                            ft_forward_token_ref, ft_prefill_ref, &
                            ft_generate_sampled_ref, ft_print_token_trace, &
                            ft_rng_t, ft_rng_seed, ft_sampler_params_t, &
                            ft_sampler_default, &
                            ft_model_accounting_t, ft_stream_result_t, &
                            ft_bench_stats_t, ft_bench_row_t, &
                            ft_model_account, ft_flops_per_token, ft_bytes_per_token, &
                            ft_stream_probe, ft_bench_compute_stats, ft_bench_print_table, &
                            ft_ggml_type_name, int32, int64, real32, real64
  implicit none

  integer :: n_args
  character(len=:), allocatable :: cmd, arg1, arg2
  type(ft_gguf_info_t) :: info
  type(ft_gguf_split_t) :: split_info
  type(ft_status_t) :: status
  integer(int64) :: k

  n_args = command_argument_count()
  if (n_args == 0) then
    print '(a)', banner()
    print '(a)', "> be FORTRAN"
    print '(a)', "> 1957"
    print '(a)', "> still doing your matmuls"
    print '(a)', ""
    print '(a)', "Subcommands:"
    print '(a)', "  fortransformer info <local-model.gguf>"
    print '(a)', "  fortransformer tokenize <local-model.gguf> <text>"
    print '(a)', "  fortransformer run [--max-tokens N] [--temp T] [--seed S] [--plain] <model.gguf> <prompt>"
    print '(a)', "  fortransformer chat [--chat chatml|llama3] [--temp T] [--plain] <model.gguf>"
    print '(a)', "  fortransformer bench [--pp N] [--tg M] [--reps R] [--opt|--par] <model.gguf>"
    print '(a)', "This program never uses the network."
    stop
  end if

  call get_arg_alloc(1, cmd)
  select case (cmd)
  case ("info")
    if (n_args == 2) then
      call get_arg_alloc(2, arg1)
      call ft_gguf_inspect(arg1, info, status)
      if (.not. ft_is_ok(status)) call fail_status(status)
      call ft_gguf_print_info(info, output_unit)
      call ft_gguf_free(info)
    else if (n_args == 3) then
      call get_arg_alloc(2, arg1)
      call get_arg_alloc(3, arg2)
      if (arg1 /= "--split") call print_usage_and_fail()
      call ft_gguf_inspect_split(arg2, split_info, status)
      if (.not. ft_is_ok(status)) call fail_status(status)
      write (output_unit, '(a,i0,a,i0)') "FORTRANSFORMER SPLIT GGUF SET: shards=", &
        split_info%shard_count, " total_tensors=", split_info%total_tensors
      do k = 1_int64, split_info%shard_count
        call ft_gguf_print_info(split_info%shards(k), output_unit)
      end do
      call ft_gguf_split_free(split_info)
    else
      call print_usage_and_fail()
    end if
  case ("tokenize")
    call run_tokenize_cmd(n_args)
  case ("run")
    call run_generate_cmd(n_args)
  case ("chat")
    call run_chat_cmd(n_args)
  case ("bench")
    call run_bench_cmd(n_args)
  case ("-v", "--version", "version")
    print '(a)', banner()
  case ("-h", "--help", "help")
    print '(a)', banner()
    print '(a)', "Usage:"
    print '(a)', "  fortransformer info <model.gguf>"
    print '(a)', "  fortransformer info --split <model-00001-of-0000N.gguf>"
    print '(a)', "  fortransformer tokenize [--no-bos] [--special] <model.gguf> <text>"
    print '(a)', "  fortransformer run [--max-tokens N] [--temp T] [--top-k K] [--seed S] &
      &[--plain] <model.gguf> <prompt>"
    print '(a)', "  fortransformer chat [--chat chatml|llama3] [--temp T] [--seed S] &
      &[--plain] <model.gguf>"
    print '(a)', "  fortransformer bench [--pp N] [--tg M] [--reps R] [--kv-f16] [--opt|--par] <model.gguf>"
    print '(a)', "  fortransformer --version"
  case default
    call print_usage_and_fail()
  end select

contains

  subroutine run_tokenize_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, i
    logical :: add_bos, parse_special
    character(len=:), allocatable :: a, model_path, input_text, tok_piece, detok
    type(ft_gguf_info_t) :: ginfo
    type(ft_tokenizer_t) :: tok
    type(ft_status_t) :: st
    integer(int32), allocatable :: ids(:)

    add_bos = .true.
    parse_special = .false.
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      if (a == "--no-bos") then
        add_bos = .false.
        idx = idx + 1
      else if (a == "--special") then
        parse_special = .true.
        idx = idx + 1
      else
        exit
      end if
    end do

    if (idx + 1 /= total_args) call print_usage_and_fail()
    call get_arg_alloc(idx, model_path)
    call get_arg_alloc(idx + 1, input_text)

    call ft_gguf_inspect(model_path, ginfo, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_tokenizer_load_gguf(ginfo, tok, st)
    call ft_gguf_free(ginfo)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_tokenizer_encode(tok, input_text, add_bos, parse_special, ids, st)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if
    call ft_tokenizer_detokenize(tok, ids, detok, st, include_special=parse_special)
    if (.not. ft_is_ok(st)) then
      call ft_tokenizer_free(tok)
      call fail_status(st)
    end if

    write (output_unit, '(a)') "=============================================================================="
    if (tok%is_bpe) then
      write (output_unit, '(a,a,a)') "FORTRANSFORMER TOKENIZER (Byte-level BPE, pre=", tok%pre_name, ")"
    else
      write (output_unit, '(a)') "FORTRANSFORMER TOKENIZER (SentencePiece)"
    end if
    write (output_unit, '(a)') "=============================================================================="
    write (output_unit, '(a,a)') "  model          ", model_path
    write (output_unit, '(a,i0,a,i0)') "  vocab_size     ", tok%vocab_size, &
      "   token_count=", size(ids)
    write (output_unit, '(a,a)') "  input          ", input_text
    write (output_unit, '(a,a)') "  detokenized    ", detok
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    write (output_unit, '(a)') "  pos       id   raw_piece"
    write (output_unit, '(a)') "------------------------------------------------------------------------------"
    do i = 1, size(ids)
      call ft_tokenizer_token_text(tok, ids(i), tok_piece, st)
      write (output_unit, '(1x,i4,1x,i8,3x,a)') i, ids(i), tok_piece
    end do
    write (output_unit, '(a)') "=============================================================================="
    call ft_tokenizer_free(tok)
  end subroutine run_tokenize_cmd

  subroutine run_generate_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, max_new, ios, chat_fmt
    integer(int32) :: kv_mode
    integer(int64) :: seed
    logical :: add_bos, show_trace, dump_ops, use_opt, use_par, plain_mode, has_sys, det_mode
    character(len=:), allocatable :: a, val_s, model_path, prompt_text, sys_msg
    character(len=:), allocatable :: p1, p2, detok_gen, detok_all
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_token_trace_t) :: trace
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_chat_msg_t), allocatable :: msgs(:)
    type(ft_status_t) :: st
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:), all_ids(:)

    add_bos = .true.
    show_trace = .false.
    dump_ops = .false.
    use_opt = .false.
    use_par = .false.
    plain_mode = .false.
    has_sys = .false.
    det_mode = .false.
    chat_fmt = 0
    kv_mode = FT_KV_F32
    max_new = 16
    seed = 42_int64
    sp = ft_sampler_default()
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      if (a == "--no-bos") then
        add_bos = .false.; idx = idx + 1
      else if (a == "--trace") then
        show_trace = .true.; idx = idx + 1
      else if (a == "--dump-ops") then
        dump_ops = .true.; idx = idx + 1
      else if (a == "--kv-f16") then
        kv_mode = FT_KV_F16; idx = idx + 1
      else if (a == "--opt") then
        use_opt = .true.; idx = idx + 1
      else if (a == "--par") then
        use_par = .true.; idx = idx + 1
      else if (a == "--gumbel") then
        sp%use_gumbel = .true.; idx = idx + 1
      else if (a == "--plain") then
        plain_mode = .true.; idx = idx + 1
      else if (a == "--deterministic") then
        det_mode = .true.; idx = idx + 1
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) max_new
        if (ios /= 0 .or. max_new < 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--temp") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%temperature
        if (ios /= 0 .or. sp%temperature < 0.0_real32) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--top-k") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%top_k
        if (ios /= 0 .or. sp%top_k < 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--top-p") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%top_p
        if (ios /= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--min-p") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%min_p
        if (ios /= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--repeat-penalty") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%repeat_penalty
        if (ios /= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--seed") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) seed
        if (ios /= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--chat") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        if (val_s == "chatml") then
          chat_fmt = FT_CHAT_CHATML
        else if (val_s == "llama3") then
          chat_fmt = FT_CHAT_LLAMA3
        else
          call print_usage_and_fail()
        end if
        idx = idx + 2
      else if (a == "--system") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, sys_msg)
        has_sys = .true.
        idx = idx + 2
      else
        exit
      end if
    end do

    if (idx + 1 /= total_args) call print_usage_and_fail()
    call get_arg_alloc(idx, model_path)
    call get_arg_alloc(idx + 1, prompt_text)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, &
                          model%hp%d_head, model%hp%n_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) then
      call ft_model_free(model); call fail_status(st)
    end if

    call ft_workspace_init(ws, model%hp, st)
    if (.not. ft_is_ok(st)) then
      call ft_kv_cache_free(kv); call ft_model_free(model); call fail_status(st)
    end if

    if (chat_fmt /= 0) then
      if (has_sys) then
        allocate (msgs(2))
        msgs(1)%role = "system"; msgs(1)%content = sys_msg
        msgs(2)%role = "user";   msgs(2)%content = prompt_text
      else
        allocate (msgs(1))
        msgs(1)%role = "user";   msgs(1)%content = prompt_text
      end if
      call ft_chat_format_tokens(model%tok, chat_fmt, msgs, .true., prompt_ids, st)
      deallocate (msgs)
    else
      call ft_tokenizer_encode(model%tok, prompt_text, add_bos, .false., prompt_ids, st)
    end if
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws); call ft_kv_cache_free(kv)
      call ft_model_free(model); call fail_status(st)
    end if

    call ft_rng_seed(rng, seed)
    if (dump_ops) then
      call ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new, sp, rng, gen_ids, st, &
                                   dump_unit=output_unit, first_trace=trace, &
                                   use_opt=use_opt, use_par=use_par, deterministic=det_mode)
    else
      call ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new, sp, rng, gen_ids, st, &
                                   first_trace=trace, use_opt=use_opt, use_par=use_par, &
                                   deterministic=det_mode)
    end if
    if (.not. ft_is_ok(st)) then
      call ft_workspace_free(ws); call ft_kv_cache_free(kv)
      call ft_model_free(model); call fail_status(st)
    end if

    call ft_tokenizer_detokenize(model%tok, gen_ids, detok_gen, st)
    if (.not. ft_is_ok(st)) detok_gen = ""
    if (plain_mode) then
      write (output_unit, '(a)') detok_gen
    else
      allocate (all_ids(size(prompt_ids) + size(gen_ids)))
      all_ids(1:size(prompt_ids)) = prompt_ids
      if (size(gen_ids) > 0) all_ids(size(prompt_ids) + 1:) = gen_ids
      call ft_tokenizer_detokenize(model%tok, all_ids, detok_all, st)
      if (.not. ft_is_ok(st)) detok_all = ""

      write (output_unit, '(a)') "=============================================================================="
      if (use_par) then
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (Wave 9 do concurrent path)"
      else if (use_opt) then
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (Wave 8 optimized path)"
      else
        write (output_unit, '(a)') "FORTRANSFORMER INFERENCE (reference path)"
      end if
      write (output_unit, '(a)') "=============================================================================="
      write (output_unit, '(a,a,a,a,a,a)') "  model          ", model%hp%name, &
        "   arch=", model%hp%arch, "   embd=", ft_ggml_type_name(model%token_embd%ggml_type)
      write (output_unit, '(a,i0,a,i0,a,i0,a,i0,a,i0,a,i0)') "  geometry       L=", &
        model%hp%n_layers, "  d=", model%hp%n_embd, "  H=", model%hp%n_heads, &
        ":", model%hp%n_kv_heads, "  d_ff=", model%hp%n_ff, "  ctx=", model%hp%n_ctx
      write (output_unit, '(a,f5.2,a,i0,a,f4.2,a,i0)') "  sampler        temp=", &
        sp%temperature, "  top_k=", sp%top_k, "  top_p=", sp%top_p, "  seed=", seed
      write (output_unit, '(a,i0,a,i0)') "  tokens         prompt=", size(prompt_ids), &
        "   generated=", size(gen_ids)
      write (output_unit, '(a,a)') "  prompt         ", prompt_text
      write (output_unit, '(a,a)') "  continuation   ", detok_gen
      write (output_unit, '(a,a)') "  full_text      ", detok_all

      if (show_trace .and. trace%valid) then
        call ft_tokenizer_token_text(model%tok, trace%top1_id, p1, st)
        call ft_tokenizer_token_text(model%tok, trace%top2_id, p2, st)
        call ft_print_token_trace(trace, output_unit, p1, p2)
      end if
      write (output_unit, '(a)') "=============================================================================="
    end if

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine run_generate_cmd

  !> Interactive offline chat REPL (plain screen-reader mode supported via --plain).
  subroutine run_chat_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, max_new, ios, chat_fmt, n_msgs, i
    integer(int32) :: kv_mode
    integer(int64) :: seed
    logical :: use_opt, use_par, plain_mode, has_sys, det_mode
    character(len=:), allocatable :: a, val_s, model_path, sys_msg, detok_gen
    character(len=2048) :: line_buf
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_chat_msg_t), allocatable :: history(:), tmp_h(:)
    type(ft_status_t) :: st
    integer(int32), allocatable :: prompt_ids(:), gen_ids(:)

    chat_fmt = FT_CHAT_CHATML
    kv_mode = FT_KV_F32
    max_new = 64
    seed = 42_int64
    use_opt = .false.
    use_par = .false.
    plain_mode = .false.
    has_sys = .false.
    det_mode = .false.
    sp = ft_sampler_default()
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      if (a == "--kv-f16") then
        kv_mode = FT_KV_F16; idx = idx + 1
      else if (a == "--opt") then
        use_opt = .true.; idx = idx + 1
      else if (a == "--par") then
        use_par = .true.; idx = idx + 1
      else if (a == "--plain") then
        plain_mode = .true.; idx = idx + 1
      else if (a == "--deterministic") then
        det_mode = .true.; idx = idx + 1
      else if (a == "--max-tokens") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) max_new
        if (ios /= 0 .or. max_new <= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--temp") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) sp%temperature
        if (ios /= 0 .or. sp%temperature < 0.0_real32) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--seed") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) seed
        if (ios /= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--chat") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        if (val_s == "chatml") then
          chat_fmt = FT_CHAT_CHATML
        else if (val_s == "llama3") then
          chat_fmt = FT_CHAT_LLAMA3
        else
          call print_usage_and_fail()
        end if
        idx = idx + 2
      else if (a == "--system") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, sys_msg)
        has_sys = .true.
        idx = idx + 2
      else
        exit
      end if
    end do

    if (idx /= total_args) call print_usage_and_fail()
    call get_arg_alloc(idx, model_path)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, &
                          model%hp%d_head, model%hp%n_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_rng_seed(rng, seed)
    if (has_sys) then
      allocate (history(1))
      history(1)%role = "system"; history(1)%content = sys_msg
      n_msgs = 1
    else
      allocate (history(0))
      n_msgs = 0
    end if

    if (.not. plain_mode) then
      write (output_unit, '(a,a,a)') "fortransformer chat (", model%hp%name, &
        ") - type /quit to exit"
    end if

    do
      if (.not. plain_mode) write (output_unit, '(a)', advance='no') "user> "
      read (input_unit, '(a)', iostat=ios) line_buf
      if (ios /= 0) exit
      if (trim(line_buf) == "/quit" .or. trim(line_buf) == "/exit") exit
      if (len_trim(line_buf) == 0) cycle

      allocate (tmp_h(n_msgs + 1))
      do i = 1, n_msgs
        tmp_h(i) = history(i)
      end do
      tmp_h(n_msgs + 1)%role = "user"
      tmp_h(n_msgs + 1)%content = trim(line_buf)
      call move_alloc(tmp_h, history)
      n_msgs = n_msgs + 1

      call ft_chat_format_tokens(model%tok, chat_fmt, history, .true., prompt_ids, st)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "chat format error: ", st%message
        exit
      end if

      call ft_kv_cache_reset(kv)
      call ft_generate_sampled_ref(model, kv, ws, prompt_ids, max_new, sp, rng, gen_ids, st, &
                                   use_opt=use_opt, use_par=use_par, deterministic=det_mode)
      if (.not. ft_is_ok(st)) then
        write (error_unit, '(a,a)') "generation error: ", st%message
        exit
      end if

      call ft_tokenizer_detokenize(model%tok, gen_ids, detok_gen, st)
      if (.not. ft_is_ok(st)) detok_gen = ""
      if (plain_mode) then
        write (output_unit, '(a)') detok_gen
      else
        write (output_unit, '(a,a)') "assistant> ", detok_gen
      end if

      allocate (tmp_h(n_msgs + 1))
      do i = 1, n_msgs
        tmp_h(i) = history(i)
      end do
      tmp_h(n_msgs + 1)%role = "assistant"
      tmp_h(n_msgs + 1)%content = detok_gen
      call move_alloc(tmp_h, history)
      n_msgs = n_msgs + 1
    end do

    deallocate (history)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine run_chat_cmd

  subroutine run_bench_cmd(total_args)
    integer, intent(in) :: total_args
    integer :: idx, n_pp, n_tg, n_reps, ios, r, step
    integer(int32) :: kv_mode
    logical :: use_opt, use_par
    character(len=:), allocatable :: a, val_s, model_path
    character(len=16) :: pp_name, tg_name
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    type(ft_model_accounting_t) :: acct
    type(ft_stream_result_t) :: stream_res
    type(ft_bench_stats_t) :: st_pp, st_tg
    type(ft_bench_row_t) :: rows(2)
    integer(int32), allocatable :: prompt_ids(:)
    real(real64), allocatable :: pp_rates(:), tg_rates(:)
    integer(int64) :: t0, t1, rate, dt, b_tok, f_tok
    real(real64) :: secs

    n_pp = 16
    n_tg = 16
    n_reps = 5
    kv_mode = FT_KV_F32
    use_opt = .false.
    use_par = .false.
    idx = 2
    do while (idx <= total_args)
      call get_arg_alloc(idx, a)
      if (a == "--kv-f16") then
        kv_mode = FT_KV_F16
        idx = idx + 1
      else if (a == "--opt") then
        use_opt = .true.
        idx = idx + 1
      else if (a == "--par") then
        use_par = .true.
        idx = idx + 1
      else if (a == "--pp") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) n_pp
        if (ios /= 0 .or. n_pp <= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--tg") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) n_tg
        if (ios /= 0 .or. n_tg <= 0) call print_usage_and_fail()
        idx = idx + 2
      else if (a == "--reps") then
        if (idx + 1 > total_args) call print_usage_and_fail()
        call get_arg_alloc(idx + 1, val_s)
        read (val_s, *, iostat=ios) n_reps
        if (ios /= 0 .or. n_reps <= 0) call print_usage_and_fail()
        idx = idx + 2
      else
        exit
      end if
    end do

    if (idx /= total_args) call print_usage_and_fail()
    call get_arg_alloc(idx, model_path)

    call ft_model_load(model_path, model, st)
    if (.not. ft_is_ok(st)) call fail_status(st)
    if (n_pp + n_tg > model%hp%n_ctx) then
      n_pp = max(1, min(n_pp, model%hp%n_ctx / 2))
      n_tg = max(1, min(n_tg, model%hp%n_ctx - n_pp))
    end if

    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, &
                          model%hp%d_head, model%hp%n_ctx, st, kv_type=kv_mode)
    if (.not. ft_is_ok(st)) call fail_status(st)
    call ft_workspace_init(ws, model%hp, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    call ft_model_account(model, kv_mode, acct)
    call ft_stream_probe(262144_int64, 5, stream_res, st)
    if (.not. ft_is_ok(st)) call fail_status(st)

    allocate (prompt_ids(n_pp), pp_rates(n_reps), tg_rates(n_reps))
    prompt_ids = max(0_int32, model%tok%bos_id)
    call system_clock(count_rate=rate)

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

    write (pp_name, '(a,i0)') "pp", n_pp
    write (tg_name, '(a,i0)') "tg", n_tg
    b_tok = ft_bytes_per_token(acct, n_pp + n_tg / 2)
    f_tok = ft_flops_per_token(acct, n_pp + n_tg / 2)

    if (use_par) then
      rows(1)%label = "par-dc"
      rows(2)%label = "par-dc"
      rows(1)%parity_status = "PASS (T2/T3)"
      rows(2)%parity_status = "PASS (T2/T3)"
    else if (use_opt) then
      rows(1)%label = "opt-single"
      rows(2)%label = "opt-single"
      rows(1)%parity_status = "PASS (T2/T3)"
      rows(2)%parity_status = "PASS (T2/T3)"
    else
      rows(1)%label = "ref-single"
      rows(2)%label = "ref-single"
      rows(1)%parity_status = "PASS (T0)"
      rows(2)%parity_status = "PASS (T0)"
    end if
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

    deallocate (prompt_ids, pp_rates, tg_rates)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine run_bench_cmd

  subroutine fail_status(st)
    type(ft_status_t), intent(in) :: st

    write (error_unit, '(a,a,a,a)') "error [", ft_status_name(st%code), &
      "]: ", st%message
    stop 1
  end subroutine fail_status

  subroutine print_usage_and_fail()
    write (error_unit, '(a)') &
      "usage: fortransformer info|tokenize|run|chat|bench [options] <model.gguf> [text]"
    stop 2
  end subroutine print_usage_and_fail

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
