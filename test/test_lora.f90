!> A LoRA adapter beside the weights: close to merged weights, no change at scale
!> 0, the same bits alone and in a batch, and a refusal of anything that does not
!> fit the model.
program test_lora
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use fortransformer
  use ft_trace_lab, only: ft_trace_replay
  use ft_fixture_gen, only: ft_gen_adapter_gguf, ft_gen_synthetic_llama_f32_gguf, &
                            ft_gen_synthetic_llama_quant_gguf, ft_gen_synthetic_qwen2_gguf, &
                            ft_gen_synthetic_moe_gguf, ft_fixture_truncate_file
  use ft_gguf, only: GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_NL
  implicit none
  character(len=*), parameter :: base = "test_lora_base.tmp.gguf", adapter = "test_lora_adapter.tmp.gguf"
  character(len=*), parameter :: cut = "test_lora_cut.tmp.gguf"
  integer, parameter :: L = 2, N = 11, CTX = 32
  type(ft_status_t) :: st
  integer :: failed = 0, k
  type(ft_model_t), allocatable :: subject !! the model refusals are tried on
  character(len=40) :: names(64)           !! the adapter being listed
  integer :: dims(2, 64), m
  integer(int32), parameter :: gtypes(9) = [GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, &
                                            GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, &
                                            GGML_TYPE_Q3_K, GGML_TYPE_IQ4_NL]

  call like_merged("llama", 8, GGML_TYPE_F32, .true.)
  call like_merged("llama", 1, GGML_TYPE_F16, .false.)
  call like_merged("qwen2", 11, GGML_TYPE_F16, .true.)
  call like_merged("olmoe", 3, GGML_TYPE_F32, .false.)
  do k = 1, size(gtypes)
    call every_base_type(gtypes(k))
  end do
  call mixed_types()
  call alpha_and_identity()
  call saved_cache()
  call refusals()
  call wipe(base)
  call wipe(adapter)
  call wipe(cut)
  if (failed > 0) error stop 1
  print '(a)', "adapter checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    open (newunit=u, file=path, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine make_base(arch, model)
    character(len=*), intent(in) :: arch
    type(ft_model_t), intent(out) :: model
    select case (arch)
    case ("llama")
      call ft_gen_synthetic_llama_f32_gguf(base, L, 64, 4, 2, 96, CTX, .true., .false., st)
    case ("qwen2")
      call ft_gen_synthetic_qwen2_gguf(base, L, 64, 4, 2, 96, CTX, .true., st)
    case default
      call ft_gen_synthetic_moe_gguf(base, arch, L, 64, 4, 2, 32, 6, 2, CTX, GGML_TYPE_F32, .true., st)
    end select
    call check(ft_is_ok(st), arch // " fixture: " // st%message)
    call ft_model_load(base, model, st)
    call check(ft_is_ok(st), arch // " load: " // st%message)
  end subroutine make_base

  !> Write an adapter for every projection of the model that one can change.
  subroutine make_adapter(model, rank, gtype, is_le, alpha)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: rank
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    real(real32), intent(in) :: alpha
    character(len=8) :: pre
    integer :: i

    m = 0
    call add(rank, "output.weight", model%token_embd) ! the output has this shape too
    names(m + 1) = "token_embd.weight.lora_a"
    dims(:, m + 1) = [rank, model%hp%n_vocab]
    names(m + 2) = "token_embd.weight.lora_b"
    dims(:, m + 2) = [rank, model%hp%n_embd]
    m = m + 2
    do i = 1, model%hp%n_layers
      write (pre, '(a,i0,a)') "blk.", i - 1, "."
      associate (layer => model%layers(i))
        call add(rank, trim(pre) // "attn_q.weight", layer%wq)
        call add(rank, trim(pre) // "attn_k.weight", layer%wk)
        call add(rank, trim(pre) // "attn_v.weight", layer%wv)
        call add(rank, trim(pre) // "attn_output.weight", layer%wo)
        if (layer%is_moe) then
          call add(rank, trim(pre) // "ffn_gate_inp.weight", layer%wmoe_gate)
        else
          call add(rank, trim(pre) // "ffn_gate.weight", layer%wgate)
          call add(rank, trim(pre) // "ffn_up.weight", layer%wup)
          call add(rank, trim(pre) // "ffn_down.weight", layer%wdown)
        end if
      end associate
    end do
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", model%hp%arch, alpha, names(:m), dims(:, :m), gtype, is_le, st)
    call check(ft_is_ok(st), "adapter fixture: " // st%message)

  end subroutine make_adapter

  subroutine add(rank, name, w)
    integer, intent(in) :: rank
    character(len=*), intent(in) :: name
    type(ft_weight_2d_t), intent(in) :: w
    names(m + 1) = name // ".lora_a"
    dims(:, m + 1) = [w%n_in, rank]
    names(m + 2) = name // ".lora_b"
    dims(:, m + 2) = [rank, w%n_out]
    m = m + 2
  end subroutine add

  !> Logits at every prompt position, then after each of three decoded tokens.
  !> Path 1 is the reference, 2 optimized, 3 parallel and 4 parallel and
  !> deterministic. With batch the prompt goes through in one call.
  function run(model, path_id, batch) result(logits)
    type(ft_model_t), intent(in) :: model
    integer, intent(in) :: path_id
    logical, intent(in) :: batch
    real(real32), allocatable :: logits(:, :)
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer(int32) :: ids(N + 3)
    integer :: i, first

    allocate (logits(model%hp%n_vocab, N + 3))
    logits = 0.0
    ids = [(int(mod(37 * i, 250), int32), i=1, N + 3)]
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, CTX, st)
    if (ft_is_ok(st)) call ft_workspace_init(ws, model%hp, st, max_ctx=CTX)
    first = 1
    if (batch .and. ft_is_ok(st)) then
      call ft_forward_batch_logits(model, kv, ws, ids(:N), 0, logits(:, :N), st, use_opt=path_id == 2, &
                                   use_par=path_id > 2, deterministic=path_id == 4)
      first = N + 1
    end if
    do i = first, N + 3
      if (.not. ft_is_ok(st)) exit
      call ft_forward_token_ref(model, kv, ws, ids(i), i - 1, st, use_opt=path_id == 2, use_par=path_id > 2, &
                                deterministic=path_id == 4)
      logits(:, i) = ws%logits
    end do
    call check(ft_is_ok(st), "run: " // st%message)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
  end function run

  pure logical function same(a, b)
    real(real32), intent(in) :: a(:, :), b(:, :)
    same = all(transfer(a, [0_int32]) == transfer(b, [0_int32]))
  end function same

  pure real(real32) function gap(a, b)
    real(real32), intent(in) :: a(:, :), b(:, :)
    gap = maxval(abs(a - b)) / maxval(abs(b))
  end function gap

  subroutine merge_all(model)
    type(ft_model_t), intent(inout) :: model
    integer :: i

    ! Merging gives a tied model an output of its own.
    if (model%hp%tied_embeddings) then
      model%output_weight = model%token_embd
      model%hp%tied_embeddings = .false.
    end if
    call fold(model%output_weight)
    if (allocated(model%token_embd%embd_a)) model%token_embd%f32 = real(real(model%token_embd%f32, real64) + &
      real(model%token_embd%embd_scale, real64) * matmul(transpose(real(model%token_embd%embd_b, real64)), &
                                                        real(model%token_embd%embd_a, real64)), real32)
    do i = 1, model%hp%n_layers
      call fold(model%layers(i)%wq)
      call fold(model%layers(i)%wk)
      call fold(model%layers(i)%wv)
      call fold(model%layers(i)%wo)
      call fold(model%layers(i)%wgate)
      call fold(model%layers(i)%wup)
      call fold(model%layers(i)%wdown)
      call fold(model%layers(i)%wmoe_gate)
    end do
    call ft_lora_free(model)

  end subroutine merge_all

  subroutine fold(w)
    type(ft_weight_2d_t), intent(inout) :: w
    if (allocated(w%lora_a)) w%f32 = real(real(w%f32, real64) + real(w%lora_scale, real64) * &
      matmul(real(w%lora_a, real64), real(w%lora_b, real64)), real32)
  end subroutine fold

  !> Factors beside F32 weights against the same weights with the factors added.
  subroutine like_merged(arch, rank, gtype, is_le)
    character(len=*), intent(in) :: arch
    integer, intent(in) :: rank
    integer(int32), intent(in) :: gtype
    logical, intent(in) :: is_le
    type(ft_model_t), allocatable :: model, merged
    real(real32), allocatable :: plain(:, :), plain_batch(:, :), want(:, :), got(:, :)
    type(ft_memory_plan_t) :: before, after
    integer :: p, tensors

    allocate (model, merged)
    call make_base(arch, model)
    if (failed > 0) return
    call ft_memory_plan(model, CTX, FT_KV_F32, before, st)
    call make_adapter(model, rank, gtype, is_le, 0.0)
    call ft_lora_load(model, adapter, 0.75, st)
    call check(ft_is_ok(st), arch // " adapter: " // st%message)
    if (failed > 0) return
    tensors = merge(5, 7, arch == "olmoe") * L + 2
    call check(model%hp%tied_embeddings .eqv. arch == "qwen2", arch // " output is tied or not")
    call check(model%has_lora .and. model%lora_tensors == tensors, arch // " adapts every projection")
    call ft_memory_plan(model, CTX, FT_KV_F32, after, st)
    call check(after%steady - before%steady == model%lora_bytes .and. model%lora_bytes > 0, "adapter memory is planned")
    merged = model
    call merge_all(merged)
    do p = 1, 4
      want = run(merged, p, .false.)
      got = run(model, p, .false.)
      call check(gap(got, want) < 2.0e-5, arch // " matches merged weights")
      call check(same(run(model, p, .true.), got), arch // " same bits in a batch")
      ! Without its adapter the model must give clearly different logits, or the
      ! comparison above would show nothing.
      call ft_lora_free(model)
      plain = run(model, p, .false.)
      plain_batch = run(model, p, .true.)
      call check(gap(plain, want) > 1.0e-2, arch // " adapter changes the logits")
      call ft_lora_load(model, adapter, 0.0, st)
      call check(ft_is_ok(st), "load again at scale 0")
      call check(same(run(model, p, .false.), plain), arch // " same bits at scale 0")
      call check(same(run(model, p, .true.), plain_batch), arch // " same batch bits at scale 0")
      call ft_lora_free(model)
      call ft_lora_load(model, adapter, 0.75, st)
      call check(same(run(model, p, .false.), got), arch // " same bits after a reload")
    end do
    call ft_model_free(model)
    call check(.not. model%has_lora, "freeing a model drops its adapter")
    call ft_model_free(merged)

  end subroutine like_merged

  !> Over a quantized base the factors must be added to the quantized result. The
  !> last projection shows that directly, because its input is still at hand.
  subroutine every_base_type(gtype)
    integer(int32), intent(in) :: gtype
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real32), allocatable :: plain(:), want(:), got(:, :), fast(:, :), step(:)
    integer :: p, j

    allocate (model)
    call ft_gen_synthetic_llama_quant_gguf(base, L, 256, 4, 2, 256, CTX, gtype, gtype, .true., .false., st)
    call check(ft_is_ok(st), "quantized fixture: " // st%message)
    call ft_model_load(base, model, st)
    call check(ft_is_ok(st), "quantized load: " // st%message)
    if (failed > 0) return
    names(1) = "output.weight.lora_a"
    names(2) = "output.weight.lora_b"
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, names(:2), &
                             reshape([256, 9, 9, model%hp%n_vocab], [2, 2]), GGML_TYPE_F32, .true., st)
    allocate (want(model%hp%n_vocab))
    do p = 1, 4
      call ft_kv_cache_init(kv, L, model%hp%n_kv_heads, model%hp%d_head, CTX, st)
      call ft_workspace_init(ws, model%hp, st, max_ctx=CTX)
      call ft_forward_token_ref(model, kv, ws, 5_int32, 0, st, use_opt=p == 2, use_par=p > 2, deterministic=p == 4)
      plain = ws%logits
      call ft_lora_load(model, adapter, 0.5, st)
      call check(ft_is_ok(st), "adapter over a quantized base: " // st%message)
      call ft_forward_token_ref(model, kv, ws, 5_int32, 0, st, use_opt=p == 2, use_par=p > 2, deterministic=p == 4)
      do j = 1, size(want)
        want(j) = real(real(plain(j), real64) + 0.5_real64 * &
                       sum(real(model%output_weight%lora_b(:, j), real64) * &
                           matmul(real(ws%xb(1:256), real64), real(model%output_weight%lora_a, real64))), real32)
      end do
      call check(maxval(abs(want - plain)) > 1.0e-2 * maxval(abs(plain)), "output adapter has an effect")
      call check(maxval(abs(ws%logits - want)) < 2.0e-5 * maxval(abs(want)), "factors add to the quantized result")
      call ft_lora_free(model)
      call ft_workspace_free(ws)
      call ft_kv_cache_free(kv)
    end do

    ! Every projection, one token at a time and in a batch.
    call make_adapter(model, 8, GGML_TYPE_F16, .true., 16.0)
    call ft_lora_load(model, adapter, 1.0, st)
    call check(ft_is_ok(st), "full adapter over a quantized base")
    got = run(model, 1, .false.)
    do p = 2, 4
      ! A quantized activation on a rounding boundary may move by one step of
      ! 1/127, so a few positions can differ by that much and the rest cannot.
      fast = run(model, p, .false.)
      step = [(gap(fast(:, j:j), got(:, j:j)), j=1, N + 3)]
      call check(count(step < 1.0e-5) > (N + 3) / 2 .and. all(step < 2.0e-2), "fast paths agree with the reference")
      call check(same(run(model, p, .true.), run(model, p, .false.)), "quantized base, same bits in a batch")
    end do
    call ft_model_free(model)
  end subroutine every_base_type

  !> Projections of different types cannot share a fused loop. The paths they
  !> take instead must apply every factor too.
  subroutine mixed_types()
    type(ft_model_t), allocatable :: model, other
    real(real32), allocatable :: got(:, :), fast(:, :), plain(:, :)
    integer :: p, i

    allocate (model, other)
    call ft_gen_synthetic_llama_quant_gguf(base, L, 256, 4, 2, 256, CTX, GGML_TYPE_BF16, GGML_TYPE_F16, .true., .false., st)
    call ft_model_load(base, other, st)
    call check(ft_is_ok(st), "second type")
    call ft_gen_synthetic_llama_quant_gguf(base, L, 256, 4, 2, 256, CTX, GGML_TYPE_F16, GGML_TYPE_F16, .true., .false., st)
    call ft_model_load(base, model, st)
    call check(ft_is_ok(st), "first type")
    do i = 1, L
      model%layers(i)%wk = other%layers(i)%wk
      model%layers(i)%wup = other%layers(i)%wup
    end do
    plain = run(model, 1, .false.)
    call make_adapter(model, 4, GGML_TYPE_F32, .true., 0.0)
    call ft_lora_load(model, adapter, 1.0, st)
    call check(ft_is_ok(st), "adapter over mixed types")
    got = run(model, 1, .false.)
    call check(gap(got, plain) > 1.0e-2, "adapter changes a model of mixed types")
    do p = 2, 4
      fast = run(model, p, .false.)
      call check(gap(fast, got) < 1.0e-4, "mixed types agree with the reference")
      call check(same(run(model, p, .true.), fast), "mixed types, same bits in a batch")
    end do
    call ft_model_free(model)
    call ft_model_free(other)
  end subroutine mixed_types

  !> A saved cache loads under the adapter it was made with and no other state.
  subroutine saved_cache()
    character(len=*), parameter :: path = "test_lora_kv.tmp.ftkv"
    type(ft_model_t), allocatable :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    integer(int32) :: ids(4)
    integer(int32), allocatable :: back(:)
    character(len=64) :: sha

    allocate (model)
    call make_base("llama", model)
    call make_adapter(model, 4, GGML_TYPE_F32, .true., 0.0)
    call ft_lora_load(model, adapter, 1.0, st)
    sha = repeat("c", 64)
    ids = [3_int32, 1_int32, 4_int32, 1_int32]
    call ft_kv_cache_init(kv, L, model%hp%n_kv_heads, model%hp%d_head, CTX, st)
    call ft_workspace_init(ws, model%hp, st, max_ctx=CTX)
    call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true.)
    call check(ft_is_ok(st), "prefill")
    call wipe(path)
    call ft_kv_cache_save(path, kv, ft_lora_state_id(model, sha), ids, st)
    call check(ft_is_ok(st), "save cache: " // st%message)
    call ft_kv_cache_load(path, kv, ft_lora_state_id(model, sha), back, st)
    call check(ft_is_ok(st), "load cache: " // st%message)
    call ft_lora_free(model)
    call ft_kv_cache_load(path, kv, ft_lora_state_id(model, sha), back, st)
    call check(.not. ft_is_ok(st), "a cache made with an adapter is refused without it")
    call wipe(path)
    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine saved_cache

  subroutine alpha_and_identity()
    type(ft_model_t), allocatable :: model
    real(real32), allocatable :: one(:, :), logits(:)
    character(len=64) :: sha, id, other
    type(ft_status_t) :: trace_st
    type(ft_receipt_t) :: record, again

    allocate (model)
    call make_base("llama", model)
    call make_adapter(model, 4, GGML_TYPE_F32, .true., 8.0)
    sha = repeat("a", 64)
    call check(ft_lora_state_id(model, sha) == sha, "no adapter keeps the model digest")
    call ft_lora_load(model, adapter, 0.5, st)
    call check(ft_is_ok(st), "adapter with alpha")
    call check(abs(model%layers(1)%wq%lora_scale - 1.0) <= 0.0, "alpha over rank times the scale")
    one = run(model, 3, .false.)
    id = ft_lora_state_id(model, sha)
    call check(id /= sha .and. verify(id, "0123456789abcdef") == 0, "an adapter changes the digest")
    call check(ft_lora_state_id(model, repeat("b", 64)) /= id, "digest depends on the model")
    call ft_lora_load(model, adapter, 0.5, st)
    call check(.not. ft_is_ok(st) .and. model%has_lora, "one adapter at a time")
    call ft_trace_replay(model, [1_int32, 2_int32], logits, trace_st)
    call check(.not. ft_is_ok(trace_st), "trace lab refuses an adapter")
    call ft_receipt_begin(record, sha, [1_int32], 2, 1_int64, ft_sampler_params_t(), FT_KV_F32, .false., .false., &
                          .false., st)
    call check(ft_is_ok(st), "receipt")
    record%n_steps = 1
    call ft_receipt_replay(model, record, again, st)
    call check(index(st%message, "adapter") > 0, "replay refuses an adapter")
    call ft_lora_free(model)
    call check(ft_lora_state_id(model, sha) == sha, "digest returns without the adapter")
    call ft_lora_load(model, adapter, 0.25, st)
    call check(ft_lora_state_id(model, sha) /= id, "digest depends on the scale")
    call ft_lora_free(model)
    call ft_lora_load(model, adapter, 0.0, st)
    call check(ft_lora_state_id(model, sha) == sha, "scale 0 is the model itself")
    call ft_lora_free(model)
    call make_adapter(model, 4, GGML_TYPE_F32, .true., 0.0)
    call ft_lora_load(model, adapter, 1.0, st)
    call check(same(run(model, 3, .false.), one), "without alpha the scale is used as given")
    other = ft_lora_state_id(model, sha)
    call check(other /= id .and. other /= sha, "digest depends on the adapter file")
    call ft_model_free(model)
  end subroutine alpha_and_identity

  subroutine refusals()
    real(real32), allocatable :: plain(:, :)
    character(len=*), parameter :: q = "blk.0.attn_q.weight"
    integer(int64) :: bytes
    integer :: qa(2), qb(2)

    allocate (subject)
    call make_base("llama", subject)
    plain = run(subject, 3, .false.)
    qa = [64, 4]
    qb = [4, 64]
    call pair("adapter", "lora", "llama", q, qa, qb, "")
    call pair("model", "lora", "llama", q, qa, qb, "not a GGUF adapter")
    call pair("adapter", "control_vector", "llama", q, qa, qb, "only LoRA")
    call pair("adapter", "lora", "qwen2", q, qa, qb, "another architecture")
    call pair("adapter", "lora", "llama", q, [65, 4], qb, "shape")
    call pair("adapter", "lora", "llama", q, qa, [4, 65], "shape")
    call pair("adapter", "lora", "llama", q, qa, [5, 64], "shape")
    call pair("adapter", "lora", "llama", q, [64, 1025], [1025, 64], "rank")
    call pair("adapter", "lora", "llama", "blk.2.attn_q.weight", qa, qb, "no adapter can be applied")
    call pair("adapter", "lora", "llama", "blk.00.attn_q.weight", qa, qb, "no adapter can be applied")
    call pair("adapter", "lora", "llama", "blk.x.attn_q.weight", qa, qb, "no adapter can be applied")
    call pair("adapter", "lora", "llama", "blk.99999999999.attn_q.weight", qa, qb, "no adapter can be applied")
    call pair("adapter", "lora", "llama", "blk..weight", qa, qb, "no adapter can be applied")
    call pair("adapter", "lora", "llama", "token_embd.weight", qa, qb, "shape")
    call pair("adapter", "lora", "llama", "blk.0.ffn_gate_inp.weight", qa, qb, "no adapter can be applied")

    call pair("adapter", "lora", "llama", "output.weight ", qa, [4, subject%hp%n_vocab], "blank")
    call list([character(len=40) :: q // ".lora_a", q // ".lora_b", q // " .lora_a", q // " .lora_b"], &
              reshape([qa, qb, qa, qb], [2, 4]), "blank")
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 16.0, [character(len=40) :: q // ".lora_a", &
                             q // ".lora_b"], reshape([qa, qb], [2, 2]), GGML_TYPE_F32, .true., st, alpha_as_int=.true.)
    call refused(1.0, "floating-point")
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, [character(len=40) :: q // ".lora_a", &
                             q // ".lora_b"], reshape([qa, qb], [2, 2]), GGML_TYPE_F32, .true., st, alora=.true.)
    call refused(1.0, "invocation token")

    call list([character(len=40) :: q // ".lora_a"], reshape(qa, [2, 1]), "no tensors")
    call list([character(len=40) :: q // ".lora_a", "blk.1.attn_q.weight.lora_a"], reshape([qa, qa], [2, 2]), "one factor")
    call list([character(len=40) :: q // ".lora_a", q // ".lora_b", "blk.0.attn_norm.weight"], &
              reshape([qa, qb, 64, 1], [2, 3]), "changes a normalization")
    call list([character(len=40) :: q // ".lora_a", q // ".lora_b", "blk.0.attn_norm.weight"], &
              reshape([qa, qb, 63, 1], [2, 3]), "changes a normalization")
    call list([character(len=40) :: q // ".lora_a", q // ".lora_b", "blk.0.attn_q.bias"], &
              reshape([qa, qb, 64, 1], [2, 3]), "more than LoRA")
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, [character(len=40) :: "blk.1.ffn_norm.weight", &
                             q // ".lora_a", q // ".lora_b"], reshape([64, 1, qa, qb], [2, 3]), GGML_TYPE_F32, &
                             .true., st, norms=subject%layers(2)%ffn_norm)
    call refused(1.0, "") ! a copy of the model's own vector
    call list([character(len=40) :: ".lora_a", ".lora_b"], reshape([qa, qb], [2, 2]), "more than LoRA")

    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, [character(len=40) :: q // ".lora_a", &
                             q // ".lora_b"], reshape([qa, qb], [2, 2]), GGML_TYPE_F16, .true., st, weight=huge(1.0))
    call refused(1.0, "not finite")
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, [character(len=40) :: q // ".lora_a", &
                             q // ".lora_b"], reshape([64, 32, 32, 64], [2, 2]), GGML_TYPE_Q8_0, .true., st)
    call refused(1.0, "F32 or F16")
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 8.0, [character(len=40) :: q // ".lora_a", &
                             q // ".lora_b"], reshape([qa, qb], [2, 2]), GGML_TYPE_F32, .true., st)
    call refused(huge(1.0), "too large")
    st = ft_status_ok()
    call refused(ieee_value(1.0, ieee_quiet_nan), "finite")
    inquire (file=adapter, size=bytes)
    call ft_fixture_truncate_file(adapter, cut, bytes - 40_int64, st)
    call ft_lora_load(subject, cut, 1.0, st)
    call check(.not. ft_is_ok(st) .and. .not. subject%has_lora, "a cut file is refused")
    call ft_lora_load(subject, "no_such_file.tmp.gguf", 1.0, st)
    call check(.not. ft_is_ok(st) .and. .not. subject%has_lora, "a missing file is refused")
    call check(same(run(subject, 3, .false.), plain), "refused adapters leave the model as it was")
    call ft_model_free(subject)
    call ft_lora_load(subject, adapter, 1.0, st)
    call check(.not. ft_is_ok(st), "an adapter needs a loaded model")

    ! A tied model takes factors for either use of its one matrix.
    call ft_gen_synthetic_llama_f32_gguf(base, L, 64, 4, 2, 96, CTX, .true., .true., st)
    call ft_model_load(base, subject, st)
    call check(ft_is_ok(st) .and. subject%hp%tied_embeddings, "tied model")
    call pair("adapter", "lora", "llama", "output.weight", qa, [4, subject%hp%n_vocab], "")
    call pair("adapter", "lora", "llama", "token_embd.weight", [4, subject%hp%n_vocab], qb, "")
    call pair("adapter", "lora", "llama", "output.weight", [4, subject%hp%n_vocab], qb, "shape")
    call ft_model_free(subject)
    ! Experts are stacked.
    call make_base("olmoe", subject)
    call pair("adapter", "lora", "olmoe", "blk.0.ffn_gate_exps.weight", qa, [4, 32], "no adapter can be applied")
    call pair("adapter", "lora", "olmoe", "blk.0.ffn_gate.weight", qa, [4, 32], "no adapter can be applied")
    call ft_model_free(subject)

  end subroutine refusals

  subroutine pair(general, kind_name, arch, name, da, db, why)
    character(len=*), intent(in) :: general, kind_name, arch, name, why
    integer, intent(in) :: da(2), db(2)
    character(len=48) :: two(2) ! not a constructor, which gfortran 16.2 overruns here
    two(1) = name // ".lora_a"
    two(2) = name // ".lora_b"
    call ft_gen_adapter_gguf(adapter, general, kind_name, arch, 0.0, &
                             two, &
                             reshape([da, db], [2, 2]), GGML_TYPE_F32, .true., st)
    call refused(1.0, why)
  end subroutine pair

  subroutine list(tensors, shapes, why)
    character(len=*), intent(in) :: tensors(:), why
    integer, intent(in) :: shapes(:, :)
    call ft_gen_adapter_gguf(adapter, "adapter", "lora", "llama", 0.0, tensors, shapes, GGML_TYPE_F32, .true., st)
    call refused(1.0, why)
  end subroutine list

  !> An empty reason means the file is good, which shows the others fail for
  !> the one thing they change.
  subroutine refused(scale, why)
    real(real32), intent(in) :: scale
    character(len=*), intent(in) :: why
    call check(ft_is_ok(st), "write adapter")
    call ft_lora_load(subject, adapter, scale, st)
    if (why == "") then
      call check(ft_is_ok(st), "good adapter: " // st%message)
      call ft_lora_free(subject)
    else if (ft_is_ok(st)) then
      call check(.false., "should refuse: " // why)
      call ft_lora_free(subject)
    else
      call check(index(st%message, why) > 0 .and. .not. subject%has_lora, "reason " // why // ", got " // st%message)
    end if
  end subroutine refused
end program test_lora
