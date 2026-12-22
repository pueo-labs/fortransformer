!> Receipts: exact round trip, replay across paths, divergence reports and
!> refusal of damaged or hostile files.
program test_receipt
  use fortransformer
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf
  use ft_gguf, only: GGML_TYPE_F32
  implicit none
  character(len=*), parameter :: gguf = "test_receipt.tmp.gguf"
  character(len=22) :: path = "test_receipt_0.tmp.txt" !! a new name for each cache type
  character(len=*), parameter :: bad = "test_receipt_bad.tmp.txt"
  type(ft_status_t) :: st
  integer :: failed = 0

  call wipe(path)
  call wipe(bad)
  call ft_gen_synthetic_moe_gguf(gguf, "olmoe", 2, 64, 4, 4, 32, 4, 2, 32, GGML_TYPE_F32, .true., st)
  call check(ft_is_ok(st), "fixture")
  call round_trip()
  call damaged_files()
  call switches()
  call wipe(path)
  call wipe(bad)
  call wipe(gguf)
  if (failed > 0) error stop 1
  print '(a)', "receipt checks passed"

contains

  subroutine check(ok, what)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: what
    if (ok) return
    failed = failed + 1
    print '(a,a)', "FAIL ", what
  end subroutine check

  subroutine wipe(name)
    character(len=*), intent(in) :: name
    integer :: u, ios
    open (newunit=u, file=name, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end subroutine wipe

  subroutine round_trip()
    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_rng_t) :: rng
    type(ft_sampler_params_t) :: sp
    type(ft_receipt_t), allocatable :: r, back, again
    type(ft_receipt_diff_t) :: d
    integer(int32), allocatable :: ids(:)
    integer(int32) :: prompt(6), kind_kv
    character(len=64) :: sha
    real(real32) :: odd

    allocate (r, back, again)
    prompt = [3_int32, 9_int32, 4_int32, 17_int32, 20_int32, 5_int32]
    call ft_model_load(gguf, model, st)
    call check(ft_is_ok(st), "load")
    call ft_sha256_file(gguf, sha, st)
    call check(ft_is_ok(st), "hash")
    sp = ft_sampler_default()
    odd = 0.1_real32
    sp%temperature = 7.0_real32 * odd
    sp%repeat_penalty = 1.1_real32
    allocate (sp%bias_ids(2), sp%bias_vals(2))
    sp%bias_ids = [7_int32, 11_int32]
    sp%bias_vals = [-1.3_real32, 0.7_real32]
    call ft_receipt_begin(r, sha, prompt, 2, 1_int64, sp, FT_KV_F32, .false., .true., .false., st)
    call check(ft_is_ok(st), "a prompt longer than the step limit")
    call ft_receipt_begin(r, sha, prompt, huge(1), 1_int64, sp, FT_KV_F32, .false., .true., .false., st)
    call check(st%code == FT_ERR_LIMIT, "too many steps")
    do kind_kv = FT_KV_F32, FT_KV_Q8_0
      call wipe(path)
      write (path(14:14), '(i1)') kind_kv
      call wipe(path)
      call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 24, st, kind_kv)
      call ft_workspace_init(ws, model%hp, st, 24)
      call ft_receipt_begin(r, sha, prompt, 10, -huge(1_int64) - 1_int64, sp, kind_kv, .false., .true., .false., st)
      call check(ft_is_ok(st), "begin")
      call ft_rng_seed(rng, r%seed)
      call ft_generate_sampled_ref(model, kv, ws, prompt, 10, sp, rng, ids, st, use_par=.true., receipt=r)
      call check(ft_is_ok(st) .and. r%n_steps == size(ids), "one step for each token")
      call check(all(r%steps(:r%n_steps)%token == ids), "recorded tokens")
      call ft_receipt_write(path, r, st)
      call check(ft_is_ok(st), "write")
      call ft_receipt_write(path, r, st)
      call check(st%code == FT_ERR_IO, "never replace a file")
      call ft_receipt_read(path, back, st)
      call check(ft_is_ok(st), "read")
      if (.not. ft_is_ok(st)) return
      call check(back%seed == r%seed .and. back%kv_type == kind_kv .and. back%use_par .and. &
                 .not. back%deterministic .and. back%model_sha256 == sha, "settings")
      call check(all(back%prompt == prompt) .and. all(back%sampler%bias_ids == sp%bias_ids), "integers")
      call check(all(transfer(back%sampler%bias_vals, [0_int32]) == transfer(sp%bias_vals, [0_int32])) .and. &
                 transfer(back%sampler%temperature, 0_int32) == transfer(sp%temperature, 0_int32), "exact reals")
      call ft_receipt_replay(model, back, again, st)
      call check(ft_is_ok(st), "replay")
      call ft_receipt_compare(back, again, d)
      call check(d%outcome == FT_RECEIPT_SAME_BITS .and. d%same_digests == r%n_steps, "same bits")
      call ft_receipt_replay(model, back, again, st, use_opt=.false., use_par=.false.)
      call check(ft_is_ok(st) .and. .not. again%use_par, "replay on another path")

      ! A changed digest alone, then a changed token, at a known step.
      again = back
      again%steps(3)%digest(1:1) = merge("1", "0", again%steps(3)%digest(1:1) == "0")
      call ft_receipt_compare(back, again, d)
      call check(d%outcome == FT_RECEIPT_SAME_TOKENS .and. d%bits_step == 3 .and. d%token_step == 0, "logits differ")
      again%steps(4)%token = again%steps(4)%token + 1
      call ft_receipt_compare(back, again, d)
      call check(d%outcome == FT_RECEIPT_DIFFERENT .and. d%token_step == 4 .and. d%compared == 4, "tokens differ")
      again = back
      again%n_steps = 2
      call ft_receipt_compare(back, again, d)
      call check(d%outcome == FT_RECEIPT_DIFFERENT .and. d%token_step == 3, "shorter run")
      call ft_kv_cache_free(kv)
      call ft_workspace_free(ws)
    end do
    back%prompt = [(1_int32, kind_kv = 1, 64)]
    call ft_receipt_replay(model, back, again, st)
    call check(st%code == FT_ERR_LIMIT, "longer than the model context")
    back%prompt = [huge(1_int32)]
    call ft_receipt_replay(model, back, again, st)
    call check(st%code == FT_ERR_INVALID_ARG, "token outside the vocabulary")
    call ft_model_free(model)
  end subroutine round_trip

  !> Rewrite one line of a valid file at a time.
  subroutine damaged_files()
    character(len=2048), allocatable :: lines(:)
    character(len=2048) :: kept
    integer :: n, u, ios, i, k, steps_at

    open (newunit=u, file=path, status="old", action="read")
    n = 0
    allocate (lines(200))
    do
      read (u, '(a)', iostat=ios) lines(n + 1)
      if (ios /= 0) exit
      n = n + 1
    end do
    close (u)
    steps_at = 0
    do i = 1, n
      if (index(lines(i), "steps ") == 1) steps_at = i
    end do
    call save(lines(:n))
    call expect(.true., "an unchanged copy")
    call save(lines(:n), carriage=.true.)
    call expect(.true., "carriage returns")
    do i = 1, n
      kept = lines(i)
      call save([lines(:i - 1), lines(i + 1:n)])
      call expect(.false., "missing line " // number(i))
      lines(i) = trim(kept) // achar(27)
      call save(lines(:n))
      call expect(.false., "control character on line " // number(i))
      lines(i) = kept
      if (i < n) then
        call save(lines(:i))
        call expect(.false., "file ends after line " // number(i))
      end if
    end do
    do k = 1, 6
      kept = lines(steps_at)
      select case (k)
      case (1); lines(steps_at) = "steps 1048576"
      case (2); lines(steps_at) = "steps -1"
      case (3); lines(steps_at) = "steps 0"
      case (4); lines(steps_at) = "steps 99999999999999999999"
      case (5); lines(steps_at) = "steps 1,"
      case (6); lines(steps_at) = "steps 1"
      end select
      call save(lines(:n))
      call expect(.false., trim(lines(steps_at)))
      lines(steps_at) = kept
    end do
    kept = lines(steps_at + 1)
    lines(steps_at + 1) = "-1" // kept(index(kept, " "):)
    call save(lines(:n))
    call expect(.false., "negative token")
    lines(steps_at + 1) = repeat("7", 2048)
    call save(lines(:n))
    call expect(.false., "overlong line")
    lines(steps_at + 1) = kept
    call save([lines(:n), lines(n:n)])
    call expect(.false., "text after the end")
  end subroutine damaged_files

  subroutine save(lines, carriage)
    character(len=*), intent(in) :: lines(:)
    logical, intent(in), optional :: carriage
    integer :: u, i
    call wipe(bad)
    open (newunit=u, file=bad, status="replace", action="write", access="stream", form="unformatted")
    do i = 1, size(lines)
      write (u) trim(lines(i))
      if (present(carriage)) write (u) achar(13)
      write (u) achar(10)
    end do
    close (u)
  end subroutine save

  subroutine expect(valid, what)
    logical, intent(in) :: valid
    character(len=*), intent(in) :: what
    type(ft_receipt_t) :: r
    call ft_receipt_read(bad, r, st)
    call check(ft_is_ok(st) .eqv. valid, what)
  end subroutine expect

  function number(i) result(text)
    integer, intent(in) :: i
    character(len=:), allocatable :: text
    character(len=12) :: buffer
    write (buffer, '(i0)') i
    text = trim(buffer)
  end function number

  !> Build switches can carry a home directory or a user name.
  subroutine switches()
    character(len=*), parameter :: s = achar(92)
    call check(ft_receipt_flags("-O3 -march=native -I /home/ann/inc -J build -ffp-contract=off") == &
               "-O3 -march=native -ffp-contract=off", "keep plain switches")
    call check(ft_receipt_flags("-I/home/ann -DUSER=ann -o ann main.f90 C:" // s // "Users" // s // "ann") == "none", &
               "drop paths and names")
    call check(ft_receipt_flags("") == "none", "no switches")
  end subroutine switches
end program test_receipt
