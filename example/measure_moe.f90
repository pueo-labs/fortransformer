!> Time MoE prompt prefill on a generated fixture or a local olmoe/qwen3moe file.
!> usage: measure_moe [model.gguf]   Prints medians of five and a logit digest.
program measure_moe
  use, intrinsic :: iso_fortran_env, only: int32, int64, output_unit, real32, real64
  use fortransformer
  use ft_gguf, only: GGML_TYPE_Q8_0, GGML_TYPE_Q4_K
  use ft_fixture_gen, only: ft_gen_synthetic_moe_gguf
  implicit none
  character(len=*), parameter :: temp = "measure_moe.tmp"
  character(len=1024) :: file
  type(ft_status_t) :: st
  integer :: u, ios

  if (command_argument_count() > 0) then
    call get_command_argument(1, file, status=ios)
    if (ios /= 0) error stop "model path"
    call run(trim(file), "file")
  else
    ! 32 experts with 4 used gives 8 columns per expert in a full tile, the
    ! same average as OLMoE (64 experts, 8 used).
    call ft_gen_synthetic_moe_gguf(temp, "olmoe", 1, 512, 8, 8, 1024, 32, 4, 512, GGML_TYPE_Q8_0, .true., st)
    call need()
    call run(temp, "Q8_0")
    call ft_gen_synthetic_moe_gguf(temp, "olmoe", 1, 512, 8, 8, 1024, 32, 4, 512, GGML_TYPE_Q4_K, .true., st)
    call need()
    call run(temp, "Q4_K")
    open (newunit=u, file=temp, status="old", iostat=ios)
    if (ios == 0) close (u, status="delete")
  end if

contains

  subroutine need()
    if (ft_is_ok(st)) return
    print '(a)', trim(st%message)
    error stop 1
  end subroutine need

  subroutine run(path, label)
    character(len=*), intent(in) :: path, label
    integer, parameter :: lengths(5) = [1, 4, 16, 64, 256]
    type(ft_model_t) :: model
    type(ft_workspace_t) :: ws
    type(ft_kv_cache_t) :: kv
    integer(int32), allocatable :: ids(:)
    integer(int64) :: t0, t1, hz
    integer :: i, j, n, r, mode
    real(real64) :: ms(0:5), x
    character(len=8), parameter :: routes(2) = [character(len=8) :: "varied", "repeated"]

    call ft_model_load(path, model, st)
    call need()
    if (model%hp%n_experts == 0) error stop "need a mixture-of-experts model"
    n = min(256, model%hp%n_ctx)
    call ft_workspace_init(ws, model%hp, st, n)
    call need()
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, n, st, FT_KV_F16)
    call need()
    do mode = 1, 2
      do j = 1, size(lengths)
        if (lengths(j) > n) cycle
        ids = [(int(mod(1009_int64 * i * i + 17 * i, int(model%hp%n_vocab, int64)), int32), i=1, lengths(j))]
        if (mode == 2) ids = 42_int32
        do r = 0, 5
          kv%n_used = 0
          call system_clock(t0, hz)
          call ft_prefill_ref(model, kv, ws, ids, st, use_par=.true.)
          call system_clock(t1)
          call need()
          ms(r) = 1.0e3_real64 * real(t1 - t0, real64) / real(hz, real64)
        end do
        ! Repetition 0 warms the caches and is left out of the statistics.
        do i = 1, 4
          do r = i + 1, 5
            if (ms(r) >= ms(i)) cycle
            x = ms(i)
            ms(i) = ms(r)
            ms(r) = x
          end do
        end do
        print '(a,1x,a,1x,i4,3f10.3,1x,a,z17.16)', label, routes(mode), lengths(j), ms(3), ms(1), ms(5), &
          "digest", digest(ws%logits)
        flush (output_unit)
      end do
    end do
  end subroutine run

  !> Order-sensitive 48-bit receipt of the exact logit bits.
  pure integer(int64) function digest(v) result(h)
    real(real32), intent(in) :: v(:)
    integer :: i
    h = 1469598103_int64
    do i = 1, size(v)
      h = mod(ieor(h, iand(int(transfer(v(i), 0_int32), int64), 4294967295_int64)) * 16777_int64, 281474976710597_int64)
    end do
  end function digest
end program measure_moe
