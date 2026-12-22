!> How far do logits move when nothing but the last bit of some weights changes?
!> usage: measure_noise MODEL PROMPT_TOKENS TRIALS
!> Each trial moves the attention, feed-forward and output normalization weights
!> up or down by one unit in the last place and compares the final prompt logits with those of the unchanged file.
program measure_noise
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use fortransformer
  implicit none
  type(ft_model_t) :: model, clean
  type(ft_workspace_t) :: ws
  type(ft_kv_cache_t) :: kv
  type(ft_status_t) :: st
  integer(int32), allocatable :: ids(:), prompt(:)
  character(512) :: arg(3)
  character(:), allocatable :: text
  real(real32), allocatable :: base(:)
  integer(int64) :: seed
  integer :: np, trials, r, l, i, ios

  if (command_argument_count() /= 3) error stop "usage: MODEL PROMPT_TOKENS TRIALS"
  do i = 1, 3
    call get_command_argument(i, arg(i))
  end do
  read (arg(2), *, iostat=ios) np
  if (ios == 0) read (arg(3), *, iostat=ios) trials
  if (ios /= 0) error stop "counts must be integers"
  if (np < 1 .or. trials < 1) error stop "counts must be positive"
  call ft_model_load(trim(arg(1)), model, st); call need()
  text = ""
  do i = 1, 1 + np / 12
    text = text // "The laboratory recorded a pressure of " // achar(48 + mod(i, 10)) // &
           " bar before the valve closed, and the crew wrote a note about it. "
  end do
  call ft_tokenizer_encode(model%tok, text, .false., .false., ids, st); call need()
  if (size(ids) < np) error stop "short prompt"
  prompt = ids(:np)
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, np, st, FT_KV_F16); call need()
  call ft_workspace_init(ws, model%hp, st, np); call need()

  ! Keep only the vectors that change, not a second copy of the model.
  allocate (clean%layers(model%hp%n_layers))
  clean%output_norm = model%output_norm
  do l = 1, model%hp%n_layers
    clean%layers(l)%attn_norm = model%layers(l)%attn_norm
    clean%layers(l)%ffn_norm = model%layers(l)%ffn_norm
  end do

  call run()
  base = ws%logits(:model%hp%n_vocab)
  seed = 20261221_int64
  do r = 1, trials
    model%output_norm = clean%output_norm
    call nudge(model%output_norm)
    do l = 1, model%hp%n_layers
      model%layers(l)%attn_norm = clean%layers(l)%attn_norm
      model%layers(l)%ffn_norm = clean%layers(l)%ffn_norm
      call nudge(model%layers(l)%attn_norm)
      call nudge(model%layers(l)%ffn_norm)
    end do
    call run()
    print '(a,i0,a,f9.5,a,es10.3,a,l1)', "trial ", r, "  largest logit change ", &
      maxval(abs(ws%logits(:size(base)) - base)), "  KL ", divergence(base, ws%logits(:size(base))), &
      "  same top token ", maxloc(ws%logits(:size(base)), 1) == maxloc(base, 1)
  end do
contains
  subroutine need()
    if (.not. ft_is_ok(st)) then
      print '(a)', st%message
      error stop 1
    end if
  end subroutine need

  subroutine run()
    call ft_kv_cache_reset(kv)
    call ft_prefill_ref(model, kv, ws, prompt, st, use_par=.true.); call need()
  end subroutine run

  !> A fixed generator, so a trial is the same on every compiler.
  subroutine nudge(v)
    real(real32), allocatable, intent(inout) :: v(:)
    integer :: k
    if (.not. allocated(v)) return
    do k = 1, size(v)
      seed = mod(seed * 48271_int64, 2147483647_int64)
      v(k) = nearest(v(k), merge(1.0_real32, -1.0_real32, seed > 1073741823_int64))
    end do
  end subroutine nudge

  real(real64) function divergence(a, b) result(kl)
    real(real32), intent(in) :: a(:), b(:)
    real(real64), allocatable :: p(:), q(:)
    p = real(a, real64) - maxval(a)
    q = real(b, real64) - maxval(b)
    p = p - log(sum(exp(p)))
    q = q - log(sum(exp(q)))
    kl = sum(exp(p) * (p - q))
  end function divergence
end program measure_noise
