!> CLI for the opt-in Fortran 2018 model foundry (Issue #54).
program model_foundry_cli
  use fortransformer, only: int64, real64, ft_status_t, ft_is_ok
  use mf_model, only: mf_config_t, mf_state_t, mf_state_init, mf_state_free, &
                      mf_gradient_check_f64
  use mf_io, only: mf_ckpt_save
  use mf_task, only: mf_dataset_t, mf_eval_metrics_t, mf_parity_receipt_t, &
                     mf_build_weather_dataset, mf_train_epochs, &
                     mf_eval_model_on_split, mf_eval_unigram_control, mf_eval_rules_control, &
                     mf_verify_gguf_roundtrip, mf_print_benchmark_report
  implicit none

  integer :: nargs, i, n_steps, ios
  integer(int64) :: seed, tokens_seen, c0, c1, crate
  character(len=512) :: arg, val
  character(len=:), allocatable :: gguf_path, ckpt_path
  logical :: keep_gguf, show_prompts
  type(mf_config_t) :: cfg
  type(mf_state_t) :: st
  type(mf_dataset_t) :: ds
  type(mf_eval_metrics_t) :: m_untr, m_uni, m_rules, m_tr
  type(mf_parity_receipt_t) :: parity
  type(ft_status_t) :: status
  real(real64) :: grad_err, last_nll, elapsed_s
  logical :: mask_gc(15)

  cfg = mf_config_t()
  n_steps = 80
  seed = 1957054_int64
  gguf_path = ""
  ckpt_path = ""
  keep_gguf = .false.
  show_prompts = .false.

  nargs = command_argument_count()
  i = 1
  do while (i <= nargs)
    call get_command_argument(i, arg)
    select case (trim(arg))
    case ("-h", "--help")
      call print_usage(); stop 0
    case ("--smoke")
      n_steps = 15
    case ("--run")
      n_steps = 80
    case ("--print-heldout-prompts")
      show_prompts = .true.
    case ("--steps")
      i = i + 1
      if (i > nargs) error stop "model_foundry: --steps requires an integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) n_steps
      if (ios /= 0 .or. n_steps < 1) error stop "model_foundry: invalid --steps"
    case ("--seed")
      i = i + 1
      if (i > nargs) error stop "model_foundry: --seed requires an integer"
      call get_command_argument(i, val)
      read (val, *, iostat=ios) seed
      if (ios /= 0) error stop "model_foundry: invalid --seed"
    case ("--export-gguf")
      i = i + 1
      if (i > nargs) error stop "model_foundry: --export-gguf requires a path"
      call get_command_argument(i, val)
      gguf_path = trim(val)
      keep_gguf = .true.
    case ("--save-ckpt")
      i = i + 1
      if (i > nargs) error stop "model_foundry: --save-ckpt requires a path"
      call get_command_argument(i, val)
      ckpt_path = trim(val)
    case default
      error stop "model_foundry: unknown option: " // trim(arg)
    end select
    i = i + 1
  end do

  if (len_trim(gguf_path) == 0) gguf_path = "mf_trained_tmp.gguf"

  call mf_build_weather_dataset(ds, status)
  if (.not. ft_is_ok(status)) error stop "dataset build failed: " // trim(status%message)

  if (show_prompts) then
    do i = 1, ds%n_test
      print '(i0,a,a,a,i0)', i, "|", trim(ds%test(i)%text), "|", ds%test(i)%label_tok
    end do
    stop 0
  end if

  call mf_state_init(st, cfg, seed)

  ! 1. Verify F64 gradients on initial random weights before training
  mask_gc = .false.
  mask_gc(ds%train(1)%intent_pos) = .true.
  mask_gc(ds%train(1)%intent_pos + 1) = .true.
  call mf_gradient_check_f64(cfg, st%w, ds%train(1)%toks(1:ds%train(1)%n_tok), &
                             mask_gc(1:ds%train(1)%n_tok - 1), grad_err)

  ! 2. Evaluate untrained, unigram, and deterministic rules controls on untouched held-out split
  call mf_eval_model_on_split(cfg, st%w, ds%test, ds%n_test, "untrained_init", m_untr)
  call mf_eval_unigram_control(ds, m_uni)
  call mf_eval_rules_control(ds, m_rules)

  ! 3. Train from random weights in 100% standard Fortran 2018
  call system_clock(c0, crate)
  call mf_train_epochs(st, ds, n_steps, tokens_seen, last_nll)
  call system_clock(c1)
  elapsed_s = 0.0_real64
  if (crate > 0_int64) elapsed_s = real(c1 - c0, real64) / real(crate, real64)

  if (len_trim(ckpt_path) > 0) then
    call mf_ckpt_save(ckpt_path, st, ds%train_digest, ds%test_digest, status)
    if (.not. ft_is_ok(status)) error stop "checkpoint save failed: " // trim(status%message)
  end if

  ! 4. Evaluate trained model + independent GGUF export & fresh fortransformer reload parity
  call mf_eval_model_on_split(cfg, st%w, ds%test, ds%n_test, "fortran_trained_f64", m_tr)
  call mf_verify_gguf_roundtrip(gguf_path, cfg, st%w, ds%test, ds%n_test, parity, status)
  if (.not. ft_is_ok(status)) then
    if (.not. keep_gguf) then
      block
        integer :: uu
        open (newunit=uu, file=gguf_path, status="old", iostat=ios)
        if (ios == 0) close (uu, status="delete", iostat=ios)
      end block
    end if
    call mf_state_free(st)
    error stop "GGUF export/reload parity failed: " // trim(status%message)
  end if

  call mf_print_benchmark_report(ds, seed, n_steps, tokens_seen, elapsed_s, grad_err, &
                                 m_untr, m_uni, m_rules, m_tr, parity)

  if (.not. keep_gguf) then
    block
      integer :: u
      open (newunit=u, file=gguf_path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete", iostat=ios)
    end block
  end if
  call mf_state_free(st)

contains

  subroutine print_usage()
    print '(a)', "model_foundry (Issue #54 opt-in companion, 100% standard Fortran 2018)"
    print '(a)', "Usage:"
    print '(a)', "  model_foundry [--smoke|--run] [--steps N] [--seed S]"
    print '(a)', "                [--export-gguf out.gguf] [--save-ckpt out.ckpt]"
    print '(a)', "                [--print-heldout-prompts]"
  end subroutine print_usage

end program model_foundry_cli
