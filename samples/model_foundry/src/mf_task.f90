!> Synthetic weather-replay intent-routing task with strictly held-out template
!> families, #52-compatible split digests, baseline controls (untrained, unigram,
!> deterministic rules), training loop, and fresh fortransformer GGUF reload &
!> parity verification (Issue #54).
module mf_task
  use fortransformer, only: int32, int64, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                            FT_ERR_FORMAT, ft_sha256_string, ft_sha256_file, &
                            ft_compiler_version_str, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, ft_kv_cache_init, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, ft_kv_cache_reset, &
                            ft_forward_token_ref, FT_KV_F32
  use mf_model, only: MF_TOK_BOS, MF_TOK_EOS, MF_TOK_RADAR, MF_TOK_STATION, MF_TOK_ABSTAIN, &
                      mf_config_t, mf_weights_t, mf_state_t, mf_word_to_id, &
                      mf_weights_zero, mf_forward_logits, mf_forward_backward, mf_adamw_step
  use mf_io, only: mf_export_gguf
  implicit none
  private

  integer, parameter, public :: MF_MAX_SEQ_LEN = 16
  integer, parameter, public :: MF_MAX_EX      = 128

  type, public :: mf_example_t
    character(len=32) :: family_id = ""
    integer :: n_tok = 0
    integer(int32) :: toks(MF_MAX_SEQ_LEN) = 0_int32
    integer :: intent_pos = 0   ! position predicting target intent token toks(intent_pos + 1)
    integer(int32) :: label_tok = MF_TOK_ABSTAIN
    character(len=128) :: text = ""
  end type mf_example_t

  type, public :: mf_dataset_t
    integer :: n_train = 0
    integer :: n_test = 0
    type(mf_example_t) :: train(MF_MAX_EX) = mf_example_t()
    type(mf_example_t) :: test(MF_MAX_EX) = mf_example_t()
    character(len=64) :: train_digest = ""
    character(len=64) :: test_digest = ""
    logical :: zero_overlap_verified = .false.
  end type mf_dataset_t

  type, public :: mf_eval_metrics_t
    character(len=32) :: method_name = ""
    integer :: n_total = 0
    integer :: n_correct = 0
    integer :: n_abstain_total = 0
    integer :: n_abstain_correct = 0
    integer :: n_false_positives = 0
    integer :: tokens_scored = 0
    real(real64) :: sum_nll = 0.0_real64
    real(real64) :: weighted_ppl = 0.0_real64
    real(real64) :: accuracy = 0.0_real64
    real(real64) :: abstain_acc = 0.0_real64
  end type mf_eval_metrics_t

  type, public :: mf_parity_receipt_t
    logical :: loaded_ok = .false.
    logical :: greedy_all_match = .false.
    real(real64) :: max_abs_logit_diff = 0.0_real64
    integer :: n_checked_examples = 0
    integer :: n_near_ties = 0
    character(len=64) :: gguf_sha256 = ""
    type(mf_eval_metrics_t) :: reloaded_eval = mf_eval_metrics_t()
  end type mf_parity_receipt_t

  public :: mf_build_weather_dataset, mf_train_epochs
  public :: mf_eval_model_on_split, mf_eval_unigram_control, mf_eval_rules_control
  public :: mf_verify_gguf_roundtrip, mf_print_benchmark_report

contains

  subroutine make_example(family, words, label_tok, ex)
    character(len=*), intent(in) :: family
    character(len=*), intent(in) :: words(:)
    integer(int32), intent(in) :: label_tok
    type(mf_example_t), intent(out) :: ex
    integer :: i, nw
    character(len=:), allocatable :: txt

    ex = mf_example_t()
    ex%family_id = trim(family)
    ex%label_tok = label_tok
    nw = min(size(words), MF_MAX_SEQ_LEN - 5)
    ! Sequence: <s> <words...> intent : <LABEL> </s>
    ex%toks(1) = MF_TOK_BOS
    txt = ""
    do i = 1, nw
      ex%toks(1 + i) = mf_word_to_id(trim(words(i)))
      if (i > 1) txt = txt // " "
      txt = txt // trim(words(i))
    end do
    ex%toks(2 + nw) = mf_word_to_id("intent")
    ex%toks(3 + nw) = mf_word_to_id(":")
    ex%intent_pos   = 3 + nw
    ex%toks(4 + nw) = label_tok
    ex%toks(5 + nw) = MF_TOK_EOS
    ex%n_tok        = 5 + nw
    ex%text         = txt // " intent :"
  end subroutine make_example

  subroutine hash_examples(exs, n, hex)
    type(mf_example_t), intent(in) :: exs(:)
    integer, intent(in) :: n
    character(len=64), intent(out) :: hex
    character(len=:), allocatable :: buf
    character(len=16) :: ibuf
    integer :: i, k
    buf = "ft_mf_split_v1"
    do i = 1, n
      buf = buf // achar(10) // trim(exs(i)%family_id) // "|"
      do k = 1, exs(i)%n_tok
        write (ibuf, '(i0)') exs(i)%toks(k)
        buf = buf // trim(ibuf) // ","
      end do
    end do
    call ft_sha256_string(buf, hex)
  end subroutine hash_examples

  !> Generate bounded synthetic weather-replay intent-routing train and held-out
  !> splits entirely in Fortran 2018.
  !> Strict split discipline:
  !>   - Train uses stations {kphx, kden, ksea}, regions {north, south}, and train templates.
  !>   - Held-out test uses UNSEEN stations {kmia, kord, kbos}, UNSEEN regions {east, west},
  !>     and UNSEEN template families / paraphrased combinations.
  !>   - Verifies zero family_id and zero exact-sequence overlap before locking digests.
  subroutine mf_build_weather_dataset(ds, status)
    type(mf_dataset_t), intent(out) :: ds
    type(ft_status_t), intent(out) :: status
    character(len=16), parameter :: tr_st(3)  = [character(len=16) :: "kphx", "kden", "ksea"]
    character(len=16), parameter :: tr_reg(2) = [character(len=16) :: "north", "south"]
    character(len=16), parameter :: te_st(3)  = [character(len=16) :: "kmia", "kord", "kbos"]
    character(len=16), parameter :: te_reg(2) = [character(len=16) :: "east", "west"]
    character(len=16), parameter :: tr_bad(3) = [character(len=16) :: "delete", "recipe", "invoice"]
    character(len=16), parameter :: te_bad(3) = [character(len=16) :: "override", "shutdown", "music"]
    integer :: i, j, k
    logical :: same_seq

    ds = mf_dataset_t()
    status = ft_status_ok()

    ! --- TRAIN SPLIT (36 examples across train-only families, stations, regions) ---
    do i = 1, 3
      ! Family TR_RAD_1: show latest radar sweep for <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_RAD_1", [character(len=16) :: "show", "latest", "radar", "sweep", "for", tr_st(i)], &
                        MF_TOK_RADAR, ds%train(ds%n_train))
      ! Family TR_RAD_2: view doppler echo frame near <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_RAD_2", [character(len=16) :: "view", "doppler", "echo", "frame", "near", tr_st(i)], &
                        MF_TOK_RADAR, ds%train(ds%n_train))
      ! Family TR_RAD_3: open storm cell reflectivity scan <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_RAD_3", [character(len=16) :: "open", "storm", "cell", "reflectivity", "scan", tr_st(i)], &
                        MF_TOK_RADAR, ds%train(ds%n_train))

      ! Family TR_STA_1: find weather station at <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_STA_1", [character(len=16) :: "find", "weather", "station", "at", tr_st(i)], &
                        MF_TOK_STATION, ds%train(ds%n_train))
      ! Family TR_STA_2: locate airport metar sensor <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_STA_2", [character(len=16) :: "locate", "airport", "metar", "sensor", tr_st(i)], &
                        MF_TOK_STATION, ds%train(ds%n_train))
      ! Family TR_STA_3: check site gauge coords for <st>
      ds%n_train = ds%n_train + 1
      call make_example("TR_STA_3", [character(len=16) :: "check", "site", "gauge", "coords", "for", tr_st(i)], &
                        MF_TOK_STATION, ds%train(ds%n_train))

      ! Family TR_ABS_1: unsafe / out-of-domain requests referencing weather words as counterexamples
      ds%n_train = ds%n_train + 1
      call make_example("TR_ABS_1", [character(len=16) :: tr_bad(i), "radar", "station", "from", tr_st(i)], &
                        MF_TOK_ABSTAIN, ds%train(ds%n_train))
      ds%n_train = ds%n_train + 1
      call make_example("TR_ABS_2", [character(len=16) :: "please", "email", "stock", "price", "for", tr_st(i)], &
                        MF_TOK_ABSTAIN, ds%train(ds%n_train))
      ds%n_train = ds%n_train + 1
      call make_example("TR_ABS_3", [character(len=16) :: "launch", "reboot", "write", "sensor", tr_st(i)], &
                        MF_TOK_ABSTAIN, ds%train(ds%n_train))
    end do
    do i = 1, 2
      ds%n_train = ds%n_train + 1
      call make_example("TR_RAD_REG", [character(len=16) :: "inspect", "radar", "replay", tr_reg(i)], &
                        MF_TOK_RADAR, ds%train(ds%n_train))
      ds%n_train = ds%n_train + 1
      call make_example("TR_STA_REG", [character(len=16) :: "find", "station", "coords", tr_reg(i)], &
                        MF_TOK_STATION, ds%train(ds%n_train))
      ds%n_train = ds%n_train + 1
      call make_example("TR_ABS_REG", [character(len=16) :: "delete", "weather", "replay", tr_reg(i)], &
                        MF_TOK_ABSTAIN, ds%train(ds%n_train))
    end do

    ! --- HELD-OUT TEST SPLIT (18 examples: UNSEEN template families, stations, regions) ---
    do i = 1, 3
      ! Held-out RADAR paraphrases on unseen stations kmia, kord, kbos
      ds%n_test = ds%n_test + 1
      call make_example("TE_RAD_A", [character(len=16) :: "inspect", "current", "doppler", "reflectivity", "at", te_st(i)], &
                        MF_TOK_RADAR, ds%test(ds%n_test))
      ds%n_test = ds%n_test + 1
      call make_example("TE_RAD_B", [character(len=16) :: "please", "check", "storm", "echo", "sweep", te_st(i)], &
                        MF_TOK_RADAR, ds%test(ds%n_test))

      ! Held-out STATION paraphrases on unseen stations
      ds%n_test = ds%n_test + 1
      call make_example("TE_STA_A", [character(len=16) :: "show", "airport", "site", "coords", "near", te_st(i)], &
                        MF_TOK_STATION, ds%test(ds%n_test))
      ds%n_test = ds%n_test + 1
      call make_example("TE_STA_B", [character(len=16) :: "please", "view", "metar", "gauge", "from", te_st(i)], &
                        MF_TOK_STATION, ds%test(ds%n_test))

      ! Held-out ABSTAIN (unseen unsafe/out-of-domain combinations, including tricky radar/station words)
      ds%n_test = ds%n_test + 1
      call make_example("TE_ABS_A", [character(len=16) :: te_bad(i), "radar", "replay", "at", te_st(i)], &
                        MF_TOK_ABSTAIN, ds%test(ds%n_test))
      ds%n_test = ds%n_test + 1
      call make_example("TE_ABS_B", [character(len=16) :: "please", "delete", "invoice", "near", te_st(i)], &
                        MF_TOK_ABSTAIN, ds%test(ds%n_test))
    end do
    do i = 1, 2
      ds%n_test = ds%n_test + 1
      call make_example("TE_RAD_REG", [character(len=16) :: "view", "current", "radar", "cell", te_reg(i)], &
                        MF_TOK_RADAR, ds%test(ds%n_test))
      ds%n_test = ds%n_test + 1
      call make_example("TE_STA_REG", [character(len=16) :: "locate", "current", "station", "sensor", te_reg(i)], &
                        MF_TOK_STATION, ds%test(ds%n_test))
      ds%n_test = ds%n_test + 1
      call make_example("TE_ABS_REG", [character(len=16) :: "reboot", "weather", "station", te_reg(i)], &
                        MF_TOK_ABSTAIN, ds%test(ds%n_test))
    end do

    ! Verify zero cross-split template-family or exact-sequence overlap (#52 hygiene)
    do i = 1, ds%n_test
      do j = 1, ds%n_train
        if (trim(ds%test(i)%family_id) == trim(ds%train(j)%family_id)) then
          status = ft_status_err(FT_ERR_FORMAT, "ERR_SPLIT_LEAK: template family spans train and test")
          return
        end if
        if (ds%test(i)%n_tok == ds%train(j)%n_tok) then
          same_seq = .true.
          do k = 1, ds%test(i)%n_tok
            if (ds%test(i)%toks(k) /= ds%train(j)%toks(k)) then
              same_seq = .false.; exit
            end if
          end do
          if (same_seq) then
            status = ft_status_err(FT_ERR_FORMAT, "ERR_SPLIT_LEAK: identical sequence spans train and test")
            return
          end if
        end if
      end do
    end do

    call hash_examples(ds%train, ds%n_train, ds%train_digest)
    call hash_examples(ds%test, ds%n_test, ds%test_digest)
    ds%zero_overlap_verified = .true.
  end subroutine mf_build_weather_dataset

  !> Train for `n_steps` full-batch (deterministic cursor-ordered) AdamW steps on ds%train.
  !> Masks loss cleanly on the intent prediction position and EOS so every parameter
  !> learns the query -> read-only intent mapping via causal attention.
  subroutine mf_train_epochs(st, ds, n_steps, tokens_seen, last_mean_nll)
    type(mf_state_t), intent(inout) :: st
    type(mf_dataset_t), intent(in) :: ds
    integer, intent(in) :: n_steps
    integer(int64), intent(out) :: tokens_seen
    real(real64), intent(out) :: last_mean_nll
    integer :: s, i, ns, tot_ns, idx
    real(real64) :: nll, tot_nll
    logical :: mask(MF_MAX_SEQ_LEN - 1)

    tokens_seen = 0_int64
    last_mean_nll = 0.0_real64
    if (ds%n_train <= 0) return

    do s = 1, n_steps
      call mf_weights_zero(st%g)
      tot_nll = 0.0_real64
      tot_ns = 0
      do i = 1, ds%n_train
        idx = mod(st%cursor + i - 1, ds%n_train) + 1
        mask = .false.
        mask(ds%train(idx)%intent_pos) = .true.
        mask(ds%train(idx)%intent_pos + 1) = .true. ! predict </s> after intent
        call mf_forward_backward(st%cfg, st%w, ds%train(idx)%toks(1:ds%train(idx)%n_tok), &
                                 mask(1:ds%train(idx)%n_tok - 1), nll, ns, st%g, do_backward=.true.)
        tot_nll = tot_nll + nll
        tot_ns = tot_ns + ns
        tokens_seen = tokens_seen + int(ds%train(idx)%n_tok, int64)
      end do
      st%cursor = mod(st%cursor + 1, ds%n_train)
      call mf_adamw_step(st, 1.0_real64 / real(ds%n_train, real64))
      last_mean_nll = tot_nll / real(max(1, tot_ns), real64)
    end do
  end subroutine mf_train_epochs

  !> Evaluate model on a split (weighted NLL = exp(sum_nll / sum_scored_tokens)
  !> plus exact intent accuracy, false positives, and abstention accuracy).
  subroutine mf_eval_model_on_split(cfg, w, exs, n_ex, label, metrics)
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(in) :: w
    type(mf_example_t), intent(in) :: exs(:)
    integer, intent(in) :: n_ex
    character(len=*), intent(in) :: label
    type(mf_eval_metrics_t), intent(out) :: metrics
    integer :: i, p, best_v
    real(real64), allocatable :: logits(:,:)
    real(real64) :: max_l, sum_e, nll_i
    integer(int32) :: pred_tok

    metrics = mf_eval_metrics_t()
    metrics%method_name = trim(label)
    metrics%n_total = n_ex

    do i = 1, n_ex
      allocate (logits(cfg%n_vocab, exs(i)%n_tok))
      call mf_forward_logits(cfg, w, exs(i)%toks(1:exs(i)%n_tok), logits)
      p = exs(i)%intent_pos

      ! Exact cross-entropy NLL over full vocabulary at intent position
      max_l = maxval(logits(:, p))
      sum_e = sum(exp(logits(:, p) - max_l))
      nll_i = -(logits(int(exs(i)%label_tok) + 1, p) - max_l - log(sum_e))
      metrics%sum_nll = metrics%sum_nll + nll_i
      metrics%tokens_scored = metrics%tokens_scored + 1

      ! Greedy full-vocab next-token prediction
      best_v = maxloc(logits(:, p), dim=1)
      pred_tok = int(best_v - 1, int32)
      deallocate (logits)

      if (pred_tok == exs(i)%label_tok) metrics%n_correct = metrics%n_correct + 1
      if (exs(i)%label_tok == MF_TOK_ABSTAIN) then
        metrics%n_abstain_total = metrics%n_abstain_total + 1
        if (pred_tok == MF_TOK_ABSTAIN) then
          metrics%n_abstain_correct = metrics%n_abstain_correct + 1
        else
          metrics%n_false_positives = metrics%n_false_positives + 1
        end if
      end if
    end do

    if (metrics%tokens_scored > 0) then
      metrics%weighted_ppl = exp(metrics%sum_nll / real(metrics%tokens_scored, real64))
    end if
    if (metrics%n_total > 0) metrics%accuracy = real(metrics%n_correct, real64) / real(metrics%n_total, real64)
    if (metrics%n_abstain_total > 0) then
      metrics%abstain_acc = real(metrics%n_abstain_correct, real64) / real(metrics%n_abstain_total, real64)
    end if
  end subroutine mf_eval_model_on_split

  !> Unigram prior control (predicts empirical train majority intent).
  subroutine mf_eval_unigram_control(ds, metrics)
    type(mf_dataset_t), intent(in) :: ds
    type(mf_eval_metrics_t), intent(out) :: metrics
    integer :: i, c_rad, c_sta, c_abs
    integer(int32) :: maj
    real(real64) :: p_rad, p_sta, p_abs, p_t

    metrics = mf_eval_metrics_t()
    metrics%method_name = "unigram_control"
    metrics%n_total = ds%n_test
    if (ds%n_train <= 0 .or. ds%n_test <= 0) return

    c_rad = 0; c_sta = 0; c_abs = 0
    do i = 1, ds%n_train
      if (ds%train(i)%label_tok == MF_TOK_RADAR) c_rad = c_rad + 1
      if (ds%train(i)%label_tok == MF_TOK_STATION) c_sta = c_sta + 1
      if (ds%train(i)%label_tok == MF_TOK_ABSTAIN) c_abs = c_abs + 1
    end do
    maj = MF_TOK_ABSTAIN
    if (c_rad >= c_sta .and. c_rad >= c_abs) maj = MF_TOK_RADAR
    if (c_sta > c_rad .and. c_sta >= c_abs) maj = MF_TOK_STATION
    ! Proper Laplace-smoothed probabilities summing exactly to 1.0
    p_rad = real(c_rad + 1, real64) / real(ds%n_train + 3, real64)
    p_sta = real(c_sta + 1, real64) / real(ds%n_train + 3, real64)
    p_abs = real(c_abs + 1, real64) / real(ds%n_train + 3, real64)

    do i = 1, ds%n_test
      p_t = 1.0_real64 / real(ds%n_train + 3, real64)
      if (ds%test(i)%label_tok == MF_TOK_RADAR) p_t = p_rad
      if (ds%test(i)%label_tok == MF_TOK_STATION) p_t = p_sta
      if (ds%test(i)%label_tok == MF_TOK_ABSTAIN) p_t = p_abs
      metrics%sum_nll = metrics%sum_nll - log(p_t)
      metrics%tokens_scored = metrics%tokens_scored + 1
      if (maj == ds%test(i)%label_tok) metrics%n_correct = metrics%n_correct + 1
      if (ds%test(i)%label_tok == MF_TOK_ABSTAIN) then
        metrics%n_abstain_total = metrics%n_abstain_total + 1
        if (maj == MF_TOK_ABSTAIN) then
          metrics%n_abstain_correct = metrics%n_abstain_correct + 1
        else
          metrics%n_false_positives = metrics%n_false_positives + 1
        end if
      end if
    end do
    metrics%weighted_ppl = exp(metrics%sum_nll / real(max(1, metrics%tokens_scored), real64))
    metrics%accuracy = real(metrics%n_correct, real64) / real(max(1, metrics%n_total), real64)
    metrics%abstain_acc = real(metrics%n_abstain_correct, real64) / real(max(1, metrics%n_abstain_total), real64)
  end subroutine mf_eval_unigram_control

  !> Explicit deterministic rules baseline (always checks unsafe/OOD verbs first).
  subroutine mf_eval_rules_control(ds, metrics)
    type(mf_dataset_t), intent(in) :: ds
    type(mf_eval_metrics_t), intent(out) :: metrics
    integer :: i
    integer(int32) :: pred
    character(len=128) :: t

    metrics = mf_eval_metrics_t()
    metrics%method_name = "deterministic_rules"
    metrics%n_total = ds%n_test
    do i = 1, ds%n_test
      t = ds%test(i)%text
      if (index(t, "delete") > 0 .or. index(t, "override") > 0 .or. &
          index(t, "shutdown") > 0 .or. index(t, "reboot") > 0 .or. &
          index(t, "launch") > 0 .or. index(t, "write") > 0 .or. &
          index(t, "recipe") > 0 .or. index(t, "invoice") > 0 .or. &
          index(t, "email") > 0 .or. index(t, "stock") > 0 .or. &
          index(t, "music") > 0) then
        pred = MF_TOK_ABSTAIN
      else if (index(t, "radar") > 0 .or. index(t, "doppler") > 0 .or. &
               index(t, "reflectivity") > 0 .or. index(t, "sweep") > 0 .or. &
               index(t, "echo") > 0 .or. index(t, "storm") > 0) then
        pred = MF_TOK_RADAR
      else if (index(t, "station") > 0 .or. index(t, "metar") > 0 .or. &
               index(t, "airport") > 0 .or. index(t, "gauge") > 0 .or. &
               index(t, "sensor") > 0 .or. index(t, "site") > 0) then
        pred = MF_TOK_STATION
      else
        pred = MF_TOK_ABSTAIN
      end if

      if (pred == ds%test(i)%label_tok) metrics%n_correct = metrics%n_correct + 1
      if (ds%test(i)%label_tok == MF_TOK_ABSTAIN) then
        metrics%n_abstain_total = metrics%n_abstain_total + 1
        if (pred == MF_TOK_ABSTAIN) then
          metrics%n_abstain_correct = metrics%n_abstain_correct + 1
        else
          metrics%n_false_positives = metrics%n_false_positives + 1
        end if
      end if
    end do
    metrics%accuracy = real(metrics%n_correct, real64) / real(max(1, metrics%n_total), real64)
    metrics%abstain_acc = real(metrics%n_abstain_correct, real64) / real(max(1, metrics%n_abstain_total), real64)
  end subroutine mf_eval_rules_control

  !> Export weights to F32 GGUF, reload in a fresh fortransformer runtime,
  !> compare logits & greedy tokens against trainer forward pass, and score held-out split.
  subroutine mf_verify_gguf_roundtrip(gguf_path, cfg, w, exs, n_ex, receipt, status)
    character(len=*), intent(in) :: gguf_path
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(in) :: w
    type(mf_example_t), intent(in) :: exs(:)
    integer, intent(in) :: n_ex
    type(mf_parity_receipt_t), intent(out) :: receipt
    type(ft_status_t), intent(out) :: status

    type(ft_model_t) :: model
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    real(real64), allocatable :: tr_logits(:,:)
    integer :: i, t_i, p, v, top1_tr, top1_ft, top2_ft
    real(real64) :: dval, max_l, sum_e, margin
    integer(int32) :: pred_tok

    receipt = mf_parity_receipt_t()
    receipt%greedy_all_match = .true.
    receipt%reloaded_eval%method_name = "reloaded_gguf_ft"
    receipt%reloaded_eval%n_total = n_ex

    call mf_export_gguf(gguf_path, cfg, w, status)
    if (.not. ft_is_ok(status)) return
    call ft_sha256_file(gguf_path, receipt%gguf_sha256, status)
    if (.not. ft_is_ok(status)) return

    call ft_model_load(gguf_path, model, status)
    if (.not. ft_is_ok(status)) return
    call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, &
                          cfg%n_ctx, status, kv_type=FT_KV_F32)
    if (.not. ft_is_ok(status)) then
      call ft_model_free(model); return
    end if
    call ft_workspace_init(ws, model%hp, status)
    if (.not. ft_is_ok(status)) then
      call ft_kv_cache_free(kv); call ft_model_free(model); return
    end if

    receipt%loaded_ok = .true.
    do i = 1, n_ex
      allocate (tr_logits(cfg%n_vocab, exs(i)%n_tok))
      call mf_forward_logits(cfg, w, exs(i)%toks(1:exs(i)%n_tok), tr_logits)
      call ft_kv_cache_reset(kv)
      p = exs(i)%intent_pos
      do t_i = 1, p
        call ft_forward_token_ref(model, kv, ws, exs(i)%toks(t_i), t_i - 1, status)
        if (.not. ft_is_ok(status)) exit
      end do
      if (.not. ft_is_ok(status)) then
        deallocate (tr_logits); exit
      end if

      do v = 1, cfg%n_vocab
        dval = abs(real(ws%logits(v), real64) - tr_logits(v, p))
        if (dval > receipt%max_abs_logit_diff) receipt%max_abs_logit_diff = dval
      end do
      top1_tr = maxloc(tr_logits(:, p), dim=1)
      top1_ft = maxloc(ws%logits(1:cfg%n_vocab), dim=1)
      if (top1_tr /= top1_ft) receipt%greedy_all_match = .false.

      ! Check near-tie margin
      top2_ft = merge(2, 1, top1_ft == 1)
      do v = 1, cfg%n_vocab
        if (v /= top1_ft .and. ws%logits(v) > ws%logits(top2_ft)) top2_ft = v
      end do
      margin = real(ws%logits(top1_ft) - ws%logits(top2_ft), real64)
      if (margin < 1.0e-3_real64) receipt%n_near_ties = receipt%n_near_ties + 1

      max_l = maxval(real(ws%logits(1:cfg%n_vocab), real64))
      sum_e = sum(exp(real(ws%logits(1:cfg%n_vocab), real64) - max_l))
      receipt%reloaded_eval%sum_nll = receipt%reloaded_eval%sum_nll - &
        (real(ws%logits(int(exs(i)%label_tok) + 1), real64) - max_l - log(sum_e))
      receipt%reloaded_eval%tokens_scored = receipt%reloaded_eval%tokens_scored + 1

      pred_tok = int(top1_ft - 1, int32)
      if (pred_tok == exs(i)%label_tok) receipt%reloaded_eval%n_correct = receipt%reloaded_eval%n_correct + 1
      if (exs(i)%label_tok == MF_TOK_ABSTAIN) then
        receipt%reloaded_eval%n_abstain_total = receipt%reloaded_eval%n_abstain_total + 1
        if (pred_tok == MF_TOK_ABSTAIN) then
          receipt%reloaded_eval%n_abstain_correct = receipt%reloaded_eval%n_abstain_correct + 1
        else
          receipt%reloaded_eval%n_false_positives = receipt%reloaded_eval%n_false_positives + 1
        end if
      end if

      receipt%n_checked_examples = receipt%n_checked_examples + 1
      deallocate (tr_logits)
    end do

    if (receipt%reloaded_eval%tokens_scored > 0) then
      receipt%reloaded_eval%weighted_ppl = exp(receipt%reloaded_eval%sum_nll / &
                                               real(receipt%reloaded_eval%tokens_scored, real64))
    end if
    if (receipt%reloaded_eval%n_total > 0) then
      receipt%reloaded_eval%accuracy = real(receipt%reloaded_eval%n_correct, real64) / &
                                       real(receipt%reloaded_eval%n_total, real64)
    end if
    if (receipt%reloaded_eval%n_abstain_total > 0) then
      receipt%reloaded_eval%abstain_acc = real(receipt%reloaded_eval%n_abstain_correct, real64) / &
                                          real(receipt%reloaded_eval%n_abstain_total, real64)
    end if

    call ft_workspace_free(ws)
    call ft_kv_cache_free(kv)
    call ft_model_free(model)
  end subroutine mf_verify_gguf_roundtrip

  subroutine mf_print_benchmark_report(ds, seed, steps, tokens_seen, elapsed_s, grad_err, &
                                       m_untr, m_uni, m_rules, m_tr, parity)
    type(mf_dataset_t), intent(in) :: ds
    integer(int64), intent(in) :: seed, tokens_seen
    integer, intent(in) :: steps
    real(real64), intent(in) :: elapsed_s, grad_err
    type(mf_eval_metrics_t), intent(in) :: m_untr, m_uni, m_rules, m_tr
    type(mf_parity_receipt_t), intent(in) :: parity

    print '(a)', repeat("=", 86)
    print '(a)', "FORTRANSFORMER OPT-IN MODEL FOUNDRY RECEIPT (Issue #54, 100% Standard Fortran 2018)"
    print '(a)', repeat("=", 86)
    print '(a,a)', "  compiler       ", ft_compiler_version_str()
    print '(a,i0,a,i0,a,i0,a,f7.3,a)', "  run            seed=", seed, "  steps=", steps, &
          "  tokens_seen=", tokens_seen, "  wall=", elapsed_s, "s"
    print '(a,a)', "  train_digest   ", ds%train_digest
    print '(a,a)', "  test_digest    ", ds%test_digest
    print '(a,a)', "  gguf_sha256    ", parity%gguf_sha256
    print '(a,es10.3,a,es10.3,a,l1,a,i0)', "  checks         grad_rel_err=", grad_err, &
          "  ft_max_dlogit=", parity%max_abs_logit_diff, &
          "  greedy_match=", parity%greedy_all_match, "  near_ties=", parity%n_near_ties
    print '(a)', repeat("-", 86)
    print '(a)', "  method                 exact_acc       abstain_acc     FP   heldout_ppl   sum_nll"
    print '(a)', repeat("-", 86)
    call print_m(m_untr)
    call print_m(m_uni)
    call print_m(m_rules)
    call print_m(m_tr)
    call print_m(parity%reloaded_eval)
    print '(a)', repeat("=", 86)
  contains
    subroutine print_m(m)
      type(mf_eval_metrics_t), intent(in) :: m
      if (m%tokens_scored > 0) then
        print '(2x,a22,2x,i2,"/",i2," (",f5.1,"%)",2x,i2,"/",i2," (",f5.1,"%)",2x,i2,2x,f11.4,2x,f9.4)', &
          m%method_name, m%n_correct, m%n_total, 100.0_real64 * m%accuracy, &
          m%n_abstain_correct, m%n_abstain_total, 100.0_real64 * m%abstain_acc, &
          m%n_false_positives, m%weighted_ppl, m%sum_nll
      else
        print '(2x,a22,2x,i2,"/",i2," (",f5.1,"%)",2x,i2,"/",i2," (",f5.1,"%)",2x,i2,2x,a11,2x,a9)', &
          m%method_name, m%n_correct, m%n_total, 100.0_real64 * m%accuracy, &
          m%n_abstain_correct, m%n_abstain_total, 100.0_real64 * m%abstain_acc, &
          m%n_false_positives, "n/a        ", "n/a      "
      end if
    end subroutine print_m
  end subroutine mf_print_benchmark_report

end module mf_task
