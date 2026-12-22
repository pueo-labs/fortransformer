!> Offline tests for Phase D1 capabilities (100% standard Fortran 2018):
!>   1. Exact speculative decoding (ft_generate_speculative):
!>      - Self-drafting: 100% acceptance rate and bit-identical greedy tokens vs target-only.
!>      - Distinct draft model: 100% identical greedy tokens vs target-only across
!>        mixed rejections/acceptances and KV-cache rollbacks.
!>      - Stochastic speculative sampling (temp=0.8): deterministic seeded stream.
!>   2. Causal attention heatmap (ft_eval_attn_map): upper triangle == 0, rows sum to 1,
!>      head-averaged equals mean of per-head maps.
!>   3. RFC 8259 JSON string escaping (ft_json_escape).
!> Flang can crash when it passes an internal procedure that uses host variables.
module ft_test_cancel
  use, intrinsic :: iso_fortran_env, only: int32
  implicit none
  integer :: callback_count

contains

  subroutine cancel_first(id, text, stop_now)
    integer(int32), intent(in) :: id
    character(len=*), intent(in) :: text
    logical, intent(inout) :: stop_now
    if (id >= 0 .and. len(text) >= 0) callback_count = callback_count + 1
    stop_now = .true.
  end subroutine cancel_first

end module ft_test_cancel

program test_phase_d1
  use ft_test_cancel, only: cancel_first, callback_count
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_status_t, ft_is_ok, &
                            ft_model_t, ft_kv_cache_t, ft_workspace_t, &
                            ft_model_load, ft_model_free, &
                            ft_kv_cache_init, ft_kv_cache_reset, ft_kv_cache_free, &
                            ft_workspace_init, ft_workspace_free, &
                            ft_generate_greedy_ref, ft_generate_speculative, &
                            ft_spec_stats_t, ft_rng_t, ft_rng_seed, &
                            ft_eval_attn_map, ft_print_attn_map_report, ft_json_escape
  use ft_fixture_gen, only: ft_gen_synthetic_llama_f32_gguf
  use ft_speculative, only: ft_spec_pick, ft_spec_accept
  use ft_forward, only: ft_prefill_ref
  implicit none

  call test_mass()
  call test_speculative_decoding()
  call test_attention_heatmap()
  call test_json_escape()

  print '(a)', "test_phase_d1: all speculative decoding, attention heatmap, and JSON checks passed"

contains

  subroutine remove_if_exists(path)
    character(len=*), intent(in) :: path
    integer :: u, ios
    logical :: ex

    inquire (file=path, exist=ex)
    if (ex) then
      open (newunit=u, file=path, status="old", iostat=ios)
      if (ios == 0) close (u, status="delete")
    end if
  end subroutine remove_if_exists

  subroutine test_mass()
    real(real64), parameter :: p(3) = [0.5d0, 0.25d0, 0.25d0], q(3) = [0.25d0, 0.75d0, 0d0]
    real(real64), parameter :: rare(3) = [1d-45, 0d0, 1d0], grid = 2d0**(-24)
    integer :: i, j, k, v, a(3), r(3)
    ! 4 equiprobable proposal cells x 3 acceptance cells x 2 residual cells.
    a = 0
    r = 0
    do i = 0, 3
      v = ft_spec_pick(q, i/4d0) + 1
      do j = 0, 2
        do k = 0, 1
          if (ft_spec_accept(p(v), q(v), (j+0.5d0)/3)) then
            a(v) = a(v) + 1
          else
            block
              integer :: w
              w = ft_spec_pick(p, k/2d0, q) + 1
              r(w) = r(w) + 1
            end block
          end if
        end do
      end do
    end do
    if (any(a /= [6,6,0]) .or. any(r /= [6,0,6])) error stop "accepted and residual masses"
    if (.not. ft_spec_accept(1d-45,1d-45,1d0-grid)) error stop "tiny self proposal"
    if (ft_spec_accept(0d0,1d0,0d0)) error stop "disjoint support"
    if (ft_spec_pick([0d0,1d0,0d0],0d0,[1d0,0d0,0d0]) /= 1) error stop "disjoint correction"
    if (ft_spec_pick(rare,0d0) /= 0 .or. ft_spec_pick(rare,grid) /= 2) error stop "rare interval"
    if (ft_spec_pick([0d0,1d0,1d-45],1d0-grid) /= 1) error stop "rare trailing interval"
    if (ft_spec_pick([0d0,1d0,1d-45],0d0,[0d0,1d0,0d0]) /= 2) error stop "tiny residual"
    if (ft_spec_pick(p,0.5d0,p) /= 1) error stop "empty residual"
  end subroutine test_mass

  subroutine test_speculative_decoding()
    character(len=*), parameter :: T_PATH = "ft_tmp_d1_target.gguf"
    character(len=*), parameter :: D_PATH = "ft_tmp_d1_draft.gguf"
    type(ft_model_t) :: mt, md
    type(ft_kv_cache_t) :: kvt, kvd
    type(ft_workspace_t) :: wst, wsd
    type(ft_rng_t) :: rng1, rng2
    type(ft_spec_stats_t) :: s_self, s_diff, s_st1, s_st2
    type(ft_status_t) :: st
    integer(int32) :: prompt(4)
    integer(int32), allocatable :: g_ref(:), g_self(:), g_diff(:), g_st1(:), g_st2(:)

    ! Target: 2 layers, d=64; Draft: 1 layer, d=32 (different size, same 287-token vocab!)
    call ft_gen_synthetic_llama_f32_gguf(T_PATH, 2, 64, 4, 2, 128, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen target model"
    call ft_gen_synthetic_llama_f32_gguf(D_PATH, 1, 32, 4, 2, 64, 32, .true., .false., st)
    if (.not. ft_is_ok(st)) error stop "FAIL: gen draft model"

    call ft_model_load(T_PATH, mt, st)
    call ft_model_load(D_PATH, md, st)
    call ft_kv_cache_init(kvt, mt%hp%n_layers, mt%hp%n_kv_heads, mt%hp%d_head, 32, st)
    call ft_workspace_init(wst, mt%hp, st, 32)
    call ft_kv_cache_init(kvd, md%hp%n_layers, md%hp%n_kv_heads, md%hp%d_head, 32, st)
    call ft_workspace_init(wsd, md%hp, st, 32)

    prompt = [1_int32, 10_int32, 20_int32, 30_int32]

    ! Target-only greedy baseline (12 tokens)
    call ft_generate_greedy_ref(mt, kvt, wst, prompt, 12, g_ref, st, &
                                stop_on_eos=.false., use_par=.true.)
    if (.not. ft_is_ok(st) .or. size(g_ref) /= 12) error stop "FAIL: baseline greedy"

    ! 1. Self-drafting (draft == target): must achieve 100% acceptance and exact match
    call ft_kv_cache_reset(kvt)
    block
      type(ft_kv_cache_t) :: kvt2
      type(ft_workspace_t) :: wst2
      call ft_kv_cache_init(kvt2, mt%hp%n_layers, mt%hp%n_kv_heads, mt%hp%d_head, 32, st)
      call ft_workspace_init(wst2, mt%hp, st, 32)
      call ft_rng_seed(rng1, 42_int64)
      call ft_generate_speculative(mt, kvt, wst, mt, kvt2, wst2, prompt, 12, 4, 0.0_real32, &
                                   rng1, g_self, st, stop_on_eos=.false., use_par=.true., &
                                   spec_stats=s_self)
      if (.not. ft_is_ok(st)) error stop "FAIL: self-draft speculative"
      if (size(g_self) /= 12 .or. any(g_self /= g_ref)) error stop "FAIL: self-draft tokens != target"
      if (abs(s_self%accept_rate - 1.0_real64) > 1.0e-9_real64) error stop "FAIL: self-draft accept_rate /= 1"
      callback_count = 0
      call ft_generate_speculative(mt, kvt, wst, mt, kvt2, wst2, prompt, 4, 4, 0.0_real32, &
                                   rng1, g_self, st, stop_on_eos=.false., on_token=cancel_first)
      if (.not. ft_is_ok(st) .or. callback_count /= 1) error stop "callback cancellation"
      if (kvt%n_used /= 5 .or. kvt2%n_used /= 5) error stop "uncommitted candidates in KV"
      call ft_workspace_free(wst2); call ft_kv_cache_free(kvt2)
    end block

    ! 2. Distinct smaller draft model (greedy): must STILL be 100% identical to target-only!
    call ft_kv_cache_reset(kvt); call ft_kv_cache_reset(kvd)
    call ft_rng_seed(rng1, 42_int64)
    call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, prompt, 12, 4, 0.0_real32, &
                                 rng1, g_diff, st, stop_on_eos=.false., use_par=.true., &
                                 spec_stats=s_diff)
    if (.not. ft_is_ok(st)) error stop "FAIL: distinct-draft speculative greedy"
    if (size(g_diff) /= 12 .or. any(g_diff /= g_ref)) error stop "FAIL: distinct-draft greedy != target"

    ! 3. Stochastic speculative decoding (temp=0.8): same seed must be deterministic
    call ft_kv_cache_reset(kvt); call ft_kv_cache_reset(kvd)
    call ft_rng_seed(rng1, 99_int64)
    call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, prompt, 10, 3, 0.8_real32, &
                                 rng1, g_st1, st, stop_on_eos=.false., use_par=.true., &
                                 spec_stats=s_st1)
    call ft_kv_cache_reset(kvt); call ft_kv_cache_reset(kvd)
    call ft_rng_seed(rng2, 99_int64)
    call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, prompt, 10, 3, 0.8_real32, &
                                 rng2, g_st2, st, stop_on_eos=.false., use_par=.true., &
                                 spec_stats=s_st2)
    if (.not. ft_is_ok(st)) error stop "FAIL: stochastic speculative"
    if (size(g_st1) /= 10 .or. any(g_st1 /= g_st2)) error stop "FAIL: stochastic speculative not deterministic"

    block
      real(real32), allocatable :: target_next(:), draft_next(:)
      integer :: seed
      ! A single two-proposal round with exactly one acceptance forces a
      ! rejection at position two. Find a witness without pinning libm bits.
      do seed = 1, 512
        call ft_rng_seed(rng1, int(seed,int64))
        call ft_generate_speculative(mt, kvt, wst, md, kvd, wsd, prompt, 2, 2, 0.8_real32, &
                                     rng1, g_st1, st, stop_on_eos=.false., spec_stats=s_st1)
        if (.not. ft_is_ok(st)) error stop "two-step sampling"
        if (s_st1%n_accepted == 1) exit
      end do
      if (seed > 512 .or. s_st1%n_rounds /= 1) error stop "no second-rejection witness"
      if (kvt%n_used /= 6 .or. kvd%n_used /= 6) error stop "incomplete corrected KV"
      allocate(target_next, source=wst%logits)
      allocate(draft_next, source=wsd%logits)
      call ft_kv_cache_reset(kvt)
      call ft_kv_cache_reset(kvd)
      call ft_prefill_ref(mt,kvt,wst,[prompt,g_st1],st)
      if (.not. ft_is_ok(st) .or. any(abs(target_next-wst%logits)>0)) error stop "target rollback"
      call ft_prefill_ref(md,kvd,wsd,[prompt,g_st1],st)
      if (.not. ft_is_ok(st) .or. any(abs(draft_next-wsd%logits)>0)) error stop "draft rollback"
      call ft_prefill_ref(mt,kvt,wst,prompt,st,start_pos0=huge(0))
      if (ft_is_ok(st)) error stop "invalid start accepted"
    end block
    deallocate (g_ref, g_self, g_diff, g_st1, g_st2)
    call ft_workspace_free(wst); call ft_workspace_free(wsd)
    call ft_kv_cache_free(kvt); call ft_kv_cache_free(kvd)
    call ft_model_free(mt); call ft_model_free(md)
    call remove_if_exists(T_PATH); call remove_if_exists(D_PATH)
  end subroutine test_speculative_decoding

  subroutine test_attention_heatmap()
    character(len=*), parameter :: M_PATH = "ft_tmp_d1_attn.gguf"
    type(ft_model_t) :: m
    type(ft_kv_cache_t) :: kv
    type(ft_workspace_t) :: ws
    type(ft_status_t) :: st
    integer(int32) :: prompt(5)
    real(real32), allocatable :: mat_mean(:, :), mat_h(:, :), acc(:, :)
    integer :: i, j, h, su
    real(real64) :: rsum

    call ft_gen_synthetic_llama_f32_gguf(M_PATH, 2, 64, 4, 2, 128, 16, .true., .false., st)
    call ft_model_load(M_PATH, m, st)
    call ft_kv_cache_init(kv, m%hp%n_layers, m%hp%n_kv_heads, m%hp%d_head, 16, st)
    call ft_workspace_init(ws, m%hp, st, 16)

    prompt = [1_int32, 15_int32, 25_int32, 35_int32, 45_int32]
    call ft_eval_attn_map(m, kv, ws, prompt, 2, 0, mat_mean, st, use_par=.true.)
    if (.not. ft_is_ok(st)) error stop "FAIL: eval attn map mean"

    ! Check strict causal mask & row normalization
    do i = 1, 5
      rsum = 0.0_real64
      do j = 1, 5
        if (j > i .and. abs(mat_mean(i, j)) > 1.0e-7_real32) error stop "FAIL: non-causal attention entry"
        rsum = rsum + real(mat_mean(i, j), real64)
      end do
      if (abs(rsum - 1.0_real64) > 1.0e-5_real64) error stop "FAIL: attention row does not sum to 1"
    end do

    ! Head-averaged map must match average of individual heads
    allocate (acc(5, 5))
    acc = 0.0_real32
    do h = 1, m%hp%n_heads
      call ft_eval_attn_map(m, kv, ws, prompt, 2, h, mat_h, st, use_par=.true.)
      if (.not. ft_is_ok(st)) error stop "FAIL: eval attn map single head"
      acc = acc + mat_h / real(m%hp%n_heads, real32)
      deallocate (mat_h)
    end do
    if (maxval(abs(acc - mat_mean)) > 1.0e-5_real32) error stop "FAIL: mean attn != avg of heads"

    open (newunit=su, status="scratch")
    call ft_print_attn_map_report(m%hp%name, m%tok, prompt, 2, 0, mat_mean, su)
    close (su)

    deallocate (mat_mean, acc)
    call ft_workspace_free(ws); call ft_kv_cache_free(kv); call ft_model_free(m)
    call remove_if_exists(M_PATH)
  end subroutine test_attention_heatmap

  subroutine test_json_escape()
    character(len=:), allocatable :: s

    s = ft_json_escape('hi "fortran"\' // new_line('a') // char(9) // 'ok')
    if (s /= 'hi \"fortran\"\\\n\tok') error stop "FAIL: ft_json_escape mismatch: " // s
  end subroutine test_json_escape

end program test_phase_d1
