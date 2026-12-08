!> 100% standard Fortran 2018 1-block causal Llama decoder forward/backward
!> pass, AdamW/SGD optimizer, SentencePiece weather vocabulary, and F64
!> finite-difference gradient verifier (Issue #54 opt-in companion).
!>
!> Kept strictly outside core src/ and app/ so the inference engine's
!> "no training in default build" promise remains untouched.
module mf_model
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int32, int64, real32, real64, &
                            ft_rng_t, ft_rng_seed, ft_rng_uniform_f32
  implicit none
  private

  integer, parameter, public :: MF_N_EXTRA_WORDS = 60
  integer, parameter, public :: MF_MAX_VOCAB     = 768

  ! Intent token IDs (0-indexed in GGUF/SentencePiece vocab)
  integer(int32), parameter, public :: MF_TOK_UNK     = 0_int32
  integer(int32), parameter, public :: MF_TOK_BOS     = 1_int32
  integer(int32), parameter, public :: MF_TOK_EOS     = 2_int32
  integer(int32), parameter, public :: MF_TOK_RADAR   = 259_int32
  integer(int32), parameter, public :: MF_TOK_STATION = 260_int32
  integer(int32), parameter, public :: MF_TOK_ABSTAIN = 261_int32

  type, public :: mf_config_t
    integer :: n_vocab = 0
    integer :: n_embd = 32
    integer :: n_heads = 4
    integer :: n_kv_heads = 2
    integer :: d_head = 8
    integer :: n_ff = 64
    integer :: n_ctx = 64
    real(real64) :: rms_eps = 1.0e-5_real64
    real(real64) :: rope_base = 10000.0_real64
    real(real64) :: lr = 8.0e-3_real64
    real(real64) :: beta1 = 0.9_real64
    real(real64) :: beta2 = 0.999_real64
    real(real64) :: adam_eps = 1.0e-8_real64
    real(real64) :: weight_decay = 1.0e-3_real64
  end type mf_config_t

  type, public :: mf_weights_t
    ! Column-major shapes matching GGUF v3 / fortransformer exactly:
    real(real64), allocatable :: tok_embd(:,:)   ! (n_embd, n_vocab)
    real(real64), allocatable :: attn_norm(:)    ! (n_embd)
    real(real64), allocatable :: wq(:,:)         ! (n_embd, n_embd)
    real(real64), allocatable :: wk(:,:)         ! (n_embd, kv_dim)
    real(real64), allocatable :: wv(:,:)         ! (n_embd, kv_dim)
    real(real64), allocatable :: wo(:,:)         ! (n_embd, n_embd)
    real(real64), allocatable :: ffn_norm(:)     ! (n_embd)
    real(real64), allocatable :: w_gate(:,:)     ! (n_embd, n_ff)
    real(real64), allocatable :: w_up(:,:)       ! (n_embd, n_ff)
    real(real64), allocatable :: w_down(:,:)     ! (n_ff, n_embd)
    real(real64), allocatable :: out_norm(:)     ! (n_embd)
    real(real64), allocatable :: w_out(:,:)      ! (n_embd, n_vocab)
  end type mf_weights_t

  type, public :: mf_state_t
    type(mf_config_t) :: cfg
    type(mf_weights_t) :: w
    type(mf_weights_t) :: g
    type(mf_weights_t) :: m
    type(mf_weights_t) :: v
    type(ft_rng_t) :: rng
    integer :: step = 0
    integer :: cursor = 0
  end type mf_state_t

  public :: mf_vocab_word, mf_word_to_id, mf_build_spm_vocab, mf_default_vocab_size
  public :: mf_weights_alloc, mf_weights_zero, mf_weights_free
  public :: mf_state_init, mf_state_free, mf_param_l2_diff
  public :: mf_forward_logits, mf_forward_backward, mf_adamw_step
  public :: mf_gradient_check_f64

contains

  pure function mf_vocab_word(idx0) result(w)
    integer, intent(in) :: idx0
    character(len=16) :: w
    character(len=16), parameter :: WORDS(MF_N_EXTRA_WORDS) = [character(len=16) :: &
      "RADAR", "STATION", "ABSTAIN", "intent", ":", "query", &
      "radar", "sweep", "reflectivity", "echo", "frame", "scan", &
      "storm", "cell", "doppler", "station", "site", "sensor", &
      "gauge", "metar", "airport", "coords", "locate", "find", &
      "show", "inspect", "check", "open", "view", "weather", &
      "replay", "north", "south", "east", "west", "kphx", &
      "kden", "ksea", "kmia", "kord", "kbos", "launch", &
      "delete", "override", "shutdown", "recipe", "invoice", "email", &
      "stock", "price", "music", "reboot", "write", "for", &
      "at", "near", "from", "latest", "current", "please"]
    integer :: k
    k = idx0 - 258
    if (k >= 1 .and. k <= MF_N_EXTRA_WORDS) then
      w = WORDS(k)
    else
      w = ""
    end if
  end function mf_vocab_word

  pure integer(int32) function mf_word_to_id(word) result(tid)
    character(len=*), intent(in) :: word
    integer :: k
    tid = MF_TOK_UNK
    do k = 259, 258 + MF_N_EXTRA_WORDS
      if (trim(mf_vocab_word(k)) == trim(word)) then
        tid = int(k, int32); return
      end if
    end do
  end function mf_word_to_id

  !> Build the complete SPM-mergeable vocabulary so both fortransformer and
  !> pinned llama.cpp merge every weather word identically into IDs 259..318.
  subroutine mf_build_spm_vocab(pieces, scores, ttypes, n_vocab)
    character(len=24), intent(out) :: pieces(MF_MAX_VOCAB)
    real(real32), intent(out) :: scores(MF_MAX_VOCAB)
    integer(int32), intent(out) :: ttypes(MF_MAX_VOCAB)
    integer, intent(out) :: n_vocab
    character(len=3), parameter :: SP = char(226) // char(150) // char(129)
    character(len=16), parameter :: HEX = "0123456789ABCDEF"
    character(len=24) :: cand
    character(len=16) :: w
    integer :: k, hi, lo, L, j
    logical :: exists

    pieces = ""; scores = 0.0_real32; ttypes = 1_int32
    pieces(1) = "<unk>"; ttypes(1) = 2_int32
    pieces(2) = "<s>";   ttypes(2) = 3_int32
    pieces(3) = "</s>";  ttypes(3) = 3_int32
    do k = 0, 255
      hi = ishft(k, -4) + 1
      lo = iand(k, 15) + 1
      pieces(4 + k) = "<0x" // HEX(hi:hi) // HEX(lo:lo) // ">"
      ttypes(4 + k) = 6_int32
    end do
    n_vocab = 259

    ! 1. Full weather words at fixed 0-based IDs 259..318 (1-based 260..319)
    do k = 1, MF_N_EXTRA_WORDS
      w = mf_vocab_word(258 + k)
      n_vocab = n_vocab + 1
      pieces(n_vocab) = SP // trim(w)
      scores(n_vocab) = -1.0_real32 - 0.01_real32 * real(k, real32)
      ttypes(n_vocab) = 1_int32
    end do

    ! 2. Standalone SPM space + single ASCII chars needed for character-level SPM init
    call push_piece(SP, -20.0_real32)
    call push_piece(":", -20.0_real32)
    do k = iachar('a'), iachar('z')
      call push_piece(achar(k), -20.0_real32)
    end do
    do k = iachar('A'), iachar('Z')
      call push_piece(achar(k), -20.0_real32)
    end do

    ! 3. Unique SP-anchored proper prefixes of every word (strictly unique merge path)
    do k = 1, MF_N_EXTRA_WORDS
      w = mf_vocab_word(258 + k)
      do L = 1, len_trim(w) - 1
        cand = SP // w(1:L)
        call push_piece(trim(cand), -10.0_real32 + 0.2_real32 * real(L, real32))
      end do
    end do
  contains
    subroutine push_piece(p, sc)
      character(len=*), intent(in) :: p
      real(real32), intent(in) :: sc
      exists = .false.
      do j = 260, n_vocab
        if (trim(pieces(j)) == trim(p)) then
          exists = .true.; exit
        end if
      end do
      if (.not. exists .and. n_vocab < MF_MAX_VOCAB) then
        n_vocab = n_vocab + 1
        pieces(n_vocab) = trim(p)
        scores(n_vocab) = sc
        ttypes(n_vocab) = 1_int32
      end if
    end subroutine push_piece
  end subroutine mf_build_spm_vocab

  integer function mf_default_vocab_size() result(nv)
    character(len=24) :: pieces(MF_MAX_VOCAB)
    real(real32) :: scores(MF_MAX_VOCAB)
    integer(int32) :: ttypes(MF_MAX_VOCAB)
    call mf_build_spm_vocab(pieces, scores, ttypes, nv)
  end function mf_default_vocab_size

  subroutine mf_weights_alloc(cfg, w)
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(out) :: w
    integer :: kv_dim
    kv_dim = cfg%n_kv_heads * cfg%d_head
    allocate (w%tok_embd(cfg%n_embd, cfg%n_vocab))
    allocate (w%attn_norm(cfg%n_embd))
    allocate (w%wq(cfg%n_embd, cfg%n_embd))
    allocate (w%wk(cfg%n_embd, kv_dim))
    allocate (w%wv(cfg%n_embd, kv_dim))
    allocate (w%wo(cfg%n_embd, cfg%n_embd))
    allocate (w%ffn_norm(cfg%n_embd))
    allocate (w%w_gate(cfg%n_embd, cfg%n_ff))
    allocate (w%w_up(cfg%n_embd, cfg%n_ff))
    allocate (w%w_down(cfg%n_ff, cfg%n_embd))
    allocate (w%out_norm(cfg%n_embd))
    allocate (w%w_out(cfg%n_embd, cfg%n_vocab))
    call mf_weights_zero(w)
  end subroutine mf_weights_alloc

  subroutine mf_weights_zero(w)
    type(mf_weights_t), intent(inout) :: w
    w%tok_embd = 0.0_real64; w%attn_norm = 0.0_real64
    w%wq = 0.0_real64; w%wk = 0.0_real64; w%wv = 0.0_real64; w%wo = 0.0_real64
    w%ffn_norm = 0.0_real64; w%w_gate = 0.0_real64; w%w_up = 0.0_real64; w%w_down = 0.0_real64
    w%out_norm = 0.0_real64; w%w_out = 0.0_real64
  end subroutine mf_weights_zero

  subroutine mf_weights_free(w)
    type(mf_weights_t), intent(inout) :: w
    if (allocated(w%tok_embd)) deallocate (w%tok_embd)
    if (allocated(w%attn_norm)) deallocate (w%attn_norm)
    if (allocated(w%wq)) deallocate (w%wq)
    if (allocated(w%wk)) deallocate (w%wk)
    if (allocated(w%wv)) deallocate (w%wv)
    if (allocated(w%wo)) deallocate (w%wo)
    if (allocated(w%ffn_norm)) deallocate (w%ffn_norm)
    if (allocated(w%w_gate)) deallocate (w%w_gate)
    if (allocated(w%w_up)) deallocate (w%w_up)
    if (allocated(w%w_down)) deallocate (w%w_down)
    if (allocated(w%out_norm)) deallocate (w%out_norm)
    if (allocated(w%w_out)) deallocate (w%w_out)
  end subroutine mf_weights_free

  subroutine fill_rand_2d(rng, a, scale)
    type(ft_rng_t), intent(inout) :: rng
    real(real64), intent(inout) :: a(:,:)
    real(real64), intent(in) :: scale
    integer :: i, j
    real(real32) :: u1, u2
    do j = 1, size(a, 2)
      do i = 1, size(a, 1)
        call ft_rng_uniform_f32(rng, u1)
        call ft_rng_uniform_f32(rng, u2)
        ! Centered triangular distribution in [-scale, +scale]
        a(i, j) = (real(u1, real64) + real(u2, real64) - 1.0_real64) * scale
      end do
    end do
  end subroutine fill_rand_2d

  subroutine mf_state_init(st, cfg, seed)
    type(mf_state_t), intent(out) :: st
    type(mf_config_t), intent(inout) :: cfg
    integer(int64), intent(in) :: seed
    real(real64) :: s_in, s_ff

    if (cfg%n_vocab <= 0) cfg%n_vocab = mf_default_vocab_size()
    if (cfg%n_heads <= 0 .or. cfg%n_kv_heads <= 0 .or. cfg%n_embd <= 0 .or. &
        mod(cfg%n_embd, cfg%n_heads) /= 0 .or. mod(cfg%n_heads, cfg%n_kv_heads) /= 0) then
      cfg%n_embd = 32; cfg%n_heads = 4; cfg%n_kv_heads = 2
    end if
    cfg%d_head = cfg%n_embd / cfg%n_heads
    st%cfg = cfg
    st%step = 0
    st%cursor = 0
    call ft_rng_seed(st%rng, seed)

    call mf_weights_alloc(st%cfg, st%w)
    call mf_weights_alloc(st%cfg, st%g)
    call mf_weights_alloc(st%cfg, st%m)
    call mf_weights_alloc(st%cfg, st%v)

    s_in = 1.0_real64 / sqrt(real(st%cfg%n_embd, real64))
    s_ff = 1.0_real64 / sqrt(real(st%cfg%n_ff, real64))
    call fill_rand_2d(st%rng, st%w%tok_embd, 0.25_real64)
    st%w%attn_norm = 1.0_real64
    call fill_rand_2d(st%rng, st%w%wq, s_in)
    call fill_rand_2d(st%rng, st%w%wk, s_in)
    call fill_rand_2d(st%rng, st%w%wv, s_in)
    call fill_rand_2d(st%rng, st%w%wo, s_in)
    st%w%ffn_norm = 1.0_real64
    call fill_rand_2d(st%rng, st%w%w_gate, s_in)
    call fill_rand_2d(st%rng, st%w%w_up, s_in)
    call fill_rand_2d(st%rng, st%w%w_down, s_ff)
    st%w%out_norm = 1.0_real64
    call fill_rand_2d(st%rng, st%w%w_out, s_in)
  end subroutine mf_state_init

  subroutine mf_state_free(st)
    type(mf_state_t), intent(inout) :: st
    call mf_weights_free(st%w)
    call mf_weights_free(st%g)
    call mf_weights_free(st%m)
    call mf_weights_free(st%v)
  end subroutine mf_state_free

  real(real64) function mf_param_l2_diff(a, b) result(d)
    type(mf_weights_t), intent(in) :: a, b
    real(real64) :: s
    s = sum((a%tok_embd - b%tok_embd)**2) + sum((a%attn_norm - b%attn_norm)**2) + &
        sum((a%wq - b%wq)**2) + sum((a%wk - b%wk)**2) + sum((a%wv - b%wv)**2) + &
        sum((a%wo - b%wo)**2) + sum((a%ffn_norm - b%ffn_norm)**2) + &
        sum((a%w_gate - b%w_gate)**2) + sum((a%w_up - b%w_up)**2) + &
        sum((a%w_down - b%w_down)**2) + sum((a%out_norm - b%out_norm)**2) + &
        sum((a%w_out - b%w_out)**2)
    d = sqrt(s)
  end function mf_param_l2_diff

  pure subroutine rmsnorm_fwd(x, gamma, eps, y, inv_rms)
    real(real64), intent(in) :: x(:), gamma(:), eps
    real(real64), intent(out) :: y(:), inv_rms
    real(real64) :: ms
    ms = sum(x * x) / real(size(x), real64)
    inv_rms = 1.0_real64 / sqrt(ms + eps)
    y = x * inv_rms * gamma
  end subroutine rmsnorm_fwd

  pure subroutine rmsnorm_bwd(x, gamma, inv_rms, dy, dx, dgamma)
    real(real64), intent(in) :: x(:), gamma(:), inv_rms, dy(:)
    real(real64), intent(out) :: dx(:)
    real(real64), intent(inout) :: dgamma(:)
    real(real64) :: c, n_r
    n_r = real(size(x), real64)
    dgamma = dgamma + dy * (x * inv_rms)
    c = sum(dy * gamma * x) * (inv_rms**3) / n_r
    dx = (dy * gamma) * inv_rms - x * c
  end subroutine rmsnorm_bwd

  pure subroutine rope_apply_fwd(vec, pos0, d_head, base)
    real(real64), intent(inout) :: vec(:)
    integer, intent(in) :: pos0, d_head
    real(real64), intent(in) :: base
    integer :: n_h, h, p, idx
    real(real64) :: theta, ang, c, s, x0, x1
    n_h = size(vec) / d_head
    do h = 0, n_h - 1
      do p = 0, d_head / 2 - 1
        theta = base ** (-real(2 * p, real64) / real(d_head, real64))
        ang = real(pos0, real64) * theta
        c = cos(ang); s = sin(ang)
        idx = h * d_head + 2 * p + 1
        x0 = vec(idx); x1 = vec(idx + 1)
        vec(idx)     = x0 * c - x1 * s
        vec(idx + 1) = x0 * s + x1 * c
      end do
    end do
  end subroutine rope_apply_fwd

  pure subroutine rope_apply_bwd(dvec, pos0, d_head, base)
    real(real64), intent(inout) :: dvec(:)
    integer, intent(in) :: pos0, d_head
    real(real64), intent(in) :: base
    integer :: n_h, h, p, idx
    real(real64) :: theta, ang, c, s, g0, g1
    n_h = size(dvec) / d_head
    do h = 0, n_h - 1
      do p = 0, d_head / 2 - 1
        theta = base ** (-real(2 * p, real64) / real(d_head, real64))
        ang = real(pos0, real64) * theta
        c = cos(ang); s = sin(ang)
        idx = h * d_head + 2 * p + 1
        g0 = dvec(idx); g1 = dvec(idx + 1)
        dvec(idx)     =  g0 * c + g1 * s
        dvec(idx + 1) = -g0 * s + g1 * c
      end do
    end do
  end subroutine rope_apply_bwd

  pure real(real64) function stable_sigmoid(x) result(s)
    real(real64), intent(in) :: x
    real(real64) :: ex
    if (x >= 0.0_real64) then
      s = 1.0_real64 / (1.0_real64 + exp(-x))
    else
      ex = exp(x)
      s = ex / (1.0_real64 + ex)
    end if
  end function stable_sigmoid

  !> Forward pass only: returns logits(n_vocab, T) for token sequence toks(1:T).
  subroutine mf_forward_logits(cfg, w, toks, logits)
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(in) :: w
    integer(int32), intent(in) :: toks(:)
    real(real64), intent(out) :: logits(cfg%n_vocab, size(toks))
    type(mf_weights_t) :: dummy_g
    logical :: mask(max(1, size(toks) - 1))
    real(real64) :: loss_out
    integer :: n_scored

    mask = .false.
    call mf_forward_backward(cfg, w, toks, mask, loss_out, n_scored, dummy_g, &
                             do_backward=.false., logits_out=logits)
  end subroutine mf_forward_logits

  !> Exact forward + analytical backward pass for the 1-block causal Llama decoder.
  !> Computes shifted cross-entropy loss over positions t = 1..T-1 where loss_mask(t) is true,
  !> predicting toks(t+1) from logits(:, t). Accumulates gradients into `g` (caller zeroes `g`
  !> before batch accumulation).
  subroutine mf_forward_backward(cfg, w, toks, loss_mask, total_nll, n_scored, g, &
                                 do_backward, logits_out)
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(in) :: w
    integer(int32), intent(in) :: toks(:)
    logical, intent(in) :: loss_mask(:)
    real(real64), intent(out) :: total_nll
    integer, intent(out) :: n_scored
    type(mf_weights_t), intent(inout) :: g
    logical, intent(in), optional :: do_backward
    real(real64), intent(out), optional :: logits_out(cfg%n_vocab, size(toks))

    logical :: run_bwd
    integer :: T, d, dh, nh, nkv, kv_dim, nff, nv, g_ratio
    integer :: t_i, j_i, h, kvh, q0, kv0, v_i, tgt
    real(real64) :: scale_att, max_s, sum_e, dot_p, sig_g, loss_scale

    real(real64), allocatable :: x0(:,:), x1(:,:), x2(:,:), xn1(:,:), xn2(:,:), xnf(:,:)
    real(real64), allocatable :: inv1(:), inv2(:), invf(:)
    real(real64), allocatable :: q(:,:), k(:,:), v(:,:), att_out(:,:), att_proj(:,:)
    real(real64), allocatable :: probs(:,:,:) ! (T, T, nh)
    real(real64), allocatable :: h_gate(:,:), h_up(:,:), h_act(:,:), ffn_out(:,:)
    real(real64), allocatable :: logits(:,:), dlogits(:,:)
    real(real64), allocatable :: dx(:,:), dxn(:,:), dq(:,:), dk(:,:), dv(:,:), datt(:,:)
    real(real64), allocatable :: dh_act(:), dh_gate(:), dh_up(:), dp(:), ds(:)
    real(real64) :: p_val

    run_bwd = .true.
    if (present(do_backward)) run_bwd = do_backward

    T = size(toks)
    d = cfg%n_embd; dh = cfg%d_head; nh = cfg%n_heads; nkv = cfg%n_kv_heads
    kv_dim = nkv * dh; nff = cfg%n_ff; nv = cfg%n_vocab
    g_ratio = nh / nkv
    scale_att = 1.0_real64 / sqrt(real(dh, real64))

    allocate (x0(d, T), x1(d, T), x2(d, T), xn1(d, T), xn2(d, T), xnf(d, T))
    allocate (inv1(T), inv2(T), invf(T))
    allocate (q(d, T), k(kv_dim, T), v(kv_dim, T), att_out(d, T), att_proj(d, T))
    allocate (probs(T, T, nh))
    allocate (h_gate(nff, T), h_up(nff, T), h_act(nff, T), ffn_out(d, T))
    allocate (logits(nv, T))

    ! 1. Embeddings (clamp out-of-range token IDs safely to UNK=0)
    do t_i = 1, T
      v_i = int(toks(t_i)) + 1
      if (v_i < 1 .or. v_i > nv) v_i = 1
      x0(:, t_i) = w%tok_embd(:, v_i)
    end do

    ! 2. Pre-attention RMSNorm + Q/K/V + RoPE
    do t_i = 1, T
      call rmsnorm_fwd(x0(:, t_i), w%attn_norm, cfg%rms_eps, xn1(:, t_i), inv1(t_i))
      q(:, t_i) = matmul(transpose(w%wq), xn1(:, t_i))
      k(:, t_i) = matmul(transpose(w%wk), xn1(:, t_i))
      v(:, t_i) = matmul(transpose(w%wv), xn1(:, t_i))
      call rope_apply_fwd(q(:, t_i), t_i - 1, dh, cfg%rope_base)
      call rope_apply_fwd(k(:, t_i), t_i - 1, dh, cfg%rope_base)
    end do

    ! 3. Causal GQA Attention
    probs = 0.0_real64
    att_out = 0.0_real64
    do h = 1, nh
      kvh = (h - 1) / g_ratio + 1
      q0 = (h - 1) * dh + 1
      kv0 = (kvh - 1) * dh + 1
      do t_i = 1, T
        max_s = -huge(0.0_real64)
        do j_i = 1, t_i
          dot_p = sum(q(q0:q0+dh-1, t_i) * k(kv0:kv0+dh-1, j_i)) * scale_att
          probs(j_i, t_i, h) = dot_p
          if (dot_p > max_s) max_s = dot_p
        end do
        sum_e = 0.0_real64
        do j_i = 1, t_i
          probs(j_i, t_i, h) = exp(probs(j_i, t_i, h) - max_s)
          sum_e = sum_e + probs(j_i, t_i, h)
        end do
        do j_i = 1, t_i
          probs(j_i, t_i, h) = probs(j_i, t_i, h) / sum_e
          att_out(q0:q0+dh-1, t_i) = att_out(q0:q0+dh-1, t_i) + &
                                     probs(j_i, t_i, h) * v(kv0:kv0+dh-1, j_i)
        end do
      end do
    end do

    ! 4. Output projection + residual 1
    do t_i = 1, T
      att_proj(:, t_i) = matmul(transpose(w%wo), att_out(:, t_i))
      x1(:, t_i) = x0(:, t_i) + att_proj(:, t_i)
    end do

    ! 5. Pre-FFN RMSNorm + SwiGLU FFN + residual 2
    do t_i = 1, T
      call rmsnorm_fwd(x1(:, t_i), w%ffn_norm, cfg%rms_eps, xn2(:, t_i), inv2(t_i))
      h_gate(:, t_i) = matmul(transpose(w%w_gate), xn2(:, t_i))
      h_up(:, t_i)   = matmul(transpose(w%w_up), xn2(:, t_i))
      do j_i = 1, nff
        sig_g = stable_sigmoid(h_gate(j_i, t_i))
        h_act(j_i, t_i) = (h_gate(j_i, t_i) * sig_g) * h_up(j_i, t_i)
      end do
      ffn_out(:, t_i) = matmul(transpose(w%w_down), h_act(:, t_i))
      x2(:, t_i) = x1(:, t_i) + ffn_out(:, t_i)
    end do

    ! 6. Final RMSNorm + LM head logits
    do t_i = 1, T
      call rmsnorm_fwd(x2(:, t_i), w%out_norm, cfg%rms_eps, xnf(:, t_i), invf(t_i))
      logits(:, t_i) = matmul(transpose(w%w_out), xnf(:, t_i))
    end do

    if (present(logits_out)) logits_out = logits

    ! 7. Shifted masked cross-entropy loss
    total_nll = 0.0_real64
    n_scored = 0
    allocate (dlogits(nv, T))
    dlogits = 0.0_real64
    do t_i = 1, min(T - 1, size(loss_mask))
      if (.not. loss_mask(t_i)) cycle
      tgt = int(toks(t_i + 1)) + 1
      if (tgt < 1 .or. tgt > nv) cycle
      max_s = maxval(logits(:, t_i))
      sum_e = sum(exp(logits(:, t_i) - max_s))
      total_nll = total_nll - (logits(tgt, t_i) - max_s - log(sum_e))
      n_scored = n_scored + 1
      if (run_bwd) then
        do v_i = 1, nv
          p_val = exp(logits(v_i, t_i) - max_s) / sum_e
          dlogits(v_i, t_i) = p_val
        end do
        dlogits(tgt, t_i) = dlogits(tgt, t_i) - 1.0_real64
      end if
    end do

    if (.not. run_bwd .or. n_scored == 0) then
      deallocate (x0, x1, x2, xn1, xn2, xnf, inv1, inv2, invf, q, k, v, att_out, &
                  att_proj, probs, h_gate, h_up, h_act, ffn_out, logits, dlogits)
      return
    end if

    ! Loss is mean NLL over scored tokens in sequence: d(mean_nll)/dlogits = dlogits / n_scored
    loss_scale = 1.0_real64 / real(n_scored, real64)
    dlogits = dlogits * loss_scale

    allocate (dx(d, T), dxn(d, T), dq(d, T), dk(kv_dim, T), dv(kv_dim, T), datt(d, T))
    allocate (dh_act(nff), dh_gate(nff), dh_up(nff), dp(T), ds(T))

    ! Backward 6: LM head + final RMSNorm
    do t_i = 1, T
      ! logits(:,t) = W_out^T xnf(:,t) -> dW_out += outer(xnf, dlogits), dxnf = W_out * dlogits
      do v_i = 1, nv
        if (abs(dlogits(v_i, t_i)) > 0.0_real64) then
          g%w_out(:, v_i) = g%w_out(:, v_i) + xnf(:, t_i) * dlogits(v_i, t_i)
        end if
      end do
      dxn(:, t_i) = matmul(w%w_out, dlogits(:, t_i))
      call rmsnorm_bwd(x2(:, t_i), w%out_norm, invf(t_i), dxn(:, t_i), dx(:, t_i), g%out_norm)
    end do

    ! Backward 5: FFN residual + SwiGLU + Pre-FFN RMSNorm
    do t_i = 1, T
      ! ffn_out = W_down^T h_act
      do j_i = 1, d
        g%w_down(:, j_i) = g%w_down(:, j_i) + h_act(:, t_i) * dx(j_i, t_i)
      end do
      dh_act = matmul(w%w_down, dx(:, t_i))
      do j_i = 1, nff
        sig_g = stable_sigmoid(h_gate(j_i, t_i))
        dh_up(j_i) = dh_act(j_i) * (h_gate(j_i, t_i) * sig_g)
        dh_gate(j_i) = dh_act(j_i) * h_up(j_i, t_i) * &
                       (sig_g + h_gate(j_i, t_i) * sig_g * (1.0_real64 - sig_g))
      end do
      do j_i = 1, nff
        g%w_gate(:, j_i) = g%w_gate(:, j_i) + xn2(:, t_i) * dh_gate(j_i)
        g%w_up(:, j_i)   = g%w_up(:, j_i)   + xn2(:, t_i) * dh_up(j_i)
      end do
      dxn(:, t_i) = matmul(w%w_gate, dh_gate) + matmul(w%w_up, dh_up)
      ! Residual dx1 = dx (from skip) + dx_rmsnorm
      block
        real(real64) :: dx_ffn(d)
        call rmsnorm_bwd(x1(:, t_i), w%ffn_norm, inv2(t_i), dxn(:, t_i), dx_ffn, g%ffn_norm)
        dx(:, t_i) = dx(:, t_i) + dx_ffn
      end block
    end do

    ! Backward 4: Attention output projection
    do t_i = 1, T
      do j_i = 1, d
        g%wo(:, j_i) = g%wo(:, j_i) + att_out(:, t_i) * dx(j_i, t_i)
      end do
      datt(:, t_i) = matmul(w%wo, dx(:, t_i))
    end do

    ! Backward 3: Causal GQA Attention
    dq = 0.0_real64; dk = 0.0_real64; dv = 0.0_real64
    do h = 1, nh
      kvh = (h - 1) / g_ratio + 1
      q0 = (h - 1) * dh + 1
      kv0 = (kvh - 1) * dh + 1
      do t_i = 1, T
        dp = 0.0_real64
        do j_i = 1, t_i
          dp(j_i) = sum(datt(q0:q0+dh-1, t_i) * v(kv0:kv0+dh-1, j_i))
          dv(kv0:kv0+dh-1, j_i) = dv(kv0:kv0+dh-1, j_i) + &
                                  probs(j_i, t_i, h) * datt(q0:q0+dh-1, t_i)
        end do
        dot_p = sum(dp(1:t_i) * probs(1:t_i, t_i, h))
        do j_i = 1, t_i
          ds(j_i) = probs(j_i, t_i, h) * (dp(j_i) - dot_p) * scale_att
          dq(q0:q0+dh-1, t_i) = dq(q0:q0+dh-1, t_i) + ds(j_i) * k(kv0:kv0+dh-1, j_i)
          dk(kv0:kv0+dh-1, j_i) = dk(kv0:kv0+dh-1, j_i) + ds(j_i) * q(q0:q0+dh-1, t_i)
        end do
      end do
    end do

    ! Backward 2: RoPE + Q/K/V projections + Pre-attn RMSNorm + Residual 1
    do t_i = 1, T
      call rope_apply_bwd(dq(:, t_i), t_i - 1, dh, cfg%rope_base)
      call rope_apply_bwd(dk(:, t_i), t_i - 1, dh, cfg%rope_base)
      do j_i = 1, d
        g%wq(:, j_i) = g%wq(:, j_i) + xn1(:, t_i) * dq(j_i, t_i)
      end do
      do j_i = 1, kv_dim
        g%wk(:, j_i) = g%wk(:, j_i) + xn1(:, t_i) * dk(j_i, t_i)
        g%wv(:, j_i) = g%wv(:, j_i) + xn1(:, t_i) * dv(j_i, t_i)
      end do
      dxn(:, t_i) = matmul(w%wq, dq(:, t_i)) + matmul(w%wk, dk(:, t_i)) + matmul(w%wv, dv(:, t_i))
      block
        real(real64) :: dx_att(d)
        call rmsnorm_bwd(x0(:, t_i), w%attn_norm, inv1(t_i), dxn(:, t_i), dx_att, g%attn_norm)
        dx(:, t_i) = dx(:, t_i) + dx_att
      end block
    end do

    ! Backward 1: Token embeddings
    do t_i = 1, T
      v_i = int(toks(t_i)) + 1
      if (v_i < 1 .or. v_i > nv) v_i = 1
      g%tok_embd(:, v_i) = g%tok_embd(:, v_i) + dx(:, t_i)
    end do

    deallocate (x0, x1, x2, xn1, xn2, xnf, inv1, inv2, invf, q, k, v, att_out, &
                att_proj, probs, h_gate, h_up, h_act, ffn_out, logits, dlogits, &
                dx, dxn, dq, dk, dv, datt, dh_act, dh_gate, dh_up, dp, ds)
  end subroutine mf_forward_backward

  subroutine adamw_update_1d(w, g, m, v, lr, b1, b2, eps, wd, bc1, bc2)
    real(real64), intent(inout) :: w(:), m(:), v(:)
    real(real64), intent(in) :: g(:), lr, b1, b2, eps, wd, bc1, bc2
    m = b1 * m + (1.0_real64 - b1) * g
    v = b2 * v + (1.0_real64 - b2) * g * g
    w = w * (1.0_real64 - lr * wd) - lr * (m / bc1) / (sqrt(v / bc2) + eps)
  end subroutine adamw_update_1d

  subroutine adamw_update_2d(w, g, m, v, lr, b1, b2, eps, wd, bc1, bc2)
    real(real64), intent(inout) :: w(:,:), m(:,:), v(:,:)
    real(real64), intent(in) :: g(:,:), lr, b1, b2, eps, wd, bc1, bc2
    m = b1 * m + (1.0_real64 - b1) * g
    v = b2 * v + (1.0_real64 - b2) * g * g
    w = w * (1.0_real64 - lr * wd) - lr * (m / bc1) / (sqrt(v / bc2) + eps)
  end subroutine adamw_update_2d

  !> Plain CPU AdamW step with decoupled weight decay (no decay on 1D norms).
  subroutine mf_adamw_step(st, grad_scale)
    type(mf_state_t), intent(inout) :: st
    real(real64), intent(in) :: grad_scale
    real(real64) :: bc1, bc2, lr, b1, b2, eps, wd

    st%step = st%step + 1
    lr = st%cfg%lr; b1 = st%cfg%beta1; b2 = st%cfg%beta2
    eps = st%cfg%adam_eps; wd = st%cfg%weight_decay
    bc1 = 1.0_real64 - b1 ** st%step
    bc2 = 1.0_real64 - b2 ** st%step

    call adamw_update_2d(st%w%tok_embd, st%g%tok_embd * grad_scale, st%m%tok_embd, st%v%tok_embd, &
                         lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_1d(st%w%attn_norm, st%g%attn_norm * grad_scale, st%m%attn_norm, st%v%attn_norm, &
                         lr, b1, b2, eps, 0.0_real64, bc1, bc2)
    call adamw_update_2d(st%w%wq, st%g%wq * grad_scale, st%m%wq, st%v%wq, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_2d(st%w%wk, st%g%wk * grad_scale, st%m%wk, st%v%wk, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_2d(st%w%wv, st%g%wv * grad_scale, st%m%wv, st%v%wv, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_2d(st%w%wo, st%g%wo * grad_scale, st%m%wo, st%v%wo, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_1d(st%w%ffn_norm, st%g%ffn_norm * grad_scale, st%m%ffn_norm, st%v%ffn_norm, &
                         lr, b1, b2, eps, 0.0_real64, bc1, bc2)
    call adamw_update_2d(st%w%w_gate, st%g%w_gate * grad_scale, st%m%w_gate, st%v%w_gate, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_2d(st%w%w_up, st%g%w_up * grad_scale, st%m%w_up, st%v%w_up, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_2d(st%w%w_down, st%g%w_down * grad_scale, st%m%w_down, st%v%w_down, lr, b1, b2, eps, wd, bc1, bc2)
    call adamw_update_1d(st%w%out_norm, st%g%out_norm * grad_scale, st%m%out_norm, st%v%out_norm, &
                         lr, b1, b2, eps, 0.0_real64, bc1, bc2)
    call adamw_update_2d(st%w%w_out, st%g%w_out * grad_scale, st%m%w_out, st%v%w_out, lr, b1, b2, eps, wd, bc1, bc2)
  end subroutine mf_adamw_step

  !> Central finite-difference F64 gradient check across all 12 parameter tensors.
  !> Returns max relative error across sampled coordinates in every tensor.
  subroutine mf_gradient_check_f64(cfg, w, toks, loss_mask, max_rel_err)
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(inout) :: w
    integer(int32), intent(in) :: toks(:)
    logical, intent(in) :: loss_mask(:)
    real(real64), intent(out) :: max_rel_err

    type(mf_weights_t) :: grad, dummy
    real(real64) :: nll0, h, rel
    integer :: ns

    h = 1.0e-6_real64
    max_rel_err = 0.0_real64
    call mf_weights_alloc(cfg, grad)
    call mf_weights_alloc(cfg, dummy)

    call mf_forward_backward(cfg, w, toks, loss_mask, nll0, ns, grad, do_backward=.true.)

    call check_coord(1, 1, int(toks(2)) + 1, grad%tok_embd(1, int(toks(2)) + 1), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(2, 2, 1, grad%attn_norm(2), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(3, 1, 2, grad%wq(1, 2), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(4, 2, 1, grad%wk(2, 1), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(5, 3, 2, grad%wv(3, 2), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(6, 2, 3, grad%wo(2, 3), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(7, 3, 1, grad%ffn_norm(3), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(8, 1, 4, grad%w_gate(1, 4), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(9, 2, 3, grad%w_up(2, 3), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(10, 4, 1, grad%w_down(4, 1), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(11, 4, 1, grad%out_norm(4), rel)
    max_rel_err = max(max_rel_err, rel)
    call check_coord(12, 2, int(toks(3)) + 1, grad%w_out(2, int(toks(3)) + 1), rel)
    max_rel_err = max(max_rel_err, rel)

    call mf_weights_free(grad)
    call mf_weights_free(dummy)

  contains
    subroutine set_w(tid, i1, i2, val, prev)
      integer, intent(in) :: tid, i1, i2
      real(real64), intent(in) :: val
      real(real64), intent(out), optional :: prev
      select case (tid)
      case (1)
        if (present(prev)) prev = w%tok_embd(i1, i2); w%tok_embd(i1, i2) = val
      case (2)
        if (present(prev)) prev = w%attn_norm(i1); w%attn_norm(i1) = val
      case (3)
        if (present(prev)) prev = w%wq(i1, i2); w%wq(i1, i2) = val
      case (4)
        if (present(prev)) prev = w%wk(i1, i2); w%wk(i1, i2) = val
      case (5)
        if (present(prev)) prev = w%wv(i1, i2); w%wv(i1, i2) = val
      case (6)
        if (present(prev)) prev = w%wo(i1, i2); w%wo(i1, i2) = val
      case (7)
        if (present(prev)) prev = w%ffn_norm(i1); w%ffn_norm(i1) = val
      case (8)
        if (present(prev)) prev = w%w_gate(i1, i2); w%w_gate(i1, i2) = val
      case (9)
        if (present(prev)) prev = w%w_up(i1, i2); w%w_up(i1, i2) = val
      case (10)
        if (present(prev)) prev = w%w_down(i1, i2); w%w_down(i1, i2) = val
      case (11)
        if (present(prev)) prev = w%out_norm(i1); w%out_norm(i1) = val
      case (12)
        if (present(prev)) prev = w%w_out(i1, i2); w%w_out(i1, i2) = val
      end select
    end subroutine set_w

    subroutine check_coord(tid, i1, i2, ana_g, rel_err)
      integer, intent(in) :: tid, i1, i2
      real(real64), intent(in) :: ana_g
      real(real64), intent(out) :: rel_err
      real(real64) :: orig, lp, lm, num_g, denom
      integer :: nsp, nsm
      call set_w(tid, i1, i2, 0.0_real64, prev=orig)
      call set_w(tid, i1, i2, orig + h)
      call mf_forward_backward(cfg, w, toks, loss_mask, lp, nsp, dummy, do_backward=.false.)
      call set_w(tid, i1, i2, orig - h)
      call mf_forward_backward(cfg, w, toks, loss_mask, lm, nsm, dummy, do_backward=.false.)
      call set_w(tid, i1, i2, orig)
      if (nsp <= 0 .or. nsm <= 0) then
        rel_err = 1.0_real64; return
      end if
      num_g = (lp / real(nsp, real64) - lm / real(nsm, real64)) / (2.0_real64 * h)
      denom = max(1.0e-8_real64, abs(ana_g) + abs(num_g))
      rel_err = abs(ana_g - num_g) / denom
      if (.not. ieee_is_finite(rel_err)) rel_err = 1.0_real64
    end subroutine check_coord
  end subroutine mf_gradient_check_f64

end module mf_model
