!> Versioned checkpoint save/load (FTFND001) and standard GGUF v3 F32 exporter
!> for the opt-in Fortran 2018 model foundry (Issue #54).
!>
!> Checkpoints are stored separately from exported GGUF weights and include full
!> AdamW m/v state, PRNG state, step, example cursor, config, and split digests.
module mf_io
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fortransformer, only: int8, int32, int64, real32, real64, &
                            ft_status_t, ft_status_ok, ft_status_err, &
                            FT_ERR_IO, FT_ERR_FORMAT
  use mf_model, only: MF_MAX_VOCAB, mf_config_t, mf_weights_t, mf_state_t, &
                      mf_build_spm_vocab, mf_weights_alloc, mf_state_free
  implicit none
  private

  character(len=8), parameter :: CKPT_MAGIC = "FTFND001"
  integer(int32), parameter   :: CKPT_VER   = 1_int32

  integer(int32), parameter :: GGUF_UINT32  = 4_int32
  integer(int32), parameter :: GGUF_INT32   = 5_int32
  integer(int32), parameter :: GGUF_FLOAT32 = 6_int32
  integer(int32), parameter :: GGUF_BOOL    = 7_int32
  integer(int32), parameter :: GGUF_STRING  = 8_int32
  integer(int32), parameter :: GGUF_ARRAY   = 9_int32
  integer(int32), parameter :: GGML_F32     = 0_int32

  public :: mf_ckpt_save, mf_ckpt_load, mf_export_gguf

contains

  subroutine write_weights_stream(u, w, ios)
    integer, intent(in) :: u
    type(mf_weights_t), intent(in) :: w
    integer, intent(out) :: ios
    write (u, iostat=ios) w%tok_embd
    if (ios /= 0) return
    write (u, iostat=ios) w%attn_norm
    if (ios /= 0) return
    write (u, iostat=ios) w%wq
    if (ios /= 0) return
    write (u, iostat=ios) w%wk
    if (ios /= 0) return
    write (u, iostat=ios) w%wv
    if (ios /= 0) return
    write (u, iostat=ios) w%wo
    if (ios /= 0) return
    write (u, iostat=ios) w%ffn_norm
    if (ios /= 0) return
    write (u, iostat=ios) w%w_gate
    if (ios /= 0) return
    write (u, iostat=ios) w%w_up
    if (ios /= 0) return
    write (u, iostat=ios) w%w_down
    if (ios /= 0) return
    write (u, iostat=ios) w%out_norm
    if (ios /= 0) return
    write (u, iostat=ios) w%w_out
  end subroutine write_weights_stream

  subroutine read_weights_stream(u, w, ios)
    integer, intent(in) :: u
    type(mf_weights_t), intent(inout) :: w
    integer, intent(out) :: ios
    read (u, iostat=ios) w%tok_embd
    if (ios /= 0) return
    read (u, iostat=ios) w%attn_norm
    if (ios /= 0) return
    read (u, iostat=ios) w%wq
    if (ios /= 0) return
    read (u, iostat=ios) w%wk
    if (ios /= 0) return
    read (u, iostat=ios) w%wv
    if (ios /= 0) return
    read (u, iostat=ios) w%wo
    if (ios /= 0) return
    read (u, iostat=ios) w%ffn_norm
    if (ios /= 0) return
    read (u, iostat=ios) w%w_gate
    if (ios /= 0) return
    read (u, iostat=ios) w%w_up
    if (ios /= 0) return
    read (u, iostat=ios) w%w_down
    if (ios /= 0) return
    read (u, iostat=ios) w%out_norm
    if (ios /= 0) return
    read (u, iostat=ios) w%w_out
  end subroutine read_weights_stream

  !> Save versioned binary checkpoint containing weights, AdamW m/v, PRNG state,
  !> step, example cursor, config, and locked split digests.
  subroutine mf_ckpt_save(path, st, train_digest, test_digest, status)
    character(len=*), intent(in) :: path, train_digest, test_digest
    type(mf_state_t), intent(in) :: st
    type(ft_status_t), intent(out) :: status
    integer :: u, ios
    character(len=64) :: d_tr, d_te

    status = ft_status_ok()
    d_tr = train_digest; d_te = test_digest
    open (newunit=u, file=trim(path), access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open checkpoint for write: " // trim(path))
      return
    end if
    write (u, iostat=ios) CKPT_MAGIC, CKPT_VER, &
      int(st%cfg%n_vocab, int32), int(st%cfg%n_embd, int32), &
      int(st%cfg%n_heads, int32), int(st%cfg%n_kv_heads, int32), &
      int(st%cfg%n_ff, int32), int(st%cfg%n_ctx, int32), &
      int(st%step, int32), int(st%cursor, int32), st%rng%s, d_tr, d_te
    if (ios == 0) call write_weights_stream(u, st%w, ios)
    if (ios == 0) call write_weights_stream(u, st%m, ios)
    if (ios == 0) call write_weights_stream(u, st%v, ios)
    close (u)
    if (ios /= 0) status = ft_status_err(FT_ERR_IO, "checkpoint write error")
  end subroutine mf_ckpt_save

  pure integer(int8) function u8_to_i8(u) result(b)
    integer(int64), intent(in) :: u
    integer(int64) :: m
    m = iand(u, 255_int64)
    if (m > 127_int64) then
      b = int(m - 256_int64, int8)
    else
      b = int(m, int8)
    end if
  end function u8_to_i8

  pure logical function weights_all_finite(w, require_nonneg) result(ok)
    type(mf_weights_t), intent(in) :: w
    logical, intent(in) :: require_nonneg
    ok = all(ieee_is_finite(w%tok_embd)) .and. all(ieee_is_finite(w%attn_norm)) .and. &
         all(ieee_is_finite(w%wq)) .and. all(ieee_is_finite(w%wk)) .and. &
         all(ieee_is_finite(w%wv)) .and. all(ieee_is_finite(w%wo)) .and. &
         all(ieee_is_finite(w%ffn_norm)) .and. all(ieee_is_finite(w%w_gate)) .and. &
         all(ieee_is_finite(w%w_up)) .and. all(ieee_is_finite(w%w_down)) .and. &
         all(ieee_is_finite(w%out_norm)) .and. all(ieee_is_finite(w%w_out))
    if (ok .and. require_nonneg) then
      ok = all(w%tok_embd >= 0.0_real64) .and. all(w%attn_norm >= 0.0_real64) .and. &
           all(w%wq >= 0.0_real64) .and. all(w%wk >= 0.0_real64) .and. &
           all(w%wv >= 0.0_real64) .and. all(w%wo >= 0.0_real64) .and. &
           all(w%ffn_norm >= 0.0_real64) .and. all(w%w_gate >= 0.0_real64) .and. &
           all(w%w_up >= 0.0_real64) .and. all(w%w_down >= 0.0_real64) .and. &
           all(w%out_norm >= 0.0_real64) .and. all(w%w_out >= 0.0_real64)
    end if
  end function weights_all_finite

  !> Load and validate a versioned checkpoint, refusing corrupt/truncated files,
  !> non-finite/negative AdamW moments, all-zero PRNG state, and config/digest mismatches.
  subroutine mf_ckpt_load(path, expected_cfg, expected_train_digest, expected_test_digest, st, status)
    character(len=*), intent(in) :: path, expected_train_digest, expected_test_digest
    type(mf_config_t), intent(in) :: expected_cfg
    type(mf_state_t), intent(inout) :: st
    type(ft_status_t), intent(out) :: status
    type(mf_state_t) :: tmp_st
    integer :: u, ios
    character(len=8) :: magic
    character(len=64) :: d_tr, d_te
    integer(int32) :: ver, nv, ne, nh, nkv, nff, nctx, step_i, cur_i
    integer(int64) :: rng_s(4)

    status = ft_status_ok()
    magic = ""; ver = 0_int32; d_tr = ""; d_te = ""
    open (newunit=u, file=trim(path), access="stream", form="unformatted", &
          status="old", action="read", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "ERR_CKPT_IO: cannot open checkpoint")
      return
    end if
    read (u, iostat=ios) magic, ver, nv, ne, nh, nkv, nff, nctx, step_i, cur_i, rng_s, d_tr, d_te
    if (ios /= 0) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_CORRUPT: truncated checkpoint header")
      return
    end if
    if (magic /= CKPT_MAGIC .or. ver /= CKPT_VER) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_CORRUPT: invalid magic or version")
      return
    end if
    if (nv /= expected_cfg%n_vocab .or. ne /= expected_cfg%n_embd .or. &
        nh /= expected_cfg%n_heads .or. nkv /= expected_cfg%n_kv_heads .or. &
        nff /= expected_cfg%n_ff .or. nctx /= expected_cfg%n_ctx) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_MISMATCH: model dimensions do not match config")
      return
    end if
    if (d_tr /= expected_train_digest .or. d_te /= expected_test_digest) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_MISMATCH: corpus split digest mismatch")
      return
    end if
    if (step_i < 0_int32 .or. cur_i < 0_int32 .or. all(rng_s == 0_int64)) then
      close (u)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_CORRUPT: invalid step, cursor, or zero PRNG state")
      return
    end if

    tmp_st%cfg = expected_cfg
    tmp_st%cfg%d_head = expected_cfg%n_embd / expected_cfg%n_heads
    call mf_weights_alloc(tmp_st%cfg, tmp_st%w)
    call mf_weights_alloc(tmp_st%cfg, tmp_st%g)
    call mf_weights_alloc(tmp_st%cfg, tmp_st%m)
    call mf_weights_alloc(tmp_st%cfg, tmp_st%v)

    call read_weights_stream(u, tmp_st%w, ios)
    if (ios == 0) call read_weights_stream(u, tmp_st%m, ios)
    if (ios == 0) call read_weights_stream(u, tmp_st%v, ios)
    close (u)
    if (ios /= 0) then
      call mf_state_free(tmp_st)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_CORRUPT: truncated weight or optimizer payload")
      return
    end if
    if (.not. weights_all_finite(tmp_st%w, .false.) .or. &
        .not. weights_all_finite(tmp_st%m, .false.) .or. &
        .not. weights_all_finite(tmp_st%v, .true.)) then
      call mf_state_free(tmp_st)
      status = ft_status_err(FT_ERR_FORMAT, "ERR_CKPT_CORRUPT: non-finite weights or invalid AdamW v moments")
      return
    end if

    tmp_st%step = int(step_i)
    tmp_st%cursor = int(cur_i)
    tmp_st%rng%s = rng_s
    call mf_state_free(st)
    st = tmp_st
  end subroutine mf_ckpt_load

  ! --- Portable little-endian GGUF v3 stream writer helpers ---

  subroutine write_u32_le(u, v, pos, ios)
    integer, intent(in) :: u
    integer(int64), intent(in) :: v
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int8) :: b(4)
    integer :: k
    do k = 0, 3
      b(k + 1) = u8_to_i8(ishft(v, -8 * k))
    end do
    write (u, iostat=ios) b
    pos = pos + 4_int64
  end subroutine write_u32_le

  subroutine write_u64_le(u, v, pos, ios)
    integer, intent(in) :: u
    integer(int64), intent(in) :: v
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int8) :: b(8)
    integer :: k
    do k = 0, 7
      b(k + 1) = u8_to_i8(ishft(v, -8 * k))
    end do
    write (u, iostat=ios) b
    pos = pos + 8_int64
  end subroutine write_u64_le

  subroutine write_f32_le(u, x, pos, ios)
    integer, intent(in) :: u
    real(real32), intent(in) :: x
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int32) :: bits
    integer(int8) :: b(4)
    integer :: k
    bits = transfer(x, 0_int32)
    do k = 0, 3
      b(k + 1) = u8_to_i8(int(ishft(bits, -8 * k), int64))
    end do
    write (u, iostat=ios) b
    pos = pos + 4_int64
  end subroutine write_f32_le

  subroutine write_gguf_str(u, s, pos, ios)
    integer, intent(in) :: u
    character(len=*), intent(in) :: s
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int8), allocatable :: b(:)
    integer :: n, i
    n = len(s)
    call write_u64_le(u, int(n, int64), pos, ios)
    if (ios /= 0 .or. n == 0) return
    allocate (b(n))
    do i = 1, n
      b(i) = u8_to_i8(int(iachar(s(i:i)), int64))
    end do
    write (u, iostat=ios) b
    deallocate (b)
    pos = pos + int(n, int64)
  end subroutine write_gguf_str

  subroutine write_kv_str(u, key, val, pos, ios)
    integer, intent(in) :: u
    character(len=*), intent(in) :: key, val
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    call write_gguf_str(u, key, pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_STRING, int64), pos, ios)
    if (ios == 0) call write_gguf_str(u, val, pos, ios)
  end subroutine write_kv_str

  subroutine write_kv_u32(u, key, val, pos, ios)
    integer, intent(in) :: u
    character(len=*), intent(in) :: key
    integer(int64), intent(in) :: val
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    call write_gguf_str(u, key, pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_UINT32, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, val, pos, ios)
  end subroutine write_kv_u32

  subroutine write_kv_f32(u, key, val, pos, ios)
    integer, intent(in) :: u
    character(len=*), intent(in) :: key
    real(real32), intent(in) :: val
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    call write_gguf_str(u, key, pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_FLOAT32, int64), pos, ios)
    if (ios == 0) call write_f32_le(u, val, pos, ios)
  end subroutine write_kv_f32

  subroutine write_kv_bool(u, key, val, pos, ios)
    integer, intent(in) :: u
    character(len=*), intent(in) :: key
    logical, intent(in) :: val
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int8) :: b
    call write_gguf_str(u, key, pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_BOOL, int64), pos, ios)
    if (ios == 0) then
      b = merge(1_int8, 0_int8, val)
      write (u, iostat=ios) b
      pos = pos + 1_int64
    end if
  end subroutine write_kv_bool

  subroutine write_pad_align(u, align_n, pos, ios)
    integer, intent(in) :: u
    integer(int64), intent(in) :: align_n
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer(int64) :: rem, pad
    integer(int8), allocatable :: zeros(:)
    ios = 0
    rem = mod(pos, align_n)
    if (rem == 0_int64) return
    pad = align_n - rem
    allocate (zeros(pad))
    zeros = 0_int8
    write (u, iostat=ios) zeros
    deallocate (zeros)
    pos = pos + pad
  end subroutine write_pad_align

  subroutine write_tinfo_1d(u, name, d0, rel_off, align_n, pos, ios)
    integer, intent(in) :: u, d0
    character(len=*), intent(in) :: name
    integer(int64), intent(inout) :: rel_off, pos
    integer(int64), intent(in) :: align_n
    integer, intent(out) :: ios
    integer(int64) :: nb, rem
    call write_gguf_str(u, name, pos, ios)
    if (ios == 0) call write_u32_le(u, 1_int64, pos, ios)
    if (ios == 0) call write_u64_le(u, int(d0, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGML_F32, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, rel_off, pos, ios)
    nb = int(d0, int64) * 4_int64
    rel_off = rel_off + nb
    rem = mod(rel_off, align_n)
    if (rem /= 0_int64) rel_off = rel_off + (align_n - rem)
  end subroutine write_tinfo_1d

  subroutine write_tinfo_2d(u, name, d0, d1, rel_off, align_n, pos, ios)
    integer, intent(in) :: u, d0, d1
    character(len=*), intent(in) :: name
    integer(int64), intent(inout) :: rel_off, pos
    integer(int64), intent(in) :: align_n
    integer, intent(out) :: ios
    integer(int64) :: nb, rem
    call write_gguf_str(u, name, pos, ios)
    if (ios == 0) call write_u32_le(u, 2_int64, pos, ios)
    if (ios == 0) call write_u64_le(u, int(d0, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, int(d1, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGML_F32, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, rel_off, pos, ios)
    nb = int(d0, int64) * int(d1, int64) * 4_int64
    rel_off = rel_off + nb
    rem = mod(rel_off, align_n)
    if (rem /= 0_int64) rel_off = rel_off + (align_n - rem)
  end subroutine write_tinfo_2d

  subroutine write_arr_1d_f32(u, a, align_n, pos, ios)
    integer, intent(in) :: u
    real(real64), intent(in) :: a(:)
    integer(int64), intent(in) :: align_n
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer :: i
    do i = 1, size(a)
      call write_f32_le(u, real(a(i), real32), pos, ios)
      if (ios /= 0) return
    end do
    call write_pad_align(u, align_n, pos, ios)
  end subroutine write_arr_1d_f32

  subroutine write_arr_2d_f32(u, a, align_n, pos, ios)
    integer, intent(in) :: u
    real(real64), intent(in) :: a(:,:)
    integer(int64), intent(in) :: align_n
    integer(int64), intent(inout) :: pos
    integer, intent(out) :: ios
    integer :: i, j
    do j = 1, size(a, 2)
      do i = 1, size(a, 1)
        call write_f32_le(u, real(a(i, j), real32), pos, ios)
        if (ios /= 0) return
      end do
    end do
    call write_pad_align(u, align_n, pos, ios)
  end subroutine write_arr_2d_f32

  !> Export weights + weather SentencePiece tokenizer to a standalone F32 GGUF v3
  !> file loadable by both fortransformer and pinned llama.cpp.
  subroutine mf_export_gguf(path, cfg, w, status)
    character(len=*), intent(in) :: path
    type(mf_config_t), intent(in) :: cfg
    type(mf_weights_t), intent(in) :: w
    type(ft_status_t), intent(out) :: status

    integer(int64), parameter :: ALIGN = 32_int64
    integer(int64), parameter :: N_TENSORS = 12_int64
    integer(int64), parameter :: N_KVS = 21_int64
    character(len=24) :: pieces(MF_MAX_VOCAB)
    real(real32) :: scores(MF_MAX_VOCAB)
    integer(int32) :: ttypes(MF_MAX_VOCAB)
    integer(int8) :: magic_b(4)
    integer :: u, ios, k, kv_dim, nv_built
    integer(int64) :: pos, rel_off, nv

    status = ft_status_ok()
    call mf_build_spm_vocab(pieces, scores, ttypes, nv_built)
    nv = int(cfg%n_vocab, int64)
    if (nv_built /= cfg%n_vocab) then
      status = ft_status_err(FT_ERR_FORMAT, "cfg%n_vocab does not match built SPM vocab size")
      return
    end if
    kv_dim = cfg%n_kv_heads * cfg%d_head
    pos = 0_int64

    open (newunit=u, file=trim(path), access="stream", form="unformatted", &
          status="replace", action="write", iostat=ios)
    if (ios /= 0) then
      status = ft_status_err(FT_ERR_IO, "cannot open GGUF export path: " // trim(path))
      return
    end if

    ! GGUF v3 header
    magic_b = [int(iachar('G'), int8), int(iachar('G'), int8), &
               int(iachar('U'), int8), int(iachar('F'), int8)]
    write (u, iostat=ios) magic_b
    pos = pos + 4_int64
    if (ios == 0) call write_u32_le(u, 3_int64, pos, ios)
    if (ios == 0) call write_u64_le(u, N_TENSORS, pos, ios)
    if (ios == 0) call write_u64_le(u, N_KVS, pos, ios)

    ! 11 general + Llama architecture KVs
    if (ios == 0) call write_kv_str(u, "general.architecture", "llama", pos, ios)
    if (ios == 0) call write_kv_str(u, "general.name", "fortransformer-foundry-micro-llama-f32", pos, ios)
    if (ios == 0) call write_kv_u32(u, "general.file_type", 0_int64, pos, ios)
    if (ios == 0) call write_kv_u32(u, "general.alignment", ALIGN, pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.context_length", int(cfg%n_ctx, int64), pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.embedding_length", int(cfg%n_embd, int64), pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.block_count", 1_int64, pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.feed_forward_length", int(cfg%n_ff, int64), pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.attention.head_count", int(cfg%n_heads, int64), pos, ios)
    if (ios == 0) call write_kv_u32(u, "llama.attention.head_count_kv", int(cfg%n_kv_heads, int64), pos, ios)
    if (ios == 0) call write_kv_f32(u, "llama.attention.layer_norm_rms_epsilon", real(cfg%rms_eps, real32), pos, ios)
    if (ios == 0) call write_kv_f32(u, "llama.rope.freq_base", real(cfg%rope_base, real32), pos, ios)

    ! 9 SentencePiece tokenizer KVs (exact compatibility with fortransformer & llama.cpp)
    if (ios == 0) call write_kv_str(u, "tokenizer.ggml.model", "llama", pos, ios)
    if (ios == 0) call write_kv_u32(u, "tokenizer.ggml.unknown_token_id", 0_int64, pos, ios)
    if (ios == 0) call write_kv_u32(u, "tokenizer.ggml.bos_token_id", 1_int64, pos, ios)
    if (ios == 0) call write_kv_u32(u, "tokenizer.ggml.eos_token_id", 2_int64, pos, ios)
    if (ios == 0) call write_kv_bool(u, "tokenizer.ggml.add_bos_token", .true., pos, ios)
    if (ios == 0) call write_kv_bool(u, "tokenizer.ggml.add_space_prefix", .true., pos, ios)

    ! tokenizer.ggml.tokens
    if (ios == 0) call write_gguf_str(u, "tokenizer.ggml.tokens", pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_ARRAY, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_STRING, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, nv, pos, ios)
    do k = 1, nv_built
      if (ios /= 0) exit
      call write_gguf_str(u, trim(pieces(k)), pos, ios)
    end do

    ! tokenizer.ggml.scores
    if (ios == 0) call write_gguf_str(u, "tokenizer.ggml.scores", pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_ARRAY, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_FLOAT32, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, nv, pos, ios)
    do k = 1, nv_built
      if (ios /= 0) exit
      call write_f32_le(u, scores(k), pos, ios)
    end do

    ! tokenizer.ggml.token_type
    if (ios == 0) call write_gguf_str(u, "tokenizer.ggml.token_type", pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_ARRAY, int64), pos, ios)
    if (ios == 0) call write_u32_le(u, int(GGUF_INT32, int64), pos, ios)
    if (ios == 0) call write_u64_le(u, nv, pos, ios)
    do k = 1, nv_built
      if (ios /= 0) exit
      call write_u32_le(u, int(ttypes(k), int64), pos, ios)
    end do

    ! Tensor directory (12 tensors)
    rel_off = 0_int64
    if (ios == 0) call write_tinfo_2d(u, "token_embd.weight", cfg%n_embd, cfg%n_vocab, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_1d(u, "output_norm.weight", cfg%n_embd, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "output.weight", cfg%n_embd, cfg%n_vocab, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_1d(u, "blk.0.attn_norm.weight", cfg%n_embd, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.attn_q.weight", cfg%n_embd, cfg%n_embd, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.attn_k.weight", cfg%n_embd, kv_dim, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.attn_v.weight", cfg%n_embd, kv_dim, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.attn_output.weight", cfg%n_embd, cfg%n_embd, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_1d(u, "blk.0.ffn_norm.weight", cfg%n_embd, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.ffn_gate.weight", cfg%n_embd, cfg%n_ff, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.ffn_up.weight", cfg%n_embd, cfg%n_ff, rel_off, ALIGN, pos, ios)
    if (ios == 0) call write_tinfo_2d(u, "blk.0.ffn_down.weight", cfg%n_ff, cfg%n_embd, rel_off, ALIGN, pos, ios)

    if (ios == 0) call write_pad_align(u, ALIGN, pos, ios)

    ! Tensor data payloads (matching directory order exactly)
    if (ios == 0) call write_arr_2d_f32(u, w%tok_embd, ALIGN, pos, ios)
    if (ios == 0) call write_arr_1d_f32(u, w%out_norm, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%w_out, ALIGN, pos, ios)
    if (ios == 0) call write_arr_1d_f32(u, w%attn_norm, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%wq, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%wk, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%wv, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%wo, ALIGN, pos, ios)
    if (ios == 0) call write_arr_1d_f32(u, w%ffn_norm, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%w_gate, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%w_up, ALIGN, pos, ios)
    if (ios == 0) call write_arr_2d_f32(u, w%w_down, ALIGN, pos, ios)

    close (u)
    if (ios /= 0) status = ft_status_err(FT_ERR_IO, "GGUF v3 export write failed")
  end subroutine mf_export_gguf

end module mf_io
