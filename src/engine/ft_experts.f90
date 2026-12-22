!> Experts read from the model file on demand into a cache with a byte budget.
!>
!> The model keeps only the place of each expert in its file (ft_expert_store_t)
!> and stays read-only. Each workspace owns a cache (ft_expert_cache_t) with its
!> own open file and least-recently-used replacement. A cached expert holds the
!> same bytes as a loaded one, so the budget cannot change a result.
module ft_experts
  use ft_kinds, only: int8, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       FT_ERR_FORMAT, FT_ERR_INVALID_ARG, FT_ERR_IO, FT_ERR_LIMIT
  use ft_bytes, only: ft_decode_f32, ft_stream_t, ft_stream_open, ft_stream_close, &
                      ft_stream_seek, ft_stream_read_bytes
  use ft_gguf, only: GGML_TYPE_F32
  use ft_sha256, only: ft_sha256_bytes
  implicit none
  private

  public :: ft_weight_2d_t, ft_expert_file_t, ft_expert_part_t, ft_expert_store_t
  public :: ft_expert_slot_t, ft_expert_cache_t
  public :: ft_expert_store_file, ft_expert_cache_min_bytes, ft_expert_cache_max_bytes, ft_expert_store_reset
  public :: ft_expert_cache_init, ft_expert_cache_free, ft_expert_fetch

  !> 2D weight matrix stored in GGUF column-contiguous order (n_in, n_out):
  !> F32 tensors occupy f32(n_in, n_out); quantized tensors stay packed in
  !> single-stream AoS raw(:) for optimal hardware prefetching and zero extra RAM.
  type :: ft_weight_2d_t
    integer(int32) :: ggml_type = -1_int32
    integer :: n_in = 0
    integer :: n_out = 0
    logical :: is_le = .true.
    real(real32), allocatable :: f32(:, :)
    integer(int8), allocatable :: raw(:)
    ! An attached adapter adds lora_scale * B (A x) to this projection.
    real(real32), allocatable :: lora_a(:, :) !! (n_in, rank)
    real(real32), allocatable :: lora_b(:, :) !! (rank, n_out)
    real(real32) :: lora_scale = 0.0_real32
    ! The same for reading a row of the token embedding, which a tied model also
    ! multiplies by. The two uses have separate factors.
    real(real32), allocatable :: embd_a(:, :) !! (rank, n_vocab)
    real(real32), allocatable :: embd_b(:, :) !! (rank, n_embd)
    real(real32) :: embd_scale = 0.0_real32
  end type ft_weight_2d_t

  !> One model file as it was when the model was loaded.
  type :: ft_expert_file_t
    character(len=:), allocatable :: path
    integer(int64) :: n_bytes = 0_int64
    integer(int64) :: head_bytes = 0_int64
    character(len=64) :: head_sha = ""
  end type ft_expert_file_t

  !> One stacked tensor. Expert e starts at first + (e - 1) * slice.
  type :: ft_expert_part_t
    integer :: file = 0
    integer(int64) :: first = 0_int64
    integer(int64) :: slice = 0_int64
    integer(int32) :: ggml_type = -1_int32
    integer :: n_in = 0, n_out = 0
    logical :: is_le = .true.
  end type ft_expert_part_t

  type :: ft_expert_store_t
    logical :: on_demand = .false.
    integer :: n_experts = 0, n_used = 0
    integer(int64) :: total_bytes = 0_int64
    integer(int64) :: largest = 0_int64            !! gate, up and down of one expert
    integer(int64) :: copy_bytes = 0_int64         !! buffer for decoding an F32 slice
    type(ft_expert_file_t), allocatable :: file(:)
    type(ft_expert_part_t), allocatable :: part(:, :) !! (gate, up, down; layer)
  end type ft_expert_store_t

  type :: ft_expert_slot_t
    integer :: layer = 0, expert = 0
    integer(int64) :: last_use = 0_int64
    type(ft_weight_2d_t) :: gate, up, down
  end type ft_expert_slot_t

  type :: ft_expert_cache_t
    logical :: ready = .false.
    integer(int64) :: hits = 0_int64, misses = 0_int64, bytes_read = 0_int64
    integer(int64) :: read_ticks = 0_int64
    integer(int64) :: clock = 0_int64
    integer :: used = 0
    integer, allocatable :: place(:, :)            !! slot of (expert, layer), or 0
    type(ft_expert_slot_t), allocatable :: slot(:)
    type(ft_stream_t), allocatable :: stream(:)
    integer(int8), allocatable :: copy(:)
  end type ft_expert_cache_t

contains

  !> Record a file's size and a digest of everything before its tensors.
  subroutine ft_expert_store_file(ref, path, n_bytes, head_bytes, stream, status)
    type(ft_expert_file_t), intent(out) :: ref
    character(len=*), intent(in) :: path
    integer(int64), intent(in) :: n_bytes, head_bytes
    type(ft_stream_t), intent(inout) :: stream
    type(ft_status_t), intent(out) :: status

    ref%path = path
    ref%n_bytes = n_bytes
    ref%head_bytes = head_bytes
    call head_digest(stream, head_bytes, ref%head_sha, status)
  end subroutine ft_expert_store_file

  subroutine head_digest(stream, n, digest, status)
    type(ft_stream_t), intent(inout) :: stream
    integer(int64), intent(in) :: n
    character(len=64), intent(out) :: digest
    type(ft_status_t), intent(out) :: status
    integer(int8), allocatable :: head(:)
    integer :: astat

    digest = ""
    allocate (head(max(1_int64, n)), stat=astat)
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory to check the model header")
      return
    end if
    call ft_stream_seek(stream, 0_int64, status)
    if (ft_is_ok(status)) call ft_stream_read_bytes(stream, head, n, status)
    if (ft_is_ok(status)) call ft_sha256_bytes(head(1:n), digest)
  end subroutine head_digest

  !> The smallest budget that holds every expert one token uses in a layer.
  pure integer(int64) function ft_expert_cache_min_bytes(store) result(n)
    type(ft_expert_store_t), intent(in) :: store
    n = int(store%n_used, int64) * store%largest + store%copy_bytes
  end function ft_expert_cache_min_bytes

  !> The most memory a cache can take, however large its budget.
  pure integer(int64) function ft_expert_cache_max_bytes(store) result(n)
    type(ft_expert_store_t), intent(in) :: store
    n = store%copy_bytes
    if (allocated(store%part)) &
      n = n + int(store%n_experts, int64) * size(store%part, 2, kind=int64) * store%largest
  end function ft_expert_cache_max_bytes

  !> Open the model files and set up an empty cache. Slots take memory when they
  !> are first filled and never exceed budget bytes together. Fails before any
  !> generation if the budget is too small or a file is not the one loaded.
  !> A Fortran program may connect a file to one unit only, so one process can
  !> hold one cache for each model file.
  subroutine ft_expert_cache_init(cache, store, budget, status)
    type(ft_expert_cache_t), intent(inout) :: cache
    type(ft_expert_store_t), intent(in) :: store
    integer(int64), intent(in) :: budget
    type(ft_status_t), intent(out) :: status
    character(len=64) :: digest
    character(len=20) :: need
    integer(int64) :: n_slots
    integer :: f, astat
    logical :: busy

    call ft_expert_cache_free(cache)
    if (.not. store%on_demand .or. .not. allocated(store%part) .or. store%largest <= 0_int64) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "the model was not loaded with experts on demand")
      return
    end if
    if (budget < ft_expert_cache_min_bytes(store)) then
      write (need, '(i0)') 1_int64 + (ft_expert_cache_min_bytes(store) - 1_int64) / 1048576_int64
      status = ft_status_err(FT_ERR_LIMIT, "expert cache budget is too small, one token needs " // &
                             trim(need) // " MiB")
      return
    end if
    n_slots = min((budget - store%copy_bytes) / store%largest, &
                  int(store%n_experts, int64) * size(store%part, 2, kind=int64))
    allocate (cache%slot(n_slots), cache%place(store%n_experts, size(store%part, 2)), &
              cache%stream(size(store%file)), cache%copy(store%copy_bytes), stat=astat)
    if (astat /= 0) then
      call ft_expert_cache_free(cache)
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory for the expert cache")
      return
    end if
    cache%place = 0
    do f = 1, size(store%file)
      inquire (file=store%file(f)%path, opened=busy)
      if (busy) then
        status = ft_status_err(FT_ERR_IO, "another expert cache in this program has the model file open")
      else
        call ft_stream_open(cache%stream(f), store%file(f)%path, status)
      end if
      if (ft_is_ok(status) .and. cache%stream(f)%file_size /= store%file(f)%n_bytes) then
        status = ft_status_err(FT_ERR_FORMAT, "the model file changed size after it was loaded")
      end if
      if (ft_is_ok(status)) call head_digest(cache%stream(f), store%file(f)%head_bytes, digest, status)
      if (ft_is_ok(status) .and. digest /= store%file(f)%head_sha) then
        status = ft_status_err(FT_ERR_FORMAT, "the model file changed after it was loaded")
      end if
      if (.not. ft_is_ok(status)) then
        call ft_expert_cache_free(cache)
        return
      end if
    end do
    cache%ready = .true.
  end subroutine ft_expert_cache_init

  subroutine ft_expert_cache_free(cache)
    type(ft_expert_cache_t), intent(inout) :: cache
    integer :: f

    if (allocated(cache%stream)) then
      do f = 1, size(cache%stream)
        call ft_stream_close(cache%stream(f))
      end do
    end if
    call reset_cache(cache)
  end subroutine ft_expert_cache_free

  ! Entering these with intent(out) frees every array and restores the defaults.
  ! NVFortran rejects the empty constructor of a type like these.
  subroutine reset_cache(cache)
    type(ft_expert_cache_t), intent(out) :: cache
    cache%ready = .false.
  end subroutine reset_cache

  subroutine reset_weight(w)
    type(ft_weight_2d_t), intent(out) :: w
    w%n_in = 0
  end subroutine reset_weight

  subroutine ft_expert_store_reset(store)
    type(ft_expert_store_t), intent(out) :: store
    store%on_demand = .false.
  end subroutine ft_expert_store_reset

  !> Return the slot that holds one expert, reading it first if needed. On
  !> failure the slot stays empty, so partial weights are never used.
  subroutine ft_expert_fetch(cache, store, layer, expert, slot, status)
    type(ft_expert_cache_t), intent(inout) :: cache
    type(ft_expert_store_t), intent(in) :: store
    integer, intent(in) :: layer, expert
    integer, intent(out) :: slot
    type(ft_status_t), intent(out) :: status
    integer(int64) :: t0, t1
    integer :: i

    slot = 0
    if (.not. cache%ready) then
      status = ft_status_err(FT_ERR_INVALID_ARG, "experts are read on demand, so the workspace needs an expert cache")
      return
    end if
    status = ft_status_ok()
    cache%clock = cache%clock + 1_int64
    slot = cache%place(expert, layer)
    if (slot > 0) then
      cache%hits = cache%hits + 1_int64
      cache%slot(slot)%last_use = cache%clock
      return
    end if

    cache%misses = cache%misses + 1_int64
    if (cache%used < size(cache%slot)) then
      cache%used = cache%used + 1
      slot = cache%used
    else
      slot = 1
      do i = 2, size(cache%slot)
        if (cache%slot(i)%last_use < cache%slot(slot)%last_use) slot = i
      end do
    end if
    call system_clock(t0)
    associate (s => cache%slot(slot))
      if (s%layer > 0) cache%place(s%expert, s%layer) = 0
      s%layer = 0
      s%expert = 0
      s%last_use = 0_int64
      if (.not. (fits(s%gate, store%part(1, layer)) .and. fits(s%up, store%part(2, layer)) .and. &
                 fits(s%down, store%part(3, layer)))) then
        ! Layers may use other types. Drop all three so old and new arrays
        ! never add up to more than one expert.
        call reset_weight(s%gate)
        call reset_weight(s%up)
        call reset_weight(s%down)
      end if
      call read_part(cache%stream, cache%copy, store%part(1, layer), expert, s%gate, status)
      if (ft_is_ok(status)) call read_part(cache%stream, cache%copy, store%part(2, layer), expert, s%up, status)
      if (ft_is_ok(status)) call read_part(cache%stream, cache%copy, store%part(3, layer), expert, s%down, status)
      if (.not. ft_is_ok(status)) then
        slot = 0
        return
      end if
      s%layer = layer
      s%expert = expert
      s%last_use = cache%clock
    end associate
    cache%place(expert, layer) = slot
    call system_clock(t1)
    cache%read_ticks = cache%read_ticks + max(0_int64, t1 - t0)
    cache%bytes_read = cache%bytes_read + sum(store%part(:, layer)%slice)
  end subroutine ft_expert_fetch

  !> Whether the arrays of w can be reused for this tensor.
  pure logical function fits(w, part) result(yes)
    type(ft_weight_2d_t), intent(in) :: w
    type(ft_expert_part_t), intent(in) :: part

    yes = .false.
    if (part%ggml_type == GGML_TYPE_F32) then
      if (allocated(w%f32) .and. .not. allocated(w%raw)) &
        yes = size(w%f32, 1) == part%n_in .and. size(w%f32, 2) == part%n_out
    else if (allocated(w%raw) .and. .not. allocated(w%f32)) then
      yes = size(w%raw, kind=int64) == part%slice
    end if
  end function fits

  subroutine read_part(stream, copy, part, expert, w, status)
    type(ft_stream_t), intent(inout) :: stream(:)
    integer(int8), contiguous, intent(inout) :: copy(:)
    type(ft_expert_part_t), intent(in) :: part
    integer, intent(in) :: expert
    type(ft_weight_2d_t), intent(inout) :: w
    type(ft_status_t), intent(out) :: status
    integer(int64) :: at
    integer :: i, j, astat

    astat = 0
    if (part%ggml_type == GGML_TYPE_F32) then
      if (.not. allocated(w%f32)) allocate (w%f32(part%n_in, part%n_out), stat=astat)
    else
      if (.not. allocated(w%raw)) allocate (w%raw(part%slice), stat=astat)
    end if
    if (astat /= 0) then
      status = ft_status_err(FT_ERR_LIMIT, "not enough memory to read an expert, try a smaller cache")
      return
    end if
    w%ggml_type = part%ggml_type
    w%n_in = part%n_in
    w%n_out = part%n_out
    w%is_le = part%is_le
    call ft_stream_seek(stream(part%file), part%first + int(expert - 1, int64) * part%slice, status)
    if (.not. ft_is_ok(status)) return
    if (part%ggml_type /= GGML_TYPE_F32) then
      call ft_stream_read_bytes(stream(part%file), w%raw, part%slice, status)
      return
    end if
    call ft_stream_read_bytes(stream(part%file), copy, part%slice, status)
    if (.not. ft_is_ok(status)) return
    at = 1_int64
    do j = 1, part%n_out
      do i = 1, part%n_in
        w%f32(i, j) = ft_decode_f32(copy, at, part%is_le)
        at = at + 4_int64
      end do
    end do
  end subroutine read_part

end module ft_experts
