module measurement_reader
  use iso_fortran_env, only: real64
  use fortransformer, only: ft_sci_convert_units, ft_status_t, ft_is_ok
  implicit none
  private
  public :: observation, answer, enumerate, measure

  type :: observation
    integer :: line = 0, first = 0, last = 0
    character(1) :: bench = ''
    character(11) :: attribute = ''
    character(5) :: stamp = ''
    character(17) :: decimal = ''
    character(2) :: unit = ''
    real(real64) :: value = 0
  end type

  type :: answer
    type(observation) :: source
    character(2) :: unit = ''
    real(real64), allocatable :: value
  end type

contains
  logical function compatible(attribute, unit)
    character(*), intent(in) :: attribute, unit
    compatible = .false.
    select case (attribute)
    case ('length')
      compatible = unit == 'm' .or. unit == 'mm' .or. unit == 'cm'
    case ('temperature')
      compatible = unit == 'K' .or. unit == 'C' .or. unit == 'F'
    end select
  end function

  logical function valid_decimal(token)
    character(*), intent(in) :: token
    integer :: first, point, digits
    valid_decimal = .false.
    if (len(token) < 1 .or. len(token) > 17) return
    first = 1
    if (token(1:1) == '-') first = 2
    if (first > len(token)) return
    if (verify(token(first:), '0123456789.') /= 0) return
    digits = len(token) - first + 1
    point = index(token, '.')
    if (point /= 0) then
      if (point <= first .or. point == len(token)) return
      if (index(token(point+1:), '.') /= 0) return
      digits = digits - 1
    end if
    valid_decimal = digits <= 15
  end function

  subroutine parse(line, row, item)
    character(*), intent(in) :: line
    integer, intent(in) :: row
    type(observation), intent(out) :: item
    character(:), allocatable :: field
    integer :: i, pos, finish, n, ios
    n = len_trim(line)
    if (n > 96) return
    pos = 1
    do i = 1, 8
      if (pos > n) return
      finish = index(line(pos:n), ' ') + pos - 2
      if (finish == pos-2) finish = n
      if (finish < pos) return
      field = line(pos:finish)
      select case (i)
      case (1)
        if (field /= 'Bench') return
      case (2)
        if (len(field) /= 1 .or. verify(field, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') /= 0) return
        item%bench = field
      case (3)
        if (field /= 'temperature' .and. field /= 'length') return
        item%attribute = field
      case (4)
        if (field /= 'at') return
      case (5)
        if (len(field) /= 5) return
        if (field(3:3) /= ':' .or. verify(field(:2)//field(4:), '0123456789') /= 0) return
        if (field(:2) > '23' .or. field(4:) > '59') return
        item%stamp = field
      case (6)
        if (field /= 'measured') return
      case (7)
        if (.not. valid_decimal(field)) return
        read(field, *, iostat=ios) item%value
        if (ios /= 0) return
        item%first = pos
        item%decimal = field
      case (8)
        if (finish /= n .or. .not. compatible(item%attribute, field)) return
        select case (field)
        case ('K')
          if (item%value < 0) return
        case ('C')
          if (item%value < -273.15_real64) return
        case ('F')
          if (item%value < -459.67_real64) return
        case default
          if (item%value < 0) return
        end select
        item%unit = field
        item%last = finish
        item%line = row
      end select
      pos = finish + 2
    end do
  end subroutine

  ! A malformed row could hide a conflicting reading. Reject the whole note.
  subroutine enumerate(lines, choices)
    character(*), intent(in) :: lines(:)
    type(observation), allocatable, intent(out) :: choices(:)
    integer :: i
    if (size(lines) < 1 .or. size(lines) > 32) return
    allocate(choices(size(lines)))
    do i = 1, size(lines)
      call parse(lines(i), i, choices(i))
      if (choices(i)%line == 0) then
        deallocate(choices)
        return
      end if
    end do
  end subroutine

  ! Only a row number crosses the selection boundary. Always reconstruct
  ! the spans from the original records, even after an external selection.
  subroutine measure(lines, bench, attribute, stamp, unit, result, selected)
    character(*), intent(in) :: lines(:), bench, attribute, stamp, unit
    type(answer), intent(out) :: result
    integer, optional, intent(in) :: selected
    type(observation), allocatable :: choices(:)
    type(ft_status_t) :: status
    integer :: row, i
    real(real64) :: converted
    if (.not. compatible(attribute, unit)) return
    call enumerate(lines, choices)
    if (.not. allocated(choices)) return
    row = 0
    do i = 1, size(choices)
      if (choices(i)%bench /= bench .or. choices(i)%attribute /= attribute .or. choices(i)%stamp /= stamp) cycle
      if (row /= 0) return
      row = i
    end do
    if (row == 0) return
    if (present(selected)) then
      if (selected /= row) return
    end if
    call ft_sci_convert_units(choices(row)%value, choices(row)%unit, unit, converted, status)
    if (.not. ft_is_ok(status)) return
    result%source = choices(row)
    result%unit = unit
    result%value = converted
  end subroutine
end module
