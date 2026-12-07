!> Public library facade for fortransformer: a modern transformer inference
!> engine in 100% standard Fortran 2018 with zero external dependencies.
module fortransformer
  use ft_kinds, only: int8, int16, int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, &
                       ft_status_name, FT_OK, FT_ERR_IO, FT_ERR_TRUNCATED, &
                       FT_ERR_FORMAT, FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, &
                       FT_ERR_INVALID_ARG, FT_ERR_CANCELLED
  use ft_gguf, only: ft_gguf_kv_t, ft_gguf_tensor_t, ft_gguf_info_t, &
                     ft_gguf_split_t, ft_ggml_type_info, ft_ggml_type_name, &
                     ft_gguf_inspect, ft_gguf_inspect_split, ft_gguf_free, &
                     ft_gguf_split_free, ft_gguf_print_info, ft_gguf_find_kv, &
                     ft_gguf_get_string, ft_gguf_get_int64, &
                     ft_gguf_get_real64, ft_gguf_get_array_len
  implicit none
  private

  public :: version, banner
  public :: int8, int16, int32, int64, real32, real64
  public :: ft_status_t, ft_status_ok, ft_status_err, ft_is_ok, ft_status_name
  public :: FT_OK, FT_ERR_IO, FT_ERR_TRUNCATED, FT_ERR_FORMAT, &
            FT_ERR_UNSUPPORTED, FT_ERR_LIMIT, FT_ERR_INVALID_ARG, FT_ERR_CANCELLED
  public :: ft_gguf_kv_t, ft_gguf_tensor_t, ft_gguf_info_t, ft_gguf_split_t
  public :: ft_ggml_type_info, ft_ggml_type_name, ft_gguf_inspect, &
            ft_gguf_inspect_split, ft_gguf_free, ft_gguf_split_free, &
            ft_gguf_print_info, ft_gguf_find_kv, ft_gguf_get_string, &
            ft_gguf_get_int64, ft_gguf_get_real64, ft_gguf_get_array_len

  character(len=*), parameter :: version = "0.1.0-dev"

contains

  !> One line describing the engine and current wave status.
  pure function banner() result(text)
    character(len=:), allocatable :: text

    text = "fortransformer " // version // " (Wave 1: GGUF v3 inspector, 100% Fortran 2018)"
  end function banner

end module fortransformer
