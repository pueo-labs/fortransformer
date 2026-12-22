!> Wave 21 offline tests for modern 2026+ CLI UI/X primitives (ft_ui):
!>   - ANSI SGR styling & strict no-color pass-through (zero ESC bytes when off)
!>   - Portable ASCII context meter bounds and formatting
!>   - Human-readable byte formatter (B, KiB, MiB, GiB)
!>   - Case-insensitive model path / suffix detection (.gguf, .safetensors)
!>   - Levenshtein edit distance & "Did you mean ...?" command suggestion accuracy
program test_ui
  use fortransformer, only: int64, FT_SGR_BOLD, FT_SGR_CYAN, &
                            ft_ui_color_enabled, ft_ui_style, ft_ui_bold, &
                            ft_ui_dim, ft_ui_cyan, ft_ui_green, ft_ui_yellow, &
                            ft_ui_red, ft_ui_accent, ft_ui_meter, &
                            ft_ui_human_bytes, ft_ui_edit_distance, &
                            ft_ui_suggest_command, ft_ui_looks_like_model_path, &
                            ft_ui_ends_with_ci
  use ft_cli_help, only: cli_help_text, cli_has_option, cli_closest_option
  implicit none

  call test_sgr_and_no_color()
  call test_meter_and_human_bytes()
  call test_model_path_detection()
  call test_command_suggestions()
  call test_help_text()

  print '(a)', "test_ui: all Wave 21 CLI UI/X, NO_COLOR, meter, and suggestion checks passed"

contains

  subroutine test_sgr_and_no_color()
    character(len=:), allocatable :: s_plain, s_color
    character(len=1), parameter :: ESC = achar(27)

    if (ft_ui_color_enabled(.true.)) error stop "FAIL: --no-color must disable color"

    s_plain = ft_ui_style("hello", FT_SGR_BOLD, .false.)
    if (s_plain /= "hello") error stop "FAIL: plain style altered text"
    if (index(s_plain, ESC) > 0) error stop "FAIL: ESC leaked in plain mode"

    s_plain = ft_ui_accent(ft_ui_dim(ft_ui_cyan(ft_ui_green(ft_ui_yellow( &
              ft_ui_red(ft_ui_bold("clean", .false.), .false.), .false.), &
              .false.), .false.), .false.), .false.)
    if (s_plain /= "clean") error stop "FAIL: nested no-color wrappers altered text"

    s_color = ft_ui_style("hello", FT_SGR_CYAN, .true.)
    if (s_color /= ESC // "[36mhello" // ESC // "[0m") error stop "FAIL: ANSI SGR encoding mismatch"

    if (len(ft_ui_bold("", .true.)) /= 0) error stop "FAIL: empty string should stay empty"
  end subroutine test_sgr_and_no_color

  subroutine test_meter_and_human_bytes()
    character(len=:), allocatable :: m

    m = ft_ui_meter(0, 100, 10)
    if (m /= "[----------] 0.0%") error stop "FAIL: 0% meter mismatch: " // m
    m = ft_ui_meter(50, 100, 10)
    if (m /= "[#####-----] 50.0%") error stop "FAIL: 50% meter mismatch: " // m
    m = ft_ui_meter(150, 100, 10)
    if (m /= "[##########] 100.0%") error stop "FAIL: clamped 100% meter mismatch: " // m
    m = ft_ui_meter(5, 0, 10)
    if (m /= "[----------] 0.0%") error stop "FAIL: zero-total meter mismatch: " // m

    if (ft_ui_human_bytes(-5_int64) /= "0 B") error stop "FAIL: negative bytes"
    if (ft_ui_human_bytes(512_int64) /= "512 B") error stop "FAIL: 512 B"
    if (ft_ui_human_bytes(2048_int64) /= "2.0 KiB") error stop "FAIL: 2.0 KiB"
    if (ft_ui_human_bytes(10485760_int64) /= "10.0 MiB") error stop "FAIL: 10.0 MiB"
    if (ft_ui_human_bytes(2147483648_int64) /= "2.00 GiB") error stop "FAIL: 2.00 GiB"
  end subroutine test_meter_and_human_bytes

  subroutine test_model_path_detection()
    if (.not. ft_ui_looks_like_model_path("model.gguf")) error stop "FAIL: .gguf"
    if (.not. ft_ui_looks_like_model_path("/tmp/Qwen3-0.6B.GGUF")) error stop "FAIL: .GGUF"
    if (.not. ft_ui_looks_like_model_path("weights.safetensors")) error stop "FAIL: .safetensors"
    if (ft_ui_looks_like_model_path("chat")) error stop "FAIL: subcommand false positive"
    if (ft_ui_looks_like_model_path("model.bin")) error stop "FAIL: .bin false positive"
    if (.not. ft_ui_ends_with_ci("notes.MD", ".md")) error stop "FAIL: case-insensitive suffix"
    if (ft_ui_ends_with_ci("a", ".md")) error stop "FAIL: short string suffix"
  end subroutine test_model_path_detection

  subroutine test_command_suggestions()
    character(len=12), parameter :: CMDS(8) = [ &
      "ask         ", "chat        ", "run         ", "info        ", &
      "bench       ", "tokenize    ", "doctor      ", "verify      " ]

    if (ft_ui_edit_distance("chat", "chat") /= 0) error stop "FAIL: identical dist"
    if (ft_ui_edit_distance("chatt", "chat") /= 1) error stop "FAIL: insert dist"
    if (ft_ui_edit_distance("bnech", "bench") /= 2) error stop "FAIL: swap dist"
    if (ft_ui_edit_distance("CHAT", "chat") /= 0) error stop "FAIL: case-insensitive dist"

    if (ft_ui_suggest_command("chatt", CMDS) /= "chat") error stop "FAIL: chatt -> chat"
    if (ft_ui_suggest_command("doktor", CMDS) /= "doctor") error stop "FAIL: doktor -> doctor"
    if (ft_ui_suggest_command("bnech", CMDS) /= "bench") error stop "FAIL: bnech -> bench"
    if (ft_ui_suggest_command("as", CMDS) /= "ask") error stop "FAIL: as -> ask"
    if (len_trim(ft_ui_suggest_command("completelyunrelated", CMDS)) /= 0) &
      error stop "FAIL: unrelated input should not suggest"
  end subroutine test_command_suggestions

  subroutine test_help_text()
    character(len=8), parameter :: ALL_CMDS(25) = [character(len=8) :: &
      "ask", "chat", "run", "info", "models", "tokenize", "bench", "ppl", "probs", "embed", "diff", &
      "attn", "imatrix", "agent", "team", "pi", "graph", "eval", "mcp", "a2a", "sign", "verify", &
      "doctor", "lava", "replay"]
    character(len=:), allocatable :: text
    integer :: k, at, length

    do k = 1, size(ALL_CMDS)
      text = cli_help_text(trim(ALL_CMDS(k)))
      if (index(text, "Usage: fortransformer " // trim(ALL_CMDS(k))) /= 1) &
        error stop "FAIL: a command has no help page"
      at = 1
      do while (at <= len(text))
        length = index(text(at:), achar(10)) - 1
        if (length < 0 .or. length > 90) error stop "FAIL: a help line is too long"
        at = at + length + 1
      end do
    end do
    if (len(cli_help_text("nothing")) /= 0) error stop "FAIL: help for an unknown command"

    if (.not. cli_has_option("run", "--max-tokens")) error stop "FAIL: run --max-tokens"
    if (.not. cli_has_option("run", "-n")) error stop "FAIL: run -n"
    if (.not. cli_has_option("probs", "--json")) error stop "FAIL: probs --json"
    if (cli_has_option("run", "--max-token")) error stop "FAIL: a prefix is not an option"
    if (cli_has_option("run", "--serve")) error stop "FAIL: run has no --serve"
    if (cli_has_option("run", "FILE") .or. cli_has_option("run", "") .or. cli_has_option("run", "-")) &
      error stop "FAIL: plain words are not options"
    if (cli_closest_option("run", "--max-token") /= "--max-tokens") error stop "FAIL: --max-token"
    if (cli_closest_option("run", "--tepm") /= "--temp") error stop "FAIL: --tepm"
    if (cli_closest_option("doctor", "--temp") /= "") error stop "FAIL: doctor has no options"
    if (cli_closest_option("run", "--something-else") /= "") error stop "FAIL: far from every option"
  end subroutine test_help_text

end program test_ui
