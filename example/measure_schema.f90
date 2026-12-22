!> Extract four fields from short maintenance notes with and without a schema.
!> usage: measure_schema MODEL [NOTES]
!> The notes are built here, so every correct answer is known. Each mode gets
!> the same prompt and greedy sampling. A field counts if its exact value stands
!> after its name anywhere in the reply. The "all" column also needs the whole
!> reply to be one JSON object.
program measure_schema
  use, intrinsic :: iso_fortran_env, only: int32, int64, real64
  use fortransformer
  implicit none
  character(len=*), parameter :: schema_text = '{"type":"object","properties":{' // &
    '"pump":{"type":"string","enum":["P-101","P-102","P-203","P-204"]},' // &
    '"state":{"type":"string","enum":["running","stopped","unknown"]},' // &
    '"hours":{"type":"integer","minimum":0,"maximum":99999},' // &
    '"leak":{"type":"boolean"}}}'
  character(len=*), parameter :: pumps(4) = ["P-101", "P-102", "P-203", "P-204"]
  character(len=*), parameter :: states(3) = ["running", "stopped", "unknown"]
  character(len=*), parameter :: modes(3) = ["free       ", "json-object", "schema     "]
  integer, parameter :: max_new = 80
  type(ft_model_t) :: model
  type(ft_kv_cache_t) :: kv
  type(ft_workspace_t) :: ws
  type(ft_schema_t) :: schema
  type(ft_sampler_params_t) :: sp
  type(ft_rng_t) :: rng
  type(ft_gen_stats_t) :: stats
  type(ft_status_t) :: st
  type(ft_chat_msg_t) :: msg(1)
  integer(int32), allocatable :: prompt(:), ids(:)
  character(len=:), allocatable :: out, path
  character(len=512) :: arg
  integer :: notes, i, m, pump, state, hours
  integer :: whole(3), right(4, 3), all_right(3), tokens(3)
  real(real64) :: secs(3), setup(3)
  logical :: leak, hit(4)

  if (command_argument_count() < 1) error stop "usage: measure_schema MODEL [NOTES]"
  call get_command_argument(1, arg)
  path = trim(arg)
  notes = 48
  if (command_argument_count() > 1) then
    call get_command_argument(2, arg)
    read (arg, *) notes
  end if
  call ft_schema_compile(schema_text, schema, st); call need()
  call ft_model_load(path, model, st); call need()
  call ft_kv_cache_init(kv, model%hp%n_layers, model%hp%n_kv_heads, model%hp%d_head, 512, st); call need()
  call ft_workspace_init(ws, model%hp, st, 512); call need()
  sp = ft_sampler_default()
  sp%temperature = 0.0
  whole = 0; right = 0; all_right = 0; tokens = 0; secs = 0.0_real64; setup = 0.0_real64
  do i = 0, notes - 1
    pump = 1 + mod(i, 4)
    state = 1 + mod(i / 4, 3)
    leak = mod(i / 12, 2) == 1
    hours = 137 + 977 * i
    msg(1)%role = "user"
    msg(1)%content = "Read the note and reply with one JSON object only. Keys: pump (string), " // &
      "state (""running"", ""stopped"" or ""unknown""), hours (integer), leak (true or false)." // &
      new_line("a") // "Note: " // note(pump, state, hours, leak, mod(i, 2) == 1)
    call ft_chat_format_tokens(model%tok, FT_CHAT_CHATML, msg, .true., prompt, st, no_think=.true.); call need()
    do m = 1, 3
      call ft_kv_cache_reset(kv)
      call ft_rng_seed(rng, 1_int64)
      select case (m)
      case (1)
        call ft_generate_sampled_ref(model, kv, ws, prompt, max_new, sp, rng, ids, st, use_par=.true., gen_stats=stats)
        call need()
        call ft_tokenizer_detokenize(model%tok, ids, out, st); call need()
      case (2)
        call ft_generate_json_constrained(model, kv, ws, prompt, max_new, sp, rng, ids, out, st, &
                                          use_par=.true., gen_stats=stats)
      case default
        call ft_generate_schema_constrained(model, kv, ws, prompt, max_new, sp, rng, schema, ids, out, st, &
                                            use_par=.true., gen_stats=stats)
      end select
      tokens(m) = tokens(m) + stats%n_generated
      secs(m) = secs(m) + stats%decode_secs
      setup(m) = setup(m) + stats%ttft_secs - stats%prefill_secs
      hit(1) = value_of(out, "pump") == '"' // pumps(pump) // '"'
      hit(2) = value_of(out, "state") == '"' // trim(states(state)) // '"'
      hit(3) = value_of(out, "hours") == decimal(hours)
      hit(4) = value_of(out, "leak") == trim(merge("true ", "false", leak))
      right(:, m) = right(:, m) + merge(1, 0, hit)
      if (is_object(out)) then
        whole(m) = whole(m) + 1
        if (all(hit)) all_right(m) = all_right(m) + 1
      end if
      if (i < 3) print '(a,a,a)', modes(m), " ", out
    end do
  end do
  print '(a,i0)', "notes ", notes
  print '(a)', "mode         object  pump state hours  leak  all  tokens  ms/token  setup ms"
  do m = 1, 3
    print '(a,i8,i6,i6,i6,i6,i5,i8,2f10.2)', modes(m), whole(m), right(:, m), all_right(m), tokens(m), &
      1000.0_real64 * secs(m) / real(max(1, tokens(m)), real64), 1000.0_real64 * setup(m) / real(max(1, notes), real64)
  end do
  call ft_workspace_free(ws)
  call ft_kv_cache_free(kv)
  call ft_model_free(model)

contains

  subroutine need()
    if (ft_is_ok(st)) return
    print '(a)', st%message
    error stop 1
  end subroutine need

  !> Two wordings. The other pump in the second one is a distraction.
  function note(pump, state, hours, leak, second) result(text)
    integer, intent(in) :: pump, state, hours
    logical, intent(in) :: leak, second
    character(len=:), allocatable :: text
    text = "Checked " // pumps(pump) // " after the shift change. "
    if (second) text = "Walked past " // pumps(1 + mod(pump, 4)) // " to reach " // pumps(pump) // &
                       ", which is the subject of this note. "
    select case (state)
    case (1)
      text = text // "It is running normally. "
    case (2)
      text = text // "It was shut down and is not turning. "
    case default
      text = text // "I could not tell whether it was turning. "
    end select
    text = text // "The meter shows " // decimal(hours) // " hours. "
    if (leak) then
      text = text // "Oil is dripping from the seal."
    else
      text = text // "The seal is dry with no leak."
    end if
  end function note

  function decimal(i) result(s)
    integer, intent(in) :: i
    character(len=:), allocatable :: s
    character(len=12) :: w
    write (w, '(i0)') i
    s = trim(w)
  end function decimal

  logical function is_object(text) result(yes)
    character(len=*), intent(in) :: text
    type(ft_json_fsm_t) :: fsm
    call ft_json_fsm_init(fsm)
    call ft_json_fsm_step(fsm, text, yes)
    yes = yes .and. ft_json_fsm_is_done(fsm)
  end function is_object

  !> The text after "key": up to a comma, brace or line end. No value in this
  !> task holds one of those.
  function value_of(text, key) result(v)
    character(len=*), intent(in) :: text, key
    character(len=:), allocatable :: v
    integer :: p, n
    v = ""
    p = index(text, '"' // key // '"')
    if (p == 0) return
    p = p + len(key) + 2
    n = index(text(p:), ":")
    if (n == 0) return
    p = p + n
    n = scan(text(p:), ",}" // new_line("a"))
    if (n > 1) v = trim(adjustl(text(p:p + n - 2)))
  end function value_of

end program measure_schema
