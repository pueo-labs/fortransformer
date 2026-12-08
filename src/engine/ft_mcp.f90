!> Pure standard Fortran 2018 Model Context Protocol (MCP) stdio JSON-RPC 2.0 server.
!>
!> Communicates strictly over standard input_unit / output_unit with newline-delimited
!> RFC 8259 JSON-RPC 2.0 messages (zero sockets, zero C, zero network calls, zero daemon).
!> Compatible with MCP stdio hosts (VS Code/Cline, Goose, OpenHands, desktop clients).
module ft_mcp
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end, iostat_eor
  use ft_kinds, only: int32, int64, real32, real64
  use ft_status, only: ft_status_t, ft_status_ok, ft_is_ok
  use ft_gguf, only: ft_gguf_info_t, ft_gguf_inspect, ft_gguf_free, ft_gguf_get_string
  use ft_sha256, only: ft_compiler_version_str, ft_sha256_file
  use ft_sci_tools, only: ft_sci_integrate_str, ft_sci_solve_str, ft_sci_fft_str, ft_sci_units_str
  use ft_f16, only: ft_f16_lut_ready
  use ft_kv_cache, only: ft_kv_cache_t, ft_kv_cache_reset
  use ft_model, only: ft_model_t, ft_workspace_t
  use ft_tokenizer, only: ft_tokenizer_encode, ft_tokenizer_detokenize
  use ft_rng, only: ft_rng_t, ft_rng_seed
  use ft_sampler, only: ft_sampler_params_t, ft_sampler_default
  use ft_forward, only: ft_gen_stats_t, ft_prefill_ref, ft_generate_sampled_ref
  use ft_eval, only: ft_prob_summary_t, ft_eval_probs, ft_json_escape, ft_json_real64
  use ft_agent, only: ft_context_t, ft_agent_result_t, ft_calc_eval, &
                      ft_context_init, ft_agent_run
  use ft_team, only: ft_team_result_t, ft_team_run, ft_team_format_json
  implicit none
  private

  public :: ft_mcp_server_t, ft_mcp_handle_line, ft_mcp_serve_stdio

  character(len=*), parameter :: MCP_PROTO_VER  = "2025-03-26"
  character(len=*), parameter :: MCP_SERVER_VER = "0.2.0"

  type :: ft_mcp_server_t
    logical :: has_model = .false.
    logical :: use_opt = .false.
    logical :: use_par = .false.
    logical :: no_think = .true.
    integer :: max_tokens = 128
  end type ft_mcp_server_t

contains

  pure subroutine extract_json_str(js, key, val, found)
    character(len=*), intent(in) :: js, key
    character(len=:), allocatable, intent(out) :: val
    logical, intent(out) :: found
    character(len=:), allocatable :: needle
    integer :: p, c, i, n

    found = .false.
    val = ""
    needle = '"' // trim(key) // '"'
    p = index(js, needle)
    if (p <= 0) return
    n = len(js)
    c = index(js(p + len(needle):n), ':')
    if (c <= 0) return
    i = p + len(needle) + c
    do while (i <= n)
      if (js(i:i) /= ' ' .and. js(i:i) /= char(9)) exit
      i = i + 1
    end do
    if (i > n) return
    if (js(i:i) /= '"') return
    i = i + 1
    do while (i <= n)
      if (js(i:i) == '"') then
        found = .true.
        return
      end if
      if (js(i:i) == '\' .and. i + 1 <= n) then
        i = i + 1
        select case (js(i:i))
        case ('n')
          val = val // new_line('a')
        case ('r')
          val = val // char(13)
        case ('t')
          val = val // char(9)
        case default
          val = val // js(i:i)
        end select
      else
        val = val // js(i:i)
      end if
      i = i + 1
    end do
  end subroutine extract_json_str

  !> Extract raw JSON-RPC "id" token (either integer, quoted string, or null).
  pure subroutine extract_json_id(js, id_raw, found)
    character(len=*), intent(in) :: js
    character(len=:), allocatable, intent(out) :: id_raw
    logical, intent(out) :: found
    integer :: p, c, i, j, n

    found = .false.
    id_raw = "null"
    p = index(js, '"id"')
    if (p <= 0) return
    n = len(js)
    c = index(js(p + 4:n), ':')
    if (c <= 0) return
    i = p + 4 + c
    do while (i <= n)
      if (js(i:i) /= ' ' .and. js(i:i) /= char(9)) exit
      i = i + 1
    end do
    if (i > n) return
    if (js(i:i) == '"') then
      j = i + 1
      do while (j <= n)
        if (iachar(js(j:j)) < 32) return
        if (js(j:j) == '\') then
          if (j + 1 > n) return
          j = j + 2
        else if (js(j:j) == '"') then
          id_raw = '"' // ft_json_escape(js(i + 1:j - 1)) // '"'
          found = .true.
          return
        else
          j = j + 1
        end if
      end do
    else
      j = i
      do while (j <= n)
        if (js(j:j) == ',' .or. js(j:j) == '}' .or. js(j:j) == ' ' .or. js(j:j) == char(9)) exit
        j = j + 1
      end do
      if (j > i) then
        if (is_valid_json_id_token(js(i:j - 1))) then
          id_raw = js(i:j - 1)
          found = .true.
        end if
      end if
    end if
  end subroutine extract_json_id

  pure logical function is_valid_json_id_token(tok) result(ok)
    character(len=*), intent(in) :: tok
    integer :: k, n, start_k
    character(len=1) :: ch

    ok = .false.
    n = len(tok)
    if (n <= 0 .or. n > 20) return
    if (tok == "null") then
      ok = .true.
      return
    end if
    start_k = 1
    if (tok(1:1) == '-') start_k = 2
    if (start_k > n) return
    do k = start_k, n
      ch = tok(k:k)
      if (ch < '0' .or. ch > '9') return
    end do
    ok = .true.
  end function is_valid_json_id_token

  pure function mcp_ok_envelope(id_raw, result_json) result(out)
    character(len=*), intent(in) :: id_raw, result_json
    character(len=:), allocatable :: out
    out = '{"jsonrpc":"2.0","id":' // id_raw // ',"result":' // result_json // '}'
  end function mcp_ok_envelope

  pure function mcp_err_envelope(id_raw, code, msg) result(out)
    character(len=*), intent(in) :: id_raw, msg
    integer, intent(in) :: code
    character(len=:), allocatable :: out
    character(len=16) :: cb
    write (cb, '(i0)') code
    out = '{"jsonrpc":"2.0","id":' // id_raw // ',"error":{"code":' // trim(cb) // &
          ',"message":"' // ft_json_escape(msg) // '"}}'
  end function mcp_err_envelope

  pure function mcp_tool_result(text, is_err) result(out)
    character(len=*), intent(in) :: text
    logical, intent(in) :: is_err
    character(len=:), allocatable :: out
    if (is_err) then
      out = '{"content":[{"type":"text","text":"' // ft_json_escape(text) // '"}],"isError":true}'
    else
      out = '{"content":[{"type":"text","text":"' // ft_json_escape(text) // '"}],"isError":false}'
    end if
  end function mcp_tool_result

  pure logical function safe_rel_path(p)
    character(len=*), intent(in) :: p
    character(len=:), allocatable :: trimmed, base_l
    integer :: i, c, n, slash_p, dot_p
    safe_rel_path = .false.
    n = len_trim(p)
    if (n == 0) return
    if (p(1:1) == ' ' .or. p(1:1) == char(9)) return
    trimmed = p(1:n)
    if (index(trimmed, "..") > 0 .or. index(trimmed, "\") > 0 .or. index(trimmed, ":") > 0) return
    if (trimmed(1:1) == "/" .or. trimmed(1:1) == "~") return
    do i = 1, n
      c = iachar(trimmed(i:i))
      if (c < 32 .or. c == 127) return
    end do
    slash_p = index(trimmed, "/", back=.true.)
    base_l = trimmed(slash_p + 1:n)
    do i = 1, len(base_l)
      c = iachar(base_l(i:i))
      if (c >= 65 .and. c <= 90) base_l(i:i) = achar(c + 32)
    end do
    dot_p = index(base_l, ".")
    if (dot_p > 1) base_l = base_l(1:dot_p - 1)
    if (base_l == "con" .or. base_l == "prn" .or. base_l == "aux" .or. base_l == "nul" .or. &
        base_l == "com1" .or. base_l == "com2" .or. base_l == "com3" .or. &
        base_l == "com4" .or. base_l == "com5" .or. base_l == "com6" .or. &
        base_l == "com7" .or. base_l == "com8" .or. base_l == "com9" .or. &
        base_l == "lpt1" .or. base_l == "lpt2" .or. base_l == "lpt3" .or. &
        base_l == "lpt4" .or. base_l == "lpt5" .or. base_l == "lpt6" .or. &
        base_l == "lpt7" .or. base_l == "lpt8" .or. base_l == "lpt9") return
    safe_rel_path = .true.
  end function safe_rel_path

  pure function tools_list_json() result(out)
    character(len=:), allocatable :: out
    out = '{"tools":[' // &
      '{"name":"calculator","description":"Exact IEEE 754 real64 Fortran scientific calculator",' // &
      '"inputSchema":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},' // &
      '{"name":"integrate","description":"Adaptive Simpson real64 quadrature: expr ; a ; b",' // &
      '"inputSchema":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},' // &
      '{"name":"solve","description":"Dense real64 linear system solver Ax=b with residual: a11,a12;a21,a22 | b1,b2",' // &
      '"inputSchema":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},' // &
      '{"name":"fft","description":"Radix-2 Cooley-Tukey real64 FFT power spectrum & Parseval energy",' // &
      '"inputSchema":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},' // &
      '{"name":"units","description":"SI and engineering dimensional unit converter: value from_unit to_unit",' // &
      '"inputSchema":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}},' // &
      '{"name":"gguf_info","description":"Inspect a local GGUF v3 file header and SHA-256 digest",' // &
      '"inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}},' // &
      '{"name":"tokenize","description":"Tokenize text using the active loaded GGUF model",' // &
      '"inputSchema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},' // &
      '{"name":"generate","description":"Run deterministic pure-Fortran inference on the loaded model",' // &
      '"inputSchema":{"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]}},' // &
      '{"name":"eval_probs","description":"Top-5 next-token probabilities and Shannon entropy (bits)",' // &
      '"inputSchema":{"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]}},' // &
      '{"name":"agent_run","description":"Run the pure-Fortran ReAct agent loop with local tools",' // &
      '"inputSchema":{"type":"object","properties":{"goal":{"type":"string"}},"required":["goal"]}},' // &
      '{"name":"team_run","description":"Run Planner -> Executor -> Verifier bot team on a goal",' // &
      '"inputSchema":{"type":"object","properties":{"goal":{"type":"string"}},"required":["goal"]}}' // &
      ']}'
  end function tools_list_json

  !> Handle one newline-delimited JSON-RPC 2.0 MCP message.
  !> Sets has_reply=.false. for JSON-RPC notifications (no "id").
  subroutine ft_mcp_handle_line(srv, line, reply, has_reply, model, kv, ws)
    type(ft_mcp_server_t), intent(in) :: srv
    character(len=*), intent(in) :: line
    character(len=:), allocatable, intent(out) :: reply
    logical, intent(out) :: has_reply
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws

    character(len=:), allocatable :: s, method, id_raw, tname, uri
    character(len=:), allocatable :: arg_expr, arg_path, arg_text, arg_prompt, arg_goal
    character(len=:), allocatable :: out_txt, arch_s, doc_txt
    character(len=64) :: nbuf, sha_buf
    logical :: has_id, has_m, fnd, f_t, f_u, has_m_loaded
    real(real64) :: cval
    type(ft_status_t) :: st
    type(ft_gguf_info_t) :: ginfo
    integer(int32), allocatable :: ids(:), gids(:)
    type(ft_sampler_params_t) :: sp
    type(ft_rng_t) :: rng
    type(ft_gen_stats_t) :: gstats
    type(ft_prob_summary_t) :: psum
    type(ft_context_t) :: ctx
    type(ft_agent_result_t) :: ares
    type(ft_team_result_t) :: tres

    reply = ""
    has_reply = .false.
    s = trim(adjustl(line))
    if (len(s) == 0) return

    if (s(1:1) /= '{' .or. s(len(s):len(s)) /= '}') then
      reply = mcp_err_envelope("null", -32700, "Parse error: expected JSON object")
      has_reply = .true.
      return
    end if

    call extract_json_id(s, id_raw, has_id)
    call extract_json_str(s, "method", method, has_m)
    if (.not. has_m) then
      if (has_id) then
        reply = mcp_err_envelope(id_raw, -32600, "Invalid Request: missing method")
        has_reply = .true.
      end if
      return
    end if

    ! Notifications (no id) require no reply per JSON-RPC 2.0
    if (.not. has_id .or. index(method, "notifications/") == 1) then
      has_reply = .false.
      return
    end if

    has_reply = .true.
    has_m_loaded = (srv%has_model .and. present(model) .and. present(kv) .and. present(ws))

    select case (method)
    case ("initialize")
      block
        character(len=:), allocatable :: client_ver, neg_ver
        logical :: has_cv
        call extract_json_str(s, "protocolVersion", client_ver, has_cv)
        if (has_cv .and. len_trim(client_ver) > 0) then
          neg_ver = trim(client_ver)
        else
          neg_ver = MCP_PROTO_VER
        end if
        reply = mcp_ok_envelope(id_raw, &
          '{"protocolVersion":"' // ft_json_escape(neg_ver) // &
          '","capabilities":{"tools":{},"resources":{},"prompts":{}},' // &
          '"serverInfo":{"name":"fortransformer","version":"' // MCP_SERVER_VER // '"}}')
      end block

    case ("prompts/list")
      reply = mcp_ok_envelope(id_raw, '{"prompts":[' // &
        '{"name":"fortran_review","description":"Audit Fortran 2018 source for standard compliance and numerical rigor",' // &
        '"arguments":[{"name":"file","description":"Relative path to .f90 source","required":true}]},' // &
        '{"name":"scientific_verify","description":"Solve and verify a scientific equation using the exact real64 calculator",' // &
        '"arguments":[{"name":"question","description":"Scientific or mathematical question","required":true}]},' // &
        '{"name":"kg_query","description":"Answer a codebase question grounded in the CSR Fortran ontology graph",' // &
        '"arguments":[{"name":"entity","description":"Module, type, or subroutine name","required":true}]}' // &
        ']}')

    case ("prompts/get")
      block
        character(len=:), allocatable :: pname, parg
        logical :: has_pn, has_pa
        call extract_json_str(s, "name", pname, has_pn)
        if (.not. has_pn) then
          reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing prompt name")
        else if (pname == "fortran_review") then
          call extract_json_str(s, "file", parg, has_pa)
          if (.not. has_pa) parg = "src/fortransformer.f90"
          reply = mcp_ok_envelope(id_raw, '{"description":"Fortran 2018 review","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Audit ' // ft_json_escape(parg) // &
            ' for standard Fortran 2018 purity, zero C interop, array temporaries, and numerical stability."}}]}')
        else if (pname == "scientific_verify") then
          call extract_json_str(s, "question", parg, has_pa)
          if (.not. has_pa) parg = "sqrt(1957^2 + 2026^2)"
          reply = mcp_ok_envelope(id_raw, '{"description":"Scientific verification","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Use the exact IEEE 754 real64 calculator tool to solve and verify: ' // &
            ft_json_escape(parg) // '"}}]}')
        else if (pname == "kg_query") then
          call extract_json_str(s, "entity", parg, has_pa)
          if (.not. has_pa) parg = "ft_model"
          reply = mcp_ok_envelope(id_raw, '{"description":"Knowledge graph query","messages":[{"role":"user",' // &
            '"content":{"type":"text","text":"Inspect the 2-hop CSR ontology neighborhood around entity: ' // &
            ft_json_escape(parg) // '"}}]}')
        else
          reply = mcp_err_envelope(id_raw, -32602, "Unknown prompt: " // pname)
        end if
      end block

    case ("ping")
      reply = mcp_ok_envelope(id_raw, "{}")

    case ("tools/list")
      reply = mcp_ok_envelope(id_raw, tools_list_json())

    case ("resources/list")
      reply = mcp_ok_envelope(id_raw, '{"resources":[' // &
        '{"uri":"fortransformer://doctor","name":"Runtime Diagnostics","mimeType":"text/plain"},' // &
        '{"uri":"fortransformer://model","name":"Active Model Metadata","mimeType":"application/json"}' // &
        ']}')

    case ("resources/read")
      call extract_json_str(s, "uri", uri, f_u)
      if (.not. f_u) then
        reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing uri")
      else if (uri == "fortransformer://doctor") then
        doc_txt = "compiler=" // ft_compiler_version_str() // "; f16_lut="
        if (ft_f16_lut_ready) then
          doc_txt = doc_txt // "ready"
        else
          doc_txt = doc_txt // "uninitialized"
        end if
        reply = mcp_ok_envelope(id_raw, '{"contents":[{"uri":"fortransformer://doctor",' // &
          '"mimeType":"text/plain","text":"' // ft_json_escape(doc_txt) // '"}]}')
      else if (uri == "fortransformer://model") then
        if (has_m_loaded) then
          write (nbuf, '(i0)') model%hp%n_layers
          doc_txt = '{"loaded":true,"name":"' // ft_json_escape(model%hp%name) // &
                    '","arch":"' // ft_json_escape(model%hp%arch) // &
                    '","layers":' // trim(nbuf) // '}'
        else
          doc_txt = '{"loaded":false}'
        end if
        reply = mcp_ok_envelope(id_raw, '{"contents":[{"uri":"fortransformer://model",' // &
          '"mimeType":"application/json","text":"' // ft_json_escape(doc_txt) // '"}]}')
      else
        reply = mcp_err_envelope(id_raw, -32602, "Unknown resource URI: " // uri)
      end if

    case ("tools/call")
      call extract_json_str(s, "name", tname, f_t)
      if (.not. f_t) then
        reply = mcp_err_envelope(id_raw, -32602, "Invalid params: missing tool name")
        return
      end if

      select case (tname)
      case ("calculator")
        call extract_json_str(s, "expr", arg_expr, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing expr", .true.))
          return
        end if
        call ft_calc_eval(arg_expr, cval, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(ft_json_real64(cval), .false.))
        end if

      case ("integrate")
        call extract_json_str(s, "expr", arg_expr, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing expr", .true.))
          return
        end if
        call ft_sci_integrate_str(arg_expr, out_txt, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))
        end if

      case ("solve")
        call extract_json_str(s, "expr", arg_expr, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing expr", .true.))
          return
        end if
        call ft_sci_solve_str(arg_expr, out_txt, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))
        end if

      case ("fft")
        call extract_json_str(s, "expr", arg_expr, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing expr", .true.))
          return
        end if
        call ft_sci_fft_str(arg_expr, out_txt, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))
        end if

      case ("units")
        call extract_json_str(s, "expr", arg_expr, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing expr", .true.))
          return
        end if
        call ft_sci_units_str(arg_expr, out_txt, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))
        end if

      case ("gguf_info")
        call extract_json_str(s, "path", arg_path, fnd)
        if (.not. fnd .or. .not. safe_rel_path(arg_path)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result( &
            "error: gguf_info requires a safe relative path without '..'", .true.))
          return
        end if
        call ft_gguf_inspect(trim(arg_path), ginfo, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        call ft_gguf_get_string(ginfo, "general.architecture", arch_s, fnd)
        if (.not. fnd) arch_s = "unknown"
        call ft_sha256_file(trim(arg_path), sha_buf, st)
        if (.not. ft_is_ok(st)) sha_buf = "unavailable"
        write (nbuf, '(i0," tensors, ",i0," bytes")') ginfo%tensor_count, ginfo%file_size
        out_txt = "arch=" // arch_s // ", " // trim(nbuf) // ", sha256=" // sha_buf
        call ft_gguf_free(ginfo)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))

      case ("tokenize")
        if (.not. has_m_loaded) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
          return
        end if
        call extract_json_str(s, "text", arg_text, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing text", .true.))
          return
        end if
        call ft_tokenizer_encode(model%tok, arg_text, model%tok%add_bos_default, .false., ids, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          write (nbuf, '(i0," tokens")') size(ids)
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(trim(nbuf), .false.))
          deallocate (ids)
        end if

      case ("generate")
        if (.not. has_m_loaded) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
          return
        end if
        call extract_json_str(s, "prompt", arg_prompt, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing prompt", .true.))
          return
        end if
        call ft_kv_cache_reset(kv)
        call ft_tokenizer_encode(model%tok, arg_prompt, model%tok%add_bos_default, .false., ids, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        sp = ft_sampler_default()
        call ft_rng_seed(rng, 42_int64)
        call ft_generate_sampled_ref(model, kv, ws, ids, srv%max_tokens, sp, rng, gids, st, &
                                     use_opt=srv%use_opt, use_par=srv%use_par, gen_stats=gstats)
        deallocate (ids)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        call ft_tokenizer_detokenize(model%tok, gids, out_txt, st)
        deallocate (gids)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))

      case ("eval_probs")
        if (.not. has_m_loaded) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
          return
        end if
        call extract_json_str(s, "prompt", arg_prompt, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing prompt", .true.))
          return
        end if
        call ft_kv_cache_reset(kv)
        call ft_tokenizer_encode(model%tok, arg_prompt, model%tok%add_bos_default, .false., ids, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        call ft_prefill_ref(model, kv, ws, ids, st, use_opt=srv%use_opt, use_par=srv%use_par)
        deallocate (ids)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        call ft_eval_probs(ws%logits, model%hp%n_vocab, 5, psum, st)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
          return
        end if
        out_txt = "H_bits=" // ft_json_real64(psum%entropy_bits) // &
                  ", top1_prob=" // ft_json_real64(psum%top1_prob) // &
                  ", top5_mass=" // ft_json_real64(psum%top5_mass)
        reply = mcp_ok_envelope(id_raw, mcp_tool_result(out_txt, .false.))

      case ("agent_run")
        if (.not. has_m_loaded) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
          return
        end if
        call extract_json_str(s, "goal", arg_goal, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing goal", .true.))
          return
        end if
        call ft_context_init(ctx)
        sp = ft_sampler_default()
        call ft_rng_seed(rng, 42_int64)
        call ft_agent_run(model, kv, ws, ctx, arg_goal, 4, srv%max_tokens, sp, rng, ares, st, &
                          no_think=srv%no_think, use_opt=srv%use_opt, use_par=srv%use_par)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result(ares%final_answer, .false.))
        end if

      case ("team_run")
        if (.not. has_m_loaded) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: no model loaded in MCP server", .true.))
          return
        end if
        call extract_json_str(s, "goal", arg_goal, fnd)
        if (.not. fnd) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: missing goal", .true.))
          return
        end if
        sp = ft_sampler_default()
        call ft_rng_seed(rng, 42_int64)
        call ft_team_run(model, kv, ws, arg_goal, 2, 3, srv%max_tokens, sp, rng, tres, st, &
                         no_think=srv%no_think, use_opt=srv%use_opt, use_par=srv%use_par)
        if (.not. ft_is_ok(st)) then
          reply = mcp_ok_envelope(id_raw, mcp_tool_result("error: " // st%message, .true.))
        else
          reply = mcp_ok_envelope(id_raw, mcp_tool_result( &
            ft_team_format_json(model%hp%name, arg_goal, tres), .false.))
        end if

      case default
        reply = mcp_err_envelope(id_raw, -32602, "Unknown tool: " // tname)
      end select

    case default
      reply = mcp_err_envelope(id_raw, -32601, "Method not found: " // method)
    end select
  end subroutine ft_mcp_handle_line

  !> Read one unbounded line from input_unit in 4 KiB chunks up to max_bytes.
  subroutine read_stdio_line(line, max_bytes, eof, too_long)
    character(len=:), allocatable, intent(out) :: line
    integer, intent(in) :: max_bytes
    logical, intent(out) :: eof, too_long
    character(len=4096) :: chunk
    integer :: ios, sz

    line = ""
    eof = .false.
    too_long = .false.
    do
      read (input_unit, '(a)', advance='no', size=sz, iostat=ios) chunk
      if (sz > 0) then
        if (len(line) + sz <= max_bytes) then
          line = line // chunk(1:sz)
        else
          too_long = .true.
        end if
      end if
      if (ios == iostat_eor) then
        return
      else if (ios == iostat_end) then
        if (len(line) == 0) eof = .true.
        return
      else if (ios /= 0) then
        eof = .true.
        return
      end if
    end do
  end subroutine read_stdio_line

  !> Run the streaming stdio MCP JSON-RPC 2.0 loop until EOF on input_unit.
  subroutine ft_mcp_serve_stdio(srv, model, kv, ws)
    type(ft_mcp_server_t), intent(in) :: srv
    type(ft_model_t), intent(in), optional :: model
    type(ft_kv_cache_t), intent(inout), optional :: kv
    type(ft_workspace_t), intent(inout), optional :: ws
    integer, parameter :: MCP_MAX_LINE_BYTES = 1048576
    character(len=:), allocatable :: line, reply
    logical :: has_reply, eof, too_long

    do
      call read_stdio_line(line, MCP_MAX_LINE_BYTES, eof, too_long)
      if (eof) exit
      if (too_long) then
        write (output_unit, '(a)') mcp_err_envelope("null", -32600, "Request exceeds 1 MiB limit")
        flush (output_unit)
        cycle
      end if
      if (present(model) .and. present(kv) .and. present(ws)) then
        call ft_mcp_handle_line(srv, line, reply, has_reply, model, kv, ws)
      else
        call ft_mcp_handle_line(srv, line, reply, has_reply)
      end if
      if (has_reply) then
        write (output_unit, '(a)') reply
        flush (output_unit)
      end if
    end do
  end subroutine ft_mcp_serve_stdio

end module ft_mcp
