!> What each command accepts. The help pages, the "did you mean" hints and the
!> check for options placed after the model all read this one text.
module ft_cli_help
  use ft_ui, only: ft_ui_suggest_command
  implicit none
  private

  public :: cli_help_text, cli_has_option, cli_closest_option

  character(len=1), parameter :: NL = achar(10)
  character(len=*), parameter :: PATHS = &
    "  --par | --opt | --ref  use every core the build supports (default), one core, or the" // NL // &
    "                         plain reference loops" // NL
  character(len=*), parameter :: DET = &
    "  --deterministic        sum in a fixed order, for equal bits on more machines" // NL
  character(len=*), parameter :: KV = &
    "  --kv-f16 | --kv-q8     store the KV cache in less memory" // NL
  character(len=*), parameter :: LORA = &
    "  --lora FILE            apply a GGUF LoRA adapter beside the weights" // NL // &
    "  --lora-scale S         strength of the adapter (1.0)" // NL
  character(len=*), parameter :: CHAT = &
    "  --chat NAME            chat template: auto, chatml or llama3" // NL
  character(len=*), parameter :: NO_THINK = &
    "  --no-think             ask a reasoning model to answer directly" // NL
  character(len=*), parameter :: TYPED = &
    "  --choices A,B,C        score these labels and print the best one" // NL // &
    "  --schema FILE          fill a JSON Schema. Add --namelist for a Fortran namelist" // NL // &
    "  --json-object          any JSON object" // NL // &
    "  --namelist             any Fortran namelist" // NL

contains

  !> The help page of one command, or an empty string.
  pure function cli_help_text(cmd) result(t)
    character(len=*), intent(in) :: cmd
    character(len=:), allocatable :: t

    select case (cmd)
    case ("ask")
      t = "Usage: fortransformer ask [options] [model.gguf] <prompt>" // NL // &
          "Answer one prompt with the model's chat template. The text goes to standard" // NL // &
          "output and the speed line to standard error." // NL // &
          "  --system TEXT, -s      system message" // NL // &
          "  --max-tokens N, -n     longest reply (256)" // NL // &
          "  --prompt-file FILE     read the prompt from a file" // NL // &
          "  --raw                  no chat template" // NL // NO_THINK // CHAT // TYPED // &
          "  --json                 one JSON object with the reply and timings" // NL // &
          "  --quiet, -q, --plain   no speed line" // NL // &
          "  --no-color             no terminal colors" // NL // &
          "  --stop TEXT            stop before this text" // NL // &
          "  --temp T --top-k K --top-p P --min-p M --seed S" // NL // &
          "                         sampling. The default is always the likeliest token" // NL // &
          "  --ctx C                context size (4096, or what the model allows)" // NL // KV // &
          "  --expert-cache MIB     read mixture-of-experts weights from the file as needed" // NL // &
          LORA // PATHS // DET // &
          "Example: fortransformer ask --schema fields.json model.gguf ""Fill in the run card.""" // NL
    case ("chat")
      t = "Usage: fortransformer chat [options] [model.gguf]" // NL // &
          "Talk to a model. Type /help in the session for its commands." // NL // &
          "  --system TEXT, -s      system message" // NL // &
          "  --max-tokens N, -n     longest reply (256)" // NL // NO_THINK // CHAT // &
          "  --plain, --quiet, -q   no header, speed line or colors" // NL // &
          "  --no-color             no terminal colors" // NL // &
          "  --stop TEXT            stop before this text" // NL // &
          "  --temp T --seed S --presence-penalty P --frequency-penalty F" // NL // &
          "  --dry-multiplier M --xtc-prob P" // NL // &
          "                         sampling" // NL // &
          "  --ctx C                context size (4096, or what the model allows)" // NL // &
          "  --yarn-scale S --yarn-orig-ctx N" // NL // &
          "                         stretch rotary positions to a longer context" // NL // &
          KV // LORA // PATHS // DET // &
          "Example: fortransformer chat --kv-q8 --no-think model.gguf" // NL
    case ("run")
      t = "Usage: fortransformer run [options] <model.gguf> <prompt>" // NL // &
          "Continue a prompt, with every control. Use ask for a chat reply." // NL // NL // &
          "Prompt and output" // NL // &
          "  --max-tokens N, -n     tokens to generate (16)" // NL // &
          "  --prompt-file FILE     read the prompt from a file" // NL // &
          CHAT // &
          "  --system TEXT, -s      system message. Turns the chat template on" // NL // NO_THINK // &
          "  --bos | --no-bos       force the start token on or off" // NL // &
          "  --stop TEXT            stop before this text" // NL // &
          "  --stream               print tokens as they arrive" // NL // &
          "  --plain, --quiet, -q   only the generated text" // NL // &
          "  --json                 one JSON object" // NL // &
          "  --no-color             accepted. run prints no color" // NL // TYPED // NL // &
          "Sampling" // NL // &
          "  --temp T --top-k K --top-p P --min-p M --typical-p P --top-n-sigma N" // NL // &
          "  --seed S --gumbel --logit-bias ID:V,ID:V" // NL // &
          "  --repeat-penalty R --presence-penalty P --frequency-penalty F" // NL // &
          "  --dry-multiplier M --dry-base B --dry-allowed-length L" // NL // &
          "  --xtc-prob P --xtc-threshold T --mirostat-tau T --mirostat-eta E" // NL // NL // &
          "Memory and speed" // NL // &
          "  --ctx C                context size (4096, or what the model allows)" // NL // KV // &
          "  --expert-cache MIB     read mixture-of-experts weights from the file as needed" // NL // &
          "  --draft FILE --draft-k K" // NL // &
          "                         guess with a smaller model, then check" // NL // &
          "  --lookup --lookup-n N --lookup-k K" // NL // &
          "                         guess from repeated text, then check" // NL // &
          "  --save-kv FILE --load-kv FILE" // NL // &
          "                         save or reuse the state of one prompt" // NL // &
          "  --kv-dir DIR           reuse shared prompt starts. The directory must exist" // NL // PATHS // NL // &
          "Model and evidence" // NL // LORA // &
          "  --yarn-scale S --yarn-orig-ctx N" // NL // &
          "                         stretch rotary positions to a longer context" // NL // &
          "  --receipt FILE         save a record that replay can check. Uses --ref" // NL // &
          "                         unless you choose another path" // NL // &
          "  --sha256               print the digest of the model file" // NL // DET // &
          "  --trace --dump-ops     print the two best tokens, or every operation" // NL
    case ("replay")
      t = "Usage: fortransformer replay [options] <model.gguf> <receipt>" // NL // &
          "Repeat a run saved by 'run --receipt', 'agent --receipt' or 'team --receipt'" // NL // &
          "and report the first difference (model, tool, file or board)." // NL // &
          "  --par | --opt | --ref  use another path than the recorded one" // NL // DET // &
          "Exit status: 0 same bits, 3 same tokens, 4 different, 1 or 2 on an error." // NL
    case ("tokenize")
      t = "Usage: fortransformer tokenize [options] <model.gguf> <text>" // NL // &
          "Show how a model splits text." // NL // &
          "  --file                 the argument is a file to read" // NL // &
          "  --ids | --count        print only the IDs, or only how many" // NL // &
          "  --bos | --no-bos       force the start token on or off" // NL // &
          "  --special              read control tokens such as <|im_end|> in the text" // NL // &
          "  --decode               the argument is a list of IDs, as 1,2,3" // NL // &
          "  --vocab                the argument is an ID or text to find in the vocabulary" // NL
    case ("info")
      t = "Usage: fortransformer info [options] [model.gguf | model.safetensors]" // NL // &
          "Show the header, the architecture and the tensors of a file." // NL // &
          "  --json                 a short JSON summary" // NL // &
          "  --split                read all parts of a split file" // NL // &
          "  --sha256 --sha512 --sha3-512" // NL // &
          "                         also print a digest" // NL // &
          "  --no-color             no terminal colors" // NL
    case ("models")
      t = "Usage: fortransformer models [options] <file1.gguf> [file2.gguf ...]" // NL // &
          "Compare files in one table." // NL // &
          "  --sha256 --sha512 --sha3-512" // NL // &
          "                         also print a digest" // NL
    case ("bench")
      t = "Usage: fortransformer bench [options] <model.gguf>" // NL // &
          "Measure prompt and decode speed." // NL // &
          "  --pp N --tg M          prompt and generated tokens (16 and 16)" // NL // &
          "  --reps R               timed repeats (5)" // NL // &
          "  --compare              time every path and compare its logits with --ref" // NL // KV // PATHS
    case ("ppl")
      t = "Usage: fortransformer ppl [options] <model.gguf> <text>" // NL // &
          "Perplexity and next-token accuracy on a text." // NL // &
          "  --file FILE            read the text from a file. Then give only the model" // NL // &
          "  --ctx C                window size (2048)" // NL // &
          "  --stride N             step between windows" // NL // KV // LORA // PATHS // DET
    case ("probs")
      t = "Usage: fortransformer probs [options] <model.gguf> <prompt>" // NL // &
          "Show the likeliest next tokens and the entropy." // NL // &
          "  --top-k K              rows to show (10)" // NL // &
          "  --json                 one JSON object" // NL // &
          "  --logit-lens           also show what each layer would predict" // NL // &
          "  --lava                 draw the distribution as an animated SVG lamp" // NL // &
          "  --still | --plain      with --lava, one still image or plain text" // NL // CHAT // NO_THINK // &
          "  --ctx C                context size (2048)" // NL // PATHS // DET
    case ("lava")
      t = "Usage: fortransformer lava [options]" // NL // &
          "  --svg                  write an SVG image to standard output" // NL // &
          "  --still                with --svg, no animation" // NL // &
          "  --no-color             no terminal colors" // NL // &
          "See also: fortransformer probs --lava [--still] model.gguf prompt > lamp.svg" // NL
    case ("embed")
      t = "Usage: fortransformer embed [options] <model.gguf> <text1> [text2 ...]" // NL // &
          "Unit-length embeddings and their cosine similarities." // NL // &
          "  --json                 every value, as one JSON object" // NL // &
          "  --pooling last|mean    last token or average (what the file asks for, else last)" // NL // &
          "  --ctx C                context size (2048)" // NL // PATHS // DET
    case ("diff")
      t = "Usage: fortransformer diff [options] <modelA.gguf> <modelB.gguf> <prompt>" // NL // &
          "Compare the next-token distributions of two models with one vocabulary." // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS // DET
    case ("attn")
      t = "Usage: fortransformer attn [options] <model.gguf> <prompt>" // NL // &
          "Show attention weights as a heat map." // NL // &
          "  --layer L              layer, from 1 (the last)" // NL // &
          "  --head H               head, from 1. 0 averages them (0)" // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS // DET
    case ("imatrix")
      t = "Usage: fortransformer imatrix [options] <model.gguf> <text>" // NL // &
          "Activation energy and outliers of each layer." // NL // &
          "  --file FILE            read the text from a file. Then give only the model" // NL // &
          "  --ctx C                longest text in tokens (512)" // NL // KV // PATHS // DET
    case ("eval")
      t = "Usage: fortransformer eval [options] <model.gguf>" // NL // &
          "Run a small question set and report how many answers match." // NL // &
          "  --suite FILE           your own cases: id, prompt, expected text and an" // NL // &
          "                         optional 'agent', separated by tabs" // NL // &
          "  --max-tokens N, -n     longest reply (128)" // NL // NO_THINK // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS
    case ("agent")
      t = "Usage: fortransformer agent [options] <model.gguf> <goal>" // NL // &
          "Let the model call local tools until it answers. Progress goes to standard error." // NL // &
          "  --max-steps N          most model turns (5)" // NL // &
          "  --max-tokens N, -n     longest turn (192)" // NL // NO_THINK // CHAT // &
          "  --temp T --seed S      sampling" // NL // &
          "  --receipt FILE         write a replayable agent run receipt (greedy only)" // NL // &
          "  --json                 one JSON object" // NL // &
          "  --quiet, -q            no progress lines" // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS // DET
    case ("team")
      t = "Usage: fortransformer team [options] <model.gguf> <goal>" // NL // &
          "A planner, an executor and a verifier share one model. Progress goes to" // NL // &
          "standard error." // NL // &
          "  --max-rounds R         most rounds of draft and review (2)" // NL // &
          "  --max-steps N          most turns for each role (4)" // NL // &
          "  --max-tokens N, -n     longest turn (160)" // NL // NO_THINK // &
          "  --temp T --seed S      sampling" // NL // &
          "  --receipt FILE         write a replayable team run receipt (greedy only)" // NL // &
          "  --kv-pool N            in-memory prefix pool size in 64-token blocks (0)" // NL // &
          "  --save-trace FILE      write the discussion as Markdown" // NL // &
          "  --json                 one JSON object" // NL // &
          "  --quiet, -q            no progress lines" // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS // DET
    case ("pi")
      t = "Usage: fortransformer pi [options] <model.gguf>" // NL // &
          "Research session over local files. In the session: /add notes.txt," // NL // &
          "/index code.f90, /find words, /grounded on, /team question, /board, /context," // NL // &
          "/evidence, /tree, /fork 0 trial, /checkout 0, /help, /quit" // NL // &
          "  --max-tokens N, -n     longest reply (160)" // NL // NO_THINK // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS
    case ("graph")
      t = "Usage: fortransformer graph [options] <file1.f90 | triples.tsv> [...]" // NL // &
          "Relations between modules, types and procedures." // NL // &
          "  --query TEXT           show what is near this name" // NL // &
          "  --imports              index leading USE ONLY symbols and renames" // NL // &
          "  --calls                index scoped CALL edges and unresolved targets" // NL // &
          "  --hops N               how far to follow relations (2)" // NL // &
          "  --json                 one JSON object" // NL
    case ("mcp")
      t = "Usage: fortransformer mcp [options] [model.gguf]" // NL // &
          "Model Context Protocol server on standard input and output." // NL // &
          "  --allow-files          let the client's model read files here" // NL // &
          "  --kv-pool N            in-memory prefix pool size in 64-token blocks (0)" // NL // &
          "  --max-tokens N, -n     longest reply (128)" // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS
    case ("a2a")
      t = "Usage: fortransformer a2a [options] [model.gguf]" // NL // &
          "Agent2Agent card or server on standard input and output." // NL // &
          "  --card | --serve       print the agent card (default), or serve requests" // NL // &
          "  --allow-files          let the model read files here" // NL // &
          "  --ctx C                context size (2048)" // NL // KV // PATHS
    case ("sign")
      t = "Usage: fortransformer sign [options] <file> <signature.ftsig>" // NL // &
          "Sign a file with SLH-DSA, a hash-based signature." // NL // &
          "  --passphrase-stdin     read the passphrase from standard input" // NL // &
          "  --passphrase TEXT      give it here. Other users may see it" // NL
    case ("verify")
      t = "Usage: fortransformer verify <file> <signature.ftsig> <public key in hex>" // NL // &
          "Check a signature." // NL // &
          "  --trust-embedded-key   use the key in the signature file. This shows that the" // NL // &
          "                         file is unchanged, not who signed it" // NL
    case ("doctor")
      t = "Usage: fortransformer doctor" // NL // &
          "Show the compiler, the clock, the memory speed and built-in checks." // NL
    case default
      t = ""
    end select
  end function cli_help_text

  !> True when the command documents exactly this option.
  pure logical function cli_has_option(cmd, name) result(yes)
    character(len=*), intent(in) :: cmd, name
    character(len=:), allocatable :: t
    integer :: from, at, after

    t = cli_help_text(cmd)
    yes = .false.
    if (len(name) < 2) return
    if (name(1:1) /= "-" .or. scan(name, " |," // NL) > 0) return
    from = 1
    do
      at = index(t(from:), " " // name)
      if (at == 0) return
      after = from + at + len(name)
      if (after > len(t)) return
      yes = scan(t(after:after), " ," // NL) == 1
      if (yes) return
      from = after
    end do
  end function cli_has_option

  !> The documented option that looks most like a mistyped one, or "".
  pure function cli_closest_option(cmd, name) result(best)
    character(len=*), intent(in) :: cmd, name
    character(len=:), allocatable :: best
    character(len=:), allocatable :: t
    character(len=24) :: names(96)
    integer :: n, from, at, length

    t = cli_help_text(cmd)
    n = 0
    from = 1
    do while (n < size(names))
      at = index(t(from:), " --")
      if (at == 0) exit
      from = from + at
      length = scan(t(from:), " ," // NL) - 1
      if (length < 1) exit
      n = n + 1
      names(n) = t(from:from + length - 1)
      from = from + length
    end do
    best = ft_ui_suggest_command(name, names(:n))
  end function cli_closest_option
end module ft_cli_help
